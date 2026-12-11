"""Reasoning loop, part 1: self-generated traces, signal probes on seen and held-out prompts, report."""
import tarfile
from ..contracts import artifacts, load, require, save, sha, sources
from ..evaluation import completed, compare
from ..targets import encode, hinted_prompt, parse_completion, prompt
from .data import checked
from .rlcore import parent_adapter, part_rows, phase, reason_policy
from .split_stages import group_summary, grpo_diagnostics, scores

PLACEHOLDER = 'No document-grounded reasoning was produced for this pair.'
KINDS = ('r_control', 'r_grpo')


def choose_trace(row, samples, hinted):
    """First sampled completion that is valid and gold-correct; else first valid hinted one; else a flagged placeholder."""
    for s in samples:
        if s['decision'] == row['true_label']:
            return dict(pair_id=row['pair_id'], reasoning=s['reasoning'], source='sampled')
    for s in hinted:
        if s['decision'] == row['true_label']:
            return dict(pair_id=row['pair_id'], reasoning=s['reasoning'], source='hinted')
    return dict(pair_id=row['pair_id'], reasoning=PLACEHOLDER, source='placeholder')


def trace_stats(rows, traces):
    by = {t['pair_id']: t for t in traces}
    out = {label: dict(sampled=0, hinted=0, placeholder=0) for label in ('Relation', 'No_Relation')}
    for r in rows:
        out[r['true_label']][by[r['pair_id']]['source']] += 1
    n = len(rows)
    total = {k: sum(v[k] for v in out.values()) for k in ('sampled', 'hinted', 'placeholder')}
    return dict(pairs=n, by_label=out, total=total, hinted_fraction=total['hinted'] / n,
                unusable_fraction=total['placeholder'] / n,
                positive_share=sum(r['true_label'] == 'Relation' for r in rows) / n)


def make_sampler(run, seed, adapter):
    """One vLLM engine per GPU stage. Same sampling settings as GRPO rollouts: one request per sample."""
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer
    from .. import gpu
    from .rltrain import sample_seed
    rp = reason_policy(run)['sampling']
    base = gpu.locked(run / 'models.json', 'student')
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True)
    lora = dict(enable_lora=True, max_lora_rank=16) if adapter is not None else {}
    llm = LLM(model=str(base), dtype='bfloat16', max_model_len=4096, gpu_memory_utilization=.75,
              generation_config='vllm', seed=seed, **lora)
    request = None
    if adapter is not None:
        from vllm.lora.request import LoRARequest
        request = LoRARequest('student', 1, str(adapter))

    def sample(rows, arm, n, hinted=False, stream=0, chunk=32, pair_seeds=False):
        # pair_seeds: each sample's seed depends only on (seed, stream, pair, sample index), so a sharded
        # run draws exactly the samples an unsharded run would. The loop's part 1 keeps positional seeds.
        groups = []
        for offset in range(0, len(rows), chunk):
            batch = rows[offset:offset + chunk]
            ids = [tok.encode((hinted_prompt if hinted else prompt)(r, tok, arm), add_special_tokens=False) for r in batch]
            require(all(len(x) + rp['max_new_tokens'] <= 4096 for x in ids), 'Sampling prompt exceeds context; no truncation')
            requests = [{'prompt_token_ids': ids[i]} for i in range(len(batch)) for _ in range(n)]
            params = [SamplingParams(n=1, temperature=rp['temperature'], top_p=1.0, top_k=-1, min_p=0.0,
                      repetition_penalty=1.0, presence_penalty=0.0, frequency_penalty=0.0, max_tokens=rp['max_new_tokens'],
                      seed=pair_seed(seed, stream, batch[i]['pair_id'], j) if pair_seeds else sample_seed(seed, stream, (offset + i) * n + j),
                      stop_token_ids=[tok.eos_token_id], detokenize=False)
                      for i in range(len(batch)) for j in range(n)]
            outputs = llm.generate(requests, sampling_params=params, lora_request=request, use_tqdm=False)
            require(len(outputs) == len(batch) * n, 'Missing samples')
            for i, r in enumerate(batch):
                samples = []
                for o in outputs[i * n:(i + 1) * n]:
                    c = o.outputs[0]
                    require(c.finish_reason in ('stop', 'length'), 'Aborted generation')
                    tail = list(c.token_ids)
                    ended = bool(tail) and tail[-1] == tok.eos_token_id
                    raw = tok.decode(tail[:-1] if ended else tail, skip_special_tokens=False)
                    parsed, errors = parse_completion(raw, r, arm, c.finish_reason == 'length')
                    samples.append(dict(raw=raw, tokens=len(tail), errors=errors,
                                        decision=None if errors else parsed['decision'],
                                        reasoning=None if errors else parsed.get('reasoning')))  # the direct format has none
                groups.append(dict(pair_id=r['pair_id'], doc_id=r['doc_id'], true_label=r['true_label'], samples=samples))
        return groups
    return sample, tok


def pair_seed(seed, stream, pair_id, index):
    from ..contracts import identity
    return int(identity([seed, stream, pair_id, index, 'pair-sample-v1'])[:8], 16) % (2**31 - 1)


def reward_groups(groups):
    return [dict(true_label=g['true_label'], decisions=[s['decision'] for s in g['samples']],
                 rewards=[1 if s['decision'] == g['true_label'] else -1 for s in g['samples']]) for g in groups]


def write_traces(run, name, rows, groups, hinted_groups, origin):
    hinted = {g['pair_id']: g['samples'] for g in hinted_groups}
    traces = [choose_trace(r, g['samples'], hinted.get(r['pair_id'], [])) for r, g in zip(rows, groups)]
    folder = run / 'traces' / name
    require(not folder.exists(), 'Preserve existing trace set')
    save(folder / 'traces.json', traces)
    save(folder / 'sampled_groups.json', groups)
    save(folder / 'hinted_groups.json', hinted_groups)
    stats = trace_stats(rows, traces)
    save(folder / 'manifest.json', dict(sources=sources(), frozen_sha256=sha(run / 'frozen/manifest.json'),
         traces_sha256=sha(folder / 'traces.json'), sampled_sha256=sha(folder / 'sampled_groups.json'),
         hinted_sha256=sha(folder / 'hinted_groups.json'), origin=origin, stats=stats,
         acceptance='Label match and format only; no check that the reasoning is supported by the document',
         hinted_note='Hinted traces were written with the gold label supplied in the prompt'))
    return traces, stats


def traces0(run):
    """Stage 0: the original model writes the first reasoning traces for split part A."""
    checked(run)
    rp = reason_policy()
    seed, n = rp['seed'], rp['sampling']['group_size']
    rows = part_rows(run, 'A')
    sample, tok = make_sampler(run, seed, None)
    groups = sample(rows, 'think', n, stream=0)
    solved = {g['pair_id'] for g in groups if any(s['decision'] == g['true_label'] for s in g['samples'])}
    unsolved = [r for r in rows if r['pair_id'] not in solved]
    hinted = sample(unsolved, 'think', rp['sampling']['hinted_samples'], hinted=True, stream=1) if unsolved else []
    traces, stats = write_traces(run, 'stage0_A', rows, groups, hinted, 'original student model, no adapter')
    summary = group_summary(reward_groups(groups), 0.0, 16)
    by = {t['pair_id']: t for t in traces}
    targets = run / 'targets_reason'
    require(not targets.exists(), 'Preserve existing reasoning targets')
    save(targets / 'train.json', [dict(r, reasoning=by[r['pair_id']]['reasoning'], trace_source=by[r['pair_id']]['source']) for r in rows])
    save(targets / 'manifest.json', dict(sources=sources(), files=artifacts(targets), frozen_sha256=sha(run / 'frozen/manifest.json'),
         trace_set='stage0_A', traces_sha256=sha(run / 'traces/stage0_A/traces.json'), split_part='A', gold_labels=True))
    train = load(targets / 'train.json')
    everything = load(run / 'frozen/train.json')
    for arm in rp['arms']:
        lengths = [len(encode(r, tok, arm, 4096)['input_ids']) for r in train]
        prompts = [len(tok.encode(prompt(r, tok, arm), add_special_tokens=False)) for r in everything + load(run / 'frozen/dev.json')]
        require(max(prompts) + rp['sampling']['max_new_tokens'] <= 4096, 'Reasoning prompt exceeds context')
        save(run / f'token_audit_{arm}.json', dict(passed=True, data=sha(run / 'frozen/manifest.json'), models=sha(run / 'models.json'),
             targets=sha(targets / 'manifest.json'), train_pairs=len(train), max_train_tokens=max(lengths), max_prompt_tokens=max(prompts)))
    save(run / 'stage0.json', dict(stats=stats, sampling=summary, sources=sources(),
         mean_sample_tokens=sum(s['tokens'] for g in groups for s in g['samples']) / (len(groups) * n),
         passed=stats['unusable_fraction'] <= rp['stage0']['max_unusable_fraction']))
    print('STAGE0', stats, flush=True)
    require(stats['unusable_fraction'] <= rp['stage0']['max_unusable_fraction'],
            'Too many pairs without any usable trace; stop for a decision')


def probe(run, part):
    """Signal check with the SFT-1 reasoning model. Part B gates GRPO and yields the control arm's traces."""
    checked(run)
    rp = reason_policy()
    seed, n = rp['seed'], rp['sampling']['group_size']
    out = run / f'probe_{part}.json'
    if out.exists():
        require(part != rp['probe']['gate_part'] or load(out)['passed'], 'Signal probe failed earlier; redesign instead of rerunning')
        return
    adapter = parent_adapter(run, seed, 'think')
    rows = part_rows(run, part)
    sample, _ = make_sampler(run, seed, adapter)
    groups = sample(rows, 'think', n, stream=2 if part == 'A' else 3)
    minimum = rp['probe']['min_mixed_group_fraction'] if part == rp['probe']['gate_part'] else 0.0
    summary = group_summary(reward_groups(groups), minimum, 16)
    extra = {}
    if part == 'B':
        solved = {g['pair_id'] for g in groups if any(s['decision'] == g['true_label'] for s in g['samples'])}
        unsolved = [r for r in rows if r['pair_id'] not in solved]
        hinted = sample(unsolved, 'think', rp['sampling']['hinted_samples'], hinted=True, stream=4) if unsolved else []
        _, stats = write_traces(run, 'sft1_B', rows, groups, hinted, 'SFT-1 reasoning model (one epoch on part A traces)')
        extra = dict(trace_stats=stats)
    else:
        save(run / f'probe_{part}_groups.json', groups)
    invalid = sum(s['decision'] is None for g in groups for s in g['samples'])
    save(out, dict(summary, part=part, seed=seed, seen_in_sft=part == 'A', invalid_sample_fraction=invalid / (len(groups) * n),
         mean_sample_tokens=sum(s['tokens'] for g in groups for s in g['samples']) / (len(groups) * n),
         sources=sources(), data=sha(run / 'frozen/manifest.json'), **extra,
         note='Eight samples per prompt at temperature 1 from the SFT-1 reasoning model; Dev is not used.'))
    print('SIGNAL_PROBE', part, {k: summary[k] for k in ('prompts', 'mixed_groups', 'mixed_group_fraction', 'unanimous_wrong', 'passed')}, flush=True)
    require(summary['passed'], 'Too few mixed reward groups on held-out prompts: GRPO has no signal; stop and redesign')


def report(run):
    checked(run)
    rp = reason_policy()
    seed = rp['seed']
    parent = run / f'dev_think_{seed}_epoch_1'
    label_first = run / f'dev_label_first_{seed}_epoch_1'
    results = dict(sft1_think=scores(parent), sft1_label_first=scores(label_first))
    compare(run / 'frozen', parent, label_first, run / 'label_first_vs_think.json')
    trajectories, diagnostics = {}, {}
    for kind in KINDS:
        final = run / f'dev_{kind}_{seed}'
        results[kind] = scores(final)
        compare(run / 'frozen', parent, final, run / f'{kind}_vs_parent.json')
        ph = phase(run, seed, kind)
        points = {str(step): scores(run / f'dev_{kind}_{seed}_step_{step}')['biored_f1'] for step in ph['checkpoints'][:-1]}
        points[str(ph['checkpoints'][-1])] = results[kind]['biored_f1']
        trajectories[kind] = points
        if ph['grpo']:
            diagnostics[kind] = grpo_diagnostics(run / f'train_{kind}_{seed}')
    compare(run / 'frozen', run / f'dev_r_control_{seed}', run / f'dev_r_grpo_{seed}', run / 'r_grpo_vs_control.json')
    probes = {part: {k: v for k, v in load(run / f'probe_{part}.json').items() if k not in ('sample_counts', 'sources')} for part in ('A', 'B')}
    save(run / 'comparison.json', dict(protocol=rp['protocol'], seed=seed, results=results, trajectories=trajectories,
        grpo_diagnostics=diagnostics, signal_probe=probes, stage0=load(run / 'stage0.json'),
        split=load(run / 'split.json')['summary'], references_direct_same_split=rp['references_direct_same_split'],
        rubric=rp['rubric'], deviation=rp['deviation_from_design_text'], test_inference=False,
        limits='One seed. Traces are accepted on label match and format only; a correct label does not show correct '
               'reasoning. Hinted traces were written with the gold label supplied. Paired intervals are '
               'evaluation-document uncertainty. Dev was inspected in earlier experiments.'))


def export(run):
    files = list(run.glob('*.json'))
    files += [run / 'frozen/manifest.json', run / 'frozen/config.json', run / 'targets/manifest.json',
              run / 'targets_reason/manifest.json', run / 'frozen/dev.json', run / 'frozen/dev.PubTator', run / 'frozen/reference.tar']
    for pattern in ('dev_*/summary.json', 'dev_*/completed.json', 'dev_*/rows.jsonl', 'dev_*/signature.json',
                    'train_*/completed.json', 'train_*/reference.json', 'train_*/steps/*.json', 'traces/*/manifest.json',
                    'traces/*/traces.json', '*tests.log'):
        files += list(run.glob(pattern))
    require(all(p.exists() for p in files), 'Missing report file')
    save(run / 'export_manifest.json', {str(p.relative_to(run)): sha(p) for p in files})
    archive = run / 'reason_part1_report.tar.gz'
    require(not archive.exists(), 'Preserve existing export')
    with tarfile.open(archive, 'w:gz') as t:
        for p in files + [run / 'export_manifest.json']:
            t.add(p, arcname=str(p.relative_to(run)), recursive=False)
    print('REPORT:', archive, '\nSHA256:', sha(archive), flush=True)
