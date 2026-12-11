"""Stages specific to the document-split SFT/GRPO experiment: signal probe and report."""
import tarfile
from collections import defaultdict
from ..contracts import load, require, save, sha, sources
from ..evaluation import completed, compare
from ..targets import parse_completion, prompt
from .data import checked
from .rlcore import part_rows, phase, phase_parent, split_policy

SEEDS = (3407, 3408)
B_KINDS = ('continued', 'grpo', 'grpo_nokl')
SCORE_KEYS = ('TP', 'FP', 'FN', 'TN', 'invalid', 'pairs', 'precision', 'recall', 'biored_f1')


def group_summary(groups, minimum, prompts_per_update):
    """Share of prompts whose sampled answers disagree in reward: the only source of GRPO signal."""
    n = len(groups)
    require(n > 0, 'Empty signal probe')
    mixed = sum(len(set(g['rewards'])) > 1 for g in groups)
    by_label = defaultdict(lambda: dict(samples=0, correct=0, invalid=0))
    for g in groups:
        c = by_label[g['true_label']]
        c['samples'] += len(g['rewards'])
        c['correct'] += sum(r > 0 for r in g['rewards'])
        c['invalid'] += sum(d is None for d in g['decisions'])
    fraction = mixed / n
    return dict(prompts=n, mixed_groups=mixed, mixed_group_fraction=fraction,
        unanimous_correct=sum(set(g['rewards']) == {1} for g in groups),
        unanimous_wrong=sum(set(g['rewards']) == {-1} for g in groups),
        sample_counts={k: dict(v) for k, v in by_label.items()},
        expected_fraction_of_updates_with_signal=1 - (1 - fraction) ** prompts_per_update,
        minimum_mixed_group_fraction=minimum, passed=fraction >= minimum)


def probe(run, seed):
    """Before any GRPO: do the annealed parent's sampled answers on held-out part B disagree often enough?"""
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    from transformers import AutoTokenizer
    from .. import gpu
    from .rltrain import sample_seed
    checked(run)
    sp = split_policy()
    out = run / f'probe_{seed}.json'
    if out.exists():
        require(load(out)['passed'], 'Signal probe failed earlier; redesign instead of rerunning')
        return
    G = sp['probe']['group_size']
    adapter = phase_parent(run, seed, 'grpo')
    rows = part_rows(run, 'B')
    base = gpu.locked(run / 'models.json', 'student')
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True)
    llm = LLM(model=str(base), dtype='bfloat16', max_model_len=4096, gpu_memory_utilization=.75, enable_lora=True,
              max_lora_rank=16, generation_config='vllm', seed=seed)
    request = LoRARequest('student', 1, str(adapter))
    groups = []
    for offset in range(0, len(rows), 32):
        batch = rows[offset:offset + 32]
        ids = [tok.encode(prompt(r, tok, 'direct'), add_special_tokens=False) for r in batch]
        # Same sampling settings as GRPO rollouts: one request per sample with its own seed.
        requests = [{'prompt_token_ids': ids[i]} for i in range(len(batch)) for _ in range(G)]
        params = [SamplingParams(n=1, temperature=sp['probe']['temperature'], top_p=1.0, top_k=-1, min_p=0.0,
                  repetition_penalty=1.0, presence_penalty=0.0, frequency_penalty=0.0, max_tokens=256,
                  seed=sample_seed(seed, 0, (offset + i) * G + j), stop_token_ids=[tok.eos_token_id], detokenize=False)
                  for i in range(len(batch)) for j in range(G)]
        outputs = llm.generate(requests, sampling_params=params, lora_request=request, use_tqdm=False)
        require(len(outputs) == len(batch) * G, 'Missing probe samples')
        for i, r in enumerate(batch):
            decisions, rewards = [], []
            for o in outputs[i * G:(i + 1) * G]:
                c = o.outputs[0]
                require(c.finish_reason in ('stop', 'length'), 'Aborted probe generation')
                tail = list(c.token_ids)
                ended = bool(tail) and tail[-1] == tok.eos_token_id
                raw = tok.decode(tail[:-1] if ended else tail, skip_special_tokens=False)
                parsed, errors = parse_completion(raw, r, 'direct', c.finish_reason == 'length')
                decision = None if errors else parsed['decision']
                decisions.append(decision)
                rewards.append(1 if decision == r['true_label'] else -1)
            groups.append(dict(pair_id=r['pair_id'], doc_id=r['doc_id'], true_label=r['true_label'],
                               decisions=decisions, rewards=rewards))
    save(run / f'probe_{seed}_groups.json', groups)
    summary = group_summary(groups, sp['probe']['min_mixed_group_fraction'], sp['phases']['grpo']['prompts_per_update'])
    save(out, dict(summary, seed=seed, part='B', sources=sources(), data=sha(run / 'frozen/manifest.json'),
         split=sha(run / 'split.json'), groups_sha256=sha(run / f'probe_{seed}_groups.json'),
         note='Sampled at temperature 1 from the annealed SFT parent on held-out Train part B; Dev is not used.'))
    print('SIGNAL_PROBE', seed, summary, flush=True)
    require(summary['passed'], 'Too few mixed reward groups on held-out prompts: GRPO has no signal; stop and redesign')


def grpo_diagnostics(folder):
    steps = [load(p) for p in sorted((folder / 'steps').glob('*.json'))]
    require(steps, 'Missing GRPO diagnostics')
    groups = sum(s['prompt_exposures'] for s in steps)
    zero = sum(s['zero_variance_groups'] for s in steps)
    kls = [s['mean_kl'] for s in steps]
    samples = sum(s['samples'] for s in steps)
    return dict(updates=len(steps), groups=groups, zero_variance_groups=zero, zero_variance_fraction=zero / groups,
        updates_without_signal=sum(s['zero_variance_groups'] == s['prompt_exposures'] for s in steps),
        mean_kl=sum(kls) / len(kls), max_kl=max(kls), mean_entropy=sum(s['entropy'] for s in steps) / len(steps),
        sampled_predicted_relation_share=sum(s['predicted_relation'] for s in steps) / samples,
        sampled_invalid_fraction=sum(s['invalid'] for s in steps) / samples, sampled_tokens=sum(s['sampled_tokens'] for s in steps),
        kl_is_sampled_token_estimate=True, rollout_accuracy_is_not_held_out_accuracy=True)


def scores(folder):
    _, summary, _ = completed(folder, 'dev')
    require(summary['official_reconciled'], 'Unreconciled Dev evaluation')
    return {k: summary[k] for k in SCORE_KEYS}


def report(run):
    checked(run)
    sp = split_policy()
    results, trajectories, diagnostics, probes = {}, {}, {}, {}
    for seed in SEEDS:
        sft, parent = run / f'dev_direct_{seed}_epoch_1', run / f'dev_anneal_{seed}'
        results[str(seed)] = dict(sft=scores(sft), anneal=scores(parent))
        compare(run / 'frozen', sft, parent, run / f'anneal_vs_sft_{seed}.json')
        trajectories[str(seed)], diagnostics[str(seed)] = {}, {}
        probes[str(seed)] = {k: v for k, v in load(run / f'probe_{seed}.json').items() if k != 'sample_counts'}
        for kind in B_KINDS:
            final = run / f'dev_{kind}_{seed}'
            results[str(seed)][kind] = scores(final)
            compare(run / 'frozen', parent, final, run / f'{kind}_vs_parent_{seed}.json')
            if kind != 'continued':
                compare(run / 'frozen', run / f'dev_continued_{seed}', final, run / f'{kind}_vs_control_{seed}.json')
            ph = phase(run, seed, kind)
            points = {str(step): scores(run / f'dev_{kind}_{seed}_step_{step}')['biored_f1'] for step in ph['checkpoints'][:-1]}
            points[str(ph['checkpoints'][-1])] = results[str(seed)][kind]['biored_f1']
            trajectories[str(seed)][kind] = points
            if ph['grpo']:
                diagnostics[str(seed)][kind] = grpo_diagnostics(run / f'train_{kind}_{seed}')
    means = {k: sum(results[str(s)][k]['biored_f1'] for s in SEEDS) / len(SEEDS) for k in ('sft', 'anneal') + B_KINDS}
    save(run / 'comparison.json', dict(protocol=sp['protocol'], results=results, means=means, trajectories=trajectories,
        grpo_diagnostics=diagnostics, signal_probe=probes, split=load(run / 'split.json')['summary'],
        primary_endpoint=sp['primary_endpoint'], kl_hard_stop=sp['kl_hard_stop'], behaviour_stop=sp['behaviour_stop'],
        grpo_nokl_note=sp['grpo_nokl_note'], test_inference=False, reasoning_supervision=False,
        exposure_matching='Same held-out part B prompt schedule, parent, update count and learning rate for every kind; '
                          'generated tokens and compute are not matched',
        interpretation_limits='Dev is used for no selection here, but was inspected in earlier experiments. Two seeds '
                              'do not estimate seed variance. Paired intervals are evaluation-document uncertainty.'))


def export(run):
    files = list(run.glob('*.json'))
    files += [run / 'frozen/manifest.json', run / 'frozen/config.json', run / 'targets/manifest.json',
              run / 'frozen/dev.json', run / 'frozen/dev.PubTator', run / 'frozen/reference.tar']
    for pattern in ('dev_*/summary.json', 'dev_*/completed.json', 'dev_*/rows.jsonl', 'dev_*/signature.json',
                    'train_*/completed.json', 'train_*/token_counts_per_epoch.json', 'train_*/reference.json',
                    'train_*/steps/*.json', '*tests.log'):
        files += list(run.glob(pattern))
    require(all(p.exists() for p in files), 'Missing report file')
    save(run / 'export_manifest.json', {str(p.relative_to(run)): sha(p) for p in files})
    archive = run / 'split_report.tar.gz'
    require(not archive.exists(), 'Preserve existing export')
    with tarfile.open(archive, 'w:gz') as t:
        for p in files + [run / 'export_manifest.json']:
            t.add(p, arcname=str(p.relative_to(run)), recursive=False)
    print('REPORT:', archive, '\nSHA256:', sha(archive), flush=True)
