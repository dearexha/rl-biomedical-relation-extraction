"""All-data reasoning SFT: the model A/B recipe with reasoning output, registered Test and BC8 evaluation."""
import tarfile
from pathlib import Path
from ..contracts import artifacts, identity, load, require, save, sha, sources
from ..evaluation import completed, metrics, official
from ..targets import encode, prompt
from .data import checked
from .reason_stages import make_sampler, reward_groups, write_traces
from .rlcore import reason_policy
from .split_stages import group_summary, scores
from .train import epoch_folder, verify_epoch

SHARDS = 4
SEEDS = (3407, 3408)


def shard_of(pair_id):
    return int(identity(['trace-shard-v1', pair_id])[:8], 16) % SHARDS


def trace_shard(run, shard):
    """One of four GPUs: the original model samples reasoning for every Train pair of this shard."""
    checked(run)
    rp = reason_policy(run)
    require(rp.get('experiment') in ('sft', 'sft2') and 0 <= shard < SHARDS, 'Not an all-data reasoning SFT run')
    out = run / 'trace_shards' / f'shard_{shard}.json'
    if out.exists():
        return
    rows = [r for r in load(run / 'frozen/train.json') if shard_of(r['pair_id']) == shard]
    sample, _ = make_sampler(run, rp['seed'], None)
    n = rp['sampling']['group_size']
    groups = sample(rows, 'think', n, stream=0, chunk=256, pair_seeds=True)
    solved = {g['pair_id'] for g in groups if any(s['decision'] == g['true_label'] for s in g['samples'])}
    unsolved = [r for r in rows if r['pair_id'] not in solved]
    hinted = sample(unsolved, 'think', rp['sampling']['hinted_samples'], hinted=True, stream=1, chunk=256, pair_seeds=True) if unsolved else []
    save(out, dict(shard=shard, pairs=[r['pair_id'] for r in rows], groups=groups, hinted=hinted, sources=sources(),
                   data=sha(run / 'frozen/manifest.json')))
    print('TRACE_SHARD', shard, len(rows), 'pairs', len(unsolved), 'unsolved', flush=True)


def merge_traces(run):
    """Combine the shards in frozen order, choose traces, write reasoning targets and prompt-length audits."""
    from transformers import AutoTokenizer
    from .. import gpu
    checked(run)
    rp = reason_policy(run)
    rows = load(run / 'frozen/train.json')
    groups, hinted = {}, []
    for shard in range(SHARDS):
        part = load(run / 'trace_shards' / f'shard_{shard}.json')
        require(part['sources'] == sources() and part['data'] == sha(run / 'frozen/manifest.json'), 'Trace shard from another source or freeze')
        require(part['pairs'] == [r['pair_id'] for r in rows if shard_of(r['pair_id']) == shard], 'Trace shard covers the wrong pairs')
        groups.update({g['pair_id']: g for g in part['groups']})
        hinted += part['hinted']
    require(set(groups) == {r['pair_id'] for r in rows}, 'Shards do not cover frozen Train exactly')
    ordered = [groups[r['pair_id']] for r in rows]
    by_pair = {r['pair_id']: r['true_label'] for r in rows}
    traces, stats = write_traces(run, 'all', rows, ordered, hinted, 'original student model, no adapter; four pair-seeded shards')
    by = {t['pair_id']: t for t in traces}
    targets = run / 'targets_reason'
    require(not targets.exists(), 'Preserve existing reasoning targets')
    save(targets / 'train.json', [dict(r, reasoning=by[r['pair_id']]['reasoning'], trace_source=by[r['pair_id']]['source']) for r in rows])
    save(targets / 'manifest.json', dict(sources=sources(), files=artifacts(targets), frozen_sha256=sha(run / 'frozen/manifest.json'),
         trace_set='all', traces_sha256=sha(run / 'traces/all/traces.json'), split_part=None, gold_labels=True))
    tok = AutoTokenizer.from_pretrained(gpu.locked(run / 'models.json', 'student'), local_files_only=True)
    train = load(targets / 'train.json')
    evaluated = load(run / 'frozen/dev.json') + load(run / 'frozen/test.json') + load(run / 'frozen/bc8.json')
    for arm in [a for a in rp['arms'] if a != 'direct']:
        lengths = [len(encode(r, tok, arm, 4096)['input_ids']) for r in train]
        prompts = [len(tok.encode(prompt(r, tok, arm), add_special_tokens=False)) for r in train + evaluated]
        require(max(prompts) + rp['sampling']['max_new_tokens'] <= 4096, 'Reasoning prompt exceeds context')
        save(run / f'token_audit_{arm}.json', dict(passed=True, data=sha(run / 'frozen/manifest.json'), models=sha(run / 'models.json'),
             targets=sha(targets / 'manifest.json'), train_pairs=len(train), max_train_tokens=max(lengths), max_prompt_tokens=max(prompts)))
    if rp.get('oversample'):
        mixed = [g['pair_id'] for g in ordered if 0 < sum(x['decision'] == g['true_label'] for x in g['samples']) < len(g['samples'])]
        save(run / 'oversample.json', dict(factor=rp['oversample']['factor'], definition=rp['oversample']['definition'],
             pair_ids=mixed, frozen_sha256=sha(run / 'frozen/manifest.json'),
             by_label={lab: sum(by_pair[p] == lab for p in mixed) for lab in ('Relation', 'No_Relation')}))
        print('OVERSAMPLE', len(mixed), 'mixed pairs', flush=True)
    n = rp['sampling']['group_size']
    save(run / 'stage0.json', dict(stats=stats, sampling=group_summary(reward_groups(ordered), 0.0, 16), sources=sources(),
         mean_sample_tokens=sum(s['tokens'] for g in ordered for s in g['samples']) / (len(ordered) * n),
         passed=stats['unusable_fraction'] <= rp['stage0']['max_unusable_fraction']))
    print('TRACES', stats, flush=True)
    require(stats['unusable_fraction'] <= rp['stage0']['max_unusable_fraction'], 'Too many pairs without any usable trace; stop for a decision')


def choose_epoch(means):
    """Highest mean Dev F1; the earliest epoch wins an exact tie."""
    return max(means, key=lambda e: (means[e], -e))


def select(run):
    """Registered rule, per format: highest two-seed mean Dev Relation F1 over epochs 1-5, earliest tie."""
    checked(run)
    rp = reason_policy(run)
    table, epochs, means = {}, {}, {}
    for arm in rp['arms']:
        table[arm], means[arm] = {}, {}
        for epoch in range(1, 6):
            table[arm][str(epoch)] = {str(s): scores(run / f'dev_{arm}_{s}_epoch_{epoch}') for s in SEEDS}
            means[arm][epoch] = sum(v['biored_f1'] for v in table[arm][str(epoch)].values()) / len(SEEDS)
        epochs[arm] = choose_epoch(means[arm])
    save(run / 'sft_comparison.json', dict(scores=table, means=means, selected_epochs=epochs, rule=rp['sft']['selection'],
         performance_floor=None, test_inference=False))
    save(run / 'selection.json', dict(passed=True, epoch=None, epochs=epochs, means=means, sources=sources(), rule=rp['sft']['selection']))
    print('SELECTED', epochs, {a: round(means[a][e], 4) for a, e in epochs.items()}, flush=True)


def adapters(run, arm, seed):
    """Registered model A (selected epoch) and model B (one further pass) of one format and seed."""
    epoch = load(run / 'selection.json')['epochs'][arm]
    ep = epoch_folder(run, arm, seed, epoch)
    verify_epoch(run / f'train_{arm}_{seed}', epoch, load(ep / 'completed.json')['signature'])
    b = run / f'train_rc_{arm}_{seed}' / 'adapter'
    proof = load(b.parent / 'completed.json')
    require(proof['passed'] and proof['adapter'] == artifacts(b), 'Model B adapter missing or changed')
    out = dict(A=(ep / 'adapter', run / f'dev_{arm}_{seed}_epoch_{epoch}'), B=(b, run / f'dev_rc_{arm}_{seed}'))
    if f'g_{arm}' in reason_policy(run)['phases']:
        g = run / f'train_g_{arm}_{seed}' / 'adapter'
        proof = load(g.parent / 'completed.json')
        require(proof['passed'] and proof['adapter'] == artifacts(g), 'Model G adapter missing or changed')
        out['G'] = (g, run / f'dev_g_{arm}_{seed}')
    return out


def names(run, arm):
    return ('A', 'B') + (('G',) if f'g_{arm}' in reason_policy(run)['phases'] else ())


def freeze(run):
    """Freeze receipt before any Test/BC8 inference: adapters, Dev scores and the rule."""
    checked(run)
    out = run / 'reason_final_freeze.json'
    require(not out.exists(), 'Preserve the existing freeze receipt')
    require(not any(run.glob('final_*/rows.jsonl')), 'Test/BC8 inference before the freeze receipt; stop')
    rp = reason_policy(run)
    models = {}
    for arm in rp['arms']:
        for seed in SEEDS:
            for name, (adapter, dev) in adapters(run, arm, seed).items():
                models[f'{arm}:{name}:{seed}'] = dict(arm=arm, model=name, seed=seed, adapter=str(adapter),
                    files=artifacts(adapter), dev=scores(dev), role=rp['final']['models'][name]['role'])
    save(out, dict(protocol=rp['protocol'], approved=rp['approved'], rule=rp['final']['rule'], vote=rp['final']['vote'],
         models=models, selection=load(run / 'selection.json'), frozen_manifest_sha256=sha(run / 'frozen/manifest.json'),
         scope={k: load(run / 'frozen/manifest.json')['scope'][k] for k in rp['final']['splits']}, sources=sources()))
    print('REASON_FREEZE', sorted(models), flush=True)


def final_eval(run, key, split):
    from .evaluate import generate
    checked(run)
    receipt = load(run / 'reason_final_freeze.json')
    require(receipt['frozen_manifest_sha256'] == sha(run / 'frozen/manifest.json') and split in ('test', 'bc8'), 'Freeze changed or unknown split')
    entry = receipt['models'][key]
    adapter = Path(entry['adapter'])
    require(artifacts(adapter) == entry['files'], 'Registered adapter changed')
    generate(run, adapter, run / f"final_{split}_{entry['arm']}_{entry['model']}_{entry['seed']}", split, entry['seed'], entry['arm'],
             dict(model=entry['model'], freeze_sha256=sha(run / 'reason_final_freeze.json')))


def vote(run, arm, split, models=('A', 'B')):
    rows = load(run / f'frozen/{split}.json')
    count = {r['pair_id']: 0 for r in rows}
    need = len(models) * len(SEEDS) // 2  # 2 of 4 for A/B; 3 of 6 with G.
    for name in models:
        for seed in SEEDS:
            journal, _, _ = completed(run / f'final_{split}_{arm}_{name}_{seed}', split)
            require(len(journal) == len(rows), 'Incomplete journal for the vote')
            for j in journal:
                count[j['pair_id']] += j['decision'] == 'Relation'
    preds = [dict(r, decision='Relation' if count[r['pair_id']] >= need else 'No_Relation') for r in rows]
    m = metrics(preds, load(run / 'frozen/manifest.json')['scope'][split]['unreachable'])
    work = run / (f'vote_{split}_{arm}' if models == ('A', 'B') else f"vote_{split}_{arm}_{''.join(models)}")
    work.mkdir(exist_ok=True)
    scorer = official(preds, run / 'frozen', split, work)
    require(scorer == (m['TP'], m['FP'], m['FN']), 'Vote does not reconcile with the released scorer')
    return {k: m[k] for k in ('TP', 'FP', 'FN', 'precision', 'recall', 'biored_f1')}


def report(run):
    checked(run)
    rp = reason_policy(run)
    receipt = load(run / 'reason_final_freeze.json')
    results = {}
    for key, entry in receipt['models'].items():
        row = dict(arm=entry['arm'], model=entry['model'], seed=entry['seed'], role=entry['role'], dev=entry['dev']['biored_f1'])
        for split in rp['final']['splits']:
            folder = run / f"final_{split}_{entry['arm']}_{entry['model']}_{entry['seed']}"
            _, summary, sig = completed(folder, split)
            require(summary['official_reconciled'] and sig['freeze_sha256'] == sha(run / 'reason_final_freeze.json'), 'Unregistered or unreconciled final evaluation')
            row[split] = {k: summary[k] for k in ('TP', 'FP', 'FN', 'invalid', 'pairs', 'precision', 'recall', 'biored_f1')}
        results[key] = row
    means = {}
    for arm in rp['arms']:
        for name in names(run, arm):
            for split in ('dev',) + tuple(rp['final']['splits']):
                vals = [results[f'{arm}:{name}:{s}'][split] if split == 'dev' else results[f'{arm}:{name}:{s}'][split]['biored_f1'] for s in SEEDS]
                means[f'{arm}:{name}:{split}'] = sum(vals) / len(vals)
    votes = {f'{arm}:{split}': vote(run, arm, split) for arm in rp['arms'] for split in rp['final']['splits']}
    votes.update({f'{arm}:ABG:{split}': vote(run, arm, split, ('A', 'B', 'G')) for arm in rp['arms'] if 'G' in names(run, arm)
                  for split in rp['final']['splits']})
    save(run / 'reason_final_report.json', dict(protocol=rp['protocol'], rule=receipt['rule'], results=results, means=means, votes=votes,
         selected_epochs=load(run / 'selection.json')['epochs'], traces=load(run / 'stage0.json')['stats'],
         references_direct=rp['references_direct'], metric='Binary relation existence between gold entity pairs (released scorer, to_binary)',
         limits='Traces accepted on label match and format only; hinted traces written with the gold label supplied; '
                'two seeds; Dev selected the epoch; earlier, different models were evaluated on Test.'))
    files = [p for p in run.glob('*.json')] + [run / 'frozen/manifest.json', run / 'targets_reason/manifest.json', run / 'traces/all/manifest.json']
    for pattern in ('dev_*/summary.json', 'dev_*/completed.json', 'final_*/summary.json', 'final_*/completed.json',
                    'final_*/rows.jsonl', 'final_*/signature.json', 'train_*/completed.json', 'vote_*/official.txt', '*tests.log'):
        files += list(run.glob(pattern))
    archive = run / 'reason_sft_report.tar.gz'
    require(not archive.exists(), 'Preserve existing export')
    save(run / 'export_manifest.json', {str(p.relative_to(run)): sha(p) for p in files})
    with tarfile.open(archive, 'w:gz') as t:
        for p in files + [run / 'export_manifest.json']:
            t.add(p, arcname=str(p.relative_to(run)), recursive=False)
    print('REASON_SFT_REPORT', {k: round(v, 4) for k, v in means.items()}, '\nVOTES', {k: round(v['biored_f1'], 4) for k, v in votes.items()},
          '\nREPORT:', archive, '\nSHA256:', sha(archive), flush=True)
