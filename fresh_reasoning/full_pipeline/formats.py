"""Format comparison E1 for both seeds, and the zero-shot floor. Dev only.

Label-first SFT 1 of seed 3408 is trained on the stage-0 traces of half A with the recipe of seed 3407. The original model
without an adapter is scored on Dev in the direct format. The report compares the three formats per seed with the paired
document bootstrap. Its inputs are the Dev journals of the split run (direct), loop part 1 (seed 3407) and the plateau run
(reasoning-first, seed 3408). It also checks that every model of a seed saw the same training order.
"""
import json
import tarfile
from pathlib import Path
from ..contracts import artifacts, load, require, save, sha, sources
from ..evaluation import compare, completed
from .convert import DATA_FILES, journal_reference, same_train_dev
from .data import checked

ARM = 'label_first'
SEEDS = (3407, 3408)
SCORE_KEYS = ('TP', 'FP', 'FN', 'TN', 'invalid', 'pairs', 'precision', 'recall', 'biored_f1')
PAIRS = (('direct', 'label_first'), ('direct', 'think'), ('label_first', 'think'))  # (left, right): right minus left
ZERO_SHOT = 'dev_zero_shot_direct'


def policy(run):
    from .rlcore import reason_policy
    rp = reason_policy(run)
    require(rp.get('experiment') == 'formats', 'Not a formats run')
    return rp


def inputs(run):
    """The plateau run (--recover-from), the split run (--direct-from) and loop part 1, named by the plateau run."""
    request = load(run / 'request.json')
    plateau, split = Path(request['recover_from']), Path(request['direct_from'])
    return plateau, split, Path(load(plateau / 'plateau_import.json')['part1_run'])


def existing(plateau, split, part1):
    """Where the models of the comparison that already exist were trained and scored: (run, arm, seed)."""
    return {'direct_3407': (split, 'direct', 3407), 'direct_3408': (split, 'direct', 3408),
            'think_3407': (part1, 'think', 3407), 'label_first_3407': (part1, 'label_first', 3407),
            'think_3408': (plateau, 'think', 3408)}


def order_sha(run, arm, seed):
    return sha(run / f'train_{arm}_{seed}/epochs/epoch_1/order.json')


def same_orders(orders, expected):
    """Every model of a seed saw one training order, the one registered for that seed."""
    for seed in SEEDS:
        mine = {v for k, v in orders.items() if k.endswith(f'_{seed}')}
        if len(mine) != 1 or not next(iter(mine)).startswith(expected[str(seed)]):
            return False
    return True


def formats_import(run):
    require(not (run / 'formats_import.json').exists(), 'Preserve existing import')
    fm, _ = checked(run)
    rp = policy(run)
    seed = rp['seed']
    plateau, split, part1 = inputs(run)
    for name, source in (('part1', part1), ('plateau', plateau), ('split', split)):
        old = load(source / 'frozen/manifest.json')
        for file in DATA_FILES:
            require(sha(source / 'frozen' / file) == old['files'][file], f'{name} run input changed: {file}')
        require(same_train_dev(fm, old), f'New freeze differs from the {name} Train/Dev data; stop')
        require(load(run / 'models.json') == load(source / 'models.json'), 'Student model lock differs: ' + name)
        require(load(run / 'split.json')['documents'] == load(source / 'split.json')['documents'], 'Document split differs: ' + name)

    # The recipe of label-first SFT 1, seed 3407: same loss weights and one epoch on the same targets.
    part1_policy = load(Path(__file__).parent / 'reason_policy.json')
    require(rp['loss_weights'] == part1_policy['loss_weights'] and rp['sft'] | dict(targets=None, same_as=None) ==
            part1_policy['sft'] | dict(targets=None, same_as=None), 'Recipe differs from loop part 1')
    require(ARM in part1_policy['arms'], 'Loop part 1 has no label-first arm')

    # Stage-0 traces of half A, re-registered under this run's code and freeze, exactly as the plateau run did for seed 3408.
    from .rlcore import part_rows
    rows_a = part_rows(run, 'A')
    m0 = load(part1 / 'traces/stage0_A/manifest.json')
    require(sha(part1 / 'traces/stage0_A/traces.json') == m0['traces_sha256'], 'Part-1 stage-0 traces changed')
    traces0 = load(part1 / 'traces/stage0_A/traces.json')
    require([t['pair_id'] for t in traces0] == [r['pair_id'] for r in rows_a], 'Stage-0 traces do not cover half A exactly')
    folder, targets = run / 'traces/stage0_A', run / 'targets_reason'
    require(not folder.exists() and not targets.exists(), 'Preserve existing traces and targets')
    save(folder / 'traces.json', traces0)
    save(folder / 'manifest.json', dict(sources=sources(), frozen_sha256=sha(run / 'frozen/manifest.json'), traces_sha256=sha(folder / 'traces.json'),
         imported_from=str(part1 / 'traces/stage0_A'), source_traces_sha256=m0['traces_sha256'], origin=m0['origin'], stats=m0['stats'],
         acceptance=m0['acceptance']))
    by = {t['pair_id']: t for t in traces0}
    train = [dict(r, reasoning=by[r['pair_id']]['reasoning'], trace_source=by[r['pair_id']]['source']) for r in rows_a]
    require(train == load(part1 / 'targets_reason/train.json'), 'Rebuilt SFT 1 targets differ from the part-1 targets')
    seed0 = load(part1 / f'train_{ARM}_3407/epochs/epoch_1/completed.json')['signature']
    require(seed0['arm'] == ARM and seed0['targets'] == sha(part1 / 'targets_reason/manifest.json'),
            'Label-first SFT 1 of seed 3407 was not trained on these targets')
    save(targets / 'train.json', train)
    save(targets / 'manifest.json', dict(sources=sources(), files=artifacts(targets), frozen_sha256=sha(run / 'frozen/manifest.json'),
         trace_set='stage0_A', traces_sha256=sha(folder / 'traces.json'), split_part='A', gold_labels=True))

    from transformers import AutoTokenizer
    from .. import gpu
    from ..targets import encode, prompt
    tok = AutoTokenizer.from_pretrained(gpu.locked(run / 'models.json', 'student'), local_files_only=True)
    lengths = [len(encode(r, tok, ARM, 4096)['input_ids']) for r in train]
    prompts = [len(tok.encode(prompt(r, tok, ARM), add_special_tokens=False)) for r in load(run / 'frozen/train.json') + load(run / 'frozen/dev.json')]
    require(max(prompts) + rp['sampling']['max_new_tokens'] <= 4096, 'Label-first prompt exceeds context')
    save(run / f'token_audit_{ARM}.json', dict(passed=True, data=sha(run / 'frozen/manifest.json'), models=sha(run / 'models.json'),
         targets=sha(targets / 'manifest.json'), train_pairs=len(train), max_train_tokens=max(lengths), max_prompt_tokens=max(prompts)))

    # Dev journals and training orders of the five models that already exist.
    journals, orders = {}, {}
    for name, (source, arm, s) in existing(plateau, split, part1).items():
        journals[name] = journal_reference(source / f'dev_{arm}_{s}_epoch_1', fm)
        require(load(source / f'train_{arm}_{s}/epochs/epoch_1/completed.json')['passed'], 'Training not completed: ' + name)
        orders[name] = order_sha(source, arm, s)
    require(same_orders({k: v for k, v in orders.items()}, rp['expected_order_sha256_prefix']), 'Existing models of a seed saw different training orders')
    save(run / 'formats_import.json', dict(protocol=rp['protocol'], plateau_run=str(plateau), split_run=str(split), part1_run=str(part1),
         sources=sources(), data=sha(run / 'frozen/manifest.json'), models=sha(run / 'models.json'), dev_journals=journals, orders=orders,
         traces=dict(sha256=sha(folder / 'traces.json'), source_sha256=m0['traces_sha256'], stats=m0['stats']),
         seed_3407_signature_targets=seed0['targets'], data_files_identical=True, split_identical=True, seed=seed))
    print('FORMATS_IMPORT', json.dumps({k: round(v['biored_f1'], 4) for k, v in journals.items()}), flush=True)


def imported(run):
    receipt = load(run / 'formats_import.json')
    require(receipt['sources'] == sources() and receipt['data'] == sha(run / 'frozen/manifest.json') and
            receipt['models'] == sha(run / 'models.json'), 'Import receipt belongs to other code or data')
    return receipt


def zero_shot(run):
    """The original model, no adapter, on Dev in the direct format: the floor every trained model is measured against."""
    from .evaluate import generate
    checked(run)
    zs = policy(run)['zero_shot']
    require(zs['split'] == 'dev' and zs['arm'] == 'direct', 'Zero-shot run is registered for Dev in the direct format only')
    generate(run, None, run / ZERO_SHOT, 'dev', zs['seed'], zs['arm'], dict(kind='zero_shot', model=zs['model']))


def scores(folder):
    _, summary, _ = completed(folder, 'dev')
    require(summary['official_reconciled'], 'Unreconciled Dev evaluation: ' + str(folder))
    return {k: summary[k] for k in SCORE_KEYS}


def report(run):
    checked(run)
    rp, receipt = policy(run), imported(run)
    seed = rp['seed']
    require(not (run / 'formats_comparison.json').exists(), 'Preserve the existing report')
    for entry in receipt['dev_journals'].values():
        require(sha(Path(entry['folder']) / 'summary.json') == entry['summary_sha256'], 'Imported Dev journal changed')
    folders = {k: Path(v['folder']) for k, v in receipt['dev_journals'].items()}
    folders[f'{ARM}_{seed}'] = run / f'dev_{ARM}_{seed}_epoch_1'
    orders = dict(receipt['orders'], **{f'{ARM}_{seed}': order_sha(run, ARM, seed)})
    require(same_orders(orders, rp['expected_order_sha256_prefix']), 'Label-first SFT 1 of seed 3408 saw another training order')
    equivalent = sorted({e['frozen_manifest_sha256'] for e in receipt['dev_journals'].values()})
    deltas = {}
    for s in SEEDS:
        for left, right in PAIRS:
            out = run / f'formats_{right}_minus_{left}_{s}.json'
            compare(run / 'frozen', folders[f'{left}_{s}'], folders[f'{right}_{s}'], out, equivalent)
            deltas[f'{right}_minus_{left}_{s}'] = {k: load(out)[k] for k in ('delta', 'document_bootstrap_95')}
    dev = {k: scores(v) for k, v in folders.items()}
    means = {arm: sum(dev[f'{arm}_{s}']['biored_f1'] for s in SEEDS) / len(SEEDS) for arm in rp['formats']}
    save(run / 'formats_comparison.json', dict(protocol=rp['protocol'], question=rp['question'], dev=dev, two_seed_mean_f1=means,
        deltas=deltas, zero_shot=scores(run / ZERO_SHOT), zero_shot_spec=rp['zero_shot'], orders=orders, same_order_per_seed=True,
        rule=rp['rule'], test_inference=False,
        limits='Two seeds; intervals are evaluation-document uncertainty for one trained model, not seed uncertainty. Only the '
               'output format differs within a seed. The direct models come from the split run, the reasoning models from loop part 1 '
               'and the plateau run, all on byte-identical Train and Dev data. Dev was inspected in earlier experiments.'))
    files = [p for p in run.glob('*.json')] + [run / 'frozen/manifest.json', run / 'frozen/config.json', run / 'traces/stage0_A/manifest.json']
    for pattern in ('dev_*/summary.json', 'dev_*/completed.json', 'dev_*/rows.jsonl', 'dev_*/signature.json', 'train_*/completed.json',
                    'train_*/epochs/epoch_1/order.json', '*tests.log'):
        files += sorted(run.glob(pattern))
    archive = run / 'reason_formats_report.tar.gz'
    require(not archive.exists(), 'Preserve existing export')
    save(run / 'export_manifest.json', {str(p.relative_to(run)): sha(p) for p in files})
    with tarfile.open(archive, 'w:gz') as t:
        for p in files + [run / 'export_manifest.json']:
            t.add(p, arcname=str(p.relative_to(run)), recursive=False)
    print('FORMATS Dev', {k: round(v['biored_f1'], 4) for k, v in dev.items()},
          '\nzero-shot', {k: round(v, 4) if isinstance(v, float) else v for k, v in scores(run / ZERO_SHOT).items()},
          '\ndeltas', {k: [round(v['delta'], 4)] + [round(x, 4) for x in v['document_bootstrap_95']] for k, v in deltas.items()},
          '\nREPORT:', archive, '\nSHA256:', sha(archive), flush=True)
