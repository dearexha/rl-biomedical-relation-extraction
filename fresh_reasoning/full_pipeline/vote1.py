"""Vote E4' of four one-epoch direct models on all Train pairs (registered 2026-11-22).

Members: the epoch-1 adapters of the five-epoch run of model A (seeds 3407, 3408), imported read-only, and two
one-epoch models trained here with the same recipe (seeds 3409, 3410). Under a constant learning rate and a per-epoch
shuffle seeded by seed + epoch - 1, an epoch-1 adapter is the adapter of a one-epoch run. Threshold 2 of 4 comes from the
registered vote E4. Members and threshold are frozen before any Test or BC8 inference; every member is evaluated once
per split and the vote is computed from these decisions and reconciled with the released scorer.
"""
import json
import random
import shutil
import tarfile
from collections import defaultdict
from pathlib import Path
from ..contracts import artifacts, load, require, save, sha, sources
from ..evaluation import completed, metrics, official
from .data import HERE, checked
from .train import epoch_folder, verify_epoch

SCORE_KEYS = ('TP', 'FP', 'FN', 'invalid', 'pairs', 'precision', 'recall', 'biored_f1')


def vote_policy():
    return load(HERE / 'vote1_policy.json')


def member(seed):
    return f'A1_{seed}'


# ---- pure logic (covered by vote1_checks) ----

def vote(rows, decisions, min_votes):
    """Rows with the vote's decision: Relation if at least `min_votes` members say Relation. decisions: member -> pair -> label."""
    require(all(set(d) == {r['pair_id'] for r in rows} for d in decisions.values()), 'A member has no decision for some pair')
    return [dict(r, decision='Relation' if sum(d[r['pair_id']] == 'Relation' for d in decisions.values()) >= min_votes else 'No_Relation')
            for r in rows]


def same_training_recipe(new_cfg, old_cfg, keys):
    return all(new_cfg.get(k) == old_cfg.get(k) for k in keys)


def paired_bootstrap(left, right, unreachable, docs, resamples=2000, seed=3407):
    """Delta F1 (right - left) and its 95% document-bootstrap interval; rows carry doc_id and decision."""
    by_l, by_r, by_u = defaultdict(list), defaultdict(list), defaultdict(list)
    for x in left:
        by_l[x['doc_id']].append(x)
    for x in right:
        by_r[x['doc_id']].append(x)
    for k in unreachable:
        by_u[k[0]].append(k)
    rng, deltas = random.Random(seed), []
    for _ in range(resamples):
        chosen = rng.choices(docs, k=len(docs))
        u = [k for d in chosen for k in by_u[d]]
        deltas.append(metrics([x for d in chosen for x in by_r[d]], u)['biored_f1'] - metrics([x for d in chosen for x in by_l[d]], u)['biored_f1'])
    deltas.sort()
    lo, hi = int(.025 * resamples) - 1, int(.975 * resamples) - 1
    return dict(delta=metrics(right, unreachable)['biored_f1'] - metrics(left, unreachable)['biored_f1'],
                document_bootstrap_95=[deltas[lo], deltas[hi]], resamples=resamples)


# ---- stages ----

def source_chain(final_run):
    """The final-evaluation run names the recovery run, which names the five-epoch run that trained model A."""
    recovery = Path(load(final_run / 'final_freeze.json')['source_run'])
    full = Path(load(recovery / 'recovery_import.json')['source_run'])
    return recovery, full


def vote_import(run):
    from .convert import journal_reference
    request = load(run / 'request.json')
    final_run = Path(request['recover_from'])
    require(not (run / 'vote_import.json').exists(), 'Preserve existing import')
    fm, tm = checked(run)
    vp = vote_policy()
    recovery, full = source_chain(final_run)
    old_f, old_t = load(full / 'frozen/manifest.json'), load(full / 'targets/manifest.json')
    for folder, manifest in (('frozen', old_f), ('targets', old_t)):
        for name, digest in manifest['files'].items():
            require(sha(full / folder / name) == digest, f'Five-epoch run input changed: {folder}/{name}')
    data = {k: v for k, v in old_f['files'].items() if k != 'config.json'}
    require({k: fm['files'].get(k) for k in data} == data and all(fm['scope'][k] == old_f['scope'][k] for k in ('train', 'dev', 'test')) and
            tm['files'] == old_t['files'], 'Train/Dev/Test data differ from the five-epoch run')
    new_cfg, old_cfg = load(run / 'frozen/config.json'), load(full / 'frozen/config.json')
    require(same_training_recipe(new_cfg, old_cfg, vp['training_keys']) and old_cfg['epochs'] == 5 and new_cfg['epochs'] == vp['epochs'] == 1,
            'Training recipe differs from model A beyond the number of epochs')
    require(load(run / 'models.json') == load(full / 'models.json'), 'Student model lock differs')
    members = {}
    for seed in vp['imported_seeds']:
        ep = epoch_folder(full, 'direct', seed, 1)
        proof = load(ep / 'completed.json')
        verify_epoch(full / f'train_direct_{seed}', 1, proof['signature'])
        sig = proof['signature']
        require(sig['data'] == sha(full / 'frozen/manifest.json') and sig['targets'] == sha(full / 'targets/manifest.json') and
                sig['arm'] == 'direct' and sig['seed'] == seed and proof['epoch'] == 1 and proof['steps'] * 4 >= proof['examples'],
                'Epoch-1 adapter was not trained on the five-epoch run\'s data')
        order = load(ep / 'order.json')
        require(len(order) == proof['examples'] == len(load(run / 'targets/train.json')), 'Epoch 1 did not see every Train pair once')
        target = run / 'imported' / member(seed) / 'adapter'
        require(not target.exists(), 'Preserve existing member copy')
        shutil.copytree(ep / 'adapter', target)
        require(artifacts(target) == proof['adapter'], 'Member copy differs')
        members[member(seed)] = dict(seed=seed, origin='epoch 1 of the five-epoch run of model A', source=str(ep / 'adapter'), files=proof['adapter'],
                                     training_signature=sig, order_sha256=sha(ep / 'order.json'),
                                     dev=journal_reference(full / f'dev_direct_{seed}_epoch_1', fm))
    save(run / 'vote_import.json', dict(protocol=vp['protocol'], final_run=str(final_run), recovery_run=str(recovery), five_epoch_run=str(full),
         sources=sources(), data=sha(run / 'frozen/manifest.json'), models=sha(run / 'models.json'), members=members,
         equivalence=vp['equivalence'], five_epoch_frozen_manifest_sha256=sha(full / 'frozen/manifest.json'), nothing_retrained=True))
    print('VOTE_IMPORT', json.dumps({n: round(m['dev']['biored_f1'], 4) for n, m in members.items()}), flush=True)


def imported(run):
    receipt = load(run / 'vote_import.json')
    require(receipt['sources'] == sources() and receipt['data'] == sha(run / 'frozen/manifest.json') and
            receipt['models'] == sha(run / 'models.json'), 'Import receipt belongs to other code or data')
    return receipt


def vote_freeze(run):
    """Members, threshold and prompt-length audit, fixed before any Test or BC8 inference."""
    from transformers import AutoTokenizer
    from .. import gpu
    from ..targets import prompt
    checked(run)
    vp = vote_policy()
    out = run / 'vote1_freeze.json'
    require(not out.exists(), 'Preserve the existing freeze receipt')
    require(not any(run.glob('final_*/rows.jsonl')), 'Test/BC8 inference before the freeze receipt; stop')
    receipt = imported(run)
    members = {}
    for seed in vp['imported_seeds']:
        m = receipt['members'][member(seed)]
        adapter = run / 'imported' / member(seed) / 'adapter'
        require(artifacts(adapter) == m['files'], 'Imported member changed')
        require(sha(Path(m['dev']['folder']) / 'summary.json') == m['dev']['summary_sha256'], 'Imported Dev journal changed')
        members[member(seed)] = dict(seed=seed, origin=m['origin'], adapter=str(adapter), files=m['files'], dev_folder=m['dev']['folder'],
                                     dev_biored_f1=m['dev']['biored_f1'])
    for seed in vp['trained_seeds']:
        ep = epoch_folder(run, 'direct', seed, 1)
        _, proof = verify_epoch(run / f'train_direct_{seed}', 1, load(ep / 'completed.json')['signature'])
        _, dev, _ = completed(run / f'dev_direct_{seed}_epoch_1', 'dev')
        members[member(seed)] = dict(seed=seed, origin='one-epoch run of this package', adapter=str(ep / 'adapter'), files=proof['adapter'],
                                     dev_folder=str(run / f'dev_direct_{seed}_epoch_1'), dev_biored_f1=dev['biored_f1'])
    require(len(members) == vp['rule']['members'], 'Vote needs exactly its registered members')
    tok = AutoTokenizer.from_pretrained(gpu.locked(run / 'models.json', 'student'), local_files_only=True)
    lengths = {}
    for split in vp['final']['splits']:
        n = [len(tok.encode(prompt(r, tok, 'direct'), add_special_tokens=False)) for r in load(run / f'frozen/{split}.json')]
        require(max(n) + 256 <= 4096, f'{split} prompt exceeds context; no truncation')
        lengths[split] = dict(prompts=len(n), max_prompt_tokens=max(n))
    save(out, dict(protocol=vp['protocol'], approved=vp['approved'], rule=vp['rule'], final_rule=vp['final']['rule'], members=members,
         prompt_tokens=lengths, frozen_manifest_sha256=sha(run / 'frozen/manifest.json'),
         scope={k: load(run / 'frozen/manifest.json')['scope'][k] for k in vp['final']['splits']}, sources=sources()))
    print('VOTE_FREEZE', {n: round(m['dev_biored_f1'], 4) for n, m in members.items()}, 'rule', vp['rule']['decision'], flush=True)


def final_folder(run, seed, split):
    return run / f'final_{split}_{member(seed)}'


def vote_final(run, seed, split):
    from .evaluate import generate
    checked(run)
    vp = vote_policy()
    receipt = load(run / 'vote1_freeze.json')
    require(receipt['frozen_manifest_sha256'] == sha(run / 'frozen/manifest.json') and split in vp['final']['splits'], 'Freeze changed or unknown split')
    entry = receipt['members'][member(seed)]
    adapter = Path(entry['adapter'])
    require(artifacts(adapter) == entry['files'], 'Registered member changed')
    generate(run, adapter, final_folder(run, seed, split), split, seed, 'direct',
             dict(model=member(seed), freeze_sha256=sha(run / 'vote1_freeze.json')))


def member_rows(run, receipt, split):
    """member -> journal rows of one split (Dev from the members' Dev journals, Test and BC8 from this run)."""
    out = {}
    for name, m in receipt['members'].items():
        folder = Path(m['dev_folder']) if split == 'dev' else final_folder(run, m['seed'], split)
        rows, summary, sig = completed(folder, split)
        if split != 'dev':
            require(summary['official_reconciled'] and sig['freeze_sha256'] == sha(run / 'vote1_freeze.json'), 'Unregistered or unreconciled final evaluation')
        out[name] = (rows, summary)
    return out


def vote_report(run):
    from ..data import parse
    checked(run)
    vp = vote_policy()
    receipt = load(run / 'vote1_freeze.json')
    require(receipt['frozen_manifest_sha256'] == sha(run / 'frozen/manifest.json'), 'Freeze changed')
    require(not (run / 'vote1_report.json').exists(), 'Preserve the existing report')
    fm = load(run / 'frozen/manifest.json')
    k = vp['rule']['min_votes']
    results, comparisons, thresholds = {}, {}, {}
    for split in ('dev',) + tuple(vp['final']['splits']):
        rows = load(run / f'frozen/{split}.json')
        unreachable = fm['scope'][split]['unreachable']
        per = member_rows(run, receipt, split)
        decisions = {}
        for name, (journal, _) in per.items():
            require({j['pair_id'] for j in journal} == {r['pair_id'] for r in rows}, f'{name} journal does not cover {split}')
            decisions[name] = {j['pair_id']: j['decision'] for j in journal}
        voted = vote(rows, decisions, k)
        m = metrics(voted, unreachable)
        work = run / f'vote_{split}'
        work.mkdir(exist_ok=True)
        require(official(voted, run / 'frozen', split, work) == (m['TP'], m['FP'], m['FN']), 'Vote does not reconcile with the released scorer')
        results[split] = dict(vote={x: m[x] for x in SCORE_KEYS}, members={n: {x: s[x] for x in SCORE_KEYS} for n, (_, s) in per.items()},
                              member_mean_f1=sum(s['biored_f1'] for _, s in per.values()) / len(per))
        docs = sorted(parse(run / 'frozen' / f'{split}.PubTator', allow_dangling=split == 'bc8'))
        for name, (journal, _) in per.items():
            comparisons[f'{split}_vote_vs_{name}'] = paired_bootstrap([dict(r, decision=decisions[name][r['pair_id']]) for r in rows], voted, unreachable, docs)
        if split == 'dev':
            # Every threshold on Dev, for description only: the registered threshold was not chosen here.
            thresholds = {str(t): {x: metrics(vote(rows, decisions, t), unreachable)[x] for x in ('TP', 'FP', 'FN', 'biored_f1')} for t in range(1, 5)}
    save(run / 'vote1_report.json', dict(protocol=vp['protocol'], question=vp['question'], rule=vp['rule'], members={n: {x: m[x] for x in ('seed', 'origin', 'dev_biored_f1')} for n, m in receipt['members'].items()},
         results=results, comparisons=comparisons, dev_thresholds_descriptive=thresholds, references=vp['references'],
         metric='Binary relation existence between gold entity pairs (released BioRED scorer, to_binary); not relation type or novelty',
         limits='Two members are epoch-1 adapters of a five-epoch run (equivalent to one-epoch runs under the constant schedule, up to GPU '
                'nondeterminism); two are one-epoch runs of this package. The threshold comes from E4, which was read off Dev. Bootstrap '
                'intervals are over evaluation documents, not training seeds. Earlier, different models were evaluated on Test.'))
    files = [run / 'vote1_report.json', run / 'vote1_freeze.json', run / 'vote_import.json', run / 'frozen/manifest.json', run / 'frozen/config.json']
    for pattern in ('final_*/summary.json', 'final_*/completed.json', 'final_*/signature.json', 'final_*/rows.jsonl', 'dev_*/summary.json',
                    'dev_*/completed.json', 'dev_*/rows.jsonl', 'dev_*/signature.json', 'vote_*/official.txt', 'train_*/completed.json',
                    'train_*/epochs/epoch_1/order.json', '*tests.log'):
        files += sorted(run.glob(pattern))
    archive = run / 'vote1_report.tar.gz'
    require(not archive.exists(), 'Preserve existing export')
    save(run / 'export_manifest.json', {str(p.relative_to(run)): sha(p) for p in files})
    with tarfile.open(archive, 'w:gz') as t:
        for p in files + [run / 'export_manifest.json']:
            t.add(p, arcname=str(p.relative_to(run)), recursive=False)
    print('VOTE1', {s: (round(r['vote']['biored_f1'], 4), round(r['member_mean_f1'], 4)) for s, r in results.items()},
          '\nREPORT:', archive, '\nSHA256:', sha(archive), flush=True)
