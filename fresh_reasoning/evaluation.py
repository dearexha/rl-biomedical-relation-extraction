"""Full-coverage metrics, official scorer reconciliation and paired document bootstrap."""
from collections import defaultdict
import contextlib
import io
import random
from .contracts import require, save, load, sha, verified, Journal
from .data import parse, key


def metrics(rows, unreachable=()):
    tp = fp = fn = tn = invalid = correct = 0
    for r in rows:
        gold = r['true_label'] == 'Relation'
        pred = r['decision'] == 'Relation'
        invalid += r['decision'] is None
        correct += r['decision'] == r['true_label']
        tp += gold and pred
        fp += not gold and pred
        fn += gold and not pred
        tn += not gold and not pred
    fn += len(unreachable)
    ratio = lambda a, b: a / b if b else 0.0
    f1 = ratio(2*tp, 2*tp+fp+fn)
    # Candidate macro-F1 excludes unreachable gold, which has no candidate row.
    candidate_fn = fn - len(unreachable)
    macro = (ratio(2*tp, 2*tp+fp+candidate_fn) + ratio(2*tn, 2*tn+fp+candidate_fn)) / 2
    return dict(TP=tp, FP=fp, FN=fn, TN=tn, precision=ratio(tp, tp+fp), recall=ratio(tp, tp+fn),
        biored_f1=f1, candidate_macro_f1=macro, invalid=invalid, strict_accuracy=ratio(correct, len(rows)),
        pairs=len(rows), unreachable_gold=len(unreachable),
        invalid_policy='Abstain: emit no positive relation for extraction/scorer; invalids separately '
                       'count as wrong in strict accuracy. Candidate macro-F1 uses emitted binary relations.')


def official(rows, frozen, split, out):
    from marked_refresh_4b.reference import source_functions
    ns = source_functions(frozen / 'reference.tar')
    docs = parse(frozen / (split + '.PubTator'), allow_dangling=split == 'bc8')
    by_doc = defaultdict(list)
    for r in rows:
        if r['decision'] == 'Relation':
            by_doc[r['doc_id']].append((r['entity1_id'], r['entity2_id']))
    # Old scorer misreads BioRED direction rows as relations. Remove directions
    # in BOTH files; preserve entity IDs/offsets and all binary gold pairs.
    for name, is_gold in (('gold', True), ('predicted', False)):
        lines = []
        for doc, data in docs.items():
            for line in data['lines']:
                fields = line.split('\t')
                if len(fields) == 6:
                    fields[5] = fields[5].replace(';', ',')
                    line = '\t'.join(fields)
                lines.append(line)
            pairs = [(k[1], k[2]) for k in sorted(data['gold'])] if is_gold else by_doc[doc]
            lines.extend(f'{doc}\tAssociation\t{a}\t{b}\tNovel' for a, b in pairs)
            lines.append('')
        (out / (name + '.PubTator')).write_text('\n'.join(lines) + '\n')
    with contextlib.redirect_stdout(io.StringIO()):
        ns['eval'](str(out / 'gold.PubTator'), str(out / 'predicted.PubTator'),
                   str(out / 'official.txt'), to_binary=True)
    tp, fp, fn = map(int, (out / 'official.txt').read_text().splitlines()[0].split('\t')[2:5])
    # The released scorer cannot read gold relations whose entity is unannotated (BC8 only); they
    # are withheld from its input and added back as false negatives, exactly as our metrics count them.
    return tp, fp, fn + sum(len(d.get('dangling', [])) for d in docs.values())


def finish(journal, rows, unreachable, frozen, split, seconds, tokens):
    require(set(journal.rows) == {r['pair_id'] for r in rows}, 'Partial evaluation')
    preds = [dict(r, **{k: journal.rows[r['pair_id']][k] for k in ('decision',)}) for r in rows]
    summary = metrics(preds, unreachable)
    if split in ('dev', 'test', 'bc8'):
        require(official(preds, frozen, split, journal.folder) == tuple(summary[k] for k in ('TP', 'FP', 'FN')),
                'Official scorer disagreement')
    save(journal.folder / 'summary.json', dict(summary, split=split, seconds_this_session=seconds,
         generated_tokens_this_session=tokens, tokens_per_second_this_session=tokens/max(seconds, 1e-9),
         official_reconciled=split in ('dev', 'test', 'bc8')))
    journal.complete(summary_sha256=sha(journal.folder / 'summary.json'))


def completed(folder, expected_split):
    signature = load(folder / 'signature.json')
    require(signature['split'] == expected_split, 'Evaluation split differs')
    rows = [__import__('json').loads(s) for s in (folder / 'rows.jsonl').read_text().splitlines()]
    journal = Journal(folder, signature, [r['pair_id'] for r in rows])
    receipt = load(folder / 'completed.json')
    require(receipt['summary_sha256'] == sha(folder / 'summary.json'), 'Summary changed')
    return rows, load(folder / 'summary.json'), signature


def compare(frozen, left, right, out, equivalent=()):
    m = verified(frozen)
    l, lm, ls = completed(left, 'dev')
    r, rm, rs = completed(right, 'dev')
    expected = {r['pair_id'] for r in load(frozen / 'dev.json')}
    require({r['pair_id'] for r in l} == {r['pair_id'] for r in r} == expected, 'Missing comparison rows')
    # `equivalent`: manifest hashes of freezes proven byte-identical in data (an import receipt); only the code hash differs.
    allowed = {sha(frozen / 'manifest.json'), *equivalent}
    require(ls['data'] in allowed and rs['data'] in allowed, 'Evaluation inputs differ')
    right_map = {r['pair_id']: r for r in r}
    require(all(x['doc_id'] == right_map[x['pair_id']]['doc_id'] and
                x['true_label'] == right_map[x['pair_id']]['true_label'] for x in l), 'Gold identity differs')
    by_l, by_r, by_u = defaultdict(list), defaultdict(list), defaultdict(list)
    for row in l: by_l[row['doc_id']].append(row)
    for row in r: by_r[row['doc_id']].append(row)
    for k in m['scope']['dev']['unreachable']: by_u[k[0]].append(k)
    docs = sorted(parse(frozen / 'dev.PubTator'))
    rng = random.Random(3407)
    deltas = []
    for _ in range(2000):
        chosen = rng.choices(docs, k=len(docs))
        u = [k for doc in chosen for k in by_u[doc]]
        deltas.append(metrics([x for d in chosen for x in by_r[d]], u)['biored_f1'] -
                      metrics([x for d in chosen for x in by_l[d]], u)['biored_f1'])
    deltas.sort()
    save(out, dict(left=lm, right=rm, delta=rm['biored_f1']-lm['biored_f1'],
         document_bootstrap_95=[deltas[49], deltas[1949]], resamples=2000,
         note='Paired evaluation-document uncertainty, not training-seed uncertainty.'))


def final_report(frozen, lock, root, out):
    verified(frozen)
    cfg = load(frozen / 'config.json')
    promotion = load(root / 'test_promotion.json')
    require(promotion['data'] == sha(frozen / 'manifest.json') and promotion['models'] == sha(lock),
            'Final report promotion identity differs')
    expected = {r['pair_id'] for r in load(frozen / 'test.json')}
    result = {}
    for arm, prefix in (('selected', 'test'), ('retained', 'baseline_test')):
        per_seed = {}
        for seed in cfg['seeds']:
            rows, summary, sig = completed(root / f'{prefix}_{seed}', 'test')
            require({r['pair_id'] for r in rows} == expected and summary['official_reconciled'], 'Incomplete Test')
            require(sig['data'] == promotion['data'] and sig['models'] == promotion['models'], 'Final Test inputs differ')
            per_seed[str(seed)] = summary
        result[arm] = dict(per_seed=per_seed, arithmetic_mean_f1=sum(x['biored_f1'] for x in per_seed.values()) / len(per_seed))
    save(out, dict(selected_variant=promotion['selected_arm'], results=result,
        historical_test_exposure=True, gold_sha256=cfg['hashes']['test'],
        note='Gold-entity binary relation existence, fixed pre-Test Dev selection. '
             'Arithmetic means, not ensemble predictions. Two seeds do not precisely estimate seed uncertainty.'))
