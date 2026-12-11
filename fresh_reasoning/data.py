"""Strict PubTator parsing and reconciliation with the hashed released scorer."""
from collections import Counter, defaultdict
from itertools import combinations
import random
import re
from pathlib import Path
from .contracts import require, sha, save, load, identity, sources

RELATIONS = {'Association', 'Bind', 'Comparison', 'Conversion', 'Cotreatment',
             'Drug_Interaction', 'Negative_Correlation', 'Positive_Correlation'}
ALLOWED = {tuple(sorted(x)) for x in [
    ('ChemicalEntity', 'ChemicalEntity'), ('ChemicalEntity', 'DiseaseOrPhenotypicFeature'),
    ('ChemicalEntity', 'GeneOrGeneProduct'), ('DiseaseOrPhenotypicFeature', 'GeneOrGeneProduct'),
    ('GeneOrGeneProduct', 'GeneOrGeneProduct')]}
MARKERS = ('[E1]', '[/E1]', '[E2]', '[/E2]')


def key(doc, a, b):
    return (doc, *sorted((a, b)))


def parse(path, allow_dangling=False):
    """allow_dangling only for external test sets: gold relations naming an unannotated entity are
    kept as unreachable gold (scored as false negatives), never silently dropped."""
    docs = {}
    for block in re.split(r'\n\s*\n', Path(path).read_text().strip()):
        doc = block.split('|', 1)[0]
        require(doc not in docs, 'Duplicate document: ' + doc)
        parts, entities, spans, gold, directions, dangling = {}, {}, defaultdict(set), set(), [], set()
        annotations, kept, pending = [], [], []
        for line in block.splitlines():
            if re.match(r'^\d+\|[ta]\|', line):
                d, section, text = line.split('|', 2)
                require(d == doc and section not in parts, 'Duplicate text section')
                parts[section] = text
                kept.append(line)
                continue
            f = line.split('\t')
            require(f[0] == doc, 'Document identity mismatch')
            if len(f) == 6 and f[1].isdigit() and f[2].isdigit():
                _, a, b, mention, kind, raw = f
                a, b = int(a), int(b)
                ids = sorted(set(re.split(r'[,;]', raw)))
                require(all(ids), 'Empty normalized identifier')
                annotations.append((a, b, mention, kind, ids))
                for ident in ids:
                    if ident not in entities:
                        entities[ident] = dict(type=kind, mentions=[])
                    require(ident in ('-', '-1') or entities[ident]['type'] == kind, 'Conflicting entity type')
                    if mention not in entities[ident]['mentions']:
                        entities[ident]['mentions'].append(mention)
                    spans[ident].add((a, b))
                kept.append(line)
            elif len(f) in (4, 5) and f[1] in RELATIONS:
                pending.append((f[2], f[3]))
            elif len(f) == 4 and (f[3] in ('Left_to_Right', 'Right_to_Left', 'No_Direct', 'Both')
                                  or f[3].startswith('Subject:')):
                if f[3].startswith('Subject:'):
                    require(f[3][8:] in (f[1], f[2]), 'Direction subject is not a pair member')
                directions.append(f[1:])
            else:
                raise ValueError('Unknown PubTator record: ' + line)
        require(set(parts) == {'t', 'a'}, 'Missing title/abstract: ' + doc)
        text = parts['t'] + ' ' + parts['a']
        for a, b, mention, _, _ in annotations:
            require(0 <= a < b <= len(text) and text[a:b] == mention, f'Offset mismatch: {doc}/{a}:{b}')
        for a, b in pending:
            if a in entities and b in entities:
                gold.add(key(doc, a, b))
            else:
                require(allow_dangling, f'Dangling relation: {doc}/{a}/{b}')
                dangling.add(key(doc, a, b))
        for a, b, _ in directions:
            require(key(doc, a, b) in gold | dangling, 'Direction without relation')
        docs[doc] = dict(text=text, entities=entities, spans={i: sorted(v) for i, v in spans.items()},
                         gold=gold, directions=len(directions), lines=kept, dangling=sorted(dangling))
    require(docs, 'Empty PubTator input')
    return docs


def candidates(docs):
    rows, unreachable = [], []
    for doc, d in sorted(docs.items()):
        keys = set()
        for a, b in combinations(sorted(set(d['entities']) - {'-', '-1'}), 2):
            types = [d['entities'][i]['type'] for i in (a, b)]
            if set(types) == {'GeneOrGeneProduct', 'SequenceVariant'}:
                continue
            normalized = ['GeneOrGeneProduct' if t == 'SequenceVariant' else t for t in types]
            if tuple(sorted(normalized)) not in ALLOWED:
                continue
            k = key(doc, a, b)
            keys.add(k)
            rows.append(dict(pair_id=identity(k), doc_id=doc, entity1_id=a, entity2_id=b,
                entity1=d['entities'][a], entity2=d['entities'][b], text=d['text'],
                entity1_spans=d['spans'][a], entity2_spans=d['spans'][b],
                true_label='Relation' if k in d['gold'] else 'No_Relation'))
        # Gold outside the released scorer's type scope is excluded; self-pairs
        # inside that scope remain unreachable FNs, as in the historical scorer.
        scoped_gold = {k for k in d['gold'] if tuple(sorted(d['entities'][i]['type'] for i in k[1:]))
                       not in {('DiseaseOrPhenotypicFeature', 'DiseaseOrPhenotypicFeature'),
                               ('GeneOrGeneProduct', 'SequenceVariant'), ('GeneOrGeneProduct', 'OrganismTaxon')}}
        unreachable.extend(sorted(scoped_gold - keys))
        unreachable.extend(d.get('dangling', []))  # Unannotated entity: no candidate can exist
    return rows, unreachable


def audit_splits(splits):
    for a, b in combinations(splits, 2):
        require(not set(splits[a]) & set(splits[b]), f'Document overlap: {a}/{b}')
        normalized = lambda docs: {re.sub(r'\W+', '', d['text']).casefold() for d in docs.values()}
        require(not normalized(splits[a]) & normalized(splits[b]), f'Normalized text overlap: {a}/{b}')


def sentences(text):
    ends = [0] + [m.end() for m in re.finditer(r'[.!?]\s+', text)] + [len(text)]
    return [dict(id=f'S{i+1}', start=a, end=b, text=text[a:b])
            for i, (a, b) in enumerate(( (a, b) for a, b in zip(ends, ends[1:]) if b > a))]


def marked(row, allow_missing=False):
    # Same reversible event-sweep policy as marked_refresh_4b/mentions.py.
    text = row['text']
    require(not any(m in text for m in MARKERS), 'Reserved entity marker in source')
    events = defaultdict(lambda: [0, 0])
    for role in (1, 2):
        require(allow_missing or row[f'entity{role}_spans'], 'Target has no mention')
        for a, b in set(map(tuple, row[f'entity{role}_spans'])):
            require(0 <= a < b <= len(text), 'Invalid target span')
            events[a][role-1] += 1
            events[b][role-1] -= 1
    events[0]; events[len(text)]
    out, active, stack, previous = [], [0, 0], [], 0
    for position in sorted(events):
        out.append(text[previous:position])
        active = [a + b for a, b in zip(active, events[position])]
        desired = [i+1 for i, n in enumerate(active) if n > 0]
        common = 0
        while common < min(len(stack), len(desired)) and stack[common] == desired[common]:
            common += 1
        out.extend(f'[/E{i}]' for i in reversed(stack[common:]))
        out.extend(f'[E{i}]' for i in desired[common:])
        stack, previous = desired, position
    result = ''.join(out)
    restored = result
    for m in MARKERS:
        restored = restored.replace(m, '')
    require(restored == text and not stack, 'Entity marking changed source')
    return result


def marked_sentences(row):
    marked(row)  # validate full targets before splitting spans at display boundaries
    result = []
    for s in sentences(row['text']):
        fragment = dict(text=s['text'])
        for role in (1, 2):
            fragment[f'entity{role}_spans'] = [(max(a, s['start'])-s['start'], min(b, s['end'])-s['start'])
                for a, b in row[f'entity{role}_spans'] if a < s['end'] and b > s['start']]
        result.append(dict(s, text=marked(fragment, allow_missing=True)))
    return result


def strata(row):
    memberships = [{s['id'] for s in sentences(row['text']) for a, b in row[f'entity{i}_spans']
                    if s['start'] <= a and b <= s['end']} for i in (1, 2)]
    return '/'.join([row['true_label'], *sorted([row['entity1']['type'], row['entity2']['type']]),
                     'same_sentence' if memberships[0] & memberships[1] else 'cross_sentence'])


def freeze(train, dev, test, out, config, reference):
    from marked_refresh_4b.reference import source_functions, reference_keys
    require(not out.exists(), 'Freeze output must be new')
    cfg = load(config)
    paths = dict(train=train, dev=dev, test=test)
    for split, path in paths.items():
        require(sha(path) == cfg['hashes'][split], 'Unexpected gold version: ' + split)
    splits = {s: parse(p) for s, p in paths.items()}
    audit_splits(splits)
    ns = source_functions(reference)  # validates archive SHA, then extracts only known functions
    # Reconcile scope against the actual released candidate enumerator.
    from marked_refresh_4b.reference import parse_gold
    all_rows, report = {}, {}
    for split, docs in splits.items():
        rows, unreachable = candidates(docs)
        _, released, _ = reference_keys(parse_gold(paths[split]), ns)
        require({key(r['doc_id'], r['entity1_id'], r['entity2_id']) for r in rows} == released,
                'Released candidate enumerator disagrees: ' + split)
        all_rows[split] = rows
        report[split] = dict(documents=len(docs), pairs=len(rows),
            positives=sum(r['true_label'] == 'Relation' for r in rows),
            direction_rows=sum(d['directions'] for d in docs.values()), unreachable=unreachable)
    rng = random.Random(cfg['pilot_seed'])
    doc_ids = sorted(splits['train'])
    pilot_docs = set(rng.sample(doc_ids, cfg['pilot_documents']))
    train_rows = []
    for is_pilot in (False, True):
        pool = [r for r in all_rows['train'] if (r['doc_id'] in pilot_docs) == is_pilot]
        positives = [r for r in pool if r['true_label'] == 'Relation']
        negatives = [r for r in pool if r['true_label'] == 'No_Relation']
        negatives = rng.sample(negatives, min(len(negatives), round(len(positives) * cfg['negative_ratio'])))
        train_rows.extend(dict(r, partition='pilot' if is_pilot else 'main') for r in positives + negatives)
    train_rows.sort(key=lambda r: r['pair_id'])
    out.mkdir(parents=True)
    save(out / 'train.json', train_rows)
    save(out / 'pilot.json', [r for r in train_rows if r['partition'] == 'pilot'])
    for split in ('dev', 'test'):
        save(out / (split + '.json'), all_rows[split])
    # Keep original gold for scorer reconciliation. No Test generation occurs in freeze.
    for s, p in paths.items():
        (out / (s + '.PubTator')).write_bytes(p.read_bytes())
    (out / 'reference.tar').write_bytes(reference.read_bytes())
    save(out / 'config.json', cfg)
    save(out / 'manifest.json', dict(protocol=cfg['protocol'], sources=sources(),
        inputs={s: dict(path=str(p.resolve()), sha256=sha(p)) for s, p in paths.items()},
        scope=report, pilot_documents=sorted(pilot_docs),
        selection=dict(Counter(r['partition'] + '/' + strata(r) for r in train_rows)),
        unique_pairs=len(train_rows), repeated_exposures=0,
        historical_test_exposure=True, demonstration_count=0,
        teacher_pretraining_exposure='unknown',
        files={p.name: sha(p) for p in out.iterdir() if p.is_file()}))
    return report
