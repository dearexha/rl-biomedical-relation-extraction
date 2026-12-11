"""Read-only v1 audit and a separately frozen, bounded teacher confirmation.

Old source archives are hashed as data, never imported or executed. Nothing in
the original run is rewritten or retroactively marked approved.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path, PurePosixPath
import random
import re
import tarfile
from .contracts import ROOT, require, load, save, sha, sources, Journal, verified
from .targets import normalize_completion, parse_completion, PARSER_PROTOCOL
from .teacher_policy import TEACHER_PROTOCOL
from .grounding import assessed_record


def historical_manifest(run, archives):
    """Validate archived sources as bytes; never import an earlier run's code."""
    run = Path(run)
    frozen = run / 'frozen'
    m = load(frozen / 'manifest.json')
    for name, digest in m['files'].items():
        require(Path(name).name == name and sha(frozen / name) == digest, 'Legacy frozen file changed: ' + name)
    require(load(frozen / 'config.json')['hashes'] == load(ROOT / 'config.json')['hashes'], 'Gold version differs')
    for split, digest in load(ROOT / 'config.json')['hashes'].items():
        require(sha(frozen / (split+'.PubTator')) == digest, 'Pinned legacy gold bytes differ: ' + split)
    archive = next((run / p for p in archives
                    if (run / p).is_file()), None)
    require(archive is not None, 'Missing original code.tar.gz; preserve the old DAG source archive')
    with tarfile.open(archive) as t:
        for name, digest in m['sources'].items():
            if name.startswith('../marked_refresh_4b/'):
                require(name.split('/')[-1] in ('reference.py', 'modeling.py', 'mentions.py', 'common.py'), 'Unknown source dependency')
                target = 'marked_refresh_4b/' + name.split('/')[-1]
            else:
                require('..' not in PurePosixPath(name).parts and not name.startswith('/'), 'Unsafe source name')
                target = 'fresh_reasoning/' + name
            member = t.getmember(target)
            require(member.isfile() and member.size < 2_000_000, 'Invalid archived source member')
            require(hashlib.sha256(t.extractfile(member).read()).hexdigest() == digest, 'Legacy code archive differs: ' + name)
    return m, archive


def legacy_run(run):
    run = Path(run); frozen = run / 'frozen'
    m, archive = historical_manifest(run, ('dag_teacher/code.tar.gz', 'dag_preflight/code.tar.gz'))
    require(m['protocol'] == 'fresh-reasoning-v1', 'Expected the completed v1 run')
    rows = load(frozen / 'train.json')
    teacher = run / 'teacher'
    for name in ('completed.json', 'signature.json', 'rows.jsonl'):
        require((teacher / name).is_file(), 'Incomplete legacy teacher')
    sig = load(teacher / 'signature.json')
    require(sig['purpose'] == 'teacher' and sig['teacher_smoke'] is False and sig['split'] == 'train'
            and sig['data'] == sha(frozen / 'manifest.json') and sig['models'] == sha(run / 'models.json'),
            'Legacy teacher identity differs')
    journal = Journal(teacher, sig, [r['pair_id'] for r in rows])
    for row in rows:
        rec = journal.rows[row['pair_id']]
        require(rec['true_label'] == row['true_label'] and rec['doc_id'] == row['doc_id']
                and rec['entity1_id'] == row['entity1_id'] and rec['entity2_id'] == row['entity2_id'],
                'Legacy row identity differs')
        require(rec['raw_sha256'] == hashlib.sha256(rec['raw'].encode()).hexdigest(), 'Legacy raw output hash differs')
    return rows, journal, dict(run=str(run.resolve()), frozen_sha256=sha(frozen / 'manifest.json'),
        teacher_sha256=sha(teacher / 'completed.json'), models_sha256=sha(run / 'models.json'),
        code_archive_sha256=sha(archive), original_signature=sig)


def interpreted(row, rec, teacher=False):
    parsed, errors = (assessed_record(row, rec) if teacher else
                      parse_completion(rec['raw'], row, 'reasoning', rec['truncated']))
    normalized, normalization = normalize_completion(rec['raw'])
    return dict(pair_id=row['pair_id'], doc_id=row['doc_id'], true_label=row['true_label'],
        raw=rec['raw'], raw_sha256=rec['raw_sha256'], normalized_raw=normalized, normalization=normalization,
        parsed=parsed, errors=errors, truncated=rec['truncated'], decision=parsed['decision'] if not errors else None)


def summary(records):
    confusion, errors, labels = Counter(), Counter(), defaultdict(Counter)
    for r in records:
        label = r['true_label']
        confusion[label + ' -> ' + (r['decision'] or 'INVALID')] += 1
        errors.update(r['errors'])
        labels[label]['total'] += 1
        labels[label]['valid'] += not r['errors']
        labels[label]['correct'] += r['decision'] == label
    n = len(records)
    per_label = {k: dict(v, agreement=v['correct']/v['total']) for k, v in labels.items()}
    valid = sum(not r['errors'] for r in records)
    correct = sum(r['decision'] == r['true_label'] for r in records)
    return dict(total=n, valid=valid, valid_fraction=valid/max(n, 1), correct=correct,
        agreement=correct/max(n, 1), agreement_among_valid=correct/max(valid, 1),
        per_label=per_label, confusion=dict(confusion), errors=dict(errors),
        note='Train teacher diagnostics. Invalids count as incorrect in all-pair agreement; not Dev/Test performance.')


def metric_failures(report, policy):
    control, revised = report['control'], report['revised']
    failures = []
    if revised['valid_fraction'] < policy['min_valid_fraction']: failures.append('structural_or_verification_acceptance')
    if revised['agreement'] < control['agreement']: failures.append('overall_agreement_regression')
    for label in ('Relation', 'No_Relation'):
        new, old = revised['per_label'][label]['agreement'], control['per_label'][label]['agreement']
        if new < policy['min_agreement_per_label']: failures.append(label + '/agreement_below_floor')
        if new < old-policy['max_per_label_drop_vs_control']: failures.append(label + '/agreement_regression')
    return failures


def audit(run, out):
    require(not out.exists(), 'Use a new audit output; do not replace an earlier report')
    rows, journal, provenance = legacy_run(run)
    records = [interpreted(r, journal.rows[r['pair_id']]) for r in rows]
    out.mkdir(parents=True)
    with (out / 'reparsed.jsonl').open('x') as f:
        for r in records: f.write(json.dumps(r, ensure_ascii=False) + '\n')
    save(out / 'summary.json', summary(records))
    save(out / 'completed.json', dict(purpose='diagnostic-reanalysis-only', parser=PARSER_PROTOCOL,
        provenance=provenance, records_sha256=sha(out / 'reparsed.jsonl'), summary_sha256=sha(out / 'summary.json'),
        training_approved=False))


def confirmation_pools(rows, excluded_docs):
    """One eligibility rule shared by reporting and exact allocation."""
    labels = ('Relation', 'No_Relation')
    excluded_text = {re.sub(r'\W+', '', r['text']).casefold() for r in rows
                     if r['doc_id'] in excluded_docs or r['partition'] != 'main'}
    pools = {
        label: [
            r for r in rows
            if r['partition'] == 'main'
            and r['doc_id'] not in excluded_docs
            and re.sub(r'\W+', '', r['text']).casefold() not in excluded_text
            and r['true_label'] == label
        ] for label in labels
    }
    return pools


def confirmation_capacity(rows, excluded_docs, policy):
    pools = confirmation_pools(rows, excluded_docs)
    counts = {label: Counter(r['doc_id'] for r in pool) for label, pool in pools.items()}
    docs = set().union(*(set(c) for c in counts.values()))
    cap = policy['max_pairs_per_document']
    need = policy['confirmation_pairs_per_label']
    require(type(cap) is int and cap > 0 and type(need) is int and need > 0,
            'Invalid confirmation capacity policy')
    class_capacity = {label: sum(min(cap, n) for n in c.values()) for label, c in counts.items()}
    shared = sum(min(cap, sum(c[d] for c in counts.values())) for d in docs)
    # For two class nodes these are all nontrivial max-flow/min-cut conditions.
    feasible = all(n >= need for n in class_capacity.values()) and shared >= 2 * need
    return dict(eligible_documents=len(docs), eligible_pairs_by_class={k: sum(v.values()) for k, v in counts.items()},
        required_pairs_per_class=need, maximum_pairs_per_document=cap,
        class_capacity_under_document_cap=class_capacity, shared_capacity_under_document_cap=shared,
        balanced_selection_feasible=feasible, excluded_documents=sorted(excluded_docs),
        note='Eligibility and thresholds unchanged; no sampling or quality approval.')


def confirmation_sample(rows, excluded_docs, policy):
    """Exact class/document capacity allocation; exclusions remain unchanged."""
    from collections import deque
    labels = ('Relation', 'No_Relation')
    pools = confirmation_pools(rows, excluded_docs)
    rng = random.Random(policy['sample_seed'])
    for pool in pools.values():
        rng.shuffle(pool)

    groups = {}
    for label in labels:
        for row in pools[label]:
            groups.setdefault(row['doc_id'], {k: [] for k in labels})[label].append(row)
    documents = sorted(groups)
    rng.shuffle(documents)

    need = policy['confirmation_pairs_per_label']
    cap = policy['max_pairs_per_document']
    require(type(need) is int and need > 0 and type(cap) is int and cap > 0,
            'Invalid confirmation capacity policy')

    # Source -> class -> document -> sink.
    # Reverse edges permit reassignment when scarce-class slots are occupied.
    source, sink = 0, 3 + len(documents)
    graph = [[] for _ in range(sink + 1)]

    def add_edge(u, v, capacity):
        forward = [v, capacity, len(graph[v])]
        reverse = [u, 0, len(graph[u])]
        graph[u].append(forward)
        graph[v].append(reverse)
        return forward

    for index, label in enumerate(labels, 1):
        add_edge(source, index, need)

    allocations = []
    for index, doc in enumerate(documents, 3):
        add_edge(index, sink, cap)
        for label_index, label in enumerate(labels, 1):
            capacity = min(cap, len(groups[doc][label]))
            edge = add_edge(label_index, index, capacity)
            allocations.append((doc, label, capacity, edge))

    flow = 0
    while flow < 2 * need:
        parent = [None] * len(graph)
        parent[source] = (-1, -1)
        queue = deque([source])
        while queue and parent[sink] is None:
            u = queue.popleft()
            for edge_index, edge in enumerate(graph[u]):
                v, remaining, _ = edge
                if remaining > 0 and parent[v] is None:
                    parent[v] = (u, edge_index)
                    queue.append(v)
        if parent[sink] is None:
            break
        amount = 2 * need - flow
        v = sink
        while v != source:
            u, edge_index = parent[v]
            amount = min(amount, graph[u][edge_index][1])
            v = u
        v = sink
        while v != source:
            u, edge_index = parent[v]
            edge = graph[u][edge_index]
            edge[1] -= amount
            graph[v][edge[2]][1] += amount
            v = u
        flow += amount

    require(flow == 2 * need,
            'Insufficient disjoint Train coverage for confirmation; '
            f'exact allocation found {flow}/{2 * need} pairs; do not relax exclusions')

    chosen = []
    for doc, label, initial, edge in allocations:
        chosen.extend(groups[doc][label][:initial - edge[1]])

    require(Counter(r['true_label'] for r in chosen) ==
            {label: need for label in labels}, 'Confirmation class allocation error')
    require(all(n <= cap for n in Counter(r['doc_id'] for r in chosen).values()),
            'Confirmation document allocation error')
    require(len({r['pair_id'] for r in chosen}) == len(chosen),
            'Duplicate confirmation pair')
    return sorted(chosen, key=lambda r: r['pair_id'])


def previous_exclusions(previous, legacy, rows):
    """Exclude the ENTIRE earlier confirmation, not only its uploaded review sample."""
    require(previous.resolve() != legacy.resolve(), 'Expected the separate v2 confirmation run')
    manifest, _ = historical_manifest(previous, ('dag_teacher_confirm/code.tar.gz',))
    require(manifest['protocol'] == 'fresh-reasoning-v2', 'Expected the completed v2 confirmation')
    require(sha(previous / 'models.json') == sha(legacy / 'models.json'), 'Previous models differ')
    require((previous / 'frozen/train.json').read_bytes() == (legacy / 'frozen/train.json').read_bytes(),
            'Previous Train pool differs')
    require(manifest['legacy']['teacher_sha256'] == sha(legacy / 'teacher/completed.json'),
            'Previous confirmation belongs to a different original teacher')
    selected = load(previous / 'frozen/confirmation.json')
    previous_policy = load(previous / 'frozen/config.json')['teacher_quality']
    require(Counter(r['true_label'] for r in selected) ==
            {label: previous_policy['confirmation_pairs_per_label'] for label in ('Relation', 'No_Relation')},
            'Previous confirmation class coverage differs')
    by_id = {r['pair_id']: r for r in rows}
    require(selected and len({r['pair_id'] for r in selected}) == len(selected), 'Invalid previous confirmation IDs')
    require(all(r == by_id.get(r['pair_id']) for r in selected), 'Previous confirmation row differs')
    sig = load(previous / 'teacher-confirmation/signature.json')
    require(sig['data'] == sha(previous / 'frozen/manifest.json') and
            sig['models'] == sha(previous / 'models.json') and sig['teacher_phase'] == 'confirmation'
            and sig['teacher_protocol'] == 'exact-pair-teacher-v2', 'Previous confirmation identity differs')
    journal = Journal(previous / 'teacher-confirmation', sig, [r['pair_id'] for r in selected])
    require((previous / 'teacher-confirmation/completed.json').is_file(), 'Finish previous confirmation first')
    for rec in journal.rows.values():
        require(rec['raw_sha256'] == hashlib.sha256(rec['raw'].encode()).hexdigest(), 'Previous output changed')
    return {r['doc_id'] for r in selected}, dict(run=str(previous.resolve()),
        frozen_sha256=sha(previous / 'frozen/manifest.json'),
        confirmation_sha256=sha(previous / 'teacher-confirmation/completed.json'),
        excluded_documents=sorted({r['doc_id'] for r in selected}))


def audit_capacity(run, previous, out):
    """Report feasibility without creating a freeze or approving a teacher."""
    require(not out.exists(), 'Preserve the existing capacity report')
    rows, _, provenance = legacy_run(run)
    previous_docs, previous_receipt = previous_exclusions(previous, run, rows)
    excluded = set(load(ROOT/'audited_documents.json')) | previous_docs
    report = confirmation_capacity(rows, excluded, load(ROOT/'config.json')['teacher_quality'])
    report.update(legacy=provenance, previous_confirmation=previous_receipt,
                  full_generation_unlocked=False, training_unlocked=False)
    save(out, report)
    return report


def freeze_repair(run, diagnostic, out, previous=None):
    require(not out.resolve().is_relative_to(run.resolve()), 'Repair output must be outside the original run')
    require(not (out / 'frozen').exists() and not (out / 'models.json').exists(), 'Use a fresh repair run')
    rows, journal, provenance = legacy_run(run)
    by_id = {r['pair_id']: r for r in rows}
    packet = load(diagnostic)
    require(isinstance(packet, list) and packet, 'Need the actual inspected diagnostic sample')
    require(len({r['pair_id'] for r in packet}) == len(packet), 'Duplicate diagnostic identity')
    for item in packet:
        key = item['pair_id']
        require(key in by_id and item['source'] == by_id[key] and item['generated'] == journal.rows[key],
                'Diagnostic sample does not match original Train/teacher records')
    excluded = set(load(ROOT / 'audited_documents.json')) | {r['source']['doc_id'] for r in packet}
    if previous is not None:
        require(not out.resolve().is_relative_to(previous.resolve()), 'Preserve the previous confirmation run')
        previous_docs, previous_receipt = previous_exclusions(previous, run, rows)
        excluded |= previous_docs
        provenance['previous_confirmation'] = previous_receipt
    cfg = load(ROOT / 'config.json')
    capacity = confirmation_capacity(rows, excluded, cfg['teacher_quality'])
    require(not (out / 'confirmation_capacity.json').exists(), 'Preserve previous capacity report')
    save(out / 'confirmation_capacity.json', capacity)
    require(capacity['balanced_selection_feasible'],
            'Insufficient disjoint Train coverage for confirmation; see confirmation_capacity.json; do not relax exclusions')
    selected = confirmation_sample(rows, excluded, cfg['teacher_quality'])
    provenance.update(diagnostic_sha256=sha(diagnostic), excluded_audited_documents=sorted(excluded),
                      excluded_sft_pilot_documents=sorted({r['doc_id'] for r in rows if r['partition'] != 'main'}))
    frozen = out / 'frozen'; frozen.mkdir(parents=True)
    for name in load(run / 'frozen/manifest.json')['files']:
        if name != 'config.json': (frozen / name).write_bytes((run / 'frozen' / name).read_bytes())
    save(frozen / 'config.json', cfg)
    save(frozen / 'confirmation.json', selected)
    save(frozen / 'control.json', [interpreted(r, journal.rows[r['pair_id']]) for r in selected])
    save(frozen / 'legacy_provenance.json', provenance)
    old = load(run / 'frozen/manifest.json')
    save(frozen / 'manifest.json', dict(old, protocol=cfg['protocol'], sources=sources(),
        legacy=provenance, teacher_protocol=TEACHER_PROTOCOL,
        confirmation=dict(pairs=len(selected), documents=len({r['doc_id'] for r in selected}),
                          note='Disjoint from audited, prior-confirmation and SFT-pilot documents, including normalized duplicate text.'),
        files={p.name: sha(p) for p in frozen.iterdir() if p.is_file()}))
    (out / 'models.json').write_bytes((run / 'models.json').read_bytes())
    audit(run, out / 'legacy_audit')
    save(out / 'repair_completed.json', dict(frozen=sha(frozen / 'manifest.json'), models=sha(out / 'models.json'),
         sources=sources(), teacher_full_unlocked=False, training_unlocked=False))


def paired_packet(run):
    frozen = run / 'frozen'; verified(frozen)
    rows = load(frozen / 'confirmation.json')
    sig = load(run / 'teacher-confirmation/signature.json')
    require(sig['teacher_phase'] == 'confirmation' and sig['data'] == sha(frozen / 'manifest.json')
            and sig['models'] == sha(run / 'models.json') and sig['teacher_protocol'] == TEACHER_PROTOCOL
            and sig['parser'] == PARSER_PROTOCOL and sig['purpose'] == 'teacher', 'Confirmation identity differs')
    journal = Journal(run / 'teacher-confirmation', sig, [r['pair_id'] for r in rows])
    require((run / 'teacher-confirmation/completed.json').exists(), 'Confirmation incomplete')
    control = {r['pair_id']: r for r in load(frozen / 'control.json')}
    revised = {r['pair_id']: interpreted(r, journal.rows[r['pair_id']], teacher=True) for r in rows}
    save(run / 'confirmation_summary.json', dict(control=summary(list(control.values())), revised=summary(list(revised.values())),
        parser=PARSER_PROTOCOL, paired=True, shared_original_raw_outputs=True, semantic_quality='unreviewed'))
    failures = metric_failures(load(run / 'confirmation_summary.json'), load(frozen / 'config.json')['teacher_quality'])
    save(run / 'confirmation_metrics_gate.json', dict(passed=not failures, failures=failures,
        summary_sha256=sha(run / 'confirmation_summary.json'), full_generation_unlocked=False,
        note='A metric pass still requires semantic review; a failure already blocks promotion.'))
    review_count = load(frozen / 'config.json')['teacher_quality']['review_pairs_per_label']
    rng = random.Random(3493)
    sample = []
    for label in ('Relation', 'No_Relation'):
        pool = [r for r in rows if r['true_label'] == label]
        require(len(pool) >= review_count, 'Insufficient confirmation review coverage')
        sample.extend(rng.sample(pool, review_count))
    rng.shuffle(sample)
    packet, mapping = [], {}
    for row in sample:
        key = row['pair_id']; arms = ['control', 'revised']; rng.shuffle(arms)
        mapping[key] = dict(zip(('A', 'B'), arms))
        outputs = dict(control=control[key], revised=revised[key])
        packet.append(dict(pair_id=key, source={k: v for k, v in row.items() if k not in ('true_label', 'partition')},
            outputs={alias: dict(raw=outputs[arm]['raw'], raw_sha256=outputs[arm]['raw_sha256'],
                verification=journal.rows[key].get('verification') if arm == 'revised' else None,
                review=dict(reviewer='', target_pair_correct=None, evidence_supported=None, unsupported_claims=None, notes=''))
                     for alias, arm in mapping[key].items()}))
    require(not (run / 'paired_quality_review.json').exists(), 'Preserve existing semantic review annotations')
    save(run / 'paired_quality_review.json', packet)
    save(run / 'paired_quality_key.json', mapping)
    save(run / 'paired_quality_original.json', packet)
    save(run / 'paired_packet_completed.json', dict(signature=sig, count=len(packet),
        confirmation_sha256=sha(run / 'teacher-confirmation/completed.json'),
        original_sha256=sha(run / 'paired_quality_original.json'), key_sha256=sha(run / 'paired_quality_key.json'),
        summary_sha256=sha(run / 'confirmation_summary.json')))


def quality_gate(run):
    frozen = run / 'frozen'; verified(frozen)
    require(not (run / 'teacher_quality.json').exists(), 'Quality decision already recorded; preserve it')
    done = load(run / 'paired_packet_completed.json')
    require(sha(run / 'teacher-confirmation/completed.json') == done['confirmation_sha256'], 'Confirmation receipt changed')
    Journal(run / 'teacher-confirmation', done['signature'],
            [r['pair_id'] for r in load(frozen / 'confirmation.json')])
    for name, key in [('paired_quality_original.json', 'original_sha256'), ('paired_quality_key.json', 'key_sha256'),
                      ('confirmation_summary.json', 'summary_sha256')]:
        require(sha(run / name) == done[key], 'Paired quality packet changed: ' + name)
    current = load(run / 'paired_quality_review.json'); original = load(run / 'paired_quality_original.json')
    require(len(current) == len(original), 'Missing review rows')
    keys = load(run / 'paired_quality_key.json')
    gold = {r['pair_id']: r['true_label'] for r in load(frozen / 'confirmation.json')}
    semantic = {arm: defaultdict(Counter) for arm in ('control', 'revised')}
    for item, expected in zip(current, original):
        require(item['pair_id'] == expected['pair_id'] and item['source'] == expected['source']
                and set(item['outputs']) == {'A', 'B'}, 'Review identity changed')
        for alias, rec in item['outputs'].items():
            require(rec['raw'] == expected['outputs'][alias]['raw'] and
                    rec['raw_sha256'] == expected['outputs'][alias]['raw_sha256'] and
                    rec.get('verification') == expected['outputs'][alias].get('verification'), 'Reviewed output changed')
            v = rec['review']
            require(isinstance(v.get('reviewer'), str) and v['reviewer'].strip(), 'Reviewer name required')
            require(all(type(v.get(k)) is bool for k in ('target_pair_correct', 'evidence_supported', 'unsupported_claims')),
                    'Incomplete semantic review; no automatic approval')
            supported = v['target_pair_correct'] and v['evidence_supported'] and not v['unsupported_claims']
            counts = semantic[keys[item['pair_id']][alias]][gold[item['pair_id']]]
            counts['total'] += 1; counts['supported'] += supported
    report = load(run / 'confirmation_summary.json')
    policy = load(frozen / 'config.json')['teacher_quality']
    control, revised = report['control'], report['revised']
    failures = metric_failures(report, policy)
    rates = {}
    for label in ('Relation', 'No_Relation'):
        rates[label] = {}
        for arm in ('control', 'revised'):
            c = semantic[arm][label]
            require(c['total'] == policy['review_pairs_per_label'], 'Wrong semantic-review class coverage')
            rates[label][arm] = c['supported'] / c['total']
        if rates[label]['revised'] < policy['min_semantic_support_per_label']: failures.append(label + '/semantic_support')
        if rates[label]['revised'] < rates[label]['control']-policy['max_semantic_drop_vs_control']:
            failures.append(label + '/semantic_regression')
    decision = dict(passed=not failures, failures=failures, data=sha(frozen / 'manifest.json'), models=sha(run / 'models.json'),
        parser=PARSER_PROTOCOL, teacher_protocol=TEACHER_PROTOCOL, confirmation_signature=done['signature'],
        revised_summary=revised, control_summary=control, semantic_rates=rates, policy=policy,
        review_sha256=sha(run / 'paired_quality_review.json'), semantic_assessment='Reviewer judgments, not ground truth or proof of faithfulness')
    save(run / 'teacher_quality.json', decision)
    require(not failures, 'Teacher quality gate failed: ' + ', '.join(failures))


def check_quality(path, frozen, lock):
    require(path is not None and Path(path).is_file(), 'Full teacher generation needs the paired semantic quality gate')
    q = load(path)
    require(q['passed'] and q['data'] == sha(frozen / 'manifest.json') and q['models'] == sha(lock)
            and q['teacher_protocol'] == TEACHER_PROTOCOL and q['parser'] == PARSER_PROTOCOL,
            'Teacher quality gate failed or provenance differs')
    require(q['policy'] == load(frozen / 'config.json')['teacher_quality'], 'Quality thresholds differ from freeze')
    return q


def main():
    p = argparse.ArgumentParser(description=__doc__); sub = p.add_subparsers(dest='stage', required=True)
    for stage in ('audit', 'capacity', 'freeze', 'packet', 'quality-gate'):
        q = sub.add_parser(stage); q.add_argument('--run', type=Path, required=True)
        if stage in ('audit', 'capacity', 'freeze'): q.add_argument('--out', type=Path, required=True)
        if stage == 'freeze': q.add_argument('--diagnostic', type=Path, required=True)
        if stage in ('capacity', 'freeze'): q.add_argument('--previous-confirmation', type=Path, required=True)
    a = p.parse_args()
    if a.stage == 'audit':
        audit(a.run, a.out)
        print(json.dumps(load(a.out / 'summary.json'), indent=2), flush=True)
    elif a.stage == 'capacity':
        print(json.dumps(audit_capacity(a.run, a.previous_confirmation, a.out), indent=2), flush=True)
    elif a.stage == 'freeze':
        freeze_repair(a.run, a.diagnostic, a.out, a.previous_confirmation)
        print('REPAIR_CPU_COMPLETE', a.out, flush=True)
        print(json.dumps(load(a.out / 'legacy_audit/summary.json'), indent=2), flush=True)
        print('Full generation and SFT remain locked.', flush=True)
    elif a.stage == 'packet':
        paired_packet(a.run)
        print(json.dumps(load(a.run / 'confirmation_summary.json'), indent=2), flush=True)
        print('REVIEW_REQUIRED', a.run / 'paired_quality_review.json', flush=True)
    else:
        quality_gate(a.run)
        print('TEACHER_QUALITY_PASSED', a.run / 'teacher_quality.json', flush=True)


if __name__ == '__main__': main()
