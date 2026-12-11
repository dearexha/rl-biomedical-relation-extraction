"""Bounded replay of inspected Train cases, never prospective quality evidence."""
import argparse
from collections import Counter
import hashlib
from pathlib import Path
import tarfile
from .contracts import ROOT, require, load, save, sha, sources, verified, Journal
from .diagnose_v41 import diagnose
from .grounding import parse_teacher, parse_critic, assessed_record, GROUNDING_PROTOCOL
from .teacher_policy import TEACHER_PROTOCOL
from .targets import PARSER_PROTOCOL

ARCHIVE_SHA256 = 'f0146de417f0f71011f089ecb9e6a88dcfb4129d65bd96a99a29bcd4e7b7bdc1'
MEMBERS = ('teacher-smoke/rows.jsonl', 'teacher-smoke/completed.json',
           'teacher-smoke/signature.json', 'frozen/confirmation.json',
           'frozen/config.json', 'frozen/manifest.json', 'models.json', 'dag_repair/code.tar.gz')
TEST_COMMAND = ('unittest', 'discover', '-s', 'fresh_reasoning/tests', '-t', '.', '-v')


def prepare(run):
    """After the BAF CPU suite, freeze only the same 32 inspected source rows."""
    require(not (run/'frozen').exists() and not (run/'baseline').exists()
            and not (run/'models.json').exists(), 'Preserve prior replay inputs; use a new run')
    require((run/'replay_tests_completed.json').is_file(), 'Replay needs the completed CPU test receipt')
    tests = load(run/'replay_tests_completed.json')
    require(tests['exit_code'] == 0 and tests['sources'] == sources()
            and tests['command'] == list(TEST_COMMAND), 'Replay test receipt differs')
    archive = ROOT.parent/'release/provenance/v41_smoke_diagnostic.tar.gz'
    require(sha(archive) == ARCHIVE_SHA256, 'Original diagnostic archive changed')
    baseline = run/'baseline'
    baseline.mkdir(parents=True)
    # Fixed names, ordinary files, bounded size; never execute archived source.
    with tarfile.open(archive) as t:
        members = t.getmembers()
        require(len(members) == len(MEMBERS) and {m.name for m in members} == set(MEMBERS),
                'Unexpected diagnostic archive membership')
        for name in MEMBERS:
            m = t.getmember(name)
            require(m.isfile() and m.size <= 2_000_000, 'Invalid diagnostic member')
            dest = baseline/name
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open('xb') as f:
                f.write(t.extractfile(m).read())
    diagnostic = diagnose(baseline)
    fixture = load(ROOT/'tests/teacher_round4_fixture.json')
    original = load(baseline/'teacher-smoke/completed.json')
    import json
    old_rows = [json.loads(line) for line in (baseline/'teacher-smoke/rows.jsonl').read_text().splitlines()]
    confirmation = {r['pair_id']: r for r in load(baseline/'frozen/confirmation.json')}
    expected = [dict(source=confirmation[r['pair_id']], generated=r) for r in old_rows]
    require(fixture == expected, 'Replay fixture differs from original frozen sources/outputs')
    require(len(fixture) == 32 and Counter(x['source']['true_label'] for x in fixture) ==
            {'Relation': 16, 'No_Relation': 16}, 'Replay class coverage differs')
    cfg = load(ROOT/'config.json')
    old_cfg = load(baseline/'frozen/config.json')
    require(cfg['teacher_quality'] == old_cfg['teacher_quality'] and
            cfg['accepted_coverage'] == old_cfg['accepted_coverage'] and cfg['hashes'] == old_cfg['hashes'],
            'Replay must preserve quality policy and gold versions')
    require(cfg['teacher_proposal']['max_new_tokens'] == 512 and
            cfg['teacher_grounding']['max_new_tokens'] == 256 and cfg['max_length'] == 4096
            and cfg['max_new_tokens'] == old_cfg['max_new_tokens'] == 256,
            'Unexpected replay budget/context')
    frozen = run/'frozen'
    frozen.mkdir()
    save(frozen/'config.json', cfg)
    save(frozen/'replay.json', [x['source'] for x in fixture])
    save(frozen/'baseline.json', [x['generated'] for x in fixture])
    (run/'models.json').write_bytes((baseline/'models.json').read_bytes())
    from .gpu import DECODING_PROTOCOL
    save(frozen/'manifest.json', dict(protocol='fresh-reasoning-development-replay-v2-decoding',
        decoding_protocol=DECODING_PROTOCOL,
        purpose='development-replay-only', inspected_documents=True, prospective=False,
        original_archive_sha256=ARCHIVE_SHA256, original_runtime=original['signature']['runtime'],
        original_manifest_sha256=sha(baseline/'frozen/manifest.json'),
        original_rows_sha256=sha(baseline/'teacher-smoke/rows.jsonl'),
        teacher_quality_approved=False, full_generation_unlocked=False, training_unlocked=False,
        sources=sources(), files={p.name: sha(p) for p in frozen.iterdir() if p.is_file()}))
    from .teacher_context_audit import audit
    teacher_path = Path(load(run/'models.json')['teacher']['path'])
    audit(teacher_path, run/'models.json', run/'teacher_context_audit.json')
    save(run/'replay_cpu_completed.json', dict(purpose='development-replay-only', tests_completed=True,
        tests_receipt_sha256=sha(run/'replay_tests_completed.json'),
        data=sha(frozen/'manifest.json'), models=sha(run/'models.json'), sources=sources(),
        context_audit_sha256=sha(run/'teacher_context_audit.json'),
        baseline_integrity=diagnostic, teacher_quality_approved=False,
        full_generation_unlocked=False, training_unlocked=False))
    print('DEVELOPMENT_REPLAY_CPU_COMPLETE', run, flush=True)


def verified_cpu(run):
    from .gpu import DECODING_PROTOCOL
    m = verified(run/'frozen')
    require(m.get('purpose') == 'development-replay-only' and m.get('prospective') is False,
            'Expected isolated development replay inputs')
    require(m.get('decoding_protocol') == DECODING_PROTOCOL, 'Expected corrected decoding freeze')
    receipt = load(run/'replay_cpu_completed.json')
    require(receipt['purpose'] == 'development-replay-only' and receipt['tests_completed'] is True
            and receipt['tests_receipt_sha256'] == sha(run/'replay_tests_completed.json')
            and receipt['data'] == sha(run/'frozen/manifest.json')
            and receipt['models'] == sha(run/'models.json') and receipt['sources'] == sources()
            and receipt['context_audit_sha256'] == sha(run/'teacher_context_audit.json')
            and load(run/'teacher_context_audit.json')['passed'] is True,
            'Replay CPU receipt/context changed or incomplete')
    require(receipt['teacher_quality_approved'] is False and receipt['training_unlocked'] is False
            and receipt['full_generation_unlocked'] is False, 'Replay cannot grant approval')
    require(sha(run/'baseline/teacher-smoke/rows.jsonl') == m['original_rows_sha256'] and
            sha(run/'baseline/frozen/manifest.json') == m['original_manifest_sha256'],
            'Original replay evidence changed')
    return m


def generate(run):
    verified_cpu(run)
    from .gpu import generate as generate_teacher
    generate_teacher(run/'frozen', run/'models.json', run/'development-replay', 'reasoning', 'train',
                     teacher=True, development_replay=True)


def counts(rows, records):
    mechanical = sum(not parse_teacher(rec['raw'], row, rec['truncated'])[1]
                     and isinstance(rec.get('verification'), dict)
                     and not parse_critic(rec['verification']['raw'], row, rec['verification']['truncated'])[1]
                     for row, rec in zip(rows, records))
    errors = [assessed_record(row, rec)[1] for row, rec in zip(rows, records)]
    accepted = sum(not e for e in errors)
    per_class = {}
    for label in ('Relation', 'No_Relation'):
        items = [(row, rec, e) for row, rec, e in zip(rows, records, errors) if row['true_label'] == label]
        per_class[label] = dict(total=len(items), accepted=sum(not e for _, _, e in items),
            accepted_gold_agreeing=sum(not e and parse_teacher(rec['raw'], row, rec['truncated'])[0]['decision'] == label
                                       for row, rec, e in items))
    return dict(total=len(rows), mechanical_valid=mechanical, mechanical_valid_fraction=mechanical/len(rows),
        accepted=accepted, accepted_fraction=accepted/len(rows), per_class=per_class,
        errors=dict(Counter(e for es in errors for e in es)),
        note='Inspected development cases; no prospective quality claim. Rejected outputs remain rejected.')


def compare(run):
    verified_cpu(run)
    require(not (run/'development_replay_completed.json').exists()
            and not (run/'development_semantic_review.json').exists(), 'Preserve earlier replay report/review')
    rows = load(run/'frozen/replay.json')
    old = load(run/'frozen/baseline.json')
    folder = run/'development-replay'
    done = load(folder/'completed.json')
    sig = done['signature']
    require(sig.get('source_presentation', 'literal') ==
            load(run/'frozen/manifest.json').get('source_presentation', 'literal'),
            'Replay signature presentation differs')
    if load(run/'frozen/manifest.json').get('audit_protocol'):
        proof = load(run/'decoding_probe.json')
        require(sig.get('decoding_probe_sha256') == sha(run/'decoding_probe.json')
                and proof['passed'] is True
                and proof['presentation'] == sig.get('source_presentation')
                and proof['bindings'] == dict(data=sig['data'], models=sig['models']),
                'Audit real-checkpoint probe missing or changed')
    require(sig['purpose'] == 'development-replay-only' and sig['teacher_phase'] == 'development-replay'
            and sig['teacher_smoke'] is False and sig['data'] == sha(run/'frozen/manifest.json')
            and sig['models'] == sha(run/'models.json') and sig['runtime'] == load(run/'frozen/manifest.json')['original_runtime']
            and sig['teacher_protocol'] == TEACHER_PROTOCOL and sig['parser'] == PARSER_PROTOCOL
            and sig['grounding']['protocol'] == GROUNDING_PROTOCOL
            and sig['generation'] == dict(do_sample=False, max_new_tokens=512, thinking=False)
            and sig['adapter'] is None and sig['quality_sha256'] is None, 'Replay journal identity differs')
    from .gpu import DECODING_PROTOCOL
    require(sig.get('decoding', {}).get('protocol') == DECODING_PROTOCOL,
            'Missing effective decoding provenance')
    for role, budget in (('proposal', 512), ('critic', 256)):
        decoding = sig['decoding'][role]
        effective = decoding['effective']
        require(decoding['protocol'] == DECODING_PROTOCOL and
                decoding['mode'] == 'greedy_search' and
                decoding['call_kwargs'] == dict(use_model_defaults=False, do_sample=False) and
                decoding['requested']['do_sample'] is False and effective['do_sample'] is False
                and effective['num_beams'] == 1 and effective['max_new_tokens'] == budget,
                'Effective replay decoding differs: '+role)
    journal = Journal(folder, sig, [r['pair_id'] for r in rows])
    new = [journal.rows[row['pair_id']] for row in rows]
    for row, rec in zip(rows, new):
        require(all(row[k] == rec[k] for k in ('doc_id', 'entity1_id', 'entity2_id', 'true_label')),
                'Replay row identity differs')
        require(hashlib.sha256(rec['raw'].encode()).hexdigest() == rec['raw_sha256'], 'Replay raw changed')
        require(parse_teacher(rec['raw'], row, rec['truncated'])[1] == rec['proposal_errors']
                and assessed_record(row, rec)[1] == rec['errors'], 'Replay cached errors differ from raw')
        if rec.get('verification'):
            critique = rec['verification']
            require(parse_critic(critique['raw'], row, critique['truncated'])[1] == critique['errors'],
                    'Replay cached critic errors differ from raw')
    before, after = counts(rows, old), counts(rows, new)
    require(done['mechanical_valid_fraction'] == after['mechanical_valid_fraction']
            and done['accepted_fraction'] == after['accepted_fraction'], 'Replay receipt fractions differ')
    transitions, review = [], []
    for index, (row, previous, current) in enumerate(zip(rows, old, new)):
        transitions.append(dict(index=index, pair_id=row['pair_id'], doc_id=row['doc_id'],
            original_proposal_errors=previous['proposal_errors'], replay_proposal_errors=current['proposal_errors'],
            original_errors=previous['errors'], replay_errors=current['errors']))
        review.append(dict(index=index, pair_id=row['pair_id'], source=row,
            original=previous, replay=current,
            review=dict(reviewer='', target_pair_correct=None, evidence_supported=None,
                        unsupported_claims=None, notes='')))
    save(run/'replay_report.json', dict(purpose='development-replay-only', paired_same_32_cases=True,
        decoding_protocol=DECODING_PROTOCOL,
        controlled_prompt_comparison=False,
        baseline_decoding='Historical requested-greedy settings; effective greedy decoding not established.',
        comparison_limit='Same inspected pairs; corrected decoding differs from unaudited historical baseline. No causal prompt claim.',
        prospective=False, original=before, replay=after, transitions=transitions,
        teacher_quality_approved=False, full_generation_unlocked=False, training_unlocked=False))
    save(run/'development_semantic_review.json', review)
    save(run/'development_replay_completed.json', dict(purpose='development-replay-only',
        data=sig['data'], models=sig['models'], generated_receipt_sha256=sha(folder/'completed.json'),
        report_sha256=sha(run/'replay_report.json'), review_template_sha256=sha(run/'development_semantic_review.json'),
        teacher_quality_approved=False, full_generation_unlocked=False, training_unlocked=False))
    print('DEVELOPMENT_REPLAY_COMPLETE', run, flush=True)
    print('ORIGINAL', before, flush=True)
    print('REPLAY', after, flush=True)
    print('SEMANTIC_REVIEW_REQUIRED', run/'development_semantic_review.json', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=('prepare', 'generate', 'compare'))
    p.add_argument('--run', type=Path, required=True)
    a = p.parse_args()
    {'prepare': prepare, 'generate': generate, 'compare': compare}[a.stage](a.run)
