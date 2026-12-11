"""Read-only integrity/replay analysis of the supplied V4.1 diagnostic directory.

Archived Python is hashed as data and never imported. Missing model weights,
frozen inputs and CPU logs are explicitly outside the verification scope.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path, PurePosixPath
import tarfile
from .contracts import load, sha, identity, require, save
from .grounding import parse_teacher, assessed_record


def diagnose(folder):
    folder = Path(folder)
    manifest = load(folder/'frozen/manifest.json')
    sig = load(folder/'teacher-smoke/signature.json')
    done = load(folder/'teacher-smoke/completed.json')
    require(done['signature'] == sig, 'Signature/receipt differs')
    require(sig['data'] == sha(folder/'frozen/manifest.json'), 'Manifest binding differs')
    require(sig['models'] == sha(folder/'models.json'), 'Model lock binding differs')
    require(done['rows_sha256'] == sha(folder/'teacher-smoke/rows.jsonl'), 'Rows digest differs')
    available, unavailable = {}, []
    for name, digest in manifest['files'].items():
        require(PurePosixPath(name).name == name, 'Unsafe frozen filename')
        path = folder/'frozen'/name
        if not path.is_file():
            unavailable.append(name)
        else:
            require(sha(path) == digest, 'Frozen bytes differ: '+name)
            available[name] = digest
    with tarfile.open(folder/'dag_repair/code.tar.gz') as archive:
        names = [m.name for m in archive.getmembers()]
        require(len(names) == len(set(names)), 'Duplicate archive members')
        for name, digest in manifest['sources'].items():
            if name.startswith('../marked_refresh_4b/'):
                require(name.split('/')[-1] in ('common.py', 'reference.py', 'mentions.py', 'modeling.py'), 'Unknown dependency')
                target = 'marked_refresh_4b/'+name.split('/')[-1]
            else:
                require(not name.startswith('/') and '..' not in PurePosixPath(name).parts, 'Unsafe source name')
                target = 'fresh_reasoning/'+name
            member = archive.getmember(target)
            require(member.isfile() and member.size < 2_000_000, 'Invalid source member')
            require(hashlib.sha256(archive.extractfile(member).read()).hexdigest() == digest, 'Archived source differs: '+name)
    sources = load(folder/'frozen/confirmation.json')
    by_id = {r['pair_id']: r for r in sources}
    require(len(by_id) == len(sources) == 200, 'Confirmation IDs/count differ')
    rows = [json.loads(line) for line in (folder/'teacher-smoke/rows.jsonl').read_text().splitlines()]
    require(len(rows) == len({r['pair_id'] for r in rows}) == done['count'] == 32, 'Smoke IDs/count differ')
    expected = [r['pair_id'] for label in ('Relation', 'No_Relation')
                for r in [x for x in sources if x['true_label'] == label][:16]]
    require([r['pair_id'] for r in rows] == expected, 'Smoke selection differs')
    critics, mechanical, accepted = 0, 0, 0
    details = []
    for r in rows:
        row = by_id[r['pair_id']]
        require(all(row[k] == r[k] for k in ('doc_id', 'entity1_id', 'entity2_id', 'true_label')), 'Source identity differs')
        require(r['record_sha256'] == identity({k:v for k,v in r.items() if k != 'record_sha256'}), 'Record differs')
        require(r['raw_sha256'] == hashlib.sha256(r['raw'].encode()).hexdigest(), 'Raw differs')
        parsed, proposal_errors = parse_teacher(r['raw'], row, r['truncated'])
        require(proposal_errors == r['proposal_errors'], 'Mechanical replay differs')
        require(assessed_record(row, r)[1] == r['errors'], 'Acceptance replay differs')
        critique = r.get('verification')
        if critique:
            critics += 1
            require(critique['proposal_sha256'] == r['raw_sha256'] and
                critique['raw_sha256'] == hashlib.sha256(critique['raw'].encode()).hexdigest(), 'Critic binding differs')
        mechanical += not proposal_errors and critique is not None and not critique['errors']
        accepted += not r['errors']
        details.append(dict(pair_id=r['pair_id'], doc_id=r['doc_id'], proposal_errors=proposal_errors,
                            final_errors=r['errors'], accepted=not r['errors']))
    require(done['mechanical_valid_fraction'] == mechanical/32 and done['accepted_fraction'] == accepted/32,
            'Receipt fractions differ')
    return dict(purpose='read-only diagnostic, not semantic approval',
        files={str(p.relative_to(folder)): sha(p) for p in folder.rglob('*') if p.is_file()},
        available_frozen_files=available, unavailable_frozen_files=sorted(unavailable),
        archived_source_files_verified=len(manifest['sources']), raw_and_record_hashes_verified=len(rows),
        critic_hashes_and_bindings_verified=critics, matched_smoke_documents=len({r['doc_id'] for r in rows}),
        confirmation_documents=len({r['doc_id'] for r in sources}), mechanical_valid=mechanical,
        accepted=accepted, mechanically_valid_rejections=mechanical-accepted,
        mechanical_gate_passed=mechanical/32 >= .95, truncated=sum(r['truncated'] for r in rows),
        errors=dict(Counter(e for r in rows for e in r['errors'])), records=details,
        limitations=['Model lock bytes verified, model weights unavailable.',
            'Missing frozen files are not verified; no full frozen-run readiness claim.',
            'CPU logs and repair_completed.json not included: 44-test completion not independently established.',
            'Critic acceptance is not human semantic approval; no new experiment executed.'])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    require(not a.out.exists(), 'Preserve the prior diagnostic report')
    save(a.out, diagnose(a.input))
