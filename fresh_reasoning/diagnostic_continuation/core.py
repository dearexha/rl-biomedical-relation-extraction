"""Immutable parent import and explicit authorization of a failed-gate diagnostic."""
from collections import Counter
import importlib.metadata
from pathlib import Path
import random
import shutil

from ..contracts import ROOT, artifacts, identity, load, require, save, sha, sources, verified

HERE = Path(__file__).parent


def policy():
    return load(HERE / 'protocol.json')


def versions():
    actual = {name: importlib.metadata.version(name) for name in policy()['runtime_packages']}
    require(all(actual[k].split('+')[0] == v for k, v in policy()['runtime_packages'].items()),
            'Pinned diagnostic runtime differs')
    return actual


def plan(rows, seed):
    require(len(rows) == 6000 and len({r['pair_id'] for r in rows}) == 6000, 'Frozen 6000-pair population changed')
    result = sorted(rows, key=lambda r: r['pair_id'])
    random.Random(seed).shuffle(result)
    return result


def prepare(run):
    spec = policy()
    lock = load(HERE / 'parent_lock.json')
    parent = Path(lock['parent_run'])
    require(load(run / 'validation.json')['passed'] and load(run / 'validation.json')['sources'] == sources(),
            'Validate this exact source first')
    require(not (run / 'origin').exists(), 'Preserve existing import; do not overwrite')
    for name, digest in lock['files'].items():
        require(sha(parent / name) == digest, 'Pinned parent evidence changed: ' + name)
    selection = load(parent / 'selection.json')
    require(selection['epoch'] == 3 and selection['eligibility_for_result_review']['reasoning'] is False,
            'Expected failed-gate epoch-3 parents')
    require(selection['means']['reasoning'] == lock['expected_parent_mean_f1'], 'Parent result changed')
    require(spec['diagnostic_authorization']['original_eligibility_passed'] is False,
            'Diagnostic authorization must not rewrite the failed gate')
    origin = run / 'origin'
    for name in lock['files']:
        dest = origin / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(parent / name, dest)
    for folder in ('frozen', 'targets'):
        old = load(parent / folder / 'manifest.json')
        for name, digest in old['files'].items():
            require(sha(parent / folder / name) == digest, 'Frozen parent payload changed: ' + name)
            dest = run / folder / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(parent / folder / name, dest)
        updated = dict(old, sources=sources(), imported_manifest_sha256=sha(parent / folder / 'manifest.json'))
        if folder == 'targets':
            updated['frozen_sha256'] = sha(run / 'frozen/manifest.json')
        save(run / folder / 'manifest.json', updated)
    shutil.copyfile(parent / 'models.json', run / 'models.json')
    save(run / 'protocol.json', spec)
    save(run / 'diagnostic_authorization.json', spec['diagnostic_authorization'])
    rows = load(run / 'targets/train.json')
    require(Counter(r['true_label'] for r in rows) == lock['expected_counts'], 'Training membership/class mix changed')
    parents = {}
    for seed in spec['seeds']:
        ep = parent / f'train_reasoning_{seed}/epochs/epoch_3'
        receipt = load(ep / 'completed.json')
        signature = receipt['signature']
        require(receipt['passed'] and not receipt['smoke'] and not receipt['pilot'] and
                receipt['epoch'] == 3 and signature['kind'] == 'sft' and
                signature['arm'] == 'reasoning' and signature['seed'] == seed and
                signature['data'] == sha(parent / 'frozen/manifest.json') and
                signature['targets'] == sha(parent / 'targets/manifest.json') and
                signature['models'] == sha(parent / 'models.json'), 'Parent lineage differs')
        require(artifacts(ep / 'adapter') == receipt['adapter'], 'Parent adapter changed')
        target = run / 'parents' / str(seed)
        shutil.copytree(ep / 'adapter', target / 'adapter')
        shutil.copyfile(ep / 'completed.json', target / 'original_receipt.json')
        require(artifacts(target / 'adapter') == receipt['adapter'], 'Copied parent adapter differs')
        parents[str(seed)] = dict(path=str(target / 'adapter'), files=receipt['adapter'],
                                 original_receipt_sha256=sha(target / 'original_receipt.json'))
        save(run / 'schedules' / f'{seed}.json', [r['pair_id'] for r in plan(rows, seed)])
    # New local checkpoint view has identical weight/tokenizer/config bytes, with
    # minimal generation defaults. Never modify the original checkpoint.
    model = load(run / 'models.json')['student']
    original = Path(model['path'])
    require(artifacts(original) == model['files'], 'Original 4B checkpoint changed')
    shutil.copytree(original, run / 'base_view')
    config = load(original / 'config.json')
    save(run / 'base_view/generation_config.json', {k: config[k] for k in
         ('bos_token_id', 'eos_token_id', 'pad_token_id') if config.get(k) is not None})
    view = artifacts(run / 'base_view')
    require(all(view[k] == digest for k, digest in model['files'].items() if k != 'generation_config.json'),
            'Base weight/tokenizer view differs')
    save(run / 'base_view_receipt.json', dict(files=view, original=model,
        difference='Only generation_config.json replaced by token IDs; all sampling specified by caller.'))
    save(run / 'import.json', dict(sources=sources(), parent_lock_sha256=sha(HERE / 'parent_lock.json'),
        data=sha(run / 'frozen/manifest.json'), targets=sha(run / 'targets/manifest.json'), models=sha(run / 'models.json'),
        parents=parents, protocol_sha256=sha(run / 'protocol.json'),
        base_view_sha256=sha(run / 'base_view_receipt.json'),
        authorization_sha256=sha(run / 'diagnostic_authorization.json'),
        schedules={str(s): sha(run / 'schedules' / f'{s}.json') for s in spec['seeds']},
        parent_gate_passed=False, diagnostic_continuation_authorized=True))
    token_audit(run)
    print('DIAGNOSTIC_IMPORT_COMPLETE; original failed eligibility preserved; 6000 unchanged pairs', flush=True)


def checked(run):
    verified(run / 'frozen')
    verified(run / 'targets')
    r = load(run / 'import.json')
    require(r['sources'] == sources() and r['parent_lock_sha256'] == sha(HERE / 'parent_lock.json') and
            r['data'] == sha(run / 'frozen/manifest.json') and r['targets'] == sha(run / 'targets/manifest.json') and
            r['models'] == sha(run / 'models.json') and r['protocol_sha256'] == sha(run / 'protocol.json') and
            load(run / 'protocol.json') == policy() and
            r['authorization_sha256'] == sha(run / 'diagnostic_authorization.json') and
            r['base_view_sha256'] == sha(run / 'base_view_receipt.json'), 'Diagnostic import changed')
    for seed, digest in r['schedules'].items():
        require(sha(run / 'schedules' / f'{seed}.json') == digest, 'Prompt schedule changed')
    return r


def base(run):
    checked(run)
    require(artifacts(run / 'base_view') == load(run / 'base_view_receipt.json')['files'], 'Local base view changed')
    return run / 'base_view'


def parent_adapter(run, seed):
    receipt = checked(run)['parents'][str(seed)]
    path = Path(receipt['path'])
    require(artifacts(path) == receipt['files'] and sha(path.parent / 'original_receipt.json') ==
            receipt['original_receipt_sha256'], 'Imported SFT parent changed')
    return path


def token_audit(run):
    from transformers import AutoTokenizer
    from ..targets import prompt, encode
    tok = AutoTokenizer.from_pretrained(run / 'base_view', local_files_only=True)
    cfg = policy()
    report = {}
    for split, path in (('train', run / 'targets/train.json'), ('dev', run / 'frozen/dev.json')):
        rows = load(path)
        lengths = [len(tok.encode(prompt(r, tok, 'reasoning'), add_special_tokens=False)) for r in rows]
        require(max(lengths) + cfg['max_new_tokens'] <= cfg['max_length'], 'Context overflow; never truncate')
        report[split] = dict(pairs=len(rows), max_prompt_tokens=max(lengths))
        if split == 'train':
            sizes = [len(encode(r, tok, 'reasoning', cfg['max_length'])['input_ids']) for r in rows]
            report[split]['max_supervised_tokens_with_prompt'] = max(sizes)
    save(run / 'token_audit.json', dict(passed=True, report=report, import_sha256=sha(run / 'import.json'),
        chat_template_sha256=identity(tok.chat_template), eos_token_id=tok.eos_token_id,
        max_length=cfg['max_length'], max_new_tokens=cfg['max_new_tokens'], truncation=False))


def signature(run, seed, kind):
    checked(run)
    audit=load(run / 'token_audit.json')
    require(audit['passed'] and audit['import_sha256']==sha(run / 'import.json'), 'Missing bound context audit')
    return dict(protocol=policy()['protocol'], sources=sources(), import_sha256=sha(run / 'import.json'),
                runtime_sha256=sha(run / 'runtime/completed.json'), seed=seed, kind=kind,
                parent=artifacts(parent_adapter(run, seed)), versions=versions())
