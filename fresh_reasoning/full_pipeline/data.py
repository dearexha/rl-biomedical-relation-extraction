import os
import shutil
from pathlib import Path
from collections import Counter
from ..contracts import ROOT, artifacts, load, require, save, sha, sources, verified
from ..data import parse, candidates, audit_splits

HERE = Path(__file__).parent


def policy():
    return load(HERE / 'protocol.json')


def checked(run):
    fm, tm = verified(run / 'frozen'), verified(run / 'targets')
    require(tm['frozen_sha256'] == sha(run / 'frozen/manifest.json'), 'Targets bound to another freeze')
    require(load(run / 'freeze_receipt.json')['models'] == sha(run / 'models.json'), 'Model lock differs')
    if (run / 'split.json').exists():
        split = load(run / 'split.json')
        require(load(run / 'freeze_receipt.json').get('split') == sha(run / 'split.json') and
                split['frozen_sha256'] == sha(run / 'frozen/manifest.json'), 'Document split changed')
        part_a = set(split['documents']['A'])
        require(not part_a & set(split['documents']['B']), 'Split parts share a document')
        require(load(run / 'targets/train.json') == [r for r in load(run / 'frozen/train.json') if r['doc_id'] in part_a],
                'SFT targets are not exactly split part A')
    else:
        require(load(run / 'targets/train.json') == load(run / 'frozen/train.json'), 'Baseline dropped or altered eligible pairs')
    return fm, tm


def prepare(run, split=False, final=False, reason=False, reason_sft=False, rubric=None, loop2=False, convert=False, plateau=False,
            loop3=False, vote=False, formats=False, lf=None, loopn=False, dgrpo=False, round1=False):
    require(load(run / 'validation.json')['passed'] and load(run / 'validation.json')['sources'] == sources(), 'CPU validation required')
    require(not (run / 'frozen').exists(), 'Preserve existing freeze')
    root = ROOT.parent
    cfg = load(HERE / 'config.json')
    cfg.update(protocol=policy()['protocol'], status='full official Train gold-label SFT',
               sampling='all official eligible Train candidates; no downsampling or document exclusions',
               epochs=5, negative_ratio=None, teacher_id=None)
    if rubric:
        cfg['rubric'] = rubric
    if vote:
        # One-epoch direct SFT on all Train pairs for the vote E4': the model-A recipe with one epoch, more seeds.
        vp = load(HERE / 'vote1_policy.json')
        require(not split, 'The vote run trains on all Train pairs')
        cfg.update(epochs=vp['epochs'], seeds=vp['seeds'], experiment=vp['protocol'],
                   status='full official Train gold-label SFT, one epoch (vote members)')
    if split:
        sp = load(HERE / 'split_policy.json')
        cfg.update(experiment=sp['protocol'], epochs=sp['sft']['epochs'], learning_rate=sp['sft']['learning_rate'],
                   status='gold-label SFT on document-split part A; part B held out for continuations',
                   sampling='all official eligible Train candidates of split part A; no downsampling')
    # BAF locations by default; another cluster (Bender) passes its own paths. Hashes are checked either way.
    paths = dict(train=Path(os.environ.get('BIORED_TRAIN', '/cephfs/user/s07drexh/rl_biored/biored_official/BioRED/Train.PubTator')),
                 dev=root / 'bioredirect_dev.pubtator', test=root / 'bioredirect_test.pubtator')
    if final:
        # External BioCreative VIII BioRED test set: evaluation only, audited against all official splits.
        paths['bc8'] = root / 'bioredirect_bc8_test.pubtator'
    for name, path in paths.items():
        require(sha(path) == cfg['hashes'][name], 'Official split changed: ' + name)
    docs = {name: parse(path, allow_dangling=name == 'bc8') for name, path in paths.items()}
    audit_splits(docs)
    from marked_refresh_4b.reference import source_functions, reference_keys, parse_gold
    ns = source_functions(root / 'biored_re_source_code.tar')
    scope = {}
    # Loop variable is not `split`: that name is the split-mode flag tested after this loop.
    for name, path in paths.items():
        rows, unreachable = candidates(docs[name])
        _, released, _ = reference_keys(parse_gold(path, allow_title_only=name == 'bc8'), ns)
        require({(r['doc_id'], *sorted((r['entity1_id'], r['entity2_id']))) for r in rows} == released, 'Candidate/scorer mismatch')
        scope[name] = dict(pairs=len(rows), unreachable=unreachable, labels=dict(Counter(r['true_label'] for r in rows)))
        if name == 'train':
            rows = [dict(r, partition='main') for r in rows]
        save(run / 'frozen' / f'{name}.json', rows)
        shutil.copyfile(path, run / 'frozen' / f'{name}.PubTator')
    shutil.copyfile(root / 'biored_re_source_code.tar', run / 'frozen/reference.tar')
    save(run / 'frozen/config.json', cfg)
    save(run / 'frozen/manifest.json', dict(sources=sources(), scope=scope, files=artifacts(run / 'frozen'),
         excluded_documents=[], negative_downsampling=False, training_cap=None, teacher_selection=False))
    model = Path(os.environ.get('BIORED_MODEL', '/cephfs/user/s07drexh/models/Qwen3-4B'))
    require((model / 'config.json').is_file() and (model / 'tokenizer_config.json').is_file(), 'Missing original 4B checkpoint')
    student = dict(path=str(model), files=artifacts(model))
    require(student == load(run / 'request.json')['student'], 'Original student differs from locked prior run')
    save(run / 'models.json', dict(student=student))
    receipt = dict(sources=sources(), data=sha(run / 'frozen/manifest.json'), models=sha(run / 'models.json'))
    train_rows = load(run / 'frozen/train.json')
    if split:
        from .split import assign
        result = assign(train_rows, sp['split'])
        save(run / 'split.json', dict(result, protocol=sp['protocol'], frozen_sha256=sha(run / 'frozen/manifest.json'),
             held_out_from_sft='B', sources=sources()))
        receipt['split'] = sha(run / 'split.json')
        part_a = set(result['documents']['A'])
        train_rows = [r for r in train_rows if r['doc_id'] in part_a]
        # Registered, not Dev-selected: one SFT epoch, then the annealed pass. Keeps parent lookup uniform.
        save(run / 'selection.json', dict(epoch=sp['sft']['epochs'], passed=True, sources=sources(), means=None,
             rule='Registered single SFT epoch on split part A; no Dev selection'))
        print('SPLIT', result['summary'], flush=True)
        if reason:
            # Marks the run as the reasoning loop: reasoning arms and phases become valid.
            # lf: round 1 or 2 of the label-first loop on Bender (one run per seed and round, as loop 3).
            # loopn: a further round (3, 4, ...) of the reasoning loop; seed and round come from the submission request.
            # dgrpo: GRPO in the direct format with the settings of the reasoning-first loop (both seeds in one run).
            # round1: Test and BC8 of the round-1 models of the reasoning-first loop (evaluation only).
            rp = load(HERE / (f'reason_lf{lf}_policy.json' if lf else 'reason_loopn_policy.json' if loopn else
                              'reason_dgrpo_policy.json' if dgrpo else 'reason_round1_policy.json' if round1 else
                              'reason_plateau_policy.json' if plateau else 'reason_convert_policy.json' if convert else
                              'reason_loop3_policy.json' if loop3 else 'reason_formats_policy.json' if formats else
                              'reason_loop2_policy.json' if loop2 else 'reason_policy.json'))
            # Part 2 of the loop, the conversion, plateau, loop-3 and formats runs name their own policy; part 1 and the GRPO rerun keep the original marker.
            extra = dict(experiment=rp['experiment']) if loop2 or convert or plateau or loop3 or formats or lf or loopn or dgrpo or round1 else {}
            if loopn:
                extra['round'] = load(run / 'request.json')['round']
                require(rp['rounds']['first'] <= extra['round'] <= rp['rounds']['cap'], 'Unregistered loop round')
            if plateau or dgrpo or round1:
                extra['seeds'] = rp['seeds']
            seed = rp['seed']
            if loop3 or lf or loopn:
                # One run per seed; the seed is part of the submission request.
                seed = load(run / 'request.json')['seed']
                require(seed in rp['seeds'], 'Unregistered loop-3 seed')
            save(run / 'reason.json', dict(protocol=rp['protocol'], seed=seed, arms=list(rp['arms']), sources=sources(),
                 frozen_sha256=sha(run / 'frozen/manifest.json'), split_sha256=sha(run / 'split.json'), **extra))
    if vote:
        save(run / 'vote.json', dict(protocol=vp['protocol'], seeds=vp['seeds'], trained_seeds=vp['trained_seeds'], epochs=vp['epochs'],
             sources=sources(), frozen_sha256=sha(run / 'frozen/manifest.json')))
    if reason_sft:
        # Marks an all-data reasoning SFT run (no split): reasoning arms, both seeds, per-format epoch selection.
        rp = load(HERE / ('reason_sft2_policy.json' if rubric == 'guideline' else 'reason_sft_policy.json'))
        save(run / 'reason.json', dict(protocol=rp['protocol'], experiment=rp['experiment'], seeds=rp['seeds'], arms=list(rp['arms']),
             sources=sources(), frozen_sha256=sha(run / 'frozen/manifest.json')))
    save(run / 'freeze_receipt.json', receipt)
    save(run / 'targets/train.json', train_rows)
    save(run / 'targets/manifest.json', dict(sources=sources(), files=artifacts(run / 'targets'),
         frozen_sha256=sha(run / 'frozen/manifest.json'), gold_only=True, teacher_selection=False,
         split_part='A' if split else None))
    print('FULL_TRAIN_COUNTS', scope['train'], flush=True)


def token_audit(run):
    from transformers import AutoTokenizer
    from ..gpu import locked
    from ..targets import encode, prompt
    checked(run)
    tok = AutoTokenizer.from_pretrained(locked(run / 'models.json', 'student'), local_files_only=True)
    train = load(run / 'targets/train.json')
    lengths = [len(encode(r, tok, 'direct', 4096)['input_ids']) for r in train]
    dev = [len(tok.encode(prompt(r, tok, 'direct'), add_special_tokens=False)) for r in load(run / 'frozen/dev.json')]
    require(all(n + 256 <= 4096 for n in dev), 'Dev context overflow: no truncation or dropping')
    # GRPO uses every Train prompt too, so check the rollout reserve before SFT starts.
    # Covers every Train prompt, including held-out split part B used only by continuations.
    require(all(len(tok.encode(prompt(r, tok, 'direct'), add_special_tokens=False)) + 256 <= 4096
                for r in load(run / 'frozen/train.json')), 'GRPO context overflow')
    save(run / 'token_audit.json', dict(passed=True, data=sha(run / 'frozen/manifest.json'),
         models=sha(run / 'models.json'), targets=sha(run / 'targets/manifest.json'),
         train_pairs=len(train), max_train_tokens=max(lengths), max_dev_prompt_tokens=max(dev)))
