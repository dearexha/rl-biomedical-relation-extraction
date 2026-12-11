"""Offline HF/PEFT GPU stages. Explicit smoke, identity and reload gates."""
import gc
import hashlib
import importlib.metadata
import json
from pathlib import Path
import time
from .contracts import require, load, save, sha, artifacts, verified, identity, Journal
from .targets import prompt, parse_completion, encode, collate, segmented_loss, reward, relative_rewards, normalize_completion, PARSER_PROTOCOL
from .teacher_policy import teacher_prompt, TEACHER_PROTOCOL
from .grounding import parse_teacher, critic_prompt, parse_critic, assessed_record, GROUNDING_PROTOCOL
from .evaluation import finish

TARGET_MODULES = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']
DECODING_PROTOCOL = 'explicit-no-model-default-fallback-v1'


def lock_models(student, teacher, parent, baselines, out):
    require(not out.exists(), 'Model lock exists; choose a new experiment')
    result = {}
    for name, path in dict(student=student, teacher=teacher, parent=parent, **baselines).items():
        path = path.resolve()
        result[name] = dict(path=str(path), files=artifacts(path))
        if name in ('student', 'teacher', 'parent'):
            require((path / 'config.json').exists() and (path / 'tokenizer_config.json').exists(),
                    'Expected complete local checkpoint/tokenizer: ' + str(path))
            require(list(path.glob('*.safetensors')), 'Missing model weights')
        else:
            require((path / 'adapter_model.safetensors').exists(), 'Missing retained baseline adapter')
    save(out, result)


def locked(lock, name):
    item = load(lock)[name]
    path = Path(item['path'])
    require(artifacts(path) == item['files'], 'Pinned model artifact changed: ' + name)
    return path


def runtime():
    import torch
    require(torch.cuda.is_available(), 'GPU stage requires NVIDIA CUDA (BAF)')
    require(torch.cuda.is_bf16_supported(), 'BF16 GPU required')
    return {n: importlib.metadata.version(n) for n in ('torch', 'transformers', 'peft')}


def generation_config(tok, cfg, sample=False):
    from transformers import GenerationConfig
    values = dict(max_new_tokens=cfg['max_new_tokens'], do_sample=sample, num_beams=1,
        bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id,
        repetition_penalty=1.0, no_repeat_ngram_size=0, use_cache=True)
    if sample:
        values.update(temperature=cfg['grpo']['temperature'], top_p=1.0, top_k=0,
                      num_return_sequences=cfg['grpo']['group_size'])
    # Callers must also disable Transformers' model-default fallback. A fresh
    # GenerationConfig alone does NOT protect values equal to global defaults.
    return GenerationConfig(**values)


def prepared_generation(model, tok, cfg, sample=False):
    """Resolve and record the effective config using the exact call policy.

    Transformers 4.57.6 can replace an explicitly supplied False with model True
    when it equals a global default. Both the fallback switch and call kwargs
    below are necessary parts of this contract; no model.generate call omits them.
    """
    requested = generation_config(tok, cfg, sample)
    call = dict(use_model_defaults=False, do_sample=sample)
    effective, _ = model._prepare_generation_config(requested, **call)
    require(effective.do_sample is sample and effective.num_beams == 1
            and effective.max_new_tokens == cfg['max_new_tokens']
            and effective.repetition_penalty == 1.0 and effective.no_repeat_ngram_size == 0,
            'Effective decoding differs from requested policy')
    if sample:
        require(effective.temperature == cfg['grpo']['temperature'] and effective.top_p == 1.0
                and effective.top_k == 0 and effective.num_return_sequences == cfg['grpo']['group_size'],
                'Effective GRPO sampling differs from log-probability policy')
    else:
        require(effective.num_return_sequences == 1, 'Greedy generation returned multiple sequences')
    mode = effective.get_generation_mode().value
    require(mode == ('sample' if sample else 'greedy_search'), 'Unexpected effective generation mode')
    return effective, dict(protocol=DECODING_PROTOCOL, call_kwargs=call, mode=mode,
        checkpoint_defaults=model.generation_config.to_dict(),
        requested=requested.to_dict(), effective=effective.to_dict())


def decoding_probe(model, tok, row, cfg, presentation, out, bindings=None, prompt_text=None):
    """Small real-checkpoint gate before a bounded audit; never trains weights."""
    import torch
    require(not out.exists(), 'Preserve previous real-checkpoint decoding probe')
    probe_cfg = dict(cfg, max_new_tokens=16)
    config, audit = prepared_generation(model, tok, probe_cfg)
    text = prompt_text if prompt_text is not None else teacher_prompt(row, tok, presentation)
    enc = tok(text, return_tensors='pt', add_special_tokens=False)
    enc.pop('token_type_ids', None)  # Qwen causal LM has no segment-ID input.
    require(enc.input_ids.shape[1]+16 <= cfg['max_length'], 'Decoding probe context overflow')
    enc = enc.to(model.device)
    tails = []
    # fork_rng restores the real run's RNG state after both diagnostic seeds.
    devices = [model.device.index if model.device.index is not None else torch.cuda.current_device()] if model.device.type == 'cuda' else []
    with torch.random.fork_rng(devices=devices):
        for seed in (3407, 3408):
            torch.manual_seed(seed)
            with torch.inference_mode():
                ids = model.generate(**enc, generation_config=config,
                    use_model_defaults=False, do_sample=False)
            tails.append(ids[0, enc.input_ids.shape[1]:].tolist())
    passed = tails[0] == tails[1]
    save(out, dict(purpose='real-checkpoint decoding gate only', passed=passed,
        bindings=bindings,
        presentation=presentation, pair_id=row['pair_id'], prompt_sha256=identity(text),
        seeds=[3407, 3408], output_token_ids=tails, decoding=audit))
    require(passed, 'Real-checkpoint greedy outputs differ across seeds; no replay started')


def load_base(path, device='cuda'):
    # Reuse the retained pipeline's disk-verified tied-head loader, unmodified.
    import sys
    folder = Path(__file__).resolve().parents[1] / 'marked_refresh_4b'
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))
    from modeling import load_model
    return load_model(path, device=device)[:2]


def signature(frozen, lock, **extra):
    verified(frozen)
    return dict(data=sha(frozen / 'manifest.json'), models=sha(lock), **extra)


def selected_model(frozen, lock, adapter, arm):
    from peft import PeftModel
    if adapter is None:
        return load_base(locked(lock, 'teacher'))
    receipt = load(adapter.parent / 'completed.json')
    require(receipt['passed'] is True and receipt['signature']['data'] == sha(frozen / 'manifest.json')
            and receipt['signature']['models'] == sha(lock) and receipt['signature']['arm'] == arm,
            'Checkpoint provenance mismatch')
    require(receipt['adapter'] == artifacts(adapter), 'Adapter changed')
    model, tok = load_base(locked(lock, receipt['signature']['initialization']))
    return PeftModel.from_pretrained(model, adapter).eval(), tok


def proposal_config(cfg, teacher):
    """Teacher output budget is separate from unchanged student/control decoding."""
    result = dict(cfg)
    if teacher:
        result['max_new_tokens'] = cfg.get('teacher_proposal', {}).get('max_new_tokens', cfg['max_new_tokens'])
    require(type(result['max_new_tokens']) is int and result['max_new_tokens'] > 0,
            'Invalid proposal token budget')
    return result


def generate(frozen, lock, out, arm, split, adapter=None, teacher=False, batch_size=None,
             teacher_smoke=False, teacher_receipt=None, confirmation=False, quality_receipt=None,
             development_replay=False, presentation='literal', _loaded_teacher=None, probe=False):
    import torch
    versions = runtime()
    manifest = verified(frozen)
    cfg = load(frozen / 'config.json')
    replay_manifest = manifest.get('purpose') == 'development-replay-only'
    require(replay_manifest == development_replay,
            'Development replay inputs cannot be used for prospective generation or training')
    require(presentation in ('literal', 'marked') and (development_replay or presentation == 'literal'),
            'Alternative teacher presentation is development-only')
    require(not probe or development_replay, 'Real-checkpoint replay probe is development-only')
    require(_loaded_teacher is None or development_replay, 'Shared teacher cache is development-only')
    if development_replay:
        require(teacher and arm == 'reasoning' and split == 'train' and adapter is None
                and not teacher_smoke and not confirmation and teacher_receipt is None
                and quality_receipt is None, 'Replay must be a separate teacher development stage')
        from .replay import verified_cpu
        verified_cpu(frozen.parent)
        require(presentation == manifest.get('source_presentation', 'literal'),
                'Teacher presentation differs from freeze')
        require(versions == manifest['original_runtime'], 'Replay requires the original teacher runtime')
    if teacher:
        require(cfg.get('teacher_grounding', {}).get('protocol') == GROUNDING_PROTOCOL,
                'Freeze the v4.2 teacher grounding protocol before generation')
    require(not (teacher_smoke and confirmation), 'Choose one bounded teacher stage')
    phase = 'development-replay' if development_replay else 'smoke' if teacher_smoke else 'confirmation' if confirmation else 'full'
    if teacher and not teacher_smoke and not development_replay:
        receipt = load(teacher_receipt) if teacher_receipt else None
        require(receipt is not None and receipt['signature']['teacher_phase'] == 'smoke'
                and receipt['signature']['data'] == sha(frozen / 'manifest.json')
                and receipt['signature']['models'] == sha(lock) and receipt['signature']['runtime'] == versions
                and receipt['signature']['teacher_protocol'] == TEACHER_PROTOCOL
                and receipt['mechanical_valid_fraction'] >= .95, 'Teacher smoke failed or provenance differs')
        if not confirmation:
            from .repair import check_quality
            check_quality(quality_receipt, frozen, lock)
    if development_replay:
        rows = load(frozen / 'replay.json')
        require(len(rows) == len({r['pair_id'] for r in rows}) == 32,
                'Replay requires exactly the frozen 32 inspected pairs')
    elif teacher and (confirmation or teacher_smoke):
        require((frozen / 'confirmation.json').exists(), 'Freeze disjoint teacher confirmation first with fresh_reasoning.repair')
        rows = load(frozen / 'confirmation.json')
        previous = load(frozen / 'legacy_provenance.json')['original_signature']
        require(previous['runtime'] == versions and previous['models'] == sha(lock),
                'Paired confirmation requires the original teacher runtime/model lock')
        require(previous['generation'] == dict(do_sample=False, max_new_tokens=cfg['max_new_tokens'], thinking=False),
                'Paired confirmation generation settings differ')
    else:
        rows = load(frozen / ('train.json' if teacher else split + '.json'))
    if teacher_smoke:
        # Label-balanced, fixed Train feasibility sample. Never used as Dev/Test.
        rows = [r for label in ('Relation', 'No_Relation')
                for r in [x for x in rows if x['true_label'] == label][:16]]
    proposal_cfg = proposal_config(cfg, teacher)
    model, tok = _loaded_teacher if _loaded_teacher is not None else selected_model(frozen, lock, adapter, arm)
    model.eval()
    tok.padding_side = 'left'
    proposal_generation, proposal_decoding = prepared_generation(model, tok, proposal_cfg)
    audit_cfg = dict(cfg, max_new_tokens=cfg['teacher_grounding']['max_new_tokens']) if teacher else None
    if teacher:
        critic_generation, critic_decoding = prepared_generation(model, tok, audit_cfg)
    sig = signature(frozen, lock, purpose='development-replay-only' if development_replay else 'teacher' if teacher else 'evaluation', arm=arm,
                    split='train' if teacher else split, runtime=versions,
                    teacher_smoke=teacher_smoke,
                    teacher_phase=phase if teacher else None, teacher_protocol=TEACHER_PROTOCOL if teacher else None,
                    parser=PARSER_PROTOCOL, quality_sha256=sha(quality_receipt) if quality_receipt else None,
                    grounding=cfg.get('teacher_grounding') if teacher else None,
                    source_presentation=presentation,
                    decoding=dict(protocol=DECODING_PROTOCOL, proposal=proposal_decoding,
                                  critic=critic_decoding if teacher else None),
                    adapter=artifacts(adapter) if adapter else None,
                    generation=dict(do_sample=False, max_new_tokens=proposal_cfg['max_new_tokens'], thinking=False))
    if probe:
        path = out.parent/'decoding_probe.json'
        bindings = dict(data=sig['data'], models=sig['models'])
        if not path.exists():
            decoding_probe(model, tok, rows[0], cfg, presentation, path, bindings)
        proof = load(path)
        require(proof['passed'] is True and proof['presentation'] == presentation
                and proof['bindings'] == bindings,
                'Missing or incompatible real-checkpoint probe')
        sig['decoding_probe_sha256'] = sha(path)
    journal = Journal(out, sig, [r['pair_id'] for r in rows])
    if (out / 'completed.json').exists():
        return
    missing = [r for r in rows if r['pair_id'] not in journal.rows]
    batch_size = batch_size or cfg['eval_batch_size']
    start, tokens = time.monotonic(), 0
    for offset in range(0, len(missing), batch_size):
        batch = missing[offset:offset+batch_size]
        texts = [teacher_prompt(r, tok, presentation) if teacher else prompt(r, tok, arm) for r in batch]
        enc = tok(texts, padding=True, add_special_tokens=False, return_tensors='pt')
        enc.pop('token_type_ids', None)
        require(enc.input_ids.shape[1] + proposal_cfg['max_new_tokens'] <= cfg['max_length'],
                'Generation context overflow: no document truncation')
        enc = enc.to(model.device)
        with torch.inference_mode():
            output = model.generate(**enc, generation_config=proposal_generation,
                                    use_model_defaults=False, do_sample=False)
        generated = output[:, enc.input_ids.shape[1]:].tolist()
        for row, ids in zip(batch, generated):
            ended = tok.eos_token_id in ids
            if ended:
                ids = ids[:ids.index(tok.eos_token_id)]
            raw = tok.decode(ids, skip_special_tokens=False)
            parsed, errors = (parse_teacher(raw, row, truncated=not ended) if teacher else
                              parse_completion(raw, row, arm, truncated=not ended))
            record = dict(pair_id=row['pair_id'], doc_id=row['doc_id'], entity1_id=row['entity1_id'],
                entity2_id=row['entity2_id'], true_label=row['true_label'], raw=raw,
                raw_sha256=hashlib.sha256(raw.encode()).hexdigest(), truncated=not ended,
                decision=parsed['decision'] if not errors else None, errors=errors, tokens=len(ids))
            record.update(normalization=normalize_completion(raw)[1], parsed=parsed)
            if teacher:
                record['proposal_errors'] = list(errors)
                if not errors:
                    # Veto only: do not turn an unsupported positive into an unearned negative.
                    audit_text = critic_prompt(row, parsed, tok, presentation)
                    audit_enc = tok(audit_text, add_special_tokens=False, return_tensors='pt')
                    audit_enc.pop('token_type_ids', None)
                    require(audit_enc.input_ids.shape[1] + audit_cfg['max_new_tokens'] <= cfg['max_length'],
                            'Critic context overflow: no document truncation')
                    with torch.inference_mode():
                        audit_ids = model.generate(**audit_enc.to(model.device),
                            generation_config=critic_generation, use_model_defaults=False,
                            do_sample=False)[0, audit_enc.input_ids.shape[1]:].tolist()
                    audit_ended = tok.eos_token_id in audit_ids
                    if audit_ended: audit_ids = audit_ids[:audit_ids.index(tok.eos_token_id)]
                    audit_raw = tok.decode(audit_ids, skip_special_tokens=False)
                    verdict, audit_errors = parse_critic(audit_raw, row, not audit_ended)
                    record['verification'] = dict(raw=audit_raw,
                        raw_sha256=hashlib.sha256(audit_raw.encode()).hexdigest(), proposal_sha256=record['raw_sha256'],
                        truncated=not audit_ended, parsed=verdict, errors=audit_errors, tokens=len(audit_ids))
                    tokens += len(audit_ids)
                _, errors = assessed_record(row, record)
                record.update(errors=errors, decision=parsed['decision'] if not errors else None)
            journal.append(record)
            tokens += len(ids)
        print(f'GENERATED {len(journal.rows)}/{len(rows)}', flush=True)
    if teacher:
        journal.complete(seconds_this_session=time.monotonic()-start, tokens_this_session=tokens,
            # Structural smoke allows the bounded quality check to diagnose semantic vetoes.
            # Final validity/agreement still count vetoed outputs as incorrect.
            mechanical_valid_fraction=sum(not r['proposal_errors'] and
                not r.get('verification', {}).get('errors', ['missing']) for r in journal.rows.values()) / len(rows),
            accepted_fraction=sum(not r['errors'] for r in journal.rows.values()) / len(rows))
    else:
        finish(journal, rows, manifest['scope'][split]['unreachable'] if split in ('dev', 'test') else [],
               frozen, split, time.monotonic()-start, tokens)


def baseline(frozen, lock, out, seed, split='dev'):
    import torch
    from peft import PeftModel
    versions = runtime()
    manifest = verified(frozen)
    model, tok = load_base(locked(lock, 'parent'))
    adapter = locked(lock, 'baseline_' + str(seed))
    model = PeftModel.from_pretrained(model, adapter).eval()
    from modeling import features_for, collate as classifier_collate, class_logits
    cfg = load(frozen / 'config.json')
    rows = load(frozen / (split + '.json'))
    features, codes = features_for(rows, tok, cfg['max_length'], 'marked')
    sig = signature(frozen, lock, purpose='baseline', split=split, seed=seed, runtime=versions,
                    decision_rule='historical A/B softmax >= 0.5', codes=codes)
    journal = Journal(out, sig, [r['pair_id'] for r in rows])
    if (out / 'completed.json').exists():
        return
    start = time.monotonic()
    pending = [i for i, r in enumerate(rows) if r['pair_id'] not in journal.rows]
    for offset in range(0, len(pending), cfg['eval_batch_size']):
        indices = pending[offset:offset+cfg['eval_batch_size']]
        batch = {k: v.to(model.device) for k, v in classifier_collate([features[i] for i in indices], tok.pad_token_id).items()}
        with torch.inference_mode():
            scores = class_logits(model, batch, codes).softmax(-1)[:, 1].tolist()
        for i, score in zip(indices, scores):
            row = rows[i]
            journal.append(dict(pair_id=row['pair_id'], doc_id=row['doc_id'], entity1_id=row['entity1_id'],
                entity2_id=row['entity2_id'], true_label=row['true_label'], score=score,
                decision='Relation' if score >= .5 else 'No_Relation'))
    finish(journal, rows, manifest['scope'][split]['unreachable'], frozen, split, time.monotonic()-start, 0)


def parameter_digest(model):
    import torch
    h, count = hashlib.sha256(), 0
    for name, p in model.named_parameters():
        if p.requires_grad:
            require('lora_' in name, 'Unexpected base-model training: ' + name)
            require(bool(torch.isfinite(p).all()), 'Nonfinite adapter parameter')
            h.update(name.encode())
            h.update(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
            count += p.numel()
    require(count > 0, 'No trainable parameters')
    return dict(sha256=h.hexdigest(), count=count)


def save_roundtrip(model, tok, base_path, probe, out):
    import torch
    from peft import PeftModel, get_peft_model_state_dict
    model.eval()
    model.gradient_checkpointing_disable()
    model.save_pretrained(out / 'adapter')
    tok.save_pretrained(out / 'adapter')
    state = {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()}
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        expected = model(probe, use_cache=False).logits[:, -1].float().cpu()
    # Keep old model on CPU while independently reloading the original checkpoint.
    model.to('cpu')
    gc.collect(); torch.cuda.empty_cache()
    fresh, _ = load_base(base_path)
    fresh = PeftModel.from_pretrained(fresh, out / 'adapter').eval()
    restored = get_peft_model_state_dict(fresh)
    require(state.keys() == restored.keys() and all(torch.equal(v, restored[k].cpu()) for k, v in state.items()),
            'Adapter tensor roundtrip mismatch')
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        actual = fresh(probe, use_cache=False).logits[:, -1].float().cpu()
    error = float((expected - actual).abs().max())
    save(out / 'reload.json', dict(max_error=error, adapter_tensors_exact=True, passed=error == 0.0))
    require(error == 0.0, 'Reload logits differ under matched inference settings; investigate, do not loosen tolerance')
    del fresh
    gc.collect(); torch.cuda.empty_cache()


def train(frozen, targets, lock, out, arm, seed, initialization='student', smoke=False,
          smoke_receipt=None, start_adapter=None, grpo=False, pilot=False, pilot_gate=None, parent_import=None):
    import torch
    from transformers import Trainer, TrainingArguments, set_seed
    from peft import LoraConfig, get_peft_model, PeftModel
    versions = runtime()
    verified(frozen); tm = verified(targets)
    require(tm['frozen_sha256'] == sha(frozen / 'manifest.json'), 'Target data provenance mismatch')
    cfg = load(frozen / 'config.json')
    require(seed in cfg['seeds'], 'Unregistered seed')
    kind = 'grpo' if grpo else 'continued' if start_adapter else 'sft'
    if grpo:
        require(start_adapter is not None and arm in ('direct', 'reasoning'), 'GRPO requires a selected SFT parent')
    sig = signature(frozen, lock, targets=sha(targets / 'manifest.json'), arm=arm, seed=seed,
        initialization=initialization, kind=kind, runtime=versions, decoding_protocol=DECODING_PROTOCOL,
        start_adapter=artifacts(start_adapter) if start_adapter else None)
    if parent_import is not None:
        require(start_adapter is not None and arm=='direct', 'Imported continuation requires a direct SFT parent')
        from .student_continuation.run import validate_parent_import
        validate_parent_import(parent_import,frozen,targets,lock,start_adapter,seed)
        sig['parent_import_sha256']=sha(parent_import)
    if not smoke:
        require(smoke_receipt is not None, 'Full training requires smoke receipt')
        receipt = load(smoke_receipt)
        require(receipt['signature'] == sig and receipt['smoke'] and receipt['passed'], 'Smoke provenance differs')
        if not pilot and not start_adapter:
            require(pilot_gate is not None, 'Full SFT requires a completed Train-heldout pilot gate')
            gate = load(pilot_gate)
            require(gate['passed'] and gate['data'] == sig['data'] and gate['models'] == sig['models']
                    and gate['targets'] == sig['targets'] and gate['initialization'] == initialization,
                    'Pilot gate provenance differs')
    require(not out.exists(), 'Training output exists: choose a new run, no implicit optimizer resume')
    set_seed(seed)
    base = locked(lock, initialization)
    model, tok = load_base(base)
    if start_adapter:
        previous = load(start_adapter.parent / 'completed.json')
        require(previous['passed'] and not previous['smoke'] and not previous['pilot']
                and previous['signature']['kind'] == 'sft',
                'Continuation must start from completed full SFT')
        for k in ('data', 'models', 'targets', 'arm', 'seed', 'initialization'):
            # Explicit import proves unchanged payload bytes across new source-bound manifests.
            if parent_import is not None and k in ('data','targets'):continue
            require(previous['signature'][k] == sig[k], 'Continuation parent mismatch: ' + k)
        require(previous['adapter'] == artifacts(start_adapter), 'Starting adapter changed')
        model = PeftModel.from_pretrained(model, start_adapter, is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(r=cfg['lora_rank'], lora_alpha=cfg['lora_alpha'],
            lora_dropout=0, bias='none', task_type='CAUSAL_LM', target_modules=TARGET_MODULES))
    model.enable_input_require_grads()
    rows = load(targets / 'train.json')
    encoded = [encode(r, tok, arm, cfg['max_length']) for r in rows]
    # Audits every selected example before expensive updates; never silently truncate.
    out.mkdir(parents=True)
    save(out / 'token_audit.json', dict(examples=len(rows), maximum=max(len(x['input_ids']) for x in encoded),
        labels={label: tok.encode(json.dumps(label), add_special_tokens=False) for label in ('Relation', 'No_Relation')},
        chat_template_sha256=identity(tok.chat_template), thinking=False, prompt_and_padding_masked=True))
    before = parameter_digest(model)
    if grpo:
        ref, _ = load_base(base)
        ref = PeftModel.from_pretrained(ref, start_adapter).eval()
        for p in ref.parameters(): p.requires_grad_(False)
        # Reference includes the exact selected SFT adapter, never bare pretrained weights.
        from peft import get_peft_model_state_dict
        policy_state, ref_state = get_peft_model_state_dict(model), get_peft_model_state_dict(ref)
        require(policy_state.keys() == ref_state.keys() and all(torch.equal(v, ref_state[k]) for k, v in policy_state.items()),
                'GRPO reference is not the selected SFT policy')
        save(out / 'reference.json', dict(base=load(lock)[initialization], adapter=artifacts(start_adapter),
             kl='k3 sampled-token estimator exp(ref_logp-policy_logp) - (ref_logp-policy_logp) - 1',
             population='all generated tokens, including EOS; truncated completions receive -1',
             temperature=cfg['grpo']['temperature'], beta=cfg['grpo']['beta'], max_mean_kl=cfg['grpo']['max_mean_kl']))
        steps = grpo_loop(model, ref, tok, rows, dict(cfg, _seed=seed, _arm=arm), out, smoke)
        del ref
    else:
        class SegmentedTrainer(Trainer):
            def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
                segments = inputs.pop('segments')
                outputs = model(**inputs, use_cache=False)
                loss = segmented_loss(outputs.logits, inputs['input_ids'], segments, cfg['loss_weights'])
                return (loss, outputs) if return_outputs else loss
        args = TrainingArguments(output_dir=str(out / 'checkpoints'), per_device_train_batch_size=1,
            gradient_accumulation_steps=cfg['gradient_accumulation'], num_train_epochs=cfg['epochs'],
            max_steps=2 if smoke else 50 if pilot else cfg['continuation_steps'] if start_adapter else -1,
            learning_rate=cfg['continuation_learning_rate'] if start_adapter else cfg['learning_rate'],
            weight_decay=cfg['weight_decay'], lr_scheduler_type='constant', bf16=True,
            gradient_checkpointing=True, gradient_checkpointing_kwargs={'use_reentrant': False},
            save_strategy='no', logging_steps=1 if smoke else 10, report_to='none',
            remove_unused_columns=False, seed=seed, data_seed=seed)
        trainer = SegmentedTrainer(model=model, args=args, train_dataset=encoded,
                                   data_collator=lambda b: collate(b, tok.pad_token_id))
        trainer.model_accepts_loss_kwargs = False
        result = trainer.train()
        require(__import__('math').isfinite(result.training_loss), 'Nonfinite final training loss')
        steps = result.global_step
        model = trainer.accelerator.unwrap_model(model, keep_fp32_wrapper=False)
        trainer.model = None; trainer.model_wrapped = None
        del trainer
    after = parameter_digest(model)
    require(before['sha256'] != after['sha256'], 'No parameter change')
    require(steps > 0, 'No optimizer updates')
    probe = torch.tensor([encoded[0]['input_ids'][:64]], device='cuda')
    save_roundtrip(model, tok, base, probe, out)
    save(out / 'completed.json', dict(signature=sig, smoke=smoke, pilot=pilot, passed=True, steps=steps,
        adapter=artifacts(out / 'adapter'), before=before, after=after,
        examples=len(rows), prompt_exposures=(steps * cfg['gradient_accumulation'] if kind != 'sft' else len(rows)),
        loss_weights=cfg['loss_weights']))


def token_logps(model, ids, start, temperature=1.0):
    import torch
    # Only allocate completion logits. Causal position start-1 predicts first response token.
    logits = model(ids, use_cache=False, logits_to_keep=ids.shape[1]-start+1).logits[:, :-1].float() / temperature
    return torch.log_softmax(logits, -1).gather(-1, ids[:, start:, None]).squeeze(-1), logits


def grpo_loop(model, ref, tok, rows, cfg, out, smoke):
    """Sampled on-policy GRPO: one update per rollout, no off-policy reuse.

    With one policy update, old-policy ratio is initially 1; detach logp is the
    sampled old policy. PPO clipping would be inactive. This is not the historical
    exact two-action expected-reward classifier objective.
    """
    import torch
    g = cfg['grpo']
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
        lr=cfg['continuation_learning_rate'], weight_decay=cfg['weight_decay'])
    # Frozen seeded permutations; CE has the same prompt-update budget, not the same token budget.
    generator = torch.Generator().manual_seed(cfg.get('_seed', 3407))
    schedule = []
    steps = 2 if smoke else cfg['continuation_steps']
    while len(schedule) < steps * cfg['gradient_accumulation']:
        schedule.extend(torch.randperm(len(rows), generator=generator).tolist())
    model.eval()  # dropout off in sampling, reference and differentiable policy forward
    sampling_generation, sampling_decoding = prepared_generation(model, tok, cfg, sample=True)
    for step in range(steps):
        optimizer.zero_grad()
        diagnostics, kl_values, entropies = [], [], []
        class_counts = {label: dict(total=0, correct=0) for label in ('Relation', 'No_Relation')}
        for index in schedule[step*cfg['gradient_accumulation']:(step+1)*cfg['gradient_accumulation']]:
            row = rows[index]
            prefix = tok.encode(prompt(row, tok, cfg.get('_arm', 'reasoning')), add_special_tokens=False, return_tensors='pt').to(model.device)
            require(prefix.shape[1] + cfg['max_new_tokens'] <= cfg['max_length'], 'GRPO prompt overflow')
            with torch.inference_mode():
                generated = model.generate(prefix, attention_mask=torch.ones_like(prefix),
                    generation_config=sampling_generation, use_model_defaults=False, do_sample=True)
            generated = generated.clone()  # leave inference-tensor mode before differentiable forwards
            samples, rewards, lengths, invalids, truncations, raw_completions = [], [], [], [], [], []
            for ids in generated:
                tail = ids[prefix.shape[1]:].tolist()
                ended = tok.eos_token_id in tail
                n = tail.index(tok.eos_token_id)+1 if ended else len(tail)
                raw = tok.decode(tail[:n-1] if ended else tail, skip_special_tokens=False)
                raw_completions.append(dict(raw=raw,raw_sha256=hashlib.sha256(raw.encode()).hexdigest(),token_ids=tail[:n]))
                parsed, errors = parse_completion(raw, row, cfg.get('_arm', 'reasoning'), not ended)
                samples.append(ids[:prefix.shape[1]+n].unsqueeze(0))
                rewards.append(reward(raw, row, not ended, arm=cfg.get('_arm', 'reasoning'))); lengths.append(n)
                invalids.append(bool(errors)); truncations.append(not ended)
                class_counts[row['true_label']]['total'] += 1
                class_counts[row['true_label']]['correct'] += not errors and parsed['decision'] == row['true_label']
            advantages, stats = relative_rewards(rewards)
            diagnostics.append(dict(pair_id=row['pair_id'], rewards=rewards, lengths=lengths,raw_completions=raw_completions,
                                    invalids=invalids, truncated=truncations, **stats))
            for ids, advantage in zip(samples, advantages):
                with torch.no_grad():
                    ref_logp, _ = token_logps(ref, ids, prefix.shape[1], g['temperature'])
                logp, logits = token_logps(model, ids, prefix.shape[1], g['temperature'])
                delta = ref_logp - logp
                kl = torch.exp(delta) - delta - 1
                # Recompute same-policy ratios; gradients flow through numerator only.
                ratio = torch.exp(logp - logp.detach())
                loss = (-ratio * advantage.to(logp.device) + g['beta'] * kl).mean()
                require(bool(torch.isfinite(loss)), 'Nonfinite GRPO loss')
                (loss / (cfg['gradient_accumulation'] * g['group_size'])).backward()
                kl_values.append(float(kl.detach().mean()))
                with torch.no_grad():
                    distribution = logits.log_softmax(-1)
                    entropies.append(float(-(distribution.exp() * distribution).sum(-1).mean()))
        mean_kl = sum(kl_values)/len(kl_values)
        entry = dict(step=step+1, groups=diagnostics, mean_kl=mean_kl,
            decoding=sampling_decoding,
            mean_entropy=sum(entropies)/len(entropies), class_conditional=class_counts,
            zero_variance_fraction=sum(d['zero_variance'] for d in diagnostics)/len(diagnostics),
            evidence_support='structural citation checks only; no semantic reward/faithfulness claim')
        with (out / 'diagnostics.jsonl').open('a') as f:
            f.write(json.dumps(entry) + '\n'); f.flush()
        require(mean_kl <= g['max_mean_kl'], 'Predefined sampled KL guard exceeded; no completed receipt')
        norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0,
                                              error_if_nonfinite=True)
        require(bool(torch.isfinite(norm)), 'Nonfinite GRPO gradient')
        optimizer.step()
        print('GRPO_UPDATE', step+1, 'KL', mean_kl, flush=True)
    return steps
