"""Pinned TRL/vLLM GRPO and a parent-matched additional-SFT control."""
import json
import math
import os
from pathlib import Path
import shutil
import time
import uuid

from .. import gpu
from ..contracts import artifacts, identity, load, require, save, sha
from ..targets import collate, encode, parse_completion, prompt, segmented_loss
from .rlcore import base, behaviour_ok, checked, class_weights, phase, phase_parent, policy, signature, trace_rows


def sample_seed(seed, step, index):
    return int(identity([seed, step, index, 'vllm-sample-v1'])[:8], 16) % (2**31 - 1)


def expected_group_ids(schedule, step, group_size, batch=4):
    return [pid for pid in schedule[step * batch:(step + 1) * batch] for _ in range(group_size)]


def resume_state(out, sig, allowed):
    """Only full committed optimizer boundaries resume. Preserve partial artifacts."""
    last = 0
    receipts = sorted((out / 'receipts').glob('step_*.json'), key=lambda p: int(p.stem.split('_')[-1]))
    hashed = {}  # Each diagnostic file is hashed once, however many receipts name it.
    for path in receipts:
        r = load(path)
        step = r['step']
        # A transient receipt is a full state between registered checkpoints (wall-time limit on Bender); see prune_states.
        require((step in allowed or r.get('transient')) and r['signature'] == sig, 'Unregistered checkpoint receipt')
        # A receipt without a checkpoint is a scored point inside a pass: verified adapter export, no optimizer state.
        if r['checkpoint'] is not None:
            require(artifacts(out / r['checkpoint']) == r['checkpoint_files'], 'Optimizer checkpoint changed')
            last = max(last, step)
        export = out / 'exports' / f'step_{step}'
        require(sha(export / 'completed.json') == r['export_receipt_sha256'] and
                artifacts(export / 'adapter') == load(export / 'completed.json')['adapter'], 'Exported adapter changed')
        for name, digest in r['diagnostics'].items():
            if name not in hashed:
                hashed[name] = sha(out / name)
            require(hashed[name] == digest, 'Committed diagnostic changed: ' + name)
    # Training resumes only from full state; scored points committed after it are replayed, so their receipts go too.
    for path in receipts:
        if load(path)['step'] > last:
            dst = out / 'interrupted_writes' / ('receipts_' + path.name + '_' + uuid.uuid4().hex)
            dst.parent.mkdir(exist_ok=True)
            shutil.move(str(path), dst)
    receipts = [p for p in receipts if p.exists()]
    require([load(x)['step'] for x in receipts if not load(x).get('transient')] == [s for s in allowed if s <= last], 'Checkpoint sequence has a gap')
    for folder in ('checkpoints', 'exports', 'steps', 'rollouts', 'sampling'):
        for path in sorted((out / folder).glob('*')):
            try:
                number = int(path.stem.split('_')[-1]) if folder != 'checkpoints' else int(path.name.split('-')[-1])
            except ValueError:
                number = last + 1  # Preserve interrupted atomic .tmp writes as well.
            if number <= last:
                continue
            dst = out / 'interrupted_writes' / (folder + '_' + path.name + '_' + uuid.uuid4().hex)
            dst.parent.mkdir(exist_ok=True)
            shutil.move(str(path), dst)
    return out / 'checkpoints' / f'checkpoint-{last}' if last else None, last


def prune_states(out, step):
    """After full state `step` is committed, earlier optimizer states are not needed to resume (Bender disk quota).

    A transient state goes completely. A registered checkpoint keeps its receipt and its exported adapter (the scored
    model) and becomes an adapter-only point. The receipt is rewritten or removed before the files, so an interruption
    leaves only unreferenced files behind.
    """
    for path in sorted((out / 'receipts').glob('step_*.json')):
        r = load(path)
        if r['step'] >= step or (r['checkpoint'] is None and not r.get('transient')):
            continue
        if r.get('transient'):
            path.unlink()
            shutil.rmtree(out / 'exports' / f"step_{r['step']}", ignore_errors=True)
        else:
            save(path, dict(r, checkpoint=None, checkpoint_files=None, pruned_checkpoint=r['checkpoint']))
        if r['checkpoint'] is not None:
            shutil.rmtree(out / r['checkpoint'], ignore_errors=True)


def out_of_time(deadline, longest_update, now):
    """True when another update might not finish and save before the job's wall-time limit."""
    return deadline is not None and now + 2.5 * longest_update + 600 > deadline


def import_committed(out, sig, spec, micro_batch):
    """Start a trajectory from a committed full checkpoint of an earlier run (plateau run, resumed arms).

    Copies the verified checkpoint (adapter, optimizer, scheduler, RNG state), its exported adapter and the
    per-update records, and commits them under this run's signature. Afterwards the ordinary resume path
    continues the trajectory: same optimizer state, same KL reference (the phase parent), a longer schedule.
    """
    source, step = Path(spec['folder']), spec['step']
    old = load(source / 'receipts' / f'step_{step:06d}.json')
    cp, export = source / old['checkpoint'], source / 'exports' / f'step_{step}'
    require(old['step'] == step and artifacts(cp) == old['checkpoint_files'], 'Source checkpoint changed')
    require(sha(export / 'completed.json') == old['export_receipt_sha256'] and
            artifacts(export / 'adapter') == load(export / 'completed.json')['adapter'], 'Source export changed')
    require(artifacts(export / 'adapter') == spec['adapter'], 'Source export differs from the import receipt')
    tmp = out.with_name(out.name + '.importing')
    if tmp.exists():
        shutil.rmtree(tmp)  # An interrupted copy holds nothing of this run's own.
    new_cp = tmp / 'checkpoints' / f'checkpoint-{step}'
    shutil.copytree(cp, new_cp)
    shutil.copytree(export, tmp / 'exports' / f'step_{step}')
    # transformers restores the per-device batch size from the checkpoint state on resume; the earlier run used 1.
    state = load(new_cp / 'trainer_state.json')
    require(state['global_step'] == step, 'Source checkpoint is not at the registered step')
    before = state.get('train_batch_size')
    state['train_batch_size'] = micro_batch
    # Written as transformers writes it (its log history may hold values the strict writer rejects).
    (new_cp / 'trainer_state.json').write_text(json.dumps(state, indent=2, sort_keys=True) + '\n')
    steps = sorted((source / 'steps').glob('step_*.json'))
    require([int(p.stem.split('_')[-1]) for p in steps] == list(range(1, step + 1)), 'Source per-update records incomplete')
    (tmp / 'steps').mkdir()
    for p in steps:
        shutil.copyfile(p, tmp / 'steps' / p.name)
    save(tmp / 'signature.json', sig)
    save(tmp / 'resume_import.json', dict(source=str(source), step=step, source_receipt_sha256=sha(source / 'receipts' / f'step_{step:06d}.json'),
         source_signature=old['signature'], trainer_state_patch=dict(train_batch_size=[before, micro_batch]),
         per_update_records=len(steps), rollouts_and_sampling='left in the source run'))
    save(tmp / 'receipts' / f'step_{step:06d}.json', dict(signature=sig, step=step, checkpoint=str(new_cp.relative_to(tmp)),
         checkpoint_files=artifacts(new_cp), diagnostics={'steps/' + p.name: sha(tmp / 'steps' / p.name) for p in steps},
         export_receipt_sha256=sha(tmp / 'exports' / f'step_{step}' / 'completed.json'), imported=True))
    tmp.rename(out)
    print('IMPORTED_CHECKPOINT', out.name, step, flush=True)


def train(run, seed, kind, smoke=False, stop_after=None, until=None):
    import torch
    from peft import PeftModel, get_peft_model_state_dict
    from safetensors.torch import load_file
    from transformers import Trainer, TrainerCallback, TrainingArguments, set_seed
    from .peft_compat import install as install_peft_guard, restore_adapter

    # Identical in both arms. Only the GRPO process initializes torch.distributed,
    # so for the additional-SFT control the guarded PEFT path is never reached.
    peft_guard = install_peft_guard()
    spec = policy()
    ph = phase(run, seed, kind)  # Rejects unregistered kinds and seeds.
    is_grpo, P, G = ph['grpo'], ph['prompts'], spec['grpo']['group_size']
    N = P * G  # Sampled completions per optimizer update.
    sig = dict(signature(run, seed, kind), smoke=smoke)
    from .train import smoke_required
    if not smoke and smoke_required(run) and ph.get('smoke_required', True):
        proof = load(run / f'smoke_{kind}_{seed}/completed.json')
        require(proof['passed'] and proof['signature'] == dict(sig, smoke=True), 'Matching real-checkpoint smoke required')
        require(load(run/'selection.json')['passed'], 'Complete SFT selection first')
    out = run / f'{"smoke" if smoke else "train"}_{kind}_{seed}'
    # Samples per forward pass. N / B accumulation steps give the same update as N single-sample steps: the TRL 0.28.0
    # GRPO loss is the mean over the samples of each sample's token mean, divided by the accumulation steps.
    B = ph.get('micro_batch', 1)
    require(N % B == 0 and (is_grpo or B == 1), 'Unregistered micro-batch')
    full = set(ph.get('full_checkpoints', ph['checkpoints']))  # Checkpoints that keep optimizer and RNG state.
    # Bender (wall-time limit): a transient full state every `resume_every` updates and before the job's deadline, so a
    # later job resumes the same trajectory. Unset for every other run, which then behaves exactly as before.
    every = None if smoke else ph.get('resume_every')
    require(every is None or (ph['interval'] is None and 'full_checkpoints' not in ph), 'Transient states need registered checkpoint steps')
    deadline = float(os.environ['BIORED_DEADLINE']) if every and os.environ.get('BIORED_DEADLINE') else None
    transient, paused, clock = set(), {}, dict(last=None, longest=0.0)
    imported_step = 0
    if ph.get('resume') and not smoke:
        # Plateau run: this arm continues a committed checkpoint of an earlier run.
        from .plateau import resume_source
        source = resume_source(run, seed, kind)
        imported_step = source['step']
        if not out.exists():
            import_committed(out, sig, source, B)
    if out.exists():
        require(load(out / 'signature.json') == sig, 'Continuation resume signature differs')
    else:
        save(out / 'signature.json', sig)
    if (out / 'peft_compat.json').exists():
        require(load(out / 'peft_compat.json') == peft_guard, 'PEFT compatibility guard changed between attempts')
    else:
        save(out / 'peft_compat.json', peft_guard)
    resume, committed = resume_state(out, sig, spec['smoke_checkpoints'] if smoke else ph['checkpoints'])
    updates = spec['smoke_updates'] if smoke else ph['updates']
    require(stop_after is None or (smoke and stop_after in spec['smoke_checkpoints'] and stop_after < updates),
            'Deliberate interruption is only registered for the resume smoke')
    stop_receipt = out / 'deliberate_stop.json'
    if stop_after is not None and stop_receipt.exists():
        require(load(stop_receipt)['signature'] == sig and committed >= stop_after, 'Resume smoke part 1 changed')
        return
    if smoke and stop_after is None and not (out / 'completed.json').exists():
        # Part 2 must genuinely resume from part 1's committed checkpoint.
        require(stop_receipt.exists() and load(stop_receipt)['signature'] == sig and committed == load(stop_receipt)['step'],
                'Resume smoke requires the deliberate part-1 stop at a committed checkpoint')
    if (out / 'completed.json').exists():
        done = load(out / 'completed.json')
        require(done['passed'] and done['signature'] == sig and (done.get('stopped_early') or committed == updates),
                'Completed continuation changed')
        return
    # One job per pass of a multi-pass trajectory: train to the end of the pass, commit, stop.
    require(until is None or (not smoke and stop_after is None and until in full), 'A pass ends at a full checkpoint')
    if until is not None and committed >= until:
        return
    schedule = load(ph['schedule'])
    # Frozen Train is a superset of the SFT targets; held-out split part B lives only here.
    arm = ph.get('arm', 'direct')
    # Supervised continuations on a reasoning arm need each pair's verified trace as its target.
    source_rows = trace_rows(run, ph['traces']) if ph.get('traces') else load(run / 'frozen/train.json')
    lookup = {r['pair_id']: r for r in source_rows}
    loss_weight = ph.get('loss_weights', spec['loss_weights'])
    rows = [lookup[pid] for pid in schedule]
    # Unit reward unless the phase registers class balancing (weights from the scheduled prompts' gold labels).
    weights = {'Relation': 1.0, 'No_Relation': 1.0}
    if is_grpo and ph.get('reward', 'unit') == 'class_balanced':
        weights = class_weights(lookup[pid]['true_label'] for pid in sorted(set(schedule)))
    stopped = {}
    set_seed(seed)
    base_path = base(run)
    model, tok = gpu.load_base(base_path)
    model = PeftModel.from_pretrained(model, phase_parent(run, seed, kind), is_trainable=True)
    model.enable_input_require_grads()
    initial = gpu.parameter_digest(model)
    if not (out / 'initialization.json').exists():
        save(out / 'initialization.json', dict(parent=sig['parent'], parameters=initial, seed=seed,
                                             import_sha256=sha(run / 'import.json')))
    else:
        require(load(out / 'initialization.json')['parameters'] == initial, 'Starting parent tensor bytes changed')
    # GRPO has no supervised target; only the control arm encodes prompt plus target.
    # A multi-pass schedule repeats every pair; each pair is tokenized once.
    unique = list({r['pair_id']: r for r in rows}.values())
    encoded_once = {} if is_grpo else {r['pair_id']: encode(r, tok, arm, spec['max_length']) for r in unique}
    tokenized = None if is_grpo else [encoded_once[r['pair_id']] for r in rows]
    prompt_ids = {r['pair_id']: tok.encode(prompt(r, tok, arm), add_special_tokens=False) for r in unique}
    prompt_lengths = {pid: len(ids) for pid, ids in prompt_ids.items()}
    seen = []
    micro_kl, micro_entropy, recent = [], [], []
    frozen_base, reference = {}, {}
    trainer_box = {}

    def assert_reference():
        if not is_grpo:
            return
        live = get_peft_model_state_dict(model, adapter_name='ref')
        require(live.keys() == reference.keys() and all(torch.equal(live[k], v) for k, v in reference.items()),
                'KL reference adapter changed')
        require(all(torch.equal(model.get_parameter(k), v) for k, v in frozen_base.items()),
                'Frozen base changed during synchronization/training')

    def restore_committed():
        # transformers 4.57.6 Trainer._load_from_checkpoint loads only adapter SUBFOLDERS when any
        # exist. GRPO checkpoints hold 'ref' in a subfolder, so the trained 'default' adapter at the
        # checkpoint root would silently stay at the SFT parent. Restore it from the verified export.
        restore_adapter(model, out / 'exports' / f'step_{committed}' / 'adapter/adapter_model.safetensors', 'default')
        model.set_adapter('default')
        for name, parameter in model.named_parameters():
            if '.ref.' in name:
                parameter.requires_grad_(False)
        require(gpu.parameter_digest(model)['sha256'] == load(out / 'exports' / f'step_{committed}' / 'completed.json')['parameter_digest']['sha256'],
                'Resumed parameters differ from the committed checkpoint')

    def commit(step, cp, live_model, is_transient=False):
        """Verified adapter export and receipt of a registered checkpoint; cp is None for a scored point inside a pass."""
        assert_reference()
        export = out / 'exports' / f'step_{step}'
        require(not export.exists(), 'Preserve committed exported checkpoint')
        live_model.save_pretrained(export / 'adapter', selected_adapters=['default'])
        tok.save_pretrained(export / 'adapter')
        saved = load_file(str(export / 'adapter/adapter_model.safetensors'))
        live = get_peft_model_state_dict(live_model)
        require(saved.keys() == live.keys() and all(torch.equal(saved[k], v.cpu()) for k, v in live.items()),
                'Exported adapter tensor roundtrip differs')
        save(export / 'completed.json', dict(signature=sig, passed=True, step=step,
            adapter=artifacts(export / 'adapter'), prompt_exposures=step * P,
            parameter_digest=gpu.parameter_digest(live_model), tensor_roundtrip_exact=True))
        diagnostics = {str(p.relative_to(out)): sha(p) for folder in ('steps', 'rollouts', 'sampling')
                       for p in (out / folder).glob('*.json')}
        save(out / 'receipts' / f'step_{step:06d}.json', dict(signature=sig, step=step,
            checkpoint=str(cp.relative_to(out)) if cp else None, checkpoint_files=artifacts(cp) if cp else None,
            diagnostics=diagnostics, export_receipt_sha256=sha(export / 'completed.json'), **(dict(transient=True) if is_transient else {})))
        print('COMMITTED', kind, seed, step, 'transient' if is_transient else 'full' if cp else 'adapter only', flush=True)

    class ReceiptCallback(TrainerCallback):
        def on_train_begin(self, args, state, control, **kwargs):
            require(state.global_step == committed, 'Restored optimizer step differs')
            # transformers restores the per-device batch size from the checkpoint state when resuming.
            require(trainer_box['trainer']._train_batch_size == B, 'Per-device batch size differs from the registered micro-batch')
            if committed:
                restore_committed()
            assert_reference()
            clock['last'] = time.time()
            if every and committed and is_grpo and ph['behaviour'] is not None:
                # The behaviour window continues across jobs as in an uninterrupted run.
                for s in range(max(1, committed - ph['behaviour']['window_updates'] + 1), committed + 1):
                    earlier = load(out / 'steps' / f'step_{s:06d}.json')
                    recent.append((earlier['predicted_relation'], earlier['invalid']))

        def on_step_end(self, args, state, control, **kwargs):
            step = state.global_step
            if not is_grpo:
                expected = schedule[(step - 1) * P:step * P]
                require(seen == expected, 'Additional-SFT consumed wrong prompts')
                consumed = [tokenized[schedule.index(pid)] for pid in seen]
                record = dict(step=step, pair_ids=list(seen), prompt_exposures=P,
                    prompt_tokens=sum(x['segments'].count(0) for x in consumed),
                    supervised_tokens=sum(sum(s != 0 for s in x['segments']) for x in consumed))
                seen.clear()
            else:
                rollout = load(out / 'rollouts' / f'step_{step:06d}.json')
                require(rollout['pair_ids'] == schedule[(step - 1) * P:step * P] and
                        len(micro_kl) == len(micro_entropy) == N // B, 'GRPO update/exposure count differs')
                mean_kl = sum(micro_kl) / len(micro_kl)
                require(math.isfinite(mean_kl), 'Nonfinite GRPO KL')
                if ph['max_mean_kl'] is not None:
                    require(mean_kl <= ph['max_mean_kl'], 'GRPO mean KL guard exceeded')
                c = rollout['class_counts']
                predicted = (c['Relation']['correct'] + c['No_Relation']['samples'] -
                             c['No_Relation']['correct'] - c['No_Relation']['invalid'])
                invalid = c['Relation']['invalid'] + c['No_Relation']['invalid']
                recent.append((predicted, invalid))
                window = None
                if ph['behaviour'] is not None and len(recent) >= ph['behaviour']['window_updates']:
                    # Collapse is detected from sampled behaviour, not from the sampled-token KL estimate.
                    last = recent[-ph['behaviour']['window_updates']:]
                    total = N * len(last)
                    window = dict(predicted_relation_share=sum(x[0] for x in last) / total,
                                  invalid_fraction=sum(x[1] for x in last) / total, updates=len(last))
                    if not behaviour_ok(window, ph['behaviour']):
                        # Registered clean stop keeps the committed checkpoints; otherwise the stop is an error.
                        require(ph['behaviour'].get('on_violation') == 'stop_cleanly',
                                'GRPO behaviour stop: sampled outputs left the registered range')
                        stopped.update(step=step, window=window)
                record = dict(step=step, pair_ids=rollout['pair_ids'], prompt_exposures=P,
                    samples=N, sampled_tokens=rollout['sampled_tokens'],
                    predicted_relation=predicted, invalid=invalid, behaviour_window=window,
                    unique_prompt_tokens=sum(prompt_lengths[pid] for pid in rollout['pair_ids']),
                    mean_kl=mean_kl, entropy=sum(micro_entropy) / len(micro_entropy),
                    zero_variance_groups=rollout['zero_variance_groups'], class_counts=rollout['class_counts'])
                micro_kl.clear()
                micro_entropy.clear()
            save(out / 'steps' / f'step_{step:06d}.json', record)
            save(out / 'progress.json', dict(kind=kind, seed=seed, optimizer_step=step,
                total_steps=updates, prompt_exposures=step * P,
                fraction=step / updates, last_update=record))
            now = time.time()
            clock['longest'] = max(clock['longest'], now - clock['last'])
            clock['last'] = now
            if every and not stopped and step < updates and out_of_time(deadline, clock['longest'], now):
                paused['step'] = step  # Save the full state now and end this job; the next job resumes here.
            if stopped:
                control.should_training_stop = True
            elif ph['interval'] is None and not smoke and step in ph['checkpoints']:
                if step in full:
                    control.should_save = True  # Registered irregular checkpoint steps.
                else:
                    commit(step, None, kwargs['model'])  # Scored point inside a pass: adapter only.
            elif every and step < updates and (step % every == 0 or paused):
                transient.add(step)
                control.should_save = True

        def on_save(self, args, state, control, model=None, **kwargs):
            step = state.global_step
            require(step in (spec['smoke_checkpoints'] if smoke else full) or step in transient, 'Unregistered checkpoint')
            cp = out / 'checkpoints' / f'checkpoint-{step}'
            for name in ('optimizer.pt', 'scheduler.pt', 'rng_state.pth', 'trainer_state.json'):
                require((cp / name).is_file(), 'Missing full resume state: ' + name)
            commit(step, cp, model, step in transient)
            if every:
                prune_states(out, step)
            if stop_after == step or until == step or paused.get('step') == step:
                control.should_training_stop = True
                return control

    common = dict(output_dir=str(out / 'checkpoints'), max_steps=updates, learning_rate=ph['learning_rate'],
        lr_scheduler_type='constant', weight_decay=spec['weight_decay'], bf16=True,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={'use_reentrant': False},
        save_strategy='steps', save_steps=1 if smoke else (ph['interval'] or updates), save_total_limit=None, save_only_model=False,
        logging_steps=1 if smoke else 10, report_to='none', remove_unused_columns=False,
        seed=seed, data_seed=seed, optim='adamw_torch', max_grad_norm=1.0)
    if not is_grpo:
        class SFTTrainer(Trainer):
            def _get_train_sampler(self, train_dataset=None):
                return torch.utils.data.SequentialSampler(self.train_dataset)

            def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
                seen.extend(schedule[i] for i in inputs.pop('pair_index').tolist())
                segments = inputs.pop('segments')
                outputs = model(**inputs, use_cache=False)
                loss = segmented_loss(outputs.logits, inputs['input_ids'], segments, loss_weight)
                return (loss, outputs) if return_outputs else loss

        encoded = [dict(x, pair_index=i) for i, x in enumerate(tokenized)]
        def collator(batch):
            return dict(collate(batch, tok.pad_token_id), pair_index=torch.tensor([x['pair_index'] for x in batch]))
        trainer = SFTTrainer(model=model, args=TrainingArguments(**common, per_device_train_batch_size=1,
            gradient_accumulation_steps=P), train_dataset=encoded, data_collator=collator, callbacks=[ReceiptCallback()])
        trainer.model_accepts_loss_kwargs = False
        trainer_box['trainer'] = trainer
    else:
        from datasets import Dataset
        from trl import GRPOConfig, GRPOTrainer
        from vllm import SamplingParams
        g = spec['grpo']

        def rollout(prompts, trainer):
            step = trainer.state.global_step
            require(trainer._last_loaded_step == step, 'vLLM weights were not synchronized for this update')
            expected = expected_group_ids(schedule, step, G, P)
            require(len(prompts) == len(expected) == N and prompts == [prompt(lookup[pid], tok, arm) for pid in expected],
                    'GRPO rollout prompt order or content differs')
            prompt_ids = [tok.encode(text, add_special_tokens=False) for text in prompts]
            require(all(len(ids) + spec['max_new_tokens'] <= spec['max_length'] for ids in prompt_ids),
                    'Rollout prompt exceeds context; no truncation')
            seeds = [sample_seed(seed, step, i) for i in range(N)]
            params = [SamplingParams(n=1, temperature=g['temperature'], top_p=1.0, top_k=-1, min_p=0.0,
                repetition_penalty=1.0, presence_penalty=0.0, frequency_penalty=0.0,
                max_tokens=spec['max_new_tokens'], min_tokens=0, seed=s, logprobs=0,
                stop_token_ids=[tok.eos_token_id], ignore_eos=False, detokenize=False) for s in seeds]
            outputs = trainer.vllm_generation.llm.generate([{'prompt_token_ids': ids} for ids in prompt_ids],
                                                          sampling_params=params, use_tqdm=False)
            require(len(outputs) == N, 'Missing vLLM samples')
            tails, logps, finishes = [], [], []
            for ids, output in zip(prompt_ids, outputs):
                require(output.prompt_token_ids == ids and len(output.outputs) == 1, 'vLLM tokenization/sample count differs')
                candidate = output.outputs[0]
                tail = list(candidate.token_ids)
                require(tail and len(tail) <= spec['max_new_tokens'], 'Empty or over-budget completion')
                lp = [float(item[token].logprob) for token, item in zip(tail, candidate.logprobs)]
                require(len(lp) == len(tail) and all(math.isfinite(v) for v in lp), 'Missing/nonfinite sampled-token logprobs')
                require(candidate.finish_reason in ('stop', 'length'), 'Aborted generation')
                finishes.append(dict(finish_reason=candidate.finish_reason, stop_reason=candidate.stop_reason))
                tails.append(tail)
                logps.append(lp)
            save(out / 'sampling' / f'step_{step + 1:06d}.json', dict(step=step + 1, seeds=seeds,
                synchronized_optimizer_step=trainer._last_loaded_step, pair_ids=expected,
                prompt_token_hashes=[identity(ids) for ids in prompt_ids], completion_token_ids=tails,
                sampling_logprobs=logps, finish_metadata=finishes, backend='vllm', generation=g))
            return dict(prompt_ids=prompt_ids, completion_ids=tails, logprobs=logps)

        def correctness(prompts, completions, completion_ids, pair_id, trainer_state, **kwargs):
            step = trainer_state.global_step
            require(list(pair_id) == expected_group_ids(schedule, step, G, P), 'Reward groups do not match frozen schedule')
            rewards, records = [], []
            counts = {label:dict(samples=0, correct=0, invalid=0, truncated=0) for label in ('Relation','No_Relation')}
            sampling = load(out / 'sampling' / f'step_{step + 1:06d}.json')
            require([list(ids) for ids in completion_ids] == sampling['completion_token_ids'], 'Reward token identities changed')
            for index, (pid, ids) in enumerate(zip(pair_id, completion_ids)):
                ids = list(ids)
                ended = bool(ids) and ids[-1] == tok.eos_token_id
                raw = tok.decode(ids[:-1] if ended else ids, skip_special_tokens=False)
                truncated = sampling['finish_metadata'][index]['finish_reason'] == 'length'
                parsed, errors = parse_completion(raw, lookup[pid], arm, truncated=truncated)
                good = not errors and parsed['decision'] == lookup[pid]['true_label']
                label = lookup[pid]['true_label']
                value = weights[label] if good else -weights[label]
                rewards.append(value)
                counts[label]['samples'] += 1
                counts[label]['correct'] += int(good)
                counts[label]['invalid'] += int(bool(errors))
                counts[label]['truncated'] += int(truncated)
                records.append(dict(pair_id=pid, raw=raw, raw_sha256=__import__('hashlib').sha256(raw.encode()).hexdigest(),
                    token_ids=ids, parsed=parsed, errors=errors, truncated=truncated, reward=value, true_label=label))
            require(len(rewards) == N, 'Incorrect reward sample accounting')
            save(out / 'rollouts' / f'step_{step + 1:06d}.json', dict(step=step + 1,
                pair_ids=schedule[step * P:(step + 1) * P], completions=records, rewards=rewards,
                sampled_tokens=sum(len(ids) for ids in completion_ids), class_counts=counts,
                zero_variance_groups=sum(len(set(rewards[i:i+G])) == 1 for i in range(0,N,G))))
            return rewards

        class DiagnosticGRPO(GRPOTrainer):
            def _generate_and_score_completions(self, inputs):
                result = super()._generate_and_score_completions(inputs)
                for key in ('old_per_token_logps','ref_per_token_logps','importance_sampling_ratio','sampling_per_token_logps'):
                    require(key in result and bool(torch.isfinite(result[key]).all()), 'Missing/nonfinite GRPO correction/reference: ' + key)
                if self.state.global_step == 0:
                    mask = result['completion_mask'].bool()
                    require(torch.equal(result['old_per_token_logps'][mask], result['ref_per_token_logps'][mask]),
                            'Initial KL reference is not exactly the selected SFT parent')
                return result

            def _compute_loss(self, model, inputs):
                require(inputs['completion_ids'].shape[0] == B, 'Forward pass does not hold the registered micro-batch')
                value = super()._compute_loss(model, inputs)
                require(bool(torch.isfinite(value)), 'Nonfinite GRPO loss')
                kl = self._metrics['train']['kl'][-1]
                entropy = self._metrics['train']['entropy'][-1]
                require(math.isfinite(kl) and math.isfinite(entropy), 'Nonfinite KL/entropy')
                micro_kl.append(kl)
                micro_entropy.append(entropy)
                return value

        args = GRPOConfig(**common, per_device_train_batch_size=B, gradient_accumulation_steps=N // B,
            generation_batch_size=N, num_generations=G, num_iterations=1, shuffle_dataset=False,
            max_completion_length=256, temperature=1.0, top_p=1.0, top_k=0, min_p=0.0,
            beta=ph['beta'], loss_type='grpo', scale_rewards=ph.get('scale_rewards', 'group'), epsilon=.2, epsilon_high=.2,
            importance_sampling_level='token', use_vllm=True, vllm_mode='colocate',
            vllm_gpu_memory_utilization=.30, vllm_max_model_length=4096, vllm_enable_sleep_mode=False,
            vllm_importance_sampling_correction=True, vllm_importance_sampling_mode='token_truncate',
            vllm_importance_sampling_cap=2.0, mask_truncated_completions=False,
            sync_ref_model=False, use_liger_kernel=False)
        trainer = DiagnosticGRPO(model=model, processing_class=tok, args=args,
            train_dataset=Dataset.from_list([dict(prompt=prompt(r, tok, arm),pair_id=r['pair_id']) for r in rows]),
            reward_funcs=correctness, rollout_func=rollout, callbacks=[ReceiptCallback()])
        model.set_adapter('default')
        for name, parameter in model.named_parameters():
            if '.ref.' in name:
                parameter.requires_grad_(False)
        live = get_peft_model_state_dict(model)
        ref = get_peft_model_state_dict(model, adapter_name='ref')
        require(live.keys() == ref.keys() and all(torch.equal(v,ref[k]) for k,v in live.items()),
                'TRL did not copy the exact SFT adapter into the reference')
        reference.update({k:v.detach().clone() for k,v in ref.items()})
        frozen_base.update({k:v.detach().clone() for k,v in model.named_parameters() if 'lora_' not in k})
        original_sync = trainer.vllm_generation.sync_weights
        def exact_base_sync():
            # TRL merges/unmerges adapters to transfer weights. Restore the exact
            # frozen BF16 base afterwards to avoid accumulated rounding drift.
            try:
                original_sync()
            finally:
                with torch.no_grad():
                    for name, saved in frozen_base.items():
                        model.get_parameter(name).copy_(saved)
        trainer.vllm_generation.sync_weights = exact_base_sync
        save(out / 'reference.json', dict(parent=sig['parent'], beta=ph['beta'], kl_hard_stop=ph['max_mean_kl'], behaviour_stop=ph['behaviour'], reward_weights=weights,
            scale_rewards=ph.get('scale_rewards', 'group'), frozen_reference_adapter='ref',
            base_restore_after_sync=True, reference_is_bare_base=False, micro_batch=B, accumulation_steps=N // B,
            importance_sampling='TRL token-level correction, upper clip 2.0', config=args.to_dict()))
        require(trainer.args.steps_per_generation == N // B and trainer.args.generation_batch_size == N,
                'Generation/update boundaries misaligned')
        trainer_box['trainer'] = trainer
    if committed < updates:
        result = trainer.train(resume_from_checkpoint=str(resume) if resume else None)
        if stop_after is not None:
            require(math.isfinite(result.training_loss) and result.global_step == stop_after and
                    (out / 'receipts' / f'step_{stop_after:06d}.json').is_file(), 'Resume smoke part 1 did not commit')
            save(stop_receipt, dict(signature=sig, step=stop_after, deliberate=True,
                 reason='Resume smoke: stop after a committed checkpoint; part 2 resumes in a new process'))
            print('DELIBERATE_STOP', kind, seed, stop_after, flush=True)
            return
        if stopped:
            # Registered clean behaviour stop: no final adapter; the committed checkpoints are the result.
            require(math.isfinite(result.training_loss) and result.global_step == stopped['step'], 'Behaviour stop step differs')
            assert_reference()
            last = max([load(p)['step'] for p in (out / 'receipts').glob('step_*.json')], default=0)
            save(out / 'behaviour_stop.json', dict(signature=sig, step=stopped['step'], window=stopped['window'],
                 behaviour=ph['behaviour'], last_committed_checkpoint=last))
            save(out / 'completed.json', dict(signature=sig, passed=True, stopped_early=True, optimizer_steps=stopped['step'],
                 last_committed_checkpoint=last, adapter=None, before=initial,
                 receipts={p.name: sha(p) for p in (out / 'receipts').glob('*.json')}))
            print('BEHAVIOUR_STOP', kind, seed, stopped['step'], stopped['window'], 'last checkpoint', last, flush=True)
            return
        if paused:
            # Wall-time limit: the state of this update is committed; exit code 75 asks the job chain to continue.
            require(math.isfinite(result.training_loss) and result.global_step == paused['step'] < updates and
                    (out / 'receipts' / f"step_{paused['step']:06d}.json").is_file(), 'Pause did not commit its state')
            assert_reference()
            print('PAUSED_FOR_TIME_LIMIT', kind, seed, paused['step'], 'of', updates, flush=True)
            raise SystemExit(75)
        if until is not None and until < updates:
            require(math.isfinite(result.training_loss) and result.global_step == until and
                    (out / 'receipts' / f'step_{until:06d}.json').is_file(), 'Pass did not end at its committed checkpoint')
            assert_reference()
            print('PASS_COMPLETE', kind, seed, until, flush=True)
            return
        require(math.isfinite(result.training_loss) and result.global_step == updates, 'Nonfinite loss or incomplete updates')
    else:
        # A crash after the final checkpoint needs verification, not another update.
        trainer._load_from_checkpoint(str(resume))
        restore_committed()
    assert_reference()
    after = gpu.parameter_digest(model)
    require(after['sha256'] != initial['sha256'], 'No parameter update; do not claim training succeeded')
    require(len(list((out / 'steps').glob('*.json'))) == updates, 'Missing optimizer-step exposure receipts')
    if is_grpo:
        # A resumed arm keeps its earlier rollouts in the source run.
        require(len(list((out / 'rollouts').glob('*.json'))) == updates - imported_step, 'Missing raw rollout groups')
    model = trainer.accelerator.unwrap_model(model, keep_fp32_wrapper=False)
    trainer.model = None
    trainer.model_wrapped = None
    # Save/reload using the same exact-tensor/logit check as the parent pipeline.
    if (out / 'adapter').exists():
        dst = out / 'interrupted_writes' / ('final_adapter_' + uuid.uuid4().hex)
        dst.parent.mkdir(exist_ok=True)
        shutil.move(str(out / 'adapter'), dst)
    gpu.save_roundtrip(model, tok, base_path, torch.tensor([prompt_ids[rows[0]['pair_id']][:64]], device='cuda'), out)
    save(out / 'completed.json', dict(signature=sig, passed=True, optimizer_steps=updates,
        prompt_exposures=updates * P, generated_samples=updates * N if is_grpo else 0,
        adapter=artifacts(out / 'adapter'), before=initial, after=after,
        receipts={p.name:sha(p) for p in (out / 'receipts').glob('*.json')},
        original_parent_gate_passed=True, weak_explanation_supervision=False, resume_from=str(resume) if resume else None))
