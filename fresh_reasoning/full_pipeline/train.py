"""One five-epoch trajectory, full epoch states, explicit verified resume."""
import math
from pathlib import Path
import shutil
import uuid

from .. import gpu
from ..contracts import artifacts, identity, load, require, save, sha
from ..targets import collate, encode, segmented_loss
from .data import HERE, checked, policy

HERE_POLICY_VOTE = HERE / 'vote1_policy.json'


def epoch_sampler(size, seed):
    """Independent of model RNG; Accelerate's loader forwards set_epoch()."""
    import torch

    class EpochSampler(torch.utils.data.Sampler):
        def __init__(self):
            self.epoch = 0

        def set_epoch(self, epoch):
            self.epoch = epoch

        def __len__(self):
            return size

        def __iter__(self):
            return iter(torch.randperm(size, generator=torch.Generator().manual_seed(seed + self.epoch)).tolist())

    return EpochSampler()


def is_vote(run):
    """One-epoch direct SFT for the vote E4' (all Train pairs, seeds 3409 and 3410)."""
    return (run / 'vote.json').exists()


def registered_seeds(run):
    seeds = list(policy()['seeds'])
    if is_vote(run):
        seeds += [s for s in load(HERE_POLICY_VOTE)['trained_seeds'] if s not in seeds]
    return seeds


def expected_epochs(run):
    """Five epochs for the full-data baseline; one for split part A and for the vote members."""
    return 1 if (run / 'split.json').exists() or is_vote(run) else 5


def smoke_required(run):
    """Smoke jobs are skipped only where the run's own policy says so (guideline-rubric run on Bender, vote run)."""
    from .rlcore import is_reason, reason_policy
    if is_vote(run):
        return load(HERE_POLICY_VOTE)['smoke_required']
    return not (is_reason(run) and reason_policy(run).get('smoke_required', True) is False)


def oversampled(run, rows):
    """Rows plus one extra copy of each registered mixed pair, in frozen order (deterministic)."""
    path = run / 'oversample.json'
    if not path.exists():
        return rows
    spec = load(path)
    require(spec['factor'] == 2 and spec['frozen_sha256'] == sha(run / 'frozen/manifest.json'), 'Oversampling list changed')
    extra = set(spec['pair_ids'])
    return rows + [r for r in rows if r['pair_id'] in extra]


def target_dir(run, arm):
    """Direct arms train on gold-label targets; reasoning arms on the verified trace targets."""
    return run / ('targets' if arm == 'direct' else 'targets_reason')


def loss_weights(run, arm):
    from .rlcore import reason_policy
    return load(run / 'frozen/config.json')['loss_weights'] if arm == 'direct' else reason_policy(run)['loss_weights']


def checkpoint_inputs(run, arm, seed):
    from .rlcore import is_reason, reason_policy, reason_seeds
    checked(run)
    targets = target_dir(run, arm)
    if arm != 'direct':
        require(is_reason(run) and arm in reason_policy(run)['arms'] and seed in reason_seeds(run), 'Unregistered reasoning arm/seed')
        from ..contracts import verified
        require(verified(targets)['frozen_sha256'] == sha(run / 'frozen/manifest.json'), 'Reasoning targets bound to another freeze')
    versions = gpu.runtime()
    require({k:v.split('+')[0] for k,v in versions.items()} == {k:v.split('+')[0] for k,v in policy()['runtime'].items()}, 'SFT runtime changed from pinned BAF runtime')
    require((arm in policy()['arms'] or arm != 'direct') and seed in registered_seeds(run), 'Unregistered arm/seed')
    sig = gpu.signature(run / 'frozen', run / 'models.json', targets=sha(targets / 'manifest.json'),
        arm=arm, seed=seed, initialization='student', kind='sft', runtime=versions,
        decoding_protocol=gpu.DECODING_PROTOCOL, start_adapter=None)
    if smoke_required(run):
        smoke = load(run / f'smoke_student_{arm}_{seed}/completed.json')
        require(smoke['signature'] == sig and smoke['smoke'] and smoke['passed'], 'Smoke signature differs')
    audit = load(run / ('token_audit.json' if arm == 'direct' else f'token_audit_{arm}.json'))
    require(audit['passed'] and all(audit[k] == sig[k] for k in ('data', 'models', 'targets')),
            'Token preflight binding differs')
    return sig


def epoch_folder(run, arm, seed, epoch):
    return run / f'train_{arm}_{seed}' / 'epochs' / f'epoch_{epoch}'


def verify_epoch(out, epoch, signature):
    receipt_path = out / 'checkpoint_receipts' / f'epoch_{epoch}.json'
    receipt = load(receipt_path)
    require(receipt['signature'] == signature and receipt['epoch'] == epoch, 'Checkpoint signature differs')
    cp = out / 'checkpoints' / receipt['checkpoint_name']
    require(artifacts(cp) == receipt['files'], 'Resumable checkpoint changed')
    ep = out / 'epochs' / f'epoch_{epoch}'
    require(sha(ep / 'completed.json') == receipt['epoch_receipt_sha256'], 'Epoch receipt changed')
    model = load(ep / 'completed.json')
    require(model['signature'] == signature and model['epoch'] == epoch and model['passed'] and
            model['adapter'] == artifacts(ep / 'adapter'), 'Epoch adapter differs')
    require(model['order_sha256'] == sha(ep / 'order.json'), 'Observed training order changed')
    return cp, model


def resume_checkpoint(out, signature, steps_per_epoch, epochs=5):
    """Only committed states resume; partial writes are preserved in quarantine."""
    receipts = out / 'checkpoint_receipts'
    completed = sorted(int(p.stem.split('_')[-1]) for p in receipts.glob('epoch_*.json'))
    require(completed == list(range(1, len(completed) + 1)) and len(completed) <= epochs,
            'Checkpoint sequence has a gap')
    valid_paths, last = set(), None
    for epoch in completed:
        last, info = verify_epoch(out, epoch, signature)
        require(info['steps'] == epoch * steps_per_epoch, 'Epoch update count differs')
        valid_paths.add(last)
    for folder in ('checkpoints', 'epochs'):
        for path in sorted((out / folder).glob('*')):
            valid = path in valid_paths if folder == 'checkpoints' else path.name in {f'epoch_{e}' for e in completed}
            if not path.is_dir() or valid:
                continue
            destination = out / 'interrupted_writes' / (path.name + '_' + uuid.uuid4().hex)
            destination.parent.mkdir(exist_ok=True)
            shutil.move(str(path), destination)
    return last, len(completed)


def train(run, arm, seed):
    import torch
    from transformers import Trainer, TrainingArguments, TrainerCallback, set_seed
    from peft import LoraConfig, get_peft_model, PeftModel, get_peft_model_state_dict
    from safetensors.torch import load_file

    sig = checkpoint_inputs(run, arm, seed)
    cfg = load(run / 'frozen/config.json')
    out = run / f'train_{arm}_{seed}'
    rows = oversampled(run, load(target_dir(run, arm) / 'train.json'))
    weights = loss_weights(run, arm)
    E = cfg['epochs']
    # Five epochs for the full-data baseline; one for split part A (followed by the annealed pass) and for the vote members.
    require(len(rows) > 0 and E == expected_epochs(run) and cfg['gradient_accumulation'] == 4,
            'Unregistered epoch/exposure budget')
    steps_per_epoch = math.ceil(len(rows) / cfg['gradient_accumulation'])
    if out.exists():
        require(load(out / 'signature.json') == sig, 'Training resume signature changed')
    else:
        save(out / 'signature.json', sig)
    resume, done_epochs = resume_checkpoint(out, sig, steps_per_epoch, E)
    if (out / 'completed.json').exists():
        done = load(out / 'completed.json')
        require(done['signature'] == sig and done['passed'] and done_epochs == E and
                done['adapter'] == artifacts(out / 'adapter'), 'Completed training changed')
        return
    set_seed(seed)
    base = gpu.locked(run / 'models.json', 'student')
    model, tok = gpu.load_base(base)
    if done_epochs == E:
        model = PeftModel.from_pretrained(model, resume, is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(r=cfg['lora_rank'], lora_alpha=cfg['lora_alpha'],
            lora_dropout=0, bias='none', task_type='CAUSAL_LM', target_modules=gpu.TARGET_MODULES))
    model.enable_input_require_grads()
    encoded = [dict(encode(r, tok, arm, cfg['max_length']), pair_index=i) for i, r in enumerate(rows)]
    initial = gpu.parameter_digest(model)
    if not (out / 'initialization.json').exists():
        save(out / 'initialization.json', dict(base=load(run / 'models.json')['student'], seed=seed,
                                             adapter_digest=initial, start_adapter=None))
    require(load(out / 'initialization.json')['base'] == load(run / 'models.json')['student'],
            'Base initialization changed')
    token_counts = dict(prompt=sum(x['segments'].count(0) for x in encoded),
                        supervised=sum(sum(s != 0 for s in x['segments']) for x in encoded),
                        examples=len(encoded), pair_order_sha256=identity([r['pair_id'] for r in rows]))
    save(out / 'token_counts_per_epoch.json', token_counts)

    observed_order = []

    def training_collator(batch):
        return dict(collate(batch, tok.pad_token_id), pair_index=torch.tensor([x['pair_index'] for x in batch]))

    class SegmentedTrainer(Trainer):
        def _get_train_sampler(self, train_dataset=None):
            return epoch_sampler(len(encoded), seed)

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            observed_order.extend(inputs.pop('pair_index').tolist())
            segments = inputs.pop('segments')
            outputs = model(**inputs, use_cache=False)
            loss = segmented_loss(outputs.logits, inputs['input_ids'], segments, weights)
            return (loss, outputs) if return_outputs else loss

    class EpochReceipt(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            save(out / 'progress.json', dict(global_step=state.global_step, epoch=state.epoch,
                total_steps=steps_per_epoch * E, logs=logs or {}, resumed_from=str(resume) if resume else None))

        def on_save(self, args, state, control, model=None, **kwargs):
            epoch = round(state.epoch)
            require(epoch in range(1, E + 1) and abs(state.epoch - epoch) < 1e-8 and
                    state.global_step == steps_per_epoch * epoch, 'Checkpoint is not an exact epoch')
            cp = out / 'checkpoints' / f'checkpoint-{state.global_step}'
            for name in ('optimizer.pt', 'scheduler.pt', 'rng_state.pth', 'trainer_state.json',
                         'adapter_model.safetensors', 'adapter_config.json'):
                require((cp / name).is_file(), 'Missing resumable checkpoint component: ' + name)
            require(load(cp / 'trainer_state.json')['global_step'] == state.global_step,
                    'Checkpoint trainer state mismatch')
            ep = out / 'epochs' / f'epoch_{epoch}'
            require(not ep.exists(), 'Preserve committed epoch; do not overwrite')
            expected_order = torch.randperm(len(rows), generator=torch.Generator().manual_seed(seed + epoch - 1)).tolist()
            require(observed_order == expected_order, 'Actual training order/exposure differs from frozen seed/epoch schedule')
            save(ep / 'order.json', [rows[i]['pair_id'] for i in observed_order])
            after = gpu.parameter_digest(model)
            require(after['sha256'] != load(out / 'initialization.json')['adapter_digest']['sha256'],
                    'No SFT parameter update')
            model.save_pretrained(ep / 'adapter')
            tok.save_pretrained(ep / 'adapter')
            # Exact tensor comparison, no inference or RNG consumption during training.
            saved = load_file(str(ep / 'adapter/adapter_model.safetensors'))
            live = get_peft_model_state_dict(model)
            require(saved.keys() == live.keys() and all(torch.equal(v.cpu(), saved[k]) for k, v in live.items()),
                    'Epoch adapter tensor serialization differs')
            save(ep / 'completed.json', dict(signature=sig, epoch=epoch, steps=state.global_step,
                passed=True, smoke=False, pilot=False, adapter=artifacts(ep / 'adapter'),
                parameter_digest=after, checkpoint=str(cp), examples=len(rows),
                prompt_exposures=len(rows) * epoch,
                supervised_tokens=token_counts['supervised'] * epoch,
                prompt_tokens=token_counts['prompt'] * epoch, fresh_initialization=True,
                tensor_roundtrip_exact=True, loss_weights=weights))
            record = load(ep / 'completed.json')
            save(ep / 'completed.json', dict(record, order_sha256=sha(ep / 'order.json')))
            # Commit last: an interrupted callback is quarantined and replayed from the previous epoch.
            save(out / 'checkpoint_receipts' / f'epoch_{epoch}.json', dict(signature=sig, epoch=epoch,
                checkpoint_name=cp.name, files=artifacts(cp), epoch_receipt_sha256=sha(ep / 'completed.json')))
            observed_order.clear()
            print('COMMITTED_EPOCH', arm, seed, epoch, state.global_step, flush=True)

    if done_epochs < E:
        args = TrainingArguments(output_dir=str(out / 'checkpoints'), per_device_train_batch_size=1,
            gradient_accumulation_steps=4, num_train_epochs=E, learning_rate=cfg['learning_rate'],
            weight_decay=cfg['weight_decay'], lr_scheduler_type='constant', bf16=True,
            gradient_checkpointing=True, gradient_checkpointing_kwargs={'use_reentrant': False},
            save_strategy='epoch', save_total_limit=None, save_only_model=False,
            logging_steps=10, report_to='none', remove_unused_columns=False, seed=seed, data_seed=seed)
        trainer = SegmentedTrainer(model=model, args=args, train_dataset=encoded,
            data_collator=training_collator, callbacks=[EpochReceipt()])
        trainer.model_accepts_loss_kwargs = False
        result = trainer.train(resume_from_checkpoint=str(resume) if resume else None)
        require(math.isfinite(result.training_loss) and result.global_step == steps_per_epoch * E,
                'Nonfinite loss or incomplete training budget')
        model = trainer.accelerator.unwrap_model(model, keep_fp32_wrapper=False)
        trainer.model = None
        trainer.model_wrapped = None
        del trainer
    for epoch in range(1, E + 1):
        verify_epoch(out, epoch, sig)
    # Smoke already checked the real model reload. Repeat on the trained final artifact.
    if (out / 'adapter').exists():
        interrupted = out / 'interrupted_writes' / ('final_adapter_' + uuid.uuid4().hex)
        interrupted.parent.mkdir(exist_ok=True)
        shutil.move(str(out / 'adapter'), interrupted)
    gpu.save_roundtrip(model, tok, base, torch.tensor([encoded[0]['input_ids'][:64]], device='cuda'), out)
    save(out / 'completed.json', dict(signature=sig, passed=True, smoke=False, pilot=False,
        steps=steps_per_epoch * E, epochs=E, examples=len(rows), prompt_exposures=len(rows)*E,
        adapter=artifacts(out / 'adapter'), checkpoint_receipts={str(e): sha(out / 'checkpoint_receipts' / f'epoch_{e}.json') for e in range(1, E + 1)},
        resumed_from=str(resume) if resume else None, optimizer_and_rng_preserved=True))
