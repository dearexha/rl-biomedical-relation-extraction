"""Scoped PEFT 0.19.1 / transformers 4.57.6 compatibility guard.

DAG 137075 (RL_SMOKE_grpo_3407/3408) failed after both GRPO smoke updates had
completed. TRL's colocated vLLM initializes a one-process torch.distributed
group. In that state PEFT 0.19.1 ``set_peft_model_state_dict`` calls
``_maybe_shard_state_dict_for_tp``, whose first statement imports
``EmbeddingParallel`` from transformers. transformers 4.57.6 has no such class,
so every LoRA adapter load inside the GRPO process raised ImportError: the
final save/reload check, and equally a checkpoint resume.

For a model without tensor-parallel layers the upstream function is a no-op:
it skips every LoRA layer whose base layer lacks ``_hf_tp_plan`` or
``_hf_device_mesh`` and changes nothing. The guard returns without the broken
import only in exactly that case and delegates to the unchanged upstream
function otherwise, which on this runtime still fails closed. Adapter tensors,
loss, sampling and rewards are untouched. Exact adapter-tensor and reload-logit
checks downstream remain in force.
"""
import importlib.metadata
import inspect
from ..contracts import require

PINNED = {'peft': '0.19.1', 'transformers': '4.57.6'}
# Fragments of the upstream function this guard was written against. A changed
# upstream body fails closed instead of being silently wrapped.
UPSTREAM_MARKERS = ('EmbeddingParallel,',
                    'tp_plan = getattr(base_layer, "_hf_tp_plan", None)',
                    'device_mesh = getattr(base_layer, "_hf_device_mesh", None)',
                    'if tp_plan is None or device_mesh is None:')


def has_tensor_parallel_lora(model):
    """Same per-layer condition under which upstream does any work."""
    from peft.tuners.lora.layer import LoraLayer
    for module in model.modules():
        if isinstance(module, LoraLayer):
            base = module.get_base_layer()
            if getattr(base, '_hf_tp_plan', None) is not None and getattr(base, '_hf_device_mesh', None) is not None:
                return True
    return False


def install():
    from peft.utils import save_and_load
    versions = {name: importlib.metadata.version(name) for name in PINNED}
    require(versions == PINNED, 'PEFT compatibility guard is pinned to peft 0.19.1 / transformers 4.57.6')
    current = save_and_load._maybe_shard_state_dict_for_tp
    upstream = getattr(current, 'upstream', current)
    require(upstream.__module__ == 'peft.utils.save_and_load' and upstream.__name__ == '_maybe_shard_state_dict_for_tp',
            'Unexpected PEFT tensor-parallel loader')
    source = inspect.getsource(upstream)
    require(all(marker in source for marker in UPSTREAM_MARKERS), 'Upstream PEFT tensor-parallel loader changed')
    if current is upstream:
        def guarded(model, state_dict, adapter_name):
            if not has_tensor_parallel_lora(model):
                return None
            return upstream(model, state_dict, adapter_name)
        guarded.upstream = upstream
        save_and_load._maybe_shard_state_dict_for_tp = guarded
    import transformers.integrations.tensor_parallel as tp
    return dict(installed=True, versions=versions, upstream_function='peft.utils.save_and_load._maybe_shard_state_dict_for_tp',
                transformers_has_embedding_parallel=hasattr(tp, 'EmbeddingParallel'),
                behaviour='No-op without tensor-parallel LoRA layers (identical to upstream); otherwise delegate unchanged',
                reason='DAG 137075 GRPO smokes: ImportError EmbeddingParallel during adapter reload under initialized process group')


def restore_adapter(model, path, adapter_name='default'):
    """Load one adapter from a verified export in place and require bit-exact tensors.

    In place keeps the optimizer's parameter references valid. Used on resume because
    transformers 4.57.6 ``Trainer._load_from_checkpoint`` loads only adapter subfolders
    whenever one exists, which skips the root-level trained adapter of a GRPO checkpoint
    that also holds the frozen ``ref`` adapter.
    """
    import torch
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load_file
    saved = load_file(str(path))
    set_peft_model_state_dict(model, saved, adapter_name=adapter_name)
    live = get_peft_model_state_dict(model, adapter_name=adapter_name)
    require(saved.keys() == live.keys() and all(torch.equal(live[k].detach().cpu(), v) for k, v in saved.items()),
            'Restored adapter differs from the committed export')
    return len(saved)
