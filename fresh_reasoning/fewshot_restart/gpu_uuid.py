"""Local vLLM 0.12 compatibility fix; never rewrite CUDA_VISIBLE_DEVICES."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path

REPLACEMENT = '''if physical_device_id.startswith("GPU-"):
            # HTCondor can allocate a UUID prefix. NVML indices are used only
            # for NVML capability queries; CUDA visibility stays unchanged.
            import pynvml
            pynvml.nvmlInit()
            try:
                matches = []
                for index in range(pynvml.nvmlDeviceGetCount()):
                    handle = pynvml.nvmlDeviceGetHandleByIndex(index)
                    uuid = pynvml.nvmlDeviceGetUUID(handle)
                    if isinstance(uuid, bytes):
                        uuid = uuid.decode("ascii")
                    if uuid.startswith(physical_device_id):
                        matches.append(index)
                if len(matches) != 1:
                    raise RuntimeError("Allocated GPU UUID must uniquely match NVML: " + physical_device_id)
                return matches[0]
            finally:
                pynvml.nvmlShutdown()
        return int(physical_device_id)'''

# The template's first line is unindented; remaining lines originally used
# an eight-space method-body margin. Normalize once, then indent at the match.
REPLACEMENT = '\n'.join([REPLACEMENT.splitlines()[0]] +
                        [line[8:] for line in REPLACEMENT.splitlines()[1:]])

def patch_source(old):
    import re
    import textwrap
    pattern = r'(?m)^(?P<indent>[ \t]*)return int\(physical_device_id\)[ \t]*$'
    matches = list(re.finditer(pattern, old))
    if len(matches) != 1:
        raise ValueError('Unexpected vLLM source; refuse patch')
    match = matches[0]
    new = old[:match.start()] + textwrap.indent(REPLACEMENT, match['indent']) + old[match.end():]
    compile(new, 'vllm_uuid_compatibility', 'exec')
    return new

def main():
    assert importlib.metadata.version('vllm')=='0.12.0', 'Re-audit patch for another vLLM version'
    dist=importlib.metadata.distribution('vllm')
    path=Path(dist.locate_file('vllm/platforms/interface.py')).resolve()
    assert path.is_relative_to('/jwd/refresh-runtime'), 'Modify private extraction only'
    old=path.read_text();needle='return int(physical_device_id)'
    assert old.count(needle)==1, 'Unexpected vLLM source; refuse patch'
    new=patch_source(old)
    compile(new,str(path),'exec')
    path.write_text(new)
    print('VLLM_UUID_COMPATIBILITY',json.dumps(dict(cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),before=hashlib.sha256(old.encode()).hexdigest(),after=hashlib.sha256(new.encode()).hexdigest())),flush=True)

if __name__=='__main__':main()


def probe(run):
    """Real assigned-device/model smoke, executed only as a Condor GPU node."""
    import torch
    import pynvml
    from vllm import LLM, SamplingParams
    from vllm.platforms import current_platform
    from ..contracts import load,save,sha,require
    from ..gpu import locked
    visible=os.environ.get('CUDA_VISIBLE_DEVICES','')
    require(torch.cuda.device_count()==1, 'Expected one allocated GPU')
    index=current_platform.device_id_to_physical_device_id(0)
    pynvml.nvmlInit()
    try:
        uuid=pynvml.nvmlDeviceGetUUID(pynvml.nvmlDeviceGetHandleByIndex(index))
        if isinstance(uuid,bytes): uuid=uuid.decode('ascii')
    finally:pynvml.nvmlShutdown()
    torch_uuid=str(torch.cuda.get_device_properties(0).uuid)
    require(torch_uuid.removeprefix('GPU-').lower()==uuid.removeprefix('GPU-').lower(),'CUDA and NVML identify different GPUs')
    model=locked(run/'models.json','student')
    llm=LLM(model=str(model),dtype='bfloat16',max_model_len=32768,gpu_memory_utilization=.8,generation_config='vllm',seed=3407)
    outputs=llm.generate(['GPU compatibility check.'],SamplingParams(temperature=0.,max_tokens=8),use_tqdm=False)
    require(len(outputs)==1 and bool(outputs[0].outputs[0].token_ids),'Real-model generation failed')
    require(os.environ.get('CUDA_VISIBLE_DEVICES','')==visible,'GPU allocation changed')
    save(run/'gpu_probe.json',dict(passed=True,cuda_visible_devices=visible,torch_uuid=torch_uuid,nvml_uuid=uuid,nvml_index=index,models_sha256=sha(run/'models.json'),token_ids=list(outputs[0].outputs[0].token_ids)))
