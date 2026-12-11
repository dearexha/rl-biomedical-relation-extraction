import hashlib
import time
from ..contracts import *
from ..targets import prompt,parse_completion
from ..evaluation import finish,completed
from .. import gpu
from .data import checked

def evaluate(run,arm,seed,epoch,kind='sft',checkpoint=None):
    from vllm import LLM,SamplingParams
    from vllm.lora.request import LoRARequest
    from transformers import AutoTokenizer
    checked(run)
    if kind=='sft':
        from .train import epoch_folder,verify_epoch
        ep=epoch_folder(run,arm,seed,epoch)
        verify_epoch(run/f'train_{arm}_{seed}',epoch,load(ep/'completed.json')['signature'])
        adapter=ep/'adapter';folder=run/f'dev_{arm}_{seed}_epoch_{epoch}'
    elif checkpoint is not None:
        # Intermediate trajectory point: the committed, tensor-verified export of a registered checkpoint.
        from .rlcore import phase
        arm=phase(run,seed,kind).get('arm',arm)  # continuation kinds carry their own output format
        steps=phase(run,seed,kind)['checkpoints'];require(1<=checkpoint<len(steps),'Unregistered intermediate checkpoint')
        step=steps[checkpoint-1];adapter=run/f'train_{kind}_{seed}/exports/step_{step}/adapter';folder=run/f'dev_{kind}_{seed}_step_{step}'
        stop=run/f'train_{kind}_{seed}/behaviour_stop.json'
        if stop.exists() and load(stop)['last_committed_checkpoint']<step:
            # Training ended cleanly at the behaviour stop before this checkpoint: nothing to score.
            save(run/f'dev_{kind}_{seed}_step_{step}_skipped.json',dict(step=step,behaviour_stop_step=load(stop)['step'],reason='Checkpoint not reached'))
            print('DEV_SKIPPED',kind,seed,step,flush=True);return
        proof=load(adapter.parent/'completed.json');require(proof['passed'] and proof['step']==step and artifacts(adapter)==proof['adapter'],'Checkpoint export changed')
    else:
        from .rlcore import phase
        arm=phase(run,seed,kind).get('arm',arm)
        adapter=run/f'train_{kind}_{seed}/adapter';folder=run/f'dev_{kind}_{seed}'
        if load(adapter.parent/'completed.json').get('stopped_early'):
            save(run/f'dev_{kind}_{seed}_skipped.json',dict(reason='Training ended at the behaviour stop; no final adapter'))
            print('DEV_SKIPPED',kind,seed,'final',flush=True);return
        proof=load(adapter.parent/'completed.json');require(proof['passed'] and artifacts(adapter)==proof['adapter'],'Continuation adapter changed')
    generate(run,adapter,folder,'dev',seed,arm,dict(epoch=epoch,kind=kind,checkpoint=checkpoint))


def generate(run,adapter,folder,split,seed,arm='direct',meta=None):
    """Greedy vLLM evaluation of one adapter on one frozen split, journalled and officially scored.
    adapter=None scores the original model itself (zero-shot floor): no LoRA is loaded."""
    from vllm import LLM,SamplingParams
    from vllm.lora.request import LoRARequest
    from transformers import AutoTokenizer
    require(split in ('dev','test','bc8'),'Unknown evaluation split')
    base=gpu.locked(run/'models.json','student');tok=AutoTokenizer.from_pretrained(base,local_files_only=True)
    rows=load(run/f'frozen/{split}.json')
    sig=dict(split=split,backend='vllm',arm=arm,seed=seed,**(meta or {}),data=sha(run/'frozen/manifest.json'),adapter=None if adapter is None else artifacts(adapter),sources=sources(),runtime_sha256=sha(run/'runtime/completed.json'),decoding=dict(temperature=0.,max_tokens=256,top_p=1.,top_k=-1,seed=seed,generation_config='vllm'))
    j=Journal(folder,sig,[r['pair_id'] for r in rows])
    if (folder/'completed.json').exists():return
    llm=LLM(model=str(base),dtype='bfloat16',max_model_len=4096,gpu_memory_utilization=.75,enable_lora=adapter is not None,max_lora_rank=16,generation_config='vllm',seed=seed)
    request=None if adapter is None else LoRARequest('student',1,str(adapter));params=SamplingParams(temperature=0.,max_tokens=256,top_p=1.,top_k=-1,seed=seed,detokenize=False)
    pending=[r for r in rows if r['pair_id'] not in j.rows];start=time.monotonic();tokens=0
    for offset in range(0,len(pending),32):
        batch=pending[offset:offset+32]
        outputs=llm.generate([{'prompt_token_ids':tok.encode(prompt(r,tok,arm),add_special_tokens=False)} for r in batch],params,lora_request=request,use_tqdm=False)
        require(len(outputs)==len(batch),'Missing evaluation output')
        for r,o in zip(batch,outputs):
            require(o.outputs[0].finish_reason in ('stop', 'length'), 'Aborted evaluation')
            ids=list(o.outputs[0].token_ids);ended=bool(ids) and ids[-1]==tok.eos_token_id
            truncated=o.outputs[0].finish_reason=='length'
            raw=tok.decode(ids[:-1] if ended else ids,skip_special_tokens=False);parsed,errors=parse_completion(raw,r,arm,truncated)
            j.append(dict(pair_id=r['pair_id'],doc_id=r['doc_id'],entity1_id=r['entity1_id'],entity2_id=r['entity2_id'],true_label=r['true_label'],raw=raw,raw_sha256=hashlib.sha256(raw.encode()).hexdigest(),parsed=parsed,errors=errors,truncated=truncated,finish_reason=o.outputs[0].finish_reason,decision=None if errors else parsed['decision'],token_ids=ids));tokens+=len(ids)
    finish(j,rows,load(run/'frozen/manifest.json')['scope'][split]['unreachable'],run/'frozen',split,time.monotonic()-start,tokens)
