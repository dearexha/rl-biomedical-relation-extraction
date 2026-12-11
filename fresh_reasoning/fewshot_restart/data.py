import ast
import json
import re
import shutil
from collections import Counter
from pathlib import Path
from ..contracts import ROOT,load,save,sha,sources,require,verified,artifacts,identity
from ..data import parse,candidates,audit_splits
from ..targets import messages,parse_completion
HERE=Path(__file__).parent

def policy(): return load(HERE/'protocol.json')
def normalized(text): return re.sub(r'\W+','',text).casefold()

def demonstrations(records,docs):
    """Map historical external demonstrations to official Train documents, fail closed."""
    by_text={normalized(d['text']):k for k,d in docs.items()}
    pool=[]
    for i,r in enumerate(records):
        problem=r.get('problem',''); solution=r.get('generated_solution','')
        if 'Text: ' not in problem or 'Entity1:' not in problem or '#Answer:' not in solution: continue
        text=problem.split('Text: ',1)[1].split('Entity1:',1)[0].strip()
        doc=by_text.get(normalized(text))
        if doc is None: continue
        answer=solution.rsplit('#Answer:',1)[1].strip()
        answer=re.sub(r'^```json\s*|\s*```$','',answer).strip()
        try: label=json.loads(answer)['relation']
        except (ValueError,KeyError,TypeError): continue
        if label!=r['expected_answer'] or label not in ('Relation','No_Relation'): continue
        # Resolve the exact annotated entities and independently verify the gold label.
        try:
            a=ast.literal_eval(re.search(r'Entity1:\s*(\[.*?\])',problem).group(1))
            b=ast.literal_eval(re.search(r'Entity2:\s*(\[.*?\])',problem).group(1))
        except (ValueError,SyntaxError,AttributeError): continue
        rows,_=candidates({doc:docs[doc]})
        matches=[r for r in rows if
            ({normalized(x) for x in a}=={normalized(x) for x in r['entity1']['mentions']} and
             {normalized(x) for x in b}=={normalized(x) for x in r['entity2']['mentions']}) or
            ({normalized(x) for x in b}=={normalized(x) for x in r['entity1']['mentions']} and
             {normalized(x) for x in a}=={normalized(x) for x in r['entity2']['mentions']})]
        if len(matches)!=1 or matches[0]['true_label']!=label: continue
        prose=solution.rsplit('#Answer:',1)[0].strip()
        # Preserve full prose; budget is checked, never silently truncate demos.
        pool.append(dict(index=i,doc_id=doc,label=label,row=matches[0],explanation=prose))
    selected=[]; used=set()
    for label in ('No_Relation','Relation'):
        for r in sorted(pool,key=lambda r:(len(r['explanation']),r['index'])):
            if r['label']==label and r['doc_id'] not in used:
                selected.append(r);used.add(r['doc_id'])
                if sum(x['label']==label for x in selected)==4: break
    require(len(selected)==8,'Cannot resolve eight distinct Train demonstration documents; inspect provenance, never substitute silently')
    return selected

def teacher_prompt(row,tok,demos):
    msg=messages(row,'reasoning')
    turns=[msg[0]]
    for d in demos:
        turns.append(messages(d['row'],'reasoning')[1])
        turns.append(dict(role='assistant',content=json.dumps(dict(explanation=d['explanation'],decision=d['label']))))
    turns.append(dict(role='user',content='The examples illustrate reasoning and labels. For this case follow the system JSON schema including evidence_ids.\n'+msg[1]['content']))
    return tok.apply_chat_template(turns,tokenize=False,add_generation_prompt=True,enable_thinking=False)

def prepare(run):
    require(load(run/'validation.json')['passed'] and load(run/'validation.json')['sources']==sources(),'Validate exact source first')
    require(not (run/'frozen').exists(),'Preserve existing freeze')
    cfg=load(HERE/'config.json'); root=ROOT.parent
    paths=dict(train=Path('/cephfs/user/s07drexh/rl_biored/biored_official/BioRED/Train.PubTator'),dev=root/'bioredirect_dev.pubtator',test=root/'bioredirect_test.pubtator')
    for s,p in paths.items():require(sha(p)==cfg['hashes'][s],'Gold hash differs: '+s)
    docs={s:parse(p) for s,p in paths.items()};audit_splits(docs)
    demos=demonstrations(load(root/'data/relations_data_binary.json'),docs['train'])
    excluded={d['doc_id'] for d in demos}; frozen=run/'frozen';frozen.mkdir()
    scope={}
    from marked_refresh_4b.reference import source_functions,reference_keys,parse_gold
    ns=source_functions(root/'biored_re_source_code.tar')
    for split in paths:
        rows,unreachable=candidates(docs[split])
        _,released,_=reference_keys(parse_gold(paths[split]),ns)
        require({(r['doc_id'],*sorted((r['entity1_id'],r['entity2_id']))) for r in rows}==released,'Candidate enumeration differs')
        scope[split]=dict(pairs=len(rows),unreachable=unreachable)
        if split=='train':rows=[dict(r,partition='main') for r in rows if r['doc_id'] not in excluded]
        save(frozen/f'{split}.json',rows)
        shutil.copyfile(paths[split],frozen/f'{split}.PubTator')
    shutil.copyfile(root/'biored_re_source_code.tar',frozen/'reference.tar')
    save(frozen/'config.json',cfg);save(frozen/'demonstrations.json',demos)
    save(frozen/'manifest.json',dict(protocol=cfg['protocol'],sources=sources(),scope=scope,excluded_demonstration_documents=sorted(excluded),negative_downsampling=False,training_cap=None,files=artifacts(frozen)))
    model=Path('/cephfs/user/s07drexh/models/Qwen3-4B')
    save(run/'models.json',dict(student=dict(path=str(model),files=artifacts(model))))
    save(run/'freeze_receipt.json',dict(sources=sources(),data=sha(frozen/'manifest.json'),models=sha(run/'models.json'),external_demonstrations_sha256=sha(root/'data/relations_data_binary.json')))

def checked(run):
    verified(run/'frozen'); verified(run/'targets')
    r=load(run/'freeze_receipt.json')
    require(r['sources']==sources() and r['data']==sha(run/'frozen/manifest.json') and r['models']==sha(run/'models.json'),'Freeze changed')
    return r

def selection_reason(record,row):
    parsed,errors=parse_completion(record['raw'],row,'reasoning',record['truncated'])
    if errors:return 'mechanical_rejection',parsed
    if parsed['decision']!=row['true_label']:return 'wrong_label',parsed
    if parsed['evidence_ids']:
        from ..data import sentences
        cited=[s for s in sentences(row['text']) if s['id'] in parsed['evidence_ids']]
        if not all(any(a < s['end'] and b > s['start'] for a,b in row[f'entity{i}_spans'] for s in cited) for i in (1,2)):
            return 'target_coverage_rejection',parsed
    return 'weak_gold_correct',parsed
