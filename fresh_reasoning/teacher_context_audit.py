"""BAF CPU tokenizer-only audit of revised prompts on inspected development rows."""
import argparse
from pathlib import Path
from .contracts import ROOT, require, load, save, sha
from .teacher_policy import teacher_prompt
from .grounding import critic_prompt


def audit(model_path, model_lock, out, presentation='literal'):
    require(not out.exists(), 'Preserve the previous context audit')
    from transformers import AutoTokenizer
    locked = load(model_lock)['teacher']
    require(Path(locked['path']).resolve() == model_path.resolve(), 'Teacher model path differs')
    tokenizer_files = {n: digest for n, digest in locked['files'].items()
                       if Path(n).name in ('config.json', 'tokenizer.json', 'tokenizer_config.json',
                                            'vocab.json', 'merges.txt', 'added_tokens.json', 'special_tokens_map.json')}
    require('tokenizer_config.json' in tokenizer_files and 'tokenizer.json' in tokenizer_files,
            'Tokenizer lock incomplete')
    for name, digest in tokenizer_files.items():
        require(sha(model_path/name) == digest, 'Teacher tokenizer changed: '+name)
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    cfg = load(ROOT/'config.json')
    lengths = []
    for item in load(ROOT/'tests/teacher_round4_fixture.json'):
        row, rec = item['source'], item['generated']
        proposal = len(tok.encode(teacher_prompt(row, tok, presentation), add_special_tokens=False))
        critic = len(tok.encode(critic_prompt(row, rec['parsed'], tok, presentation), add_special_tokens=False))
        lengths.append(dict(pair_id=row['pair_id'], proposal_input=proposal, critic_input=critic,
            fits=proposal+cfg['teacher_proposal']['max_new_tokens'] <= cfg['max_length'] and
                 critic+cfg['teacher_grounding']['max_new_tokens'] <= cfg['max_length']))
    passed = all(r['fits'] for r in lengths)
    save(out, dict(purpose='Tokenizer-only development context audit; no generation or quality approval',
        passed=passed, presentation=presentation, tokenizer_files=tokenizer_files,
        max_length=cfg['max_length'], records=lengths))
    require(passed, 'Revised teacher/critic context overflow; see teacher_context_audit.json; do not truncate documents')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--lock', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    audit(a.model, a.lock, a.out)
