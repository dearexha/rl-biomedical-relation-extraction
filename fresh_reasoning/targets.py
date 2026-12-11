"""Prompts, strict natural-label parsing, segmented token loss and GRPO rewards."""
import json
import re
from .contracts import LABELS, require
from .data import sentences, marked_sentences

SYSTEM = ('Classify the exact target entity pair under the BioRED binary relation-existence task. '
          'Use only the supplied document. Relation includes explicit negative correlations and '
          'documented background associations; a null-only finding or co-occurrence is insufficient. '
          'No_Relation denotes an unannotated benchmark pair, not universal biological nonexistence. '
          'Documented drug treatment of a disease and disease-associated measured chemical levels can qualify '
          'without proof of causality. Explicit background associations still count even when the current '
          'study is nonsignificant. Distinguish null findings from inverse correlations. Do not transfer '
          'evidence to sibling disease subtypes or symptoms. Lists, shared downstream targets, is-a membership '
          'and differential responses to a third factor alone do not establish a pairwise relation. '
          '[E1] and [E2] mark target mentions. Sentence IDs use frozen heuristic boundaries. ')
# Corrected rubric from the official BioRED annotation guideline (page numbers of the guideline PDF).
# Owner decision 2026-11-16: used from now on; the runs above keep SYSTEM for their own records.
GUIDELINE = ('Classify the exact target entity pair under the BioRED relation annotation guideline, using only '
    'the supplied abstract. Relation when the abstract states that the two entities are associated, including: '
    '(1) positive or negative (inverse) correlation, binding, regulation or expression change; (2) drug treatment '
    'of a disease, chemical induction of a disease, and disease-associated chemical levels; (3) previously reported '
    '(background) associations, even if the current study is not significant; (4) variants observed in patients '
    'with a disease, including minor associations; (5) a variant\'s association with a disease or chemical also '
    'applies to the gene of that variant; (6) members of a protein complex, pairwise, and signalling proteins acting '
    'with a receptor; (7) when a chemical induces a disease, a chemical or gene that modifies that induced disease '
    'is also related to the inducing chemical, and co-administered chemicals are related to each other. '
    'No_Relation for: (8) co-occurrence alone, including entities only listed as analysed or genotyped without a '
    'stated finding; (9) an explicit negative conclusion for the pair (no association found), which differs from '
    'an inverse correlation; (10) is-a or homologue relationships between two genes or two chemicals; '
    '(11) prognostic-factor statements for genes or variants; (12) symptoms of a disease unless the abstract links '
    'them directly; (13) reagents, dyes, vehicles or assay chemicals used only as methods. No_Relation means not '
    'annotated in this benchmark, not biologically impossible. Do not use outside knowledge. '
    '[E1] and [E2] mark target mentions. ')
RUBRICS = dict(original=SYSTEM, guideline=GUIDELINE)
_active = dict(rubric='original')


def set_rubric(name):
    """Select the rubric for every prompt built in this process (from the run's frozen config)."""
    require(name in RUBRICS, 'Unknown rubric: ' + str(name))
    _active['rubric'] = name


def active_rubric():
    return _active['rubric']


REASONING = ('Return exactly one JSON object, in order: evidence_ids (a list of at most three '
             'displayed S IDs), explanation (1-3 concise, document-grounded sentences), decision '
             '(Relation or No_Relation). Relation requires at least one cited sentence. '
             'For No_Relation explain the document evidence limitation. Do not invent evidence, '
             'supply a missing bridge from general biology, or transfer claims to a different entity pair. '
             'No hidden thinking, markdown or other text.')
DIRECT = 'Return exactly one JSON object with only decision (Relation or No_Relation).'
# Reasoning-loop formats. The rubric (SYSTEM) is unchanged; only the output instruction differs.
THINK = ('Return exactly one JSON object, in order: reasoning (1-3 concise sentences grounded in the '
         'supplied document about the target pair), then decision (Relation or No_Relation). '
         'No hidden thinking, markdown or other text.')
LABEL_FIRST = ('Return exactly one JSON object, in order: decision (Relation or No_Relation), then '
               'reasoning (1-3 concise sentences grounded in the supplied document about the target pair). '
               'No hidden thinking, markdown or other text.')
SUFFIX = dict(direct=DIRECT, reasoning=REASONING, think=THINK, label_first=LABEL_FIRST)
KEYS = dict(direct=['decision'], reasoning=['evidence_ids', 'explanation', 'decision'],
            think=['reasoning', 'decision'], label_first=['decision', 'reasoning'])
FREE_TEXT_ARMS = ('think', 'label_first')


def messages(row, arm):
    require(arm in SUFFIX, 'Invalid target arm')
    # One document view, not two copies of every abstract. Offsets refer to the
    # unmarked source; crossing target spans split/reopen at sentence boundaries.
    user = dict(sentences=marked_sentences(row))
    for i in (1, 2):
        for suffix in ('', '_id', '_spans'):
            user[f'entity{i}{suffix}'] = row[f'entity{i}{suffix}']
    return [dict(role='system', content=RUBRICS[_active['rubric']] + SUFFIX[arm]),
            dict(role='user', content=json.dumps(user, ensure_ascii=False))]


def hinted_prompt(row, tok, arm):
    """Rationalization for pairs the model never answered correctly: the gold label is supplied and
    only the reasoning is the model's own. Traces produced this way are flagged as hinted."""
    require(arm in FREE_TEXT_ARMS and bool(tok.chat_template), 'Hinted traces need a free-text reasoning arm')
    system, user = messages(row, arm)
    hint = (' The annotated decision for this pair is ' + row['true_label'] + '. Write the reasoning that the '
            'supplied document supports for this decision, then give this decision.')
    return tok.apply_chat_template([dict(system, content=system['content'] + hint), user], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)


def prompt(row, tok, arm):
    require(bool(tok.chat_template), 'No chat template: pin a checkpoint with its tokenizer')
    return tok.apply_chat_template(messages(row, arm), tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)


PARSER_PROTOCOL = 'whole-json-optional-outer-fence-v2'


def normalize_completion(raw):
    """Remove only one whole-response JSON fence. Never salvage inner objects."""
    raw = raw.strip()
    fence = re.fullmatch(r'```json[ \t]*\r?\n(.*?)\r?\n```', raw, re.DOTALL | re.IGNORECASE)
    return (fence.group(1), 'outer_json_fence') if fence else (raw, 'none')


def parse_completion(raw, row, arm, truncated=False, teacher=False):
    if truncated:
        return None, ['truncated']
    def unique(items):
        d = {}
        for k, v in items:
            if k in d:
                raise ValueError('Duplicate JSON key')
            d[k] = v
        return d
    try:
        d = json.loads(normalize_completion(raw)[0], object_pairs_hook=unique)
    except (ValueError, TypeError):
        return None, ['invalid_json']
    keys = list(KEYS[arm])
    if teacher:
        keys = ['target_pair'] + keys
    if not isinstance(d, dict) or set(d) != set(keys):
        return None, ['invalid_schema']
    errors = []
    if arm in FREE_TEXT_ARMS:
        # Key order is the experimental condition (reasoning before or after the decision).
        if list(d) != keys: errors.append('wrong_key_order')
        if not isinstance(d['reasoning'], str) or not d['reasoning'].strip(): errors.append('missing_reasoning')
    if teacher and d['target_pair'] != [row['entity1_id'], row['entity2_id']]:
        errors.append('target_pair_mismatch')
    if d['decision'] not in LABELS:
        errors.append('invalid_decision')
    if arm == 'reasoning':
        ev = d['evidence_ids']
        valid = {s['id'] for s in sentences(row['text'])}
        if not isinstance(ev, list) or not all(isinstance(v, str) for v in ev):
            errors.append('invalid_evidence_type')
        else:
            if len(ev) > 3: errors.append('too_many_evidence_ids')
            if len(set(ev)) != len(ev): errors.append('duplicate_evidence_ids')
            if not set(ev) <= valid: errors.append('unknown_evidence_ids')
            if d['decision'] == 'Relation' and not ev: errors.append('positive_without_evidence')
        if not isinstance(d['explanation'], str) or not d['explanation'].strip():
            errors.append('missing_explanation')
    return d, errors


def reward(raw, row, truncated=False, arm='reasoning'):
    parsed, errors = parse_completion(raw, row, arm, truncated)
    # Structural validity is a gate. No length/citation count/semantic-judge bonus.
    return -1.0 if errors else (1.0 if parsed['decision'] == row['true_label'] else -1.0)


def relative_rewards(rewards):
    import torch
    r = torch.as_tensor(rewards, dtype=torch.float32)
    std = r.std(unbiased=False)
    return (r - r.mean()) / (std + 1e-4), dict(variance=float(r.var(unbiased=False)),
                                              zero_variance=bool(std == 0))


def encode(item, tok, arm, max_length):
    require(tok.is_fast and tok.eos_token is not None, 'Fast tokenizer and EOS required')
    prefix = tok.encode(prompt(item, tok, arm), add_special_tokens=False)
    if arm == 'direct':
        text = json.dumps(dict(decision=item['true_label']), ensure_ascii=False)
        starts = [(0, 3)]
    elif arm == 'think':
        reasoning = '{"reasoning": ' + json.dumps(item['reasoning'], ensure_ascii=False) + ', '
        text = reasoning + '"decision": ' + json.dumps(item['true_label']) + '}'
        starts = [(0, 2), (len(reasoning), 3)]
    elif arm == 'label_first':
        decision = '{"decision": ' + json.dumps(item['true_label']) + ', '
        text = decision + '"reasoning": ' + json.dumps(item['reasoning'], ensure_ascii=False) + '}'
        starts = [(0, 3), (len(decision), 2)]
    else:
        ev = '{"evidence_ids": ' + json.dumps(item['target']['evidence_ids']) + ', '
        explanation = '"explanation": ' + json.dumps(item['target']['explanation'], ensure_ascii=False) + ', '
        text = ev + explanation + '"decision": ' + json.dumps(item['true_label']) + '}'
        starts = [(0, 1), (len(ev), 2), (len(ev + explanation), 3)]
    response = tok(text + tok.eos_token, add_special_tokens=False, return_offsets_mapping=True)
    segment = []
    for token, (start, end) in zip(response['input_ids'], response['offset_mapping']):
        # Assign a boundary-crossing token to the later segment. Includes multi-token labels.
        segment.append(3 if token == tok.eos_token_id else
                       next(code for at, code in reversed(starts) if end > at or at == 0))
    ids = prefix + response['input_ids']
    require(len(ids) <= max_length, 'Context overflow: no truncation; pair=' + item['pair_id'])
    return dict(input_ids=ids, segments=[0] * len(prefix) + segment)


def collate(batch, pad_id):
    import torch
    n = max(len(x['input_ids']) for x in batch)
    return dict(input_ids=torch.tensor([x['input_ids'] + [pad_id] * (n-len(x['input_ids'])) for x in batch]),
        attention_mask=torch.tensor([[1] * len(x['input_ids']) + [0] * (n-len(x['input_ids'])) for x in batch]),
        segments=torch.tensor([x['segments'] + [0] * (n-len(x['segments'])) for x in batch]))


def segmented_loss(logits, ids, segments, weights):
    import torch
    losses = torch.nn.functional.cross_entropy(logits[:, :-1].float().reshape(-1, logits.shape[-1]),
                                               ids[:, 1:].reshape(-1), reduction='none').view(ids.shape[0], -1)
    total = losses.new_zeros(ids.shape[0])
    for code, name in ((1, 'evidence'), (2, 'explanation'), (3, 'answer')):
        mask = segments[:, 1:] == code
        total += weights[name] * (losses * mask).sum(-1) / mask.sum(-1).clamp_min(1)
    require(bool((segments == 3).any(-1).all()), 'Missing answer supervision')
    require(bool(torch.isfinite(total).all()), 'Nonfinite SFT loss')
    return total.mean()
