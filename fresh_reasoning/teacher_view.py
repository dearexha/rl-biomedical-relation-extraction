"""Teacher-only source view: literal text and annotation-to-sentence identities.

This index is not evidence of a relation and never supplies a generated answer.
Student prompts and the strict quotation parser remain unchanged.
"""
from .data import sentences, marked_sentences
from .contracts import require


def source_view(row, presentation='literal'):
    require(presentation in ('literal', 'marked'), 'Unknown teacher presentation')
    ss = sentences(row['text'])
    targets = []
    for i in (1, 2):
        mentions = []
        for start, end in row[f'entity{i}_spans']:
            require(0 <= start < end <= len(row['text']), 'Invalid teacher target span')
            mentions.append(dict(text=row['text'][start:end], start=start, end=end,
                sentence_ids=[s['id'] for s in ss if s['start'] < end and start < s['end']]))
        targets.append(dict(id=row[f'entity{i}_id'], type=row[f'entity{i}']['type'],
                            annotated_mentions=mentions))
    return dict(target_pair=[row['entity1_id'], row['entity2_id']],
                identity_scope=('Supplied annotation IDs map to these spans; aliases are not interchangeable outside them. '
                                'When present, E1/E2 display tags mark the first/second target; offsets refer to original text.'),
                targets=targets, sentences=ss if presentation == 'literal' else marked_sentences(row))
