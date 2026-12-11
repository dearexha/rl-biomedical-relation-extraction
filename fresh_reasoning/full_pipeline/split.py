"""Document-level Train split for SFT (part A) and held-out continuation prompts (part B)."""
from collections import Counter


def assign(rows, policy):
    """Deterministic, seed-independent split balancing pair and positive counts.

    A document is never divided: every candidate pair of an abstract is in one part, so
    part B prompts share no text with anything the SFT parent was trained on.
    """
    pairs, positives = Counter(), Counter()
    for r in rows:
        pairs[r['doc_id']] += 1
        positives[r['doc_id']] += r['true_label'] == 'Relation'
    total_pairs, total_pos = sum(pairs.values()), sum(positives.values())
    if not (total_pairs and total_pos and len(pairs) >= 2):
        raise ValueError('Cannot split: need two documents and at least one positive pair')
    count = dict(A=[0, 0], B=[0, 0])
    documents = dict(A=[], B=[])
    for doc in sorted(pairs, key=lambda d: (-pairs[d], d)):
        def cost(part):
            other = 'B' if part == 'A' else 'A'
            return (abs(count[part][0] + pairs[doc] - count[other][0]) / total_pairs +
                    abs(count[part][1] + positives[doc] - count[other][1]) / total_pos)
        part = 'A' if cost('A') <= cost('B') else 'B'
        documents[part].append(doc)
        count[part][0] += pairs[doc]
        count[part][1] += positives[doc]
    summary = {part: dict(documents=len(documents[part]), pairs=count[part][0], positives=count[part][1],
                          positive_share=count[part][1] / count[part][0]) for part in ('A', 'B')}
    pair_gap = abs(summary['A']['pairs'] - summary['B']['pairs']) / total_pairs
    share_gap = abs(summary['A']['positive_share'] - summary['B']['positive_share'])
    if pair_gap > policy['max_pair_share_gap'] or share_gap > policy['max_positive_share_gap']:
        raise ValueError('Document split exceeds registered balance limits')
    return dict(documents={part: sorted(documents[part]) for part in ('A', 'B')}, summary=summary,
                pair_share_gap=pair_gap, positive_share_gap=share_gap, unit='document', rule=policy['rule'])
