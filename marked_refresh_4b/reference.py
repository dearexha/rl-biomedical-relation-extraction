#!/usr/bin/env python3
"""Complete the official BioRED candidate scope without rerunning existing pairs."""
import argparse
import ast
import collections
import contextlib
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import re
import tarfile
import warnings
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
PROMPT = re.compile(r'(?s)^(.*?Analyze this case:\nText: )(.*)\nEntity1: (.*?) \(([^()]*)\), Entity2: (.*?) \(([^()]*)\)(\n.*)$')
LABELS = {'Relation', 'No_Relation'}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def pair(doc, a, b):
    return (str(doc), *sorted((str(a), str(b))))


def load(path):
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rt', encoding='utf-8') as f:
        return json.load(f)


def dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n')


def source_functions(archive):
    require(hashlib.sha256(archive.read_bytes()).hexdigest() ==
            '8da5f2692711551fcacfadd54173337d068f7132e21e2f5712c5d013d94f2457',
            'Reference archive changed; re-audit the candidate rules')
    with tarfile.open(archive) as t:
        scorer = t.extractfile('src/utils/run_biored_eval.py').read().decode()
        converter = t.extractfile('src/dataset_format_converter/convert_pubtator_2_bert.py').read().decode()
    selected = {}
    for src, names in [(scorer, {'retrive_relation_pairs_dict', 'eval'}),
                       (converter, {'enumerate_all_id_pairs_by_specified'})]:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', SyntaxWarning)  # old source docstring escapes
            tree = ast.parse(src)
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name in names:
                selected[node.name] = node
    ns = {'re': re, 'defaultdict': collections.defaultdict}
    exec(compile(ast.Module(body=list(selected.values()), type_ignores=[]),
                 'released_biored_functions', 'exec'), ns)
    return ns


def parse_gold(path, allow_title_only=False):
    # allow_title_only: external test sets (BC8) contain title-only records; the title must exist.
    docs = {}
    for block in path.read_text().strip().split('\n\n'):
        lines = block.splitlines()
        doc = lines[0].split('|', 1)[0]
        text_parts, annotations, entities, kept = [], [], {}, []
        for line in lines:
            if '|t|' in line or '|a|' in line:
                text_parts.append(line.split('|', 2)[2]); kept.append(line)
                continue
            f = line.split('\t')
            if len(f) != 6:
                continue
            kept.append(line)
            _, start, end, mention, kind, raw = f
            ids = set(re.split(r'[,;]', raw))
            normalized = 'GeneOrGeneProduct' if kind == 'SequenceVariant' else kind
            annotations.append(SimpleNamespace(position=int(start), ids=ids, ne_type=normalized))
            for ident in ids:
                if ident not in entities:
                    entities[ident] = {'type': kind, 'mentions': []}
                require(ident in ('-', '-1') or entities[ident]['type'] == kind,
                        f'Conflicting concept types: {doc}/{ident}')
                if mention not in entities[ident]['mentions']:
                    entities[ident]['mentions'].append(mention)
        require(text_parts and (text_parts[0] if allow_title_only else all(text_parts)), f'Empty title/abstract: {doc}')
        docs[doc] = {'text': ' '.join(text_parts), 'entities': entities, 'lines': kept,
                     'object': SimpleNamespace(text_instances=[SimpleNamespace(annotations=annotations)])}
    return docs


def reference_keys(docs, ns):
    allowed = {('ChemicalEntity','ChemicalEntity'), ('ChemicalEntity','DiseaseOrPhenotypicFeature'),
               ('ChemicalEntity','GeneOrGeneProduct'), ('DiseaseOrPhenotypicFeature','GeneOrGeneProduct'),
               ('GeneOrGeneProduct','GeneOrGeneProduct')}
    before, final, unknown = set(), set(), set()
    for doc, data in docs.items():
        # Exact released enumerator; no sentence restriction in default conversion.
        enumerated = ns['enumerate_all_id_pairs_by_specified'](data['object'], allowed, False)
        for a,b,_,_ in enumerated:
            k = pair(doc,a,b)
            # Released dump_documents_2_bert_format skips -1 unconditionally and
            # '-' with its default is_test_set=False. gen_biored_dataset's TEST
            # call does not override that default. Nonempty text is checked above.
            if a in ('-', '-1') or b in ('-', '-1'):
                unknown.add(k); continue
            before.add(k)
            kinds = {data['entities'][a]['type'], data['entities'][b]['type']}
            if kinds == {'GeneOrGeneProduct', 'SequenceVariant'}:
                continue  # Explicit exclusion in the active released scorer.
            final.add(k)
    return before, final, unknown
