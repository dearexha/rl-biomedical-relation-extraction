"""Content-addressed inputs, crash-safe receipts and strict resume contracts."""
import hashlib
import json
import os
from pathlib import Path

LABELS = ('Relation', 'No_Relation')
ROOT = Path(__file__).resolve().parent


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('w') as f:
        json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def sources():
    result = {str(p.relative_to(ROOT)): sha(p) for p in sorted(ROOT.rglob('*'))
            if p.suffix in ('.py', '.json', '.sh', '.jdl', '.html') and not
            {'runs', '__pycache__'} & set(p.relative_to(ROOT).parts)}
    for name in ('reference.py', 'modeling.py', 'mentions.py', 'common.py'):
        path = ROOT.parent / 'marked_refresh_4b' / name
        result['../marked_refresh_4b/' + name] = sha(path)
    return result


def artifacts(path):
    path = Path(path)
    files = sorted(p for p in path.rglob('*') if p.is_file())
    require(files, 'Empty model/adapter artifact: ' + str(path))
    return {str(p.relative_to(path)): sha(p) for p in files}


def verified(folder):
    folder = Path(folder)
    m = load(folder / 'manifest.json')
    for name, digest in m['files'].items():
        require(sha(folder / name) == digest, 'Frozen input changed: ' + name)
    require(m['sources'] == sources(), 'Code/config changed: use a new freeze/run')
    return m


class Journal:
    """Append-only single-writer stream. Reject partial/tampered/incompatible resumes.

    Deliberately fail on an interrupted final JSON line: preserve the file and
    repair that one line explicitly rather than silently losing records.
    """
    def __init__(self, folder, signature, expected):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.path = self.folder / 'rows.jsonl'
        self.expected = set(expected)
        require(len(self.expected) == len(expected), 'Duplicate expected IDs')
        self.signature = signature
        meta = self.folder / 'signature.json'
        if meta.exists():
            require(load(meta) == signature, 'Incompatible resume signature')
        else:
            require(not self.path.exists(), 'Journal exists without signature')
            save(meta, signature)
        self.rows = {}
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                self._validate(json.loads(line))
        done = self.folder / 'completed.json'
        if done.exists():
            receipt = load(done)
            require(receipt['signature'] == signature and receipt['rows_sha256'] == sha(self.path),
                    'Completed journal changed')
            require(set(self.rows) == self.expected, 'Incomplete completed journal')

    def _validate(self, row):
        require(row.get('record_sha256') == identity({k: v for k, v in row.items() if k != 'record_sha256'}),
                'Journal record changed')
        key = row['pair_id']
        require(key in self.expected and key not in self.rows, 'Unexpected or duplicate pair: ' + key)
        self.rows[key] = row

    def append(self, row):
        require(not (self.folder / 'completed.json').exists(), 'Journal already completed')
        row = dict(row)
        row['record_sha256'] = identity({k: v for k, v in row.items() if k != 'record_sha256'})
        self._validate(row)
        with self.path.open('a') as f:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
            f.flush()
            os.fsync(f.fileno())

    def complete(self, **extra):
        require(set(self.rows) == self.expected, 'Missing predictions: evaluation is partial')
        save(self.folder / 'completed.json', dict(signature=self.signature,
             rows_sha256=sha(self.path), count=len(self.rows), **extra))
