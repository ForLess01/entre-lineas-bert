"""Strict corpus boundaries shared by audit, training and evaluation."""
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

LABELS = ('clear', 'ambiguous', 'incomplete')
LABEL2ID = {name: i for i, name in enumerate(LABELS)}


def model_texts(row, with_context):
    """Never expose rationale, correction, spans or provenance to the model."""
    return row['instruction'], row['context'] if with_context else ''


def validate_rows(rows):
    if not rows:
        raise ValueError('empty corpus')
    ids, pairs, groups = set(), set(), {}
    for row in rows:
        for key in ('id', 'group_id', 'split', 'instruction', 'context', 'label'):
            if key not in row or not isinstance(row[key], str):
                raise ValueError(f'missing or non-string field: {key}')
        if row['label'] not in LABELS:
            raise ValueError(f"invalid label: {row['label']}")
        if row['split'] not in ('train', 'validation', 'test'):
            raise ValueError(f"invalid split: {row['split']}")
        if not row['instruction'].strip():
            raise ValueError('empty instruction')
        if not row['id'] or not row['group_id']:
            raise ValueError('empty id or group_id')
        if row['id'] in ids:
            raise ValueError('duplicate id')
        ids.add(row['id'])
        pair = (row['instruction'].strip(), row['context'].strip())
        if pair in pairs:
            raise ValueError('duplicate input pair')
        pairs.add(pair)
        group = row['group_id']
        if group in groups and groups[group] != row['split']:
            raise ValueError(f'group crosses splits: {group}')
        groups[group] = row['split']


def load_rows(path):
    rows = [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]
    validate_rows(rows)
    return rows


def instruction_ceiling(rows):
    """Oracle accuracy ceiling for deterministic, instruction-only predictions."""
    labels_by_instruction = defaultdict(Counter)
    for row in rows:
        labels_by_instruction[row['instruction']][row['label']] += 1
    return sum(max(counts.values()) for counts in labels_by_instruction.values()) / len(rows)


def audit(path):
    rows = load_rows(path)
    splits = {}
    for name in ('train', 'validation', 'test'):
        subset = [r for r in rows if r['split'] == name]
        splits[name] = dict(rows=len(subset), groups=len({r['group_id'] for r in subset}),
                            labels=dict(Counter(r['label'] for r in subset)),
                            instruction_only_oracle_accuracy=instruction_ceiling(subset) if subset else None)
    return dict(sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
                rows=len(rows), splits=splits, provenance=dict(Counter(r.get('provenance', 'unknown') for r in rows)))
