"""Partial BETO fine-tuning, leakage-safe evaluation and local inference.

Gold explanations and spans are deliberately excluded from all model inputs.
"""
import gc
import json
import platform
import random
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import transformers
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

from .data import LABEL2ID, LABELS, audit, load_rows, model_texts


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(4)


def get_device(requested):
    if requested == 'auto':
        requested = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    if requested == 'mps' and not torch.backends.mps.is_available():
        raise ValueError('MPS is not available; use --device cpu')
    if requested == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA is not available; use --device cpu')
    return torch.device(requested)


def scores(gold, predicted):
    return dict(accuracy=float(accuracy_score(gold, predicted)),
                macro_f1=float(f1_score(gold, predicted, labels=list(range(3)), average='macro', zero_division=0)),
                confusion_matrix=confusion_matrix(gold, predicted, labels=list(range(3))).tolist(),
                per_class=classification_report(gold, predicted, labels=list(range(3)),
                                                target_names=LABELS, output_dict=True, zero_division=0))


def encode(tokenizer, rows, with_context, max_length):
    pairs = [model_texts(row, with_context) for row in rows]
    first = [p[0] for p in pairs]
    second = [p[1] for p in pairs] if with_context else None
    raw_lengths = [len(tokenizer(a, b if with_context else None)['input_ids']) for a, b in pairs]
    tokens = tokenizer(first, second, padding='max_length', truncation=True,
                       max_length=max_length, return_tensors='pt')
    labels = torch.tensor([LABEL2ID[r['label']] for r in rows], dtype=torch.long)
    keys = list(tokens.keys())
    dataset = TensorDataset(*(tokens[key] for key in keys), labels)
    return dataset, keys, sum(length > max_length for length in raw_lengths)


def batches(dataset, batch_size, shuffle=False, seed=42):
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=generator)


def evaluate(model, dataset, keys, batch_size, device):
    model.eval()
    probabilities, total_loss, total = [], 0.0, 0
    with torch.no_grad():
        for batch in batches(dataset, batch_size):
            inputs = {key: value.to(device) for key, value in zip(keys, batch[:-1])}
            output = model(**inputs, labels=batch[-1].to(device))
            probabilities.extend(output.logits.softmax(-1).cpu().tolist())
            total_loss += float(output.loss) * len(batch[-1])
            total += len(batch[-1])
    predicted = np.asarray(probabilities).argmax(axis=1).tolist()
    return scores(dataset.tensors[-1].tolist(), predicted) | dict(loss=total_loss / total), predicted, probabilities


def train_condition(args, rows, name, device):
    """Checkpoint selection sees validation only; test is evaluated afterwards."""
    with_context = name == 'with_context'
    folder = args.output / name
    folder.mkdir()
    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision,
                                              local_files_only=args.offline, trust_remote_code=False, token=False)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, revision=args.revision, local_files_only=args.offline, trust_remote_code=False, token=False,
        num_labels=3, id2label=dict(enumerate(LABELS)), label2id=LABEL2ID)
    if model.config.model_type != 'bert':
        raise ValueError('This experiment requires a BERT architecture, not a substituted model.')
    if args.train_layers > len(model.bert.encoder.layer):
        raise ValueError('train-layers exceeds available BERT layers')
    if args.max_length > model.config.max_position_embeddings or args.max_length < 8:
        raise ValueError('max-length must be between 8 and model position limit')
    for parameter in model.bert.parameters():
        parameter.requires_grad = False
    for layer in model.bert.encoder.layer[-args.train_layers:]:
        for parameter in layer.parameters():
            parameter.requires_grad = True
    if model.bert.pooler is not None:
        for parameter in model.bert.pooler.parameters():
            parameter.requires_grad = True
    metadata = dict(base_model=args.model, resolved_revision=getattr(model.config, '_commit_hash', None),
                    condition=name, seed=args.seed, max_length=args.max_length,
                    train_layers=args.train_layers, epochs_requested=args.epochs,
                    learning_rate=args.learning_rate, batch_size=args.batch_size,
                    parameters=sum(p.numel() for p in model.parameters()),
                    trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
    prepared = {}
    for split in ('train', 'validation', 'test'):
        prepared[split] = encode(tokenizer, [r for r in rows if r['split'] == split], with_context, args.max_length)
    metadata['truncated_examples'] = {s: data[2] for s, data in prepared.items()}
    train_data, keys, _ = prepared['train']
    model.to(device)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                 lr=args.learning_rate, weight_decay=0.01)
    history, best, start = [], (-1.0, float('-inf')), time.monotonic()
    checkpoint = folder / 'checkpoint'
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss, total = 0.0, 0
        for batch in batches(train_data, args.batch_size, shuffle=True, seed=args.seed + epoch):
            optimizer.zero_grad(set_to_none=True)
            inputs = {key: value.to(device) for key, value in zip(keys, batch[:-1])}
            loss = model(**inputs, labels=batch[-1].to(device)).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            optimizer.step()
            total_loss += float(loss.detach()) * len(batch[-1])
            total += len(batch[-1])
        validation, _, _ = evaluate(model, prepared['validation'][0], keys, args.batch_size, device)
        entry = dict(epoch=epoch, train_loss=total_loss / total, validation=validation,
                     elapsed_seconds=round(time.monotonic() - start, 2))
        history.append(entry)
        print(json.dumps(dict(event='epoch', condition=name, **entry), ensure_ascii=False), flush=True)
        candidate = (validation['macro_f1'], -validation['loss'])
        if candidate > best:
            best = candidate
            metadata['best_epoch'] = epoch
            model.save_pretrained(checkpoint, safe_serialization=True)
            tokenizer.save_pretrained(checkpoint)
        write_json(folder / 'history.json', history)
    del optimizer, model
    gc.collect()
    if device.type == 'mps':
        torch.mps.empty_cache()
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint, local_files_only=True).to(device)
    test, predictions, probabilities = evaluate(model, prepared['test'][0], keys, args.batch_size, device)
    metadata['elapsed_seconds'] = round(time.monotonic() - start, 2)
    metadata['test'] = test
    write_json(checkpoint / 'experiment.json', metadata)
    write_json(folder / 'metrics.json', metadata)
    test_rows = [r for r in rows if r['split'] == 'test']
    records = [dict(id=r['id'], group_id=r['group_id'], gold=r['label'], predicted=LABELS[p],
                    probabilities=dict(zip(LABELS, probs))) for r, p, probs in zip(test_rows, predictions, probabilities)]
    write_json(folder / 'predictions.json', records)
    del model
    gc.collect()
    if device.type == 'mps':
        torch.mps.empty_cache()
    return metadata, records


def lexical_baseline(rows, with_context):
    def text(row):
        instruction, context = model_texts(row, with_context)
        return instruction + ' [CONTEXT] ' + context if with_context else instruction
    train = [r for r in rows if r['split'] == 'train']
    test = [r for r in rows if r['split'] == 'test']
    pipeline = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
                             LogisticRegression(max_iter=1000, random_state=42, C=1.0))
    pipeline.fit([text(r) for r in train], [LABEL2ID[r['label']] for r in train])
    predicted = pipeline.predict([text(r) for r in test]).tolist()
    return scores([LABEL2ID[r['label']] for r in test], predicted)


def contrastive_summary(rows, records):
    by_id = {r['id']: r for r in records}
    by_instruction = defaultdict(list)
    for row in rows:
        if row['split'] == 'test':
            by_instruction[(row['group_id'], row['instruction'])].append(row)
    total, correct = 0, 0
    for related in by_instruction.values():
        for i, left in enumerate(related):
            for right in related[i + 1:]:
                if left['label'] != right['label']:
                    total += 1
                    correct += (by_id[left['id']]['predicted'] == left['label'] and
                                by_id[right['id']]['predicted'] == right['label'])
    return dict(pairs=total, both_correct=correct, pair_accuracy=correct / total if total else None)


def paired_bootstrap(left, right, seed):
    """Group-resampled accuracy delta (context minus no-context); descriptive."""
    by_right = {r['id']: r for r in right}
    groups = defaultdict(list)
    for row in left:
        other = by_right[row['id']]
        groups[row['group_id']].append(int(row['predicted'] == row['gold']) - int(other['predicted'] == other['gold']))
    arrays = list(groups.values())
    rng = np.random.default_rng(seed)
    deltas = [float(np.mean([v for i in rng.integers(len(arrays), size=len(arrays)) for v in arrays[i]])) for _ in range(2000)]
    return dict(metric='accuracy_with_context_minus_without_context', resamples=2000,
                unit='scenario_group', lower_95=float(np.quantile(deltas, .025)),
                upper_95=float(np.quantile(deltas, .975)), caveat='Single seed and constructed corpus; not real-world validation.')


def pin_source_revision(args):
    """Resolve the source once so both ablations load identical base bytes."""
    requested = args.revision
    config = AutoConfig.from_pretrained(args.model, revision=requested,
                                       local_files_only=args.offline, trust_remote_code=False, token=False)
    if config.model_type != 'bert':
        raise ValueError('This experiment requires a BERT architecture.')
    if args.train_layers > config.num_hidden_layers:
        raise ValueError('train-layers exceeds available BERT layers')
    if not 8 <= args.max_length <= config.max_position_embeddings:
        raise ValueError('max-length must be between 8 and model position limit')
    resolved = getattr(config, '_commit_hash', None)
    if not Path(args.model).is_dir():
        if not resolved:
            raise ValueError('Cannot establish an immutable model revision; use a local snapshot.')
        args.revision = resolved
    return dict(requested_revision=requested, resolved_revision=resolved,
                source_kind='local_directory' if Path(args.model).is_dir() else 'hub_commit')


def run_experiment(args):
    rows = load_rows(args.data)
    corpus_audit = audit(args.data)
    for split, stats in corpus_audit['splits'].items():
        if set(stats['labels']) != set(LABELS):
            raise ValueError(f'all three labels required in {split}')
    if args.output.exists():
        raise ValueError('output already exists; use a new run directory to preserve prior evidence')
    device = get_device(args.device)
    source_identity = pin_source_revision(args)
    args.output.mkdir(parents=True)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    write_json(args.output / 'run_config.json', config | {'source_identity': source_identity})
    write_json(args.output / 'corpus_audit.json', corpus_audit)
    runtime = dict(python=platform.python_version(), platform=platform.platform(), device=str(device),
                   torch=torch.__version__, transformers=transformers.__version__, numpy=np.__version__)
    write_json(args.output / 'runtime.json', runtime)
    baseline = {name: lexical_baseline(rows, name == 'with_context') for name in ('with_context', 'without_context')}
    write_json(args.output / 'baseline.json', baseline)
    conditions, predictions = {}, {}
    for name in ('with_context', 'without_context'):
        conditions[name], predictions[name] = train_condition(args, rows, name, device)
    result = dict(status='completed', corpus_sha256=corpus_audit['sha256'], runtime=runtime,
                  baseline=baseline, bert=conditions,
                  contrastive={name: contrastive_summary(rows, pred) for name, pred in predictions.items()},
                  accuracy_delta_bootstrap=paired_bootstrap(predictions['with_context'], predictions['without_context'], args.seed))
    write_json(args.output / 'summary.json', result)
    return result


class InferenceSession:
    """One local checkpoint in memory; callers serialize shared-session access."""
    def __init__(self, checkpoint, device='auto'):
        self.device = get_device(device)
        set_seed(42)
        checkpoint = Path(checkpoint)
        self.metadata = json.loads((checkpoint / 'experiment.json').read_text(encoding='utf-8'))
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True, token=False, trust_remote_code=False)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            checkpoint, local_files_only=True, token=False, trust_remote_code=False).to(self.device).eval()

    def predict(self, instruction, context='', explain=False):
        with_context = self.metadata['condition'] == 'with_context'
        instruction, context = model_texts({'instruction': instruction, 'context': context}, with_context)
        context = context if with_context else None
        raw = self.tokenizer(instruction, context)
        if len(raw['input_ids']) > self.metadata['max_length']:
            raise ValueError('input exceeds training length; shorten instruction/context rather than silently truncating')

        def probabilities(text):
            inputs = self.tokenizer(text, context, truncation=True, max_length=self.metadata['max_length'], return_tensors='pt')
            with torch.no_grad():
                return self.model(**{k: v.to(self.device) for k, v in inputs.items()}).logits.softmax(-1)[0].cpu().numpy()

        probs = probabilities(instruction)
        label = int(probs.argmax())
        result = dict(prediction=LABELS[label], probabilities=dict(zip(LABELS, map(float, probs))),
                      warning='Experimental synthetic-corpus model. Scores are uncalibrated; a human must review the instruction.',
                      context_used=with_context, candidate_span=None)
        if explain and label != LABEL2ID['clear']:
            words = list(re.finditer(r'\S+', instruction))
            candidates = []
            for i in range(len(words)):
                start, end = words[i].start(), words[min(i + 1, len(words) - 1)].end()
                altered = instruction[:start] + '[MASK]' + instruction[end:]
                drop = float(probs[label] - probabilities(altered)[label])
                candidates.append((drop, start, end))
            if candidates:
                drop, start, end = max(candidates)
                if drop > 0:
                    result['candidate_span'] = dict(text=instruction[start:end], start=start, end=end,
                                                    score_drop=drop, method='two_word_occlusion',
                                                    caveat='Sensitivity cue, not a validated explanation or trained span detector.')
        return result


def predict(args):
    """Backward-compatible public CLI wrapper around a reusable local session."""
    return InferenceSession(args.checkpoint, args.device).predict(args.instruction, args.context, args.explain)
