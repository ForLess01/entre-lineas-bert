"""Local CLI; no hosted service, credentials or external inference API."""
import argparse
import json
import os
import sys
from pathlib import Path
from .data import audit

# Keep public model files local to this project; never use a login token.
os.environ.setdefault("HF_HOME", str(Path(__file__).resolve().parents[1] / ".cache/huggingface"))
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError('must be a positive integer')
    return number


def main():
    parser = argparse.ArgumentParser(description='Entre líneas: experimental Spanish BERT instruction auditor.')
    sub = parser.add_subparsers(dest='command', required=True)
    check = sub.add_parser('audit', help='Validate corpus and print split/provenance statistics.')
    check.add_argument('--data', type=Path, default=Path('data/corpus.jsonl'))
    train = sub.add_parser('train', help='Train baseline and paired BERT ablation; write a new run directory.')
    train.add_argument('--data', type=Path, default=Path('data/corpus.jsonl'))
    train.add_argument('--output', type=Path, required=True)
    train.add_argument('--model', default='dccuchile/bert-base-spanish-wwm-cased')
    train.add_argument('--revision', default='main', help='Hub revision; resolved commit is recorded.')
    train.add_argument('--offline', action='store_true', help='Use only locally cached model files.')
    train.add_argument('--epochs', type=positive_int, default=5)
    train.add_argument('--batch-size', type=positive_int, default=8)
    train.add_argument('--max-length', type=positive_int, default=128)
    train.add_argument('--train-layers', type=positive_int, default=2, help='Fine-tune final N encoder layers plus pooler/head.')
    train.add_argument('--learning-rate', type=float, default=5e-5)
    train.add_argument('--seed', type=int, default=42)
    train.add_argument('--device', choices=('auto', 'cpu', 'mps', 'cuda'), default='auto')
    infer = sub.add_parser('predict', help='Audit one instruction using a saved local context checkpoint.')
    infer.add_argument('--checkpoint', type=Path, default=Path('results/experiment/with_context/checkpoint'))
    infer.add_argument('--instruction', required=True)
    infer.add_argument('--context', default='')
    infer.add_argument('--device', choices=('auto', 'cpu', 'mps', 'cuda'), default='auto')
    infer.add_argument('--explain', action='store_true', help='Estimate a candidate span by word-occlusion sensitivity, not a causal explanation.')
    serve = sub.add_parser('serve', help='Run a local-only interactive research demo on 127.0.0.1 (not a production server).')
    serve.add_argument('--port', type=positive_int, default=8765, help='Loopback TCP port (1-65535); host is always 127.0.0.1.')
    serve.add_argument('--checkpoint', type=Path, default=Path('results/experiment/with_context/checkpoint'))
    serve.add_argument('--device', choices=('auto', 'cpu', 'mps', 'cuda'), default='cpu')
    args = parser.parse_args()
    try:
        if args.command == 'serve':
            from .demo import serve_demo
            if args.port > 65535:
                raise ValueError('port must be between 1 and 65535')
            serve_demo(args.checkpoint, args.port, args.device)
            return 0
        if args.command == 'audit':
            result = audit(args.data)
        elif args.command == 'train':
            if args.learning_rate <= 0:
                raise ValueError('learning-rate must be positive')
            from .ml import run_experiment
            result = run_experiment(args)
        else:
            if not args.instruction.strip():
                raise ValueError('instruction must not be empty')
            from .ml import predict
            result = predict(args)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (ValueError, OSError, RuntimeError, ImportError) as exc:
        print(f'Error: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
