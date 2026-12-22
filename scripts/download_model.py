"""Download public BETO weights to the project cache; no login or remote code."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('HF_HOME', str(ROOT / '.cache/huggingface'))
os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY', '1')
from huggingface_hub import snapshot_download

if __name__ == '__main__':
    folder = snapshot_download(
        repo_id='dccuchile/bert-base-spanish-wwm-cased', token=False,
        allow_patterns=['config.json', 'model.safetensors', 'pytorch_model.bin',
                        'vocab.txt', 'tokenizer.json', 'tokenizer_config.json',
                        'special_tokens_map.json', 'added_tokens.json'])
    print(f'Public model ready in project cache: {folder}')
