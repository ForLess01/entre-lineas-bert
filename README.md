# Entre líneas

An experimental **Spanish BERT auditor of academic instructions**. It distinguishes `clear`, `ambiguous` and `incomplete` instructions and compares predictions with and without surrounding context.

**Scope:** this is a constructed-corpus research prototype, not a validated university assessment tool. It does not grade students, establish a teacher's intent, or guarantee that an instruction is unambiguous. Originality is in the proposed domain-specific experiment and contrastive corpus, not a claim that ambiguity detection is new.

## Local context workbench

After training or placing a local contextual checkpoint under `results/experiment/with_context/checkpoint/`, launch the local demo with:

```bash
python -m entre_lineas serve --port 8765
```

Open `http://127.0.0.1:8765` in your browser and press Ctrl-C in the terminal to stop the server. It uses the contextual checkpoint directly, not prerecorded predictions, and compares the same Spanish instruction under two contexts. No account, external inference API or upload is involved. This is a loopback-only educational demonstration, **not a production web service**. Do not tunnel it or expose it to a network. See `docs/DEMO.md` for API details and limitations.

## Scientific visual explanation

The revised report's figures are generated from the frozen experiment and document the BERT architecture, contextual contrast, scenario-family partition and measured behavior. `docs/FIGURES.md` records provenance and definitions. Conceptual model diagrams are not measured attention maps, and descriptive confidence diagnostics do not establish calibration or real-world educational effectiveness.

## Measured local result

The completed fixed run metadata, metrics, predictions and tokenizer configuration are stored in `results/experiment/summary.json` and its subdirectories: contextual BETO macro-F1 **0.9667**, instruction-only BETO **0.3941**, contextual TF-IDF **0.7994** on 60 constructed test examples from ten scenarios. These are not estimates of performance on authentic university assignments. The two contextual errors are preserved in the report and predictions. The example transcript deliberately retains one observed mistake.

Large binary weight files (`*.safetensors`, ~419 MB per checkpoint) are excluded from Git tracking via `.gitignore`. To obtain the local checkpoints for CLI or web-demo inference, run the reproduction commands below (~1 minute per condition on CPU).

## Quick start

Python 3.12 is recommended. All commands run from this directory.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m entre_lineas audit
python -m entre_lineas predict \
  --instruction 'Compare los dos modelos con una gráfica.' \
  --context 'Incluya una única gráfica conjunta con las curvas de ambos modelos.' \
  --explain
```

To reproduce training instead of using the delivered contextual checkpoint:

```bash
python scripts/download_model.py
python -m entre_lineas train --offline --output results/replication --device auto --revision c4d86612f51b4f46759c8390d1798c2febe71b93
python scripts/build_report.py --run results/replication
```

Use a new output folder, not the completed `results/experiment`. Rebuild the distributed corpus only for an intentional audit with `python scripts/build_corpus.py`; its expected hash is in the manifest. The compiled Spanish report is `report/informe_entre_lineas.pdf`.

The first full experiment needs public model downloads from Hugging Face and package downloads from PyPI; no API key or remote training is used. Expect GB-scale storage for packages and two complete checkpoints. Training adjusts the **last two BETO encoder layers, pooler and classification head**, not all pretrained parameters. There is no silent substitution with a different architecture or randomly initialized model when downloads fail. Run `--help` on any subcommand for supported options.

## Experiment

1. Validate IDs, input duplicates and scenario-group split isolation.
2. Fit a fixed TF-IDF + logistic-regression reference using train data only, in both input conditions.
3. Resolve the source revision once, then initialize both BERT conditions from that immutable pretrained BETO commit and the same random seed.
4. Select the best epoch by validation macro-F1 (tie: lower validation loss).
5. Evaluate each selected checkpoint once on the locked scenario-group test split.
6. Report accuracy, macro-F1, per-class metrics, confusion matrices, contrastive pair accuracy and group-bootstrap accuracy-difference interval.

Model input is **instruction + context** only. `rationale`, `correction`, `target_span`, labels and metadata never enter the tokenizer. The instruction-only condition removes context during both training and inference. A contrastive pair is counted correct only when *both* context-dependent labels are predicted correctly. Shared construction conventions remain a possible shortcut even with grouped splits.

## Output and reproducibility

`results/experiment/` is created exclusively for a new run; existing runs are never overwritten. It contains configuration, corpus SHA-256, package/device versions, resolved model revision, epoch histories, validation selection, test predictions, metrics and both checkpoints. A fixed seed is not a guarantee of bitwise reproducibility across CPU/MPS/CUDA. A single seed and a small constructed corpus cannot establish real-world effectiveness.

Public model files default to the project-local `.cache/huggingface`; authentication is explicitly disabled. Use `--offline` after the model is cached. Use `--revision <recorded-commit>` to pin the original model bytes for replication. Predictions load local checkpoints only. Overlong prediction inputs are rejected rather than silently shortened; training truncation counts are recorded.

`--explain` masks two-word windows and returns the window causing the largest positive drop in the predicted non-clear class probability. This is a **sensitivity cue**, not a causal explanation, gold-span prediction, or a trained correction generator. Softmax scores are uncalibrated. Corrections and rationales in the corpus are annotations for analysis, not generated outputs.

## Files

- `data/`: constructed scenarios, deterministic splits, annotation metadata and hash.
- `docs/`: labeling policy (`DATASET.md`), experimental protocol (`EXPERIMENT.md`), figure provenance (`FIGURES.md`) and local demo documentation (`DEMO.md`).
- `entre_lineas/`: corpus audit, training, evaluation, local CLI inference and local web workbench.
- `scripts/`: corpus builder, Hugging Face downloader, figure generator and LaTeX/PDF report builder.
- `tests/`: deterministic boundaries, figure/report integrity checks and offline miniature-model integration tests.
- `results/`: frozen experiment metrics, predictions, run configuration and CLI prediction logs (excluding binary model weights).
- `report/`: Spanish LaTeX report source, vector/PNG figures, embedded fonts and compiled PDF (`informe_entre_lineas.pdf`).

## Research basis

- Devlin et al. (2019), [BERT](https://aclanthology.org/N19-1423/).
- Cañete et al. (2020), [BETO model card and licensing caveat](https://huggingface.co/dccuchile/bert-base-spanish-wwm-cased).
- Ezzini et al. (2022), [TAPHSIR](https://arxiv.org/abs/2206.10227): prior ambiguity detection/resolution in software requirements. The present domain and experiment are a proposal, not proof of worldwide novelty.

The constructed corpus is AI-assisted, not independently human-annotated. Human annotation agreement and external university examples remain future validation requirements. Refer to the base model's own licensing notice before redistribution; the download is not evidence of unrestricted rights in its pretraining corpus.
