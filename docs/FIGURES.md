# Rebuild the scientific visual evidence

The current report uses **eight numbered figures**, each available as editable vector PDF/SVG and a 200-dpi PNG preview under `report/assets/`. They explain the controlled experiment; they do not add new training, authentic assignments, human labels, or measured attention maps.

## Quick path

```bash
MPLCONFIGDIR=/tmp/entre-lineas-mpl .venv/bin/python scripts/build_figures.py
MPLCONFIGDIR=/tmp/entre-lineas-mpl .venv/bin/python scripts/build_report.py
.venv/bin/python -m unittest discover -s tests -p test_figures.py -v
.venv/bin/python -m unittest discover -s tests -p test_report.py -v
```

Use an external temporary directory for non-mutating inspection:

```bash
.venv/bin/python scripts/build_figures.py --output-dir /tmp/entre-lineas-figure-review
```

The report builder still rejects absent measured results unless `--allow-partial` is explicit. Completed results must use actual BETO, the same immutable source revision in both conditions, and the distributed corpus SHA-256. The figure generator independently recomputes accuracy, macro-F1 and confusion matrices from the stored test predictions and refuses disagreement with the summary.

## Figure inventory

| Stem | Purpose | Evidence source |
|---|---|---|
| `context_storyboard` | Same instruction under three reference contexts | Constructed S001 rows; not claimed to be model predictions |
| `bert_architecture` | Token/position/segment embeddings, twelve encoder layers, frozen/trainable boundary and classifier | Actual checkpoint configuration and recorded train-layer count; conceptual schematic, not measured attention |
| `group_split` | Keep six variants of each family together across train/validation/test | Corpus IDs, split and label fields |
| `model_comparison` | Four-condition accuracy and macro-F1 | Frozen experiment summary |
| `confusion_matrices` | Counts plus within-class percentages, identical scales and readable dark-cell text | Recomputed test predictions |
| `learning_curves` | Training loss and validation macro-F1, selected epochs marked | Actual epoch histories and validation-selected checkpoint metadata |
| `scenario_diagnostic` | Six correlated variants per held-out family; locate concentrated failures | Test predictions joined to scenario IDs |
| `confidence_diagnostic` | Fixed-bin reliability and confidence histogram, including mistakes | Stored contextual class probabilities; no calibration training |

Figure numbering and explanatory captions are in the Spanish LaTeX source (`report/informe.tex` and `report/results_section.tex`).

## Definitions and limits

- **Multiclass Brier:** `mean_i(sum_k((p_ik - y_ik)**2))`, with one-hot targets. It is not divided by the three classes.
- **Descriptive ECE:** five fixed maximum-probability bins `[j/5,(j+1)/5)`, final bin including 1; `sum_b(n_b/N * abs(accuracy_b - mean_max_probability_b))`. Empty bins contribute zero and are omitted from the scatter; nonempty point sizes/counts are shown.
- The histogram uses ten fixed intervals. These are descriptive views of sixty constructed examples from ten scenarios, not a population calibration study.
- Small ECE does not imply high classification accuracy. No softmax confidence threshold is advertised as safe, and no scores are recalibrated.
- The only reported uncertainty interval is the existing paired scenario-bootstrap **accuracy difference**. No F1 confidence interval or synthetic error bar is invented.
- The instruction-only oracle accuracy ceiling of 0.5 is imposed by the corpus construction. The ablation cannot by itself establish unrestricted contextual reasoning.
- The two contextual errors and the very weak masking sensitivity example remain visible. A masking window is not a trained explanation or a validated span detector.

## Provenance and portability

`report/assets/manifest.json` records source hashes, generated-asset hashes, actual architecture metadata and computed diagnostics. `diagnostics.json` contains the full per-example/per-group descriptive calculations. Generation checks that source hashes remain unchanged. The saved `model_config.json` is a small copy of the real checkpoint configuration, not weights; it permits figure rebuilds in a lightweight source/report package without a model checkpoint.

PDF fonts are embedded. SVG keeps text editable; editors may need the supplied Montserrat files from `report/fonts/` to preserve appearance. PNG is a preview, not the source of the diagrams.

## Verification

Unit tests (`tests/test_figures.py` and `tests/test_report.py`) verify metric formulas, probability/reference validation, group counts, report guards and three-format rendering. The report is compiled twice with XeLaTeX and audited for layout bounds and LaTeX warnings.
