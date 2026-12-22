# Experimental protocol (specified before test evaluation)

**Question:** Does access to a supplied context improve a Spanish BERT classifier's distinction between clear, ambiguous and incomplete academic instructions on an explicitly constructed scenario-group split?

**Hypothesis, not an acceptance threshold:** context will improve macro-F1 and contrastive pair accuracy. Negative findings must be reported, not hidden by changing the test split, seed or labels.

## Fixed design

- Backbone: `dccuchile/bert-base-spanish-wwm-cased`; actual revision recorded by the loader.
- Labels: `clear=0`, `ambiguous=1`, `incomplete=2`.
- Input: `[CLS] instruction [SEP] context [SEP]`; instruction-only removes context.
- Same corpus split, seed 42, batch size 8, max length 128, AdamW at 0.00005, weight decay 0.01, gradient clipping 1.0.
- Five epochs; only final two encoder layers, pooler and classifier trainable. This is partial supervised fine-tuning, not BETO pretraining.
- Epoch selection: highest validation macro-F1, then lowest validation cross-entropy. No test checkpoint selection.
- Baseline: word unigram/bigram TF-IDF + logistic regression, fixed C=1, fit only on train data, two input conditions.

## Measures

Primary: macro-F1. Secondary: accuracy, classwise precision/recall/F1 and 3x3 confusion matrices. Contrastive: both-correct fraction among same-instruction pairs in the same scenario with different labels under different contexts. Descriptive uncertainty: 2,000 paired bootstrap resamples of test scenario groups for the accuracy delta; no independence claim between constructed variants and no correction for hyperparameter search (none authorized).

Instruction-only deterministic oracle accuracy groups identical instruction strings, chooses the most frequent gold label in each group and divides the total by test size. This ceiling demonstrates ambiguity of the input representation, not BERT's actual performance and not a target to tune against.

## Threats to validity

AI-assisted construction is not independent human ground truth. Label boundaries can be subjective. Shared language patterns can create shortcuts; group splits prevent exact scenario leakage but do not remove all template leakage. Small test size and one training seed give weak uncertainty estimates. Domain transfer and real-world usefulness are not established. Constructed corrections are available for qualitative inspection but are never used as model inputs. Attribution quality is not measured because the optional masking cue is not a supervised span detector.

## Failure policy

If model/package downloads are unavailable, preserve code and logs and mark full BETO training/evaluation **NOT EXECUTED**. Do not replace BETO with a randomly initialized small BERT and describe its scores as pretrained BETO results. A tiny offline BERT can test software plumbing only and must be labeled as such. An incomplete run directory is evidence of an attempted run, not a completed experiment.
