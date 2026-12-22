# Constructed corpus for contextual instruction auditing

**This is a controlled, AI-assisted Spanish corpus, not a collection of authentic university assignments.** It supports an initial experiment on how context resolves an instruction's referent or operational criterion. It cannot establish performance on real students, institutions, or unrestricted academic language.

## Rebuild and check

From the project root, using Python 3.11 or newer (no third-party dependencies needed):

```sh
python3 scripts/build_corpus.py
python3 -m unittest discover -s tests -p test_corpus.py
```

To avoid changing the distributed data during inspection:

```sh
python3 scripts/build_corpus.py --scenarios data/scenarios.json --output-dir /tmp/entre-lineas-rebuild
```

The builder prints the number of examples and SHA-256. The manifest records both the generated corpus hash and the authored scenario source hash.

## What one example means

The model receives **only `instruction` and optionally `context`**. `label` is the supervised target, not an input. IDs, split assignments, spans, rationales, corrections, provenance, and categories are audit metadata and must never enter model features.

| Field | Meaning |
|---|---|
| `id`, `group_id` | Unique example and its original scenario family |
| `split` | Fixed `train`, `validation`, or `test` partition |
| `instruction`, `context` | Spanish text available to the model |
| `label` | `clear` = 0, `ambiguous` = 1, `incomplete` = 2 |
| `category` | Construction category; not a validated linguistic taxonomy |
| `target_span` | Candidate reference/criterion in the instruction, empty for clear examples |
| `rationale` | Constructed annotation rationale, not a model explanation |
| `correction` | One explicit rewrite of the intended clear reading |
| `provenance` | Always `constructed_ai_assisted` |

`data/scenarios.json` contains 60 authored source scenarios. The builder expands each into six examples: two ambiguous-context variants, two incomplete-context variants, one context-resolved version, and one explicit self-contained correction. The second ambiguous and incomplete variants add an irrelevant logistical sentence. They test robustness to irrelevant additions; they are **not independent observations**.

There are 360 examples: 120 per class. A seeded shuffle of sorted scenario IDs (`random.Random(42)`) assigns 40 entire families to training, 10 to validation, and 10 to test. This yields 240/60/60 examples and 80/20/20 examples per class. All six variants of an original scenario stay in the same partition.

## Annotation policy

The policy deliberately focuses on **contextual referent/criterion selection**, a narrower construct than all forms of linguistic ambiguity.

1. **Ambiguous:** the instruction plus supplied context actively licenses at least two materially different readings of the required referent, criterion, scope, or procedure, and does not select one. The rationale names the competing readings.
2. **Incomplete:** executing the named operation requires a referent or criterion, but the supplied context does not supply that essential information. There need not be an explicit set of competing candidates. An unspecified optional implementation detail is not enough.
3. **Clear:** the context selects the required interpretation, or the instruction itself explicitly supplies it. This label is relative to the targeted referent/criterion, not a certificate that the full assignment is executable. For example, a comparison task may still rely on measurement data supplied elsewhere. Clear does not mean that every possible logistical detail is specified, or that the instruction is pedagogically ideal.

When explicit competing readings exist, `ambiguous` takes precedence over `incomplete`. This operational distinction is a construction rule, **not an objective or universally accepted boundary**: a human annotator may reasonably treat some missing referents as ambiguous. That limitation must appear in any interpretation of the results.

### Contrast example (S001)

Instruction: **“Revise los archivos y corrija el documento indicado.”**

| Context | Label under this policy |
|---|---|
| The worksheet indicates both the report and appendix as documents awaiting correction | Ambiguous: two context-supplied documents satisfy `el documento indicado` |
| Review will occur in pairs during a writing workshop | Incomplete: the logistical context does not identify the correction target |
| Only the report must be corrected; the appendix is supporting material | Clear: the context fixes the target |

Self-contained correction: **“Revise los archivos y corrija únicamente los errores de redacción del informe.”**

The literal instruction is identical across context conditions, so an instruction-only classifier cannot distinguish all targets by design. This is an intentionally controlled contrast, not a naturally occurring class distribution.

## Construction categories

The 60 families cover contextual reference, scope/distribution, comparison references, coordination, format/quantity, timing, evaluation criteria, and referential identity. These are construction tags. A timing example can also be a referential-identity problem; categories are not mutually exclusive linguistic diagnoses.

The examples span data analysis, writing, fieldwork, prototyping, experimental measurement, bibliography, presentations, and collaborative work. They do not name actual students or claim endorsement by a university.

## Leakage controls and remaining threats

**Controlled:** scenario families never cross partitions; exact `(instruction, context)` pairs and IDs are unique; metadata is excluded from model input; all classes are present in every partition; rebuilds are deterministic. Fit vocabularies and classifier parameters on training data only, select checkpoints on validation only, and reserve test for final reporting.

**Not controlled:** families share construction style, contrast logic, logistical additions, and similar phrases such as explicit context resolution. The model may learn these synthetic artifacts instead of genuine ambiguity. Group splitting reduces near-duplicate leakage but does not remove these shared templates or guarantee out-of-distribution generalization. A strong lexical baseline would be evidence that the task admits shallow shortcuts, not a reason to hide its result.

Report test uncertainty at the **scenario** level if estimating intervals: six variants are correlated. Do not present 60 test examples as 60 independent academic situations; they represent ten held-out scenario families. A single seed has training and split uncertainty that is not measured by one run.

## Human-validation status and next step

No independent annotator, inter-annotator agreement, external test corpus, or real classroom trial has been used. The source scenarios and annotations were authored with AI assistance and structurally checked; structural tests do not validate annotation semantics.

Before deployment or claims of educational usefulness, obtain permitted authentic assignments, define a broader annotation manual with instructors and students, use at least two independent annotators, adjudicate disagreements, and evaluate on held-out institutions or courses. Do not grade students or accuse teachers of writing defective assignments based on prototype predictions.

The candidate spans and corrections are reference annotations. They are not automatically available for an unseen input and must not be presented as generated BERT explanations. Any token-occlusion demonstration is model sensitivity, not proof of causal interpretation or an assessed span detector.

## Bounded annotation correction (version 1.1)

A manual spot check found that the original S001 instruction itself named both report and appendix before an ambiguous pronoun. Calling that instruction incomplete under irrelevant context conflicted with the policy that explicit competing readings take precedence. The same defect affected the first eight source scenarios. Their shared instructions now request an unresolved referent without enumerating the competing candidates; the candidates occur in ambiguous contexts, and only the clear context selects a target. These eight families are tagged `contextual_reference`, not presented as a collection of intrinsic syntactic anaphora ambiguities.

All 60 scenario instructions were reviewed for this same candidate-enumeration defect. The remaining families did not enumerate both competing choices in the instruction. Two nearby wording issues were also corrected: S030 now uses the neutral term `criterio de combinación` instead of the mathematically suggestive `criterio de unión`; S038 now presents two conflicting language requirements without implying that one merely permits a language while the other requires it. Group IDs, split membership, example IDs and class counts are unchanged. Rebuilding updates both hashes in the manifest.

The S001 regression fixture asserts the corrected text and the location of its candidates across contexts. It guards this concrete construction error, not the semantic correctness of all annotations. No independent human validation was added by this correction. Remaining uncertainty concerns the stipulated ambiguity/incompleteness boundary, conflicts between equally ranked instructions being treated as competing readings, and the target-relative meaning of `clear`.
