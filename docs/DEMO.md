# Local context-comparison workbench

The demo runs **real inference** from the delivered contextual BETO checkpoint. It does not replay saved predictions, call a cloud API, or save submitted text. The same instruction is evaluated under context A and, optionally, context B.

## Run

From the project root, after installing the existing requirements and obtaining the trained contextual checkpoint:

```bash
.venv/bin/python -m entre_lineas serve --port 8765
```

Open `http://127.0.0.1:8765` in a browser. The command does not open a browser automatically. Stop it with Ctrl+C. The server binds **only** `127.0.0.1`; there is no `--host` override. Do not expose it through a tunnel, port forward, proxy or public deployment. Python's [`http.server` documentation](https://docs.python.org/3/library/http.server.html) explicitly warns that it is not a production server.

The checkpoint defaults to `results/experiment/with_context/checkpoint`. Use `--checkpoint` for another **contextual** checkpoint and `--device cpu|auto|mps|cuda` for a supported device. Inference remains local-only. The lightweight source package does not contain trained weights and needs the contextual checkpoint before this command can run.

## Read the interface correctly

1. Enter a Spanish instruction, or explicitly load a constructed held-out example.
2. Add context A and optionally a contrasting context B. The instruction stays fixed.
3. Select **Analyze contexts**. The service uses the cached model, not precomputed example labels.
4. Inspect all three uncalibrated scores and the human-review warning. Annotated reference labels under the example inputs are construction metadata, **not** the model's predictions.

The observed failure example is deliberately included. A high score can accompany a wrong prediction. The measured macro-F1 panel describes only the fixed 60-example, ten-scenario constructed test split. It does not establish educational usefulness or independent human agreement.

The optional two-word masking cue is a sensitivity estimate, not a validated linguistic explanation. It can be absent for a predicted clear instruction or when no positive score drop is found. Weak score changes are shown in scientific notation, not rounded to a misleading zero.

## API and implementation boundary

- `GET /api/status`: model readiness/length limit, optional recorded metrics and constructed example inputs/reference annotations. Missing optional artifacts are a partial information state, not a fabricated metric. Recorded metrics are shown only when their contextual model metadata matches the loaded checkpoint; another checkpoint never silently borrows the original evaluation scores.
- `POST /api/analyze`: JSON fields `instruction` (required string), `context_a` (optional string, default empty), `context_b` (optional string or null; omitted/null means one context), `explain` (optional Boolean).
- Response: `results`, containing context A/B's unchanged public prediction object or a bounded error; `partial` indicates that one context failed while another succeeded.
- Limits: 16 KB request body; instruction at most 2,000 characters, each context at most 4,000. The model's recorded token limit (128 in the delivered checkpoint) is independently enforced: overlong token sequences are rejected rather than silently truncated.

`InferenceSession` in `entre_lineas/ml.py` owns loading, tokenization, model execution and sensitivity analysis. The existing public `predict(args)` wrapper delegates to this session and preserves its output contract. The demo handler does not implement a second classifier. A single nonblocking lock serializes shared-model requests; competing requests receive HTTP503 instead of running the model concurrently. Browser edits invalidate old results; controls are disabled during normal pending work and stale responses cannot replace a newer reading.

## Local safety constraints

The server enforces loopback Host and same-origin Origin allowlists, exact static asset routes, JSON/schema/body constraints, finite read timeouts and CSP/nosniff/referrer headers. It does not serve arbitrary filesystem paths, model weights, cached data or source files. User text is rendered with DOM `textContent`, never input-dependent HTML. No request-body/path logging or text persistence is enabled. These bounds do not turn the stdlib server into an Internet-facing production service.

## Verification

Unit tests exercise the real HTTP handler (`tests/test_demo.py`) and verify security headers, request schemas, partial/busy states, private-path rejection, and cache reuse with a miniature BERT fixture. End-to-end loopback checks confirm `/api/status` and `/api/analyze` serve live predictions from the trained contextual BETO checkpoint.

Browser test hooks: `data-testid="instruction"`, `context-a`, `context-b`, `compare`, `analyze`, `status`, `results`.
