'use strict';
const $ = (id) => document.getElementById(id);
const fields = ['instruction', 'context-a', 'context-b', 'compare', 'explain'];
const labels = ['clear', 'ambiguous', 'incomplete'];
let details = null;
let examples = [];
let pending = false;
let generation = 0;
let controller = null;
let lastResults = null;
function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}
function validInstruction(showError = false) {
  const valid = $('instruction').value.trim().length > 0;
  $('instruction-error').hidden = valid || !showError;
  $('instruction').setAttribute('aria-invalid', String(!valid && showError));
  return valid;
}
function updateControls() {
  $('analyze').disabled = pending || !details || !validInstruction();
  $('analyze').firstChild.textContent = pending ? 'Analyzing locally… ' : $('compare').checked ? 'Analyze contexts ' : 'Analyze instruction ';
  for (const id of fields) $(id).disabled = pending;
  $('example-select').disabled = pending || !examples.length;
  $('load-example').disabled = pending || !$('example-select').value;
  $('reset').disabled = pending;
  $('copy-results').disabled = pending || !lastResults;
  $('contexts').classList.toggle('single', !$('compare').checked);
  $('context-b').disabled = pending || !$('compare').checked;
  $('instruction-count').textContent = `${$('instruction').value.length.toLocaleString('en-US')} / 2,000`;
}
function clearReferences() {
  for (const id of ['reference-a', 'reference-b']) { $(id).hidden = true; $(id).textContent = ''; }
  $('example-note').textContent = 'Or write your own Spanish instruction below.';
}
function invalidate(message = 'Inputs changed. Run the model again to update the reading.') {
  generation += 1;
  if (controller) controller.abort();
  controller = null;
  pending = false;
  lastResults = null;
  $('results').replaceChildren();
  $('reading-empty').hidden = false;
  $('analysis-status').textContent = message;
  $('analysis-status').className = 'analysis-status';
}
function probabilityRow(name, value, className = '') {
  const row = element('div', `probability ${className}`);
  const heading = element('div', 'probability-label');
  heading.append(element('span', '', name), element('span', '', `${(value * 100).toFixed(2)}%`));
  const bar = element('progress');
  bar.max = 1; bar.value = value; bar.dataset.label = name;
  bar.setAttribute('aria-label', `${name}: ${(value * 100).toFixed(2)} percent uncalibrated score`);
  row.append(heading, bar);
  return row;
}
function renderResult(item) {
  const block = element('section', 'result');
  const heading = element('div', 'result-head');
  heading.append(element('h3', '', `Context ${item.context}`));
  if (item.error) {
    block.append(heading, element('p', 'field-error', item.error));
    return block;
  }
  const value = item.result;
  const prediction = element('strong', 'prediction', value.prediction);
  prediction.dataset.label = value.prediction;
  heading.append(prediction); block.append(heading);
  for (const name of labels) block.append(probabilityRow(name, Number(value.probabilities[name])));
  block.append(element('p', 'result-footnote', 'Uncalibrated scores · Human review required'));
  if (value.candidate_span) {
    const cue = element('div', 'sensitivity');
    cue.append(element('strong', '', 'Sensitivity cue, not an explanation'), element('span', '', `“${value.candidate_span.text}”`));
    cue.append(element('p', '', `Score change under masking: ${Number(value.candidate_span.score_drop).toExponential(2)}. A tiny change does not support a reliable interpretation.`));
    block.append(cue);
  }
  return block;
}
function renderMetrics(metrics) {
  const container = $('experiment-bars');
  container.replaceChildren();
  if (!metrics) { container.append(element('p', 'hint', 'Recorded metrics are unavailable. Interactive inference can still be used; no evaluation score is being substituted.')); return; }
  const rows = [['BETO with context', metrics.with_context], ['BETO instruction only', metrics.without_context], ['TF-IDF with context', metrics.lexical]];
  for (const [name, value] of rows) {
    const row = element('div', `experiment-row ${name.startsWith('TF-IDF') ? 'reference-bar' : ''}`);
    const heading = element('div', 'probability-label');
    heading.append(element('span', '', name), element('strong', '', Number(value).toFixed(3)));
    const bar = element('progress'); bar.max = 1; bar.value = Number(value); bar.setAttribute('aria-label', `${name}: macro-F1 ${Number(value).toFixed(3)}`);
    row.append(heading, bar); container.append(row);
  }
  container.append(element('p', 'hint', 'Macro-F1 · Fixed held-out scenario split · Not external validation'));
}
async function connect() {
  $('retry').disabled = true;
  $('model-status').textContent = 'Loading local model details…';
  try {
    const response = await fetch('/api/status', {cache: 'no-store'});
    if (!response.ok) throw new Error('Local service unavailable');
    details = await response.json();
    if (!details.model_ready) throw new Error('Checkpoint not ready');
    examples = details.examples || [];
    $('example-select').replaceChildren(element('option', '', 'Choose an example…'));
    $('example-select').firstChild.value = '';
    examples.forEach((example, index) => { const option = element('option', '', `${example.title} · ${example.id}`); option.value = String(index); $('example-select').append(option); });
    $('connection-error').hidden = true;
    $('model-status').textContent = `Local contextual checkpoint ready · ${details.max_length} tokens per pair · No submitted text is saved`;
    renderMetrics(details.metrics);
  } catch (error) {
    details = null;
    $('connection-error').hidden = false;
    $('model-status').textContent = 'Local service unavailable. Retry after starting the project server.';
    $('experiment-bars').replaceChildren(element('p', 'hint', 'Recorded metrics could not be loaded. No score is shown without its source.'));
  } finally { $('retry').disabled = false; updateControls(); }
}
for (const id of fields) {
  $(id).addEventListener('input', () => { invalidate(); clearReferences(); updateControls(); });
}
$('instruction').addEventListener('blur', () => validInstruction(true));
$('example-select').addEventListener('change', updateControls);
$('load-example').addEventListener('click', () => {
  const example = examples[Number($('example-select').value)];
  if (!example || pending) return;
  invalidate('Example loaded. Run the model to compare its actual predictions.');
  $('instruction').value = example.instruction; $('context-a').value = example.context_a; $('context-b').value = example.context_b; $('compare').checked = true;
  $('example-note').textContent = example.note;
  for (const [id, label] of [['reference-a', example.reference_a], ['reference-b', example.reference_b]]) { $(id).textContent = `Constructed reference: ${label}. This is an annotation, not a model prediction.`; $(id).hidden = false; }
  updateControls();
});
$('analysis-form').addEventListener('submit', async (event) => {
  event.preventDefault();
  if (pending || !details || !validInstruction(true)) return;
  generation += 1;
  const ticket = generation;
  const requestController = new AbortController();
  controller = requestController;
  let timedOut = false;
  const timeout = window.setTimeout(() => { timedOut = true; requestController.abort(); }, 60000);
  const payload = {instruction: $('instruction').value, context_a: $('context-a').value, explain: $('explain').checked};
  if ($('compare').checked) payload.context_b = $('context-b').value;
  pending = true; lastResults = null; updateControls();
  $('reading-empty').hidden = true; $('results').replaceChildren();
  $('analysis-status').className = 'analysis-status';
  $('analysis-status').textContent = 'Running the trained local BERT. No cloud request is made.';
  try {
    const response = await fetch('/api/analyze', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload), signal: requestController.signal});
    const value = await response.json();
    if (ticket !== generation) return;
    if (!response.ok) throw new Error(value.error || 'The local analysis failed. Retry.');
    lastResults = value;
    $('results').replaceChildren(...value.results.map(renderResult));
    $('analysis-status').textContent = value.partial ? 'Partial result. One context could not be analyzed; the available prediction is preserved.' : 'Analysis complete. Review the scores and the supplied context together.';
    if (value.results.length === 2 && value.results.every(item => item.result)) {
      $('analysis-status').textContent += value.results[0].result.prediction === value.results[1].result.prediction ? ' The predicted class did not change.' : ' The predicted class changed with the context.';
    }
  } catch (error) {
    if (ticket !== generation) return;
    $('analysis-status').className = 'analysis-status error';
    $('analysis-status').textContent = timedOut ? 'Local inference took too long. Your text is preserved; retry or disable the sensitivity cue.' : (error.message || 'The local service could not be reached. Keep your input and retry.');
    $('reading-empty').hidden = false;
  } finally {
    window.clearTimeout(timeout);
    if (ticket === generation) { pending = false; controller = null; updateControls(); }
  }
});
$('reset').addEventListener('click', () => {
  if (pending) return;
  $('analysis-form').reset(); clearReferences();
  $('example-select').value = ''; invalidate('');
  validInstruction(false); updateControls(); $('instruction').focus();
});
$('copy-results').addEventListener('click', async () => {
  if (!lastResults || pending) return;
  try { await navigator.clipboard.writeText(JSON.stringify(lastResults, null, 2)); $('analysis-status').textContent = 'Prediction JSON copied. It includes uncalibrated scores, not a human verdict.'; }
  catch { $('analysis-status').textContent = 'Clipboard access was unavailable. The results are still visible.'; }
});
$('retry').addEventListener('click', connect);
updateControls(); connect();
