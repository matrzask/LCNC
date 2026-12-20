'use strict';
const $ = id => document.getElementById(id);
const limits = document.querySelector('main').dataset;
const categories = ['explicit', 'inferred', 'exploratory'];
let result, busy = false, nextId = 1;

function element(tag, text, parent) {
  const node = document.createElement(tag);
  if (text !== null) node.textContent = text;
  if (parent) parent.append(node);
  return node;
}
function fragments() { return $('prompt').value.split(/\r?\n/).map(x => x.trim()).filter(Boolean); }
function rubric() {
  return Array.from($('criteria').children, card => Object.fromEntries(
    Array.from(card.querySelectorAll('[data-key]'), input => [input.dataset.key, input.value.trim()])));
}
function sync() {
  const cloud = $('provider').value === 'openai';
  $('cloud-note').hidden = !cloud;
  $('model-field').hidden = cloud;
  const n = fragments().length, c = rubric().length;
  const valid = n > 0 && n <= Number(limits.maxFragments);
  const count = valid ? 2 ** n : 0;
  $('estimate').textContent = valid ? `${count} generations + ${count * c} judgments (includes the empty prompt).` : `Enter 1–${limits.maxFragments} prompt fragments.`;
  $('run').disabled = busy || !valid || !c;
  $('suggest').disabled = busy || !valid;
  $('add').disabled = busy || c >= Number(limits.maxCriteria);
  $('example').disabled = busy;
  for (const id of ['domain', 'provider', 'model', 'prompt', 'import']) $(id).disabled = busy;
  $('criteria').querySelectorAll('fieldset').forEach(node => { node.disabled = busy; });
}
function addCriterion(data = {}) {
  if (rubric().length >= Number(limits.maxCriteria)) return;
  const card = element('fieldset', null, $('criteria'));
  card.className = 'criterion';
  element('legend', 'Criterion', card);
  const existing = new Set(rubric().filter(c => c.id).map(c => c.id));
  while (existing.has(`C${nextId}`)) nextId++;
  for (const [key, title] of Object.entries({id: 'ID', description: 'Description', satisfied_when: 'Satisfied when', not_satisfied_when: 'Not satisfied when', category: 'Category'})) {
    const label = element('label', title, card);
    const input = element(key === 'category' ? 'select' : 'input', null, label);
    input.dataset.key = key;
    if (key === 'category') for (const category of categories) element('option', category, input).value = category;
    input.value = data[key] ?? (key === 'id' ? `C${nextId++}` : key === 'category' ? 'explicit' : '');
  }
  const remove = element('button', 'Remove criterion', card);
  remove.className = 'secondary';
  remove.onclick = () => { card.remove(); sync(); };
  sync();
}
function replaceRubric(items) {
  if (!Array.isArray(items) || !items.length || items.length > Number(limits.maxCriteria) || items.some(item =>
    !item || !['id', 'description', 'satisfied_when', 'not_satisfied_when'].every(k => typeof item[k] === 'string') || !categories.includes(item.category))) {
    throw new Error(`Expected 1–${limits.maxCriteria} criteria with ID, description, both conditions, and category.`);
  }
  $('criteria').replaceChildren();
  for (const item of items) addCriterion(item);
}
function setStatus(text, error = false) {
  $('status').textContent = text;
  $('status').classList.toggle('error', error);
}
async function api(url, data) {
  const response = await fetch(url, data ? {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(data)} : undefined);
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(body.error || `Request failed (${response.status}).`);
  return body;
}
function showDetail(row, fragment) {
  const panel = $('detail');
  panel.hidden = false;
  panel.replaceChildren();
  element('h3', `${row.criterion.id} · ${row.criterion.description}`, panel);
  element('p', `${fragment.id}: ${fragment.text}`, panel);
  element('p', `Satisfied when: ${row.criterion.satisfied_when}`, panel);
  element('p', `Not satisfied when: ${row.criterion.not_satisfied_when}`, panel);
  const coverage = row.coverage?.[fragment.id]?.[row.criterion.id];
  if (coverage) {
    const judged = 2 ** result.run.fragments.length - row.missing_or_uncertain.length;
    element('p', `${judged}/${2 ** result.run.fragments.length} conclusive judgments. ${coverage.observed_pairs}/${coverage.total_pairs} usable comparisons for ${fragment.id} (${Math.round(coverage.observed_weight * 100)}% of Shapley weight).`, panel);
    element('p', coverage.observed_pairs ? 'Partial estimate: only comparisons with two conclusive verdicts count. Fragments may use different comparisons.' : 'No score: there are no comparisons with two conclusive verdicts for this fragment.', panel);
  }
  const artifacts = [...result.run.coalitions];
  for (const {fragment_ids} of row.missing_or_uncertain) {
    if (!artifacts.some(a => a.fragment_ids.length === fragment_ids.length && fragment_ids.every(id => a.fragment_ids.includes(id)))) {
      artifacts.push({fragment_ids});
    }
  }
  for (const artifact of artifacts) {
    const ids = artifact.fragment_ids;
    const judgment = result.evaluation.judgments.find(j => j.criterion_id === row.criterion.id && j.fragment_ids.length === ids.length && ids.every(id => j.fragment_ids.includes(id)));
    const entry = element('details', null, panel);
    const label = ids.length ? ids.join(' + ') : 'Empty prompt · baseline';
    element('summary', `${label}: ${judgment?.verdict?.replaceAll('_', ' ') ?? 'missing'}`, entry);
    if (judgment?.reason) element('p', judgment.reason, entry);
    if (judgment?.error) element('p', `${judgment.error.type}: ${judgment.error.message}`, entry);
    for (const evidence of judgment?.evidence ?? []) element('blockquote', String(evidence), entry);
    const output = artifact.parsed_output ?? artifact.raw_responses;
    if (output != null) element('pre', JSON.stringify(output, null, 2), entry);
    else element('p', 'No saved artifact.', entry);
  }
}
function showResults(bundle, metrics, elapsed) {
  result = {...bundle, ...(metrics ? {metrics} : {}), ...(elapsed == null ? {} : {elapsed_seconds: elapsed})};
  $('export').hidden = false;
  $('detail').hidden = true;
  const output = $('output');
  output.replaceChildren();
  const rows = result.attribution.results;
  const complete = rows.filter(row => row.complete).length;
  const verdicts = Object.values(result.evaluation.judgments).filter(j => j.verdict === 'satisfied').length;
  const usage = metrics ? ` · ${metrics.request_count} API requests · estimated $${metrics.estimated_usd.toFixed(5)}` : '';
  element('p', `${result.run.model} · ${complete}/${rows.length} complete criteria · ${verdicts} satisfied judgments${elapsed == null ? '' : ` · ${elapsed.toFixed(1)} s`}${usage}`, output).className = 'hint';
  const wrap = element('div', null, output);
  wrap.className = 'table-wrap';
  const table = element('table', null, wrap);
  const head = element('tr', null, element('thead', null, table));
  element('th', 'Criterion', head).scope = 'col';
  for (const f of result.run.fragments) element('th', f.id, head).scope = 'col';
  const body = element('tbody', null, table);
  for (const row of rows) {
    const tr = element('tr', null, body);
    element('th', row.criterion.description, tr).scope = 'row';
    for (const f of result.run.fragments) {
      const value = row.attribution?.[f.id]?.[row.criterion.id];
      const displayed = value == null ? '—' : value === 0 ? '0' : `${value > 0 ? '+' : ''}${value.toFixed(3)}`;
      const partial = value != null && !row.complete;
      const cell = element('button', `${displayed}${partial ? ' ?' : ''}`, element('td', null, tr));
      cell.dataset.sign = value == null ? 'missing' : value > 0 ? 'positive' : value < 0 ? 'negative' : 'zero';
      const label = value == null ? 'no usable comparisons' : `${displayed}${partial ? ' (partial estimate)' : ''}`;
      cell.setAttribute('aria-label', `${row.criterion.id} ${f.id}: ${label}. Inspect judgments.`);
      cell.onclick = () => showDetail(row, f);
    }
  }
  element('p', '? means a partial estimate based on conclusive comparisons. — means no usable comparisons, not zero. Select a cell to inspect judgments and coverage.', output).className = 'hint';
}
async function start(kind) {
  const criteria = rubric();
  if (kind === 'run' && (criteria.some(c => Object.values(c).some(v => !v)) || new Set(criteria.map(c => c.id)).size !== criteria.length)) {
    setStatus('Complete all criterion fields and use unique IDs.', true);
    return;
  }
  if (kind === 'criteria' && criteria.length && !confirm('Replace the current rubric with model suggestions?')) return;
  busy = true;
  sync();
  setStatus('Submitting…');
  const progress = $('progress');
  progress.hidden = false;
  progress.removeAttribute('value');
  try {
    const job = await api('/api/jobs', {kind, domain: $('domain').value, provider: $('provider').value, model: $('model').value,
      fragments: fragments(), criteria});
    while (true) {
      const state = await api(`/api/jobs/${job.id}`);
      if (state.phase === 'failed') throw new Error(state.error);
      if (state.phase === 'complete') {
        if (kind === 'criteria') {
          replaceRubric(state.criteria);
          setStatus(`Suggestions ready to edit.${state.metrics ? ` Estimated $${state.metrics.estimated_usd.toFixed(5)}.` : ''}`);
        } else {
          showResults(state.result, state.metrics, state.elapsed_seconds);
          setStatus('Run complete.');
        }
        break;
      }
      if (state.total) {
        progress.max = state.total;
        progress.value = state.done;
      } else progress.removeAttribute('value');
      setStatus(`${state.phase[0].toUpperCase()}${state.phase.slice(1)}${state.total ? ` ${state.done}/${state.total}` : '…'}`);
      await new Promise(resolve => setTimeout(resolve, 750));
    }
  } catch (error) { setStatus(error.message, true); }
  finally { progress.hidden = true; busy = false; sync(); }
}
$('prompt').oninput = sync;
$('provider').onchange = sync;
$('add').onclick = () => addCriterion();
$('suggest').onclick = () => start('criteria');
$('run').onclick = () => start('run');
$('import').onchange = async event => {
  const file = event.target.files[0];
  if (!file) return;
  try {
    if (file.size > 65536) throw new Error('Rubric file must be under 64 KiB.');
    const data = JSON.parse(await file.text());
    replaceRubric(data.criteria ?? data);
    setStatus('Rubric imported.');
  } catch (error) { setStatus(error.message, true); }
  finally { event.target.value = ''; }
};
$('example').onclick = async () => {
  busy = true;
  sync();
  try {
    const example = await api('/api/example');
    showResults(example);
    setStatus('Viewing saved architecture results. No model requests made.');
  } catch (error) { setStatus(error.message, true); }
  finally { busy = false; sync(); }
};
$('export').onclick = () => {
  const url = URL.createObjectURL(new Blob([JSON.stringify(result, null, 2)], {type: 'application/json'}));
  const link = element('a', null, document.body);
  link.href = url;
  link.download = 'attribution-results.json';
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
};
sync();
