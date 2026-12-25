// Shared by every page: data access, header behaviour, rider search, formatting.

// Local previews read docs/outputs/, the published site reads the R2 bucket.
const LOCAL = ['localhost', '127.0.0.1', '[::1]'].includes(location.hostname);
const DATA = LOCAL ? './outputs/v2/'
                   : 'https://pub-81a27de7fbbb4b5e8702070571320681.r2.dev/v2/';

export const TRACKS = {
  ALL:        ['Overall', 'Every race counts'],
  GC:         ['GC', 'Final standings of stage races'],
  mountain:   ['Mountains', 'Mountain stages and climbers’ classics'],
  sprint:     ['Sprint', 'Flat stages and sprinters’ races'],
  TT:         ['Time trial', 'Individual time trials'],
  cobbles:    ['Cobbles', 'Cobbled classics and stages'],
  punch:      ['Hilly classics', 'One-day races with short, steep climbs'],
  classics:   ['One-day races', 'All one-day races'],
  stage_race: ['Stage racing', 'Road stages and final standings'],
};

// ── DOM ─────────────────────────────────────────────────────────────────────
export const $ = (sel, root = document) => root.querySelector(sel);

// h('a', {href, class}, child, …). Text is always set as text, never as HTML.
export function h(tag, attrs, ...children) {
  const el = document.createElement(tag);
  setAttrs(el, attrs);
  el.append(...children.flat().filter(c => c != null && c !== false));
  return el;
}
export function svg(tag, attrs, ...children) {
  const el = document.createElementNS('http://www.w3.org/2000/svg', tag);
  setAttrs(el, attrs);
  el.append(...children.flat().filter(c => c != null));
  return el;
}
function setAttrs(el, attrs) {
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k.startsWith('on')) el.addEventListener(k.slice(2), v);
    else if (k === 'style') el.style.cssText = v;
    else el.setAttribute(k, v === true ? '' : v);
  }
}

// ── data ────────────────────────────────────────────────────────────────────
const cache = new Map();
function load(path) {
  if (!cache.has(path)) {
    const p = (async () => {
      const first = path === 'home.json';
      const version = first ? '' : '?v=' + encodeURIComponent((await getHome()).generated_at);
      const res = await fetch(DATA + path + version, first ? { cache: 'no-cache' } : {});
      if (!res.ok) throw new Error(`${path}: HTTP ${res.status}`);
      return res.json();
    })();
    p.catch(() => cache.delete(path));
    cache.set(path, p);
  }
  return cache.get(path);
}
export const getHome  = () => load('home.json');
export const getRaces = () => load('races.json');
export const getTop   = track => load(`top/${track}.json`);
export const getHof   = track => load(`hof/${track}.json`);

let indexPromise;
// [{id, name, from, to, races, peak, key}] and a name → row map
export function getRiders() {
  indexPromise ??= load('riders.json').then(rows => {
    const list = rows.map(([name, from, to, races, peak], id) =>
      ({ id, name, from, to, races, peak, key: fold(name) }));
    return { list, byName: new Map(list.map(r => [r.name, r])) };
  });
  indexPromise.catch(() => { indexPromise = null; });
  return indexPromise;
}

const EPOCH = Date.UTC(1900, 0, 1);
export const DAY = 864e5;
export const isoToDay = iso => Math.round((Date.parse(iso) - EPOCH) / DAY);
export const dayToIso = d => new Date(EPOCH + d * DAY).toISOString().slice(0, 10);
export const dayToYear = d => 1900 + d / 365.2425;

// Full history of one rider: {track: {d, e, s, r?, p?, real}}. `real` is the
// number of points that are actual races (the last point can be the rating
// after inactivity decay).
export async function getHistory(name) {
  const [{ byName }, home] = await Promise.all([getRiders(), getHome()]);
  const row = byName.get(name);
  if (!row) return null;
  const shard = await load(`riders/${Math.floor(row.id / home.riders_per_shard)}.json`);
  const raw = shard[row.id];
  for (const rec of Object.values(raw)) {
    if (rec.real != null) continue;
    for (const k of ['d', 'r']) {
      if (rec[k]) for (let i = 1; i < rec[k].length; i++) rec[k][i] += rec[k][i - 1];
    }
    rec.real = rec.d.length - (rec.x ? 1 : 0);
  }
  return { ...row, tracks: raw };
}

// Rating as it stood on `day`: null if the rider had not raced yet by then.
export function ratingOn(rec, day) {
  if (!rec) return null;
  let i = -1;
  while (i + 1 < rec.d.length && rec.d[i + 1] <= day) i++;
  return i < 0 ? null : { e: rec.e[i], s: rec.s[i], day: rec.d[Math.min(i, rec.real - 1)] };
}

// Chance that a finishes ahead of b, both ratings in display points.
export function winChance(a, b, betaPoints) {
  const z = (a.e - b.e) / Math.sqrt(2 * betaPoints ** 2 + a.s ** 2 + b.s ** 2);
  const x = Math.abs(z) / Math.SQRT2, t = 1 / (1 + 0.3275911 * x);
  const erf = 1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t
              - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x);
  return 0.5 * (1 + Math.sign(z) * erf);
}
export const pct = p => p > 0.995 ? '>99%' : p < 0.005 ? '<1%' : Math.round(p * 100) + '%';

// ── formatting ──────────────────────────────────────────────────────────────
export const num = n => Math.round(n).toLocaleString('en-GB');
export const fmtDate = iso => new Date(iso + 'T00:00Z').toLocaleDateString('en-GB',
  { day: 'numeric', month: 'short', year: 'numeric', timeZone: 'UTC' });
export const riderUrl = (...names) =>
  'riders.html?' + names.map(n => 'r=' + encodeURIComponent(n)).join('&');
export const riderLink = name => h('a', { href: riderUrl(name) }, name);
export const score = (x, metric) => metric === 'safe' ? x.e - 2 * x.s : x.e;

// ── small shared widgets ────────────────────────────────────────────────────
export function sparkline(values, label) {
  const lo = Math.min(...values), hi = Math.max(...values), n = values.length;
  const path = values.map((v, i) =>
    `${i ? 'L' : 'M'}${(n > 1 ? i / (n - 1) : 0) * 110},${28 - (v - lo) / (hi - lo || 1) * 26}`).join('');
  return svg('svg', { class: 'spark', viewBox: '0 0 110 30', role: 'img', 'aria-label': label },
    svg('path', { d: path }));
}

export function chips(el, options, current, onPick) {
  const draw = value => el.replaceChildren(...options.map(([key, label, title]) =>
    h('button', { type: 'button', title, 'aria-pressed': String(key === value),
      onclick: e => { draw(key); el.children[options.findIndex(o => o[0] === key)].focus(); onPick(key); } }, label)));
  draw(current);
}
export const trackChips = (el, current, onPick) =>
  chips(el, Object.entries(TRACKS).map(([k, [label, title]]) => [k, label, title]), current, onPick);
export const metricToggle = (el, current, onPick) =>
  chips(el, [['normal', 'Best estimate', 'The most likely rating'],
             ['safe', 'Cautious', 'Rating minus twice its uncertainty: rewards riders with a long, proven record']],
        current, onPick);

// Keep the current view in the address bar so it can be shared.
export function setQuery(params) {
  const q = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) {
    for (const x of [v].flat()) if (x != null && x !== '') q.append(k, x);
  }
  history.replaceState(null, '', '?' + q);
}

export function fail(el, err) {
  console.error(err);
  el.classList.remove('busy');
  el.replaceChildren(h('div', { class: 'notice' },
    h('p', {}, 'The ratings could not be loaded. Check your connection, then reload the page.')));
}

// ── rider search ────────────────────────────────────────────────────────────
export const fold = s => s.toLowerCase().normalize('NFD').replace(/[\u0300-\u036f]/g, '')
  .replace(/ø/g, 'o').replace(/ł/g, 'l').replace(/đ/g, 'd').replace(/æ/g, 'ae').replace(/ß/g, 'ss');

export function searchRiders(list, query, limit = 8) {
  const words = fold(query).split(/[\s-]+/).filter(Boolean);
  if (!words.length) return [];
  return list
    .filter(r => words.every(w => r.key.startsWith(w) || r.key.includes(' ' + w) || r.key.includes('-' + w)))
    .sort((a, b) => b.peak * Math.min(1, b.races / 30) - a.peak * Math.min(1, a.races / 30))
    .slice(0, limit);
}

let comboId = 0;
// Accessible autocomplete on `input`; calls onPick(name).
export function riderSearch(input, onPick) {
  const id = 'riders-' + ++comboId;
  const list = h('ul', { class: 'options', role: 'listbox', id, 'aria-label': 'Riders', hidden: true });
  input.after(list);
  setAttrs(input, { role: 'combobox', autocomplete: 'off', spellcheck: 'false',
    'aria-expanded': 'false', 'aria-controls': id, 'aria-autocomplete': 'list' });
  let found = [], active = 0, latest = 0;

  const close = () => { list.hidden = true; input.setAttribute('aria-expanded', 'false'); input.removeAttribute('aria-activedescendant'); };
  const pick = r => { close(); onPick(r.name); };
  const mark = i => {
    active = i;
    [...list.children].forEach((li, j) => li.setAttribute('aria-selected', String(i === j)));
    list.children[i]?.scrollIntoView({ block: 'nearest' });
    if (found.length) input.setAttribute('aria-activedescendant', `${id}-${i}`);
  };
  async function update() {
    const query = input.value.trim(), call = ++latest;
    if (!query) { found = []; return close(); }
    let index;
    try { index = await getRiders(); }
    catch { index = { list: [] }; }
    if (call !== latest) return;
    found = searchRiders(index.list, query);
    list.replaceChildren(...(found.length
      ? found.map((r, i) => h('li', { role: 'option', id: `${id}-${i}`,
          onpointerdown: e => { e.preventDefault(); pick(r); }, onpointermove: () => mark(i) },
          h('span', {}, r.name), h('span', {}, r.from === r.to ? r.from : `${r.from}–${r.to}`)))
      : [h('li', { class: 'none' }, 'No rider found. Try a surname.')]));
    list.hidden = false;
    input.setAttribute('aria-expanded', 'true');
    mark(0);
  }
  input.addEventListener('focus', () => { getRiders().catch(() => {}); });
  input.addEventListener('input', update);
  input.addEventListener('blur', close);
  input.addEventListener('keydown', e => {
    if (list.hidden || !found.length) return;
    if (e.key === 'ArrowDown') { e.preventDefault(); mark((active + 1) % found.length); }
    else if (e.key === 'ArrowUp') { e.preventDefault(); mark((active - 1 + found.length) % found.length); }
    else if (e.key === 'Enter') { e.preventDefault(); pick(found[active]); }
    else if (e.key === 'Escape') { e.preventDefault(); close(); }
  });
}

// ── header and footer ───────────────────────────────────────────────────────
function setupHeader() {
  const root = document.documentElement;
  $('#theme')?.addEventListener('click', () => {
    const dark = root.dataset.theme ? root.dataset.theme === 'dark'
      : matchMedia('(prefers-color-scheme: dark)').matches;
    root.dataset.theme = dark ? 'light' : 'dark';
    try { localStorage.setItem('theme', root.dataset.theme); } catch { /* private mode */ }
  });

  const input = h('input', { class: 'field', type: 'search', placeholder: 'Rider name', 'aria-label': 'Find a rider' });
  const dialog = h('dialog', { 'aria-label': 'Find a rider' }, h('div', { class: 'combo' }, input));
  document.body.append(dialog);
  riderSearch(input, name => { dialog.close(); location.href = riderUrl(name); });
  const open = () => { input.value = ''; dialog.showModal(); input.focus(); };
  $('#find')?.addEventListener('click', open);
  dialog.addEventListener('click', e => { if (e.target === dialog) dialog.close(); });
  document.addEventListener('keydown', e => {
    if (e.key === '/' && !e.ctrlKey && !e.metaKey && !dialog.open
        && !e.target.closest('input, select, textarea')) { e.preventDefault(); open(); }
  });

  // On phones the menu scrolls sideways: bring the current page into view.
  const here = $('.nav [aria-current]');
  if (here) here.parentElement.scrollLeft = here.offsetLeft - 40;

  getHome().then(m => {
    $('#asof').textContent = `Results up to ${fmtDate(m.last_race_date)}. `
      + `${num(m.total_races)} races, ${num(m.total_riders)} riders.`;
  }).catch(() => {});
}
setupHeader();
