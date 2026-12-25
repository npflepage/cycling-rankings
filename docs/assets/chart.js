// Line chart for rating histories: SVG, crosshair, tooltip, arrow-key access.
import { h, svg, num } from './common.js';

const H = 380, M = { t: 14, r: 14, b: 30, l: 50 };
const BREAK = 1.35;               // years without a race that split the line

function niceTicks(lo, hi, count) {
  const raw = (hi - lo) / count, mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map(m => m * mag).find(s => s >= raw);
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(v);
  return out;
}

// series: [{name, color, x: [...], y: [...]}] with x in years, ascending.
// fmtX(x) labels the crosshair, note(series, i) adds an optional tooltip line.
export function lineChart(el, { series, fmtX, tickX = String, note, label }) {
  el._stop?.();
  const box = h('div', { class: 'chart', tabindex: 0, role: 'group',
    'aria-label': `${label}. Use the left and right arrow keys to read values.` });
  const live = h('div', { class: 'sr', 'aria-live': 'polite' });
  el.replaceChildren(box, live);

  const xs = series.flatMap(s => [s.x[0], s.x.at(-1)]);
  let x0 = Math.min(...xs), x1 = Math.max(...xs);
  if (x1 - x0 < 0.5) { x0 -= 0.25; x1 += 0.25; }
  let y0 = Infinity, y1 = -Infinity;
  for (const s of series) for (const v of s.y) { if (v < y0) y0 = v; if (v > y1) y1 = v; }
  const pad = Math.max((y1 - y0) * 0.06, 20); y0 -= pad; y1 += pad;

  let W = 0, X, Y, cross, dots, tip, at = null;

  function draw() {
    W = box.clientWidth;
    if (!W) return;
    X = v => M.l + (v - x0) / (x1 - x0) * (W - M.l - M.r);
    Y = v => H - M.b - (v - y0) / (y1 - y0) * (H - M.t - M.b);
    const root = svg('svg', { viewBox: `0 0 ${W} ${H}`, height: H, 'aria-hidden': 'true' });
    for (const v of niceTicks(y0, y1, 5)) {
      root.append(svg('line', { class: 'grid', x1: M.l, x2: W - M.r, y1: Y(v), y2: Y(v) }),
        svg('text', { x: M.l - 8, y: Y(v) + 5, 'text-anchor': 'end' }, num(v)));
    }
    root.append(svg('line', { class: 'axis', x1: M.l, x2: W - M.r, y1: H - M.b, y2: H - M.b }));
    for (const v of niceTicks(x0, x1, Math.max(2, W / 110)).filter(v => Number.isInteger(v))) {
      root.append(svg('text', { x: X(v), y: H - 8, 'text-anchor': 'middle' }, tickX(v)));
    }
    for (const s of series) {
      let d = '', px = -9;
      for (let i = 0; i < s.x.length; i++) {
        const gap = i && s.x[i] - s.x[i - 1] > BREAK, x = X(s.x[i]);
        // Skip points closer than half a pixel; always keep ends of a run.
        if (i && !gap && x - px < 0.5 && i < s.x.length - 1) continue;
        d += `${i && !gap ? 'L' : 'M'}${x.toFixed(1)},${Y(s.y[i]).toFixed(1)}`;
        px = x;
      }
      if (s.x.length === 1) d += 'h0.01';
      root.append(svg('path', { class: 'line', d, style: `stroke:${s.color}` }));
    }
    cross = svg('line', { class: 'cross', y1: M.t, y2: H - M.b, visibility: 'hidden' });
    dots = series.map(s => svg('circle', { r: 5, style: `fill:${s.color}`, visibility: 'hidden' }));
    root.append(cross, ...dots);
    tip = h('div', { class: 'tip', hidden: true });
    box.replaceChildren(root, tip);
    if (at != null) show(at);
  }

  const nearest = (s, x) => {
    let a = 0, b = s.x.length - 1;
    while (b - a > 1) { const m = (a + b) >> 1; if (s.x[m] < x) a = m; else b = m; }
    return x - s.x[a] <= s.x[b] - x ? a : b;
  };

  function show(x) {
    let best = null;
    series.forEach(s => {
      const i = nearest(s, x), dist = Math.abs(s.x[i] - x);
      if (!best || dist < best.dist) best = { dist, x: s.x[i] };
    });
    at = best.x;
    const rows = [];
    series.forEach((s, k) => {
      const i = nearest(s, at), on = Math.abs(s.x[i] - at) < 0.35;
      dots[k].setAttribute('visibility', on ? 'visible' : 'hidden');
      if (!on) return;
      dots[k].setAttribute('cx', X(s.x[i])); dots[k].setAttribute('cy', Y(s.y[i]));
      rows.push({ s, v: s.y[i], note: note?.(s, i) });
    });
    rows.sort((a, b) => b.v - a.v);
    cross.setAttribute('x1', X(at)); cross.setAttribute('x2', X(at));
    cross.setAttribute('visibility', 'visible');
    tip.replaceChildren(h('span', { class: 'muted' }, fmtX(at)),
      ...rows.flatMap(r => [
        h('span', {}, h('span', { class: 'key', style: `background:${r.s.color}` }),
          h('b', { class: 'num' }, num(r.v)), ' ', h('span', { class: 'muted' }, r.s.name)),
        r.note && h('span', { class: 'small muted' }, r.note)]).filter(Boolean));
    tip.hidden = false;
    const left = X(at) + 14, w = tip.offsetWidth;
    tip.style.left = Math.max(0, left + w > W ? X(at) - 14 - w : left) + 'px';
  }
  function hide() {
    at = null; if (!tip) return;
    tip.hidden = true; cross.setAttribute('visibility', 'hidden');
    dots.forEach(d => d.setAttribute('visibility', 'hidden'));
  }

  box.addEventListener('pointermove', e => {
    const px = e.clientX - box.getBoundingClientRect().left;
    show(x0 + (px - M.l) / (W - M.l - M.r) * (x1 - x0));
  });
  box.addEventListener('pointerleave', hide);
  box.addEventListener('blur', hide);
  box.addEventListener('keydown', e => {
    if (e.key === 'Escape') return hide();
    const dir = { ArrowLeft: -1, ArrowRight: 1 }[e.key];
    if (!dir) return;
    e.preventDefault();
    show(Math.min(x1, Math.max(x0, at == null ? x1 : at + dir * Math.max((x1 - x0) / 60, 0.02))));
    live.textContent = tip.innerText.replace(/\n/g, ', ');
  });
  const ro = new ResizeObserver(() => { if (box.clientWidth !== W) draw(); });
  ro.observe(box);
  el._stop = () => ro.disconnect();
  draw();
}
