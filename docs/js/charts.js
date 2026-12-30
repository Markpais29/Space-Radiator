// Small hand-written SVG charts, no library.
//
// Each exported chart takes a <figure> and the model (see main.js) and returns redraw(state).
// Every one has: a title that says the finding, a readout that follows the pointer or the
// arrow keys, and a table with the same numbers. A figure with data-mini="#section" gets a
// small version for the first screen, with a link to the section that holds the full one.

export const COLOR = {
  discs: '#e76624',
  panels: '#338ced',
  droplet: '#00a888',
  quiet: '#8791b3',   // things shown only for context
};

const SVG = 'http://www.w3.org/2000/svg';
/** What each radiator is called: on a chart, on a narrow chart, inside a sentence. */
const NAMES = {
  discs: ['Twin discs', 'Twin discs', 'the discs'],
  panel_iss: ['Space-station panels', 'Station panels', 'space-station panels'],
  panel_near: ['NASA’s minimum target', 'NASA minimum', 'NASA’s minimum target'],
  panel_goal: ['NASA’s stretch goal', 'NASA goal', 'NASA’s stretch goal'],
  droplet: ['Droplet radiator', 'Droplets', 'a droplet radiator'],
  belt: ['Liquid belt', 'Liquid belt', 'a liquid belt'],
};
const nameOf = (d, form = 0) => NAMES[d.key]?.[form] ?? d.name;

// ------------------------------------------------------------------ numbers as text

// The table keeps four figures, so ties like 706.5 do turn up. Round them to the even number, as
// Python does. toPrecision first clears the last-digit noise from looking up logs.
const digits = (v, d = 0) => Number(v.toPrecision(12))
  .toLocaleString('en-US', { minimumFractionDigits: d, maximumFractionDigits: d, roundingMode: 'halfEven' });

export const fmt = {
  digits,
  kg(v) {
    if (v >= 10) return `${digits(v)} kg`;
    if (v >= 1) return `${digits(v, 1)} kg`;
    const g = v * 1000;
    if (g >= 10) return `${digits(g)} g`;
    return g > 0 ? `${Number(g.toPrecision(1))} g` : '0 g';
  },
  kw: (v) => (v >= 1000 ? `${Number((v / 1000).toPrecision(3))} MW` : `${digits(v)} kW`),
  celsius: (k) => `${digits(k - 273.15)} °C`,
  times: (v) => `${digits(Number(v.toPrecision(v >= 1000 ? 2 : 3)))}`,
};

// ------------------------------------------------------------------ building blocks

function add(node, attrs, kids) {
  for (const [k, v] of Object.entries(attrs ?? {})) {
    if (v === undefined || v === false) continue;
    node.setAttribute(k, v === true ? '' : v);
  }
  node.append(...kids.filter((k) => k !== null && k !== undefined));
  return node;
}
const el = (tag, attrs, ...kids) => add(document.createElement(tag), attrs, kids);
const s = (tag, attrs, ...kids) => add(document.createElementNS(SVG, tag), attrs, kids);

const pen = document.createElement('canvas').getContext('2d');
function textWidth(text, size = 13, weight = 500) {
  pen.font = `${weight} ${size}px "Red Hat Text", sans-serif`;
  return pen.measureText(text).width;
}

function scale({ domain: [a, b], log }, p, q) {
  const f = log ? Math.log : (v) => v;
  return (v) => p + ((f(v) - f(a)) / (f(b) - f(a))) * (q - p);
}

/** Round tick values covering 0..max (or min..max). */
function ticks(min, max, count = 4) {
  const raw = (max - min) / count;
  const base = 10 ** Math.floor(Math.log10(raw));
  const step = base * [1, 2, 2.5, 5, 10].find((m) => m * base >= raw * 0.999);
  const out = [];
  for (let v = Math.ceil(min / step - 1e-9) * step; v <= max + step * 1e-6; v += step) {
    out.push(Number(v.toPrecision(12)));
  }
  return out;
}

/** Bar with a rounded far end and a square foot. */
function bar(x, y, w, h, fill) {
  const r = Math.min(4, w, h / 2);
  return s('path', {
    d: `M${x} ${y}h${w - r}a${r} ${r} 0 0 1 ${r} ${r}v${h - 2 * r}a${r} ${r} 0 0 1 ${-r} ${r}h${-(w - r)}z`,
    fill,
  });
}

function label(x, y, text, attrs = {}) {
  return s('text', { x, y, ...attrs }, text);
}

/** Keep end labels at least `gap` apart; whoever moves gets a leader line. */
function spread(items, gap, top, bottom) {
  items.sort((a, b) => a.y - b.y).forEach((d) => { d.at = d.y; });
  for (let round = 0; round < 40; round++) {
    for (let i = 1; i < items.length; i++) {
      const push = gap - (items[i].at - items[i - 1].at);
      if (push > 0) { items[i].at += push / 2; items[i - 1].at -= push / 2; }
    }
    for (const d of items) d.at = Math.min(bottom, Math.max(top, d.at));
  }
}

// ------------------------------------------------------------------ the frame around a chart

/**
 * spec: { title(state), brief(state), sub(state), legend(state), draw(plot, state, tip, name, mini), table(state) }
 * Handles the caption, legend, table view, resizing and the shared readout box.
 */
function frame(figure, spec) {
  const { mini } = figure.dataset;
  const title = el(mini ? 'h2' : 'h3');
  const sub = el('p', { class: 'sub' });
  const key = el('ul', { class: 'legend' });
  const plot = el('div', { class: 'plot' });
  const box = el('div', { class: 'tip', hidden: true });
  const live = el('p', { class: 'sr', 'aria-live': 'polite' });
  const table = el('div', { class: 'table', hidden: true, tabindex: 0, role: 'region' });
  const button = el('button', { type: 'button', class: 'as-table', 'aria-expanded': 'false' },
    'Show as a table');
  figure.classList.add('chart');
  if (mini) {
    const more = el('a', { href: mini, class: 'more' }, 'Details', el('span', { class: 'sr' }, ': the full chart and its table'));
    figure.append(el('figcaption', {}, title, more), plot, live);
  } else figure.append(el('figcaption', {}, title, sub), key, plot, table, button, live);

  let state;
  let [width, height] = [0, 0];

  const tip = {
    show(x, y, heading, rows, speak = false) {
      box.replaceChildren(el('strong', {}, heading), ...rows.map((r) => el('div', {},
        el('i', { style: `background:${r.color ?? 'transparent'}` }),
        el('b', {}, r.value), el('span', {}, r.name))));
      box.hidden = false;
      const room = plot.clientWidth;
      const w = box.offsetWidth;
      box.style.left = `${Math.max(0, x + 14 + w > room ? Math.max(0, x - 14 - w) : x + 14)}px`;
      box.style.top = `${mini ? plot.clientHeight - box.offsetHeight : Math.max(0, y - box.offsetHeight / 2)}px`;
      if (speak) live.textContent = `${heading}. ${rows.map((r) => `${r.name} ${r.value}`).join('. ')}`;
    },
    hide() { box.hidden = true; },
  };

  function paint() {
    if (!state || !plot.clientWidth) return;
    [width, height] = [plot.clientWidth, plot.clientHeight];
    const name = (mini ? spec.brief : spec.title)(state);
    title.textContent = name;
    sub.textContent = spec.sub(state);
    key.replaceChildren(...(spec.legend?.(state) ?? []).map((d) => el('li', {},
      el('i', { class: d.mark ?? 'line', style: `--c:${d.color}` }), d.name)));
    plot.replaceChildren(box);
    tip.hide();
    spec.draw(plot, state, tip, name, Boolean(mini));
    if (!table.hidden) fillTable();
  }

  function fillTable() {
    const { head, rows } = spec.table(state);
    table.setAttribute('aria-label', `${title.textContent}, as a table`);
    table.replaceChildren(el('table', {},
      el('thead', {}, el('tr', {}, ...head.map((h) => el('th', { scope: 'col' }, h)))),
      el('tbody', {}, ...rows.map((r) => el('tr', {},
        ...r.map((c, i) => el(i ? 'td' : 'th', i ? {} : { scope: 'row' }, c)))))));
  }

  button.addEventListener('click', () => {
    table.hidden = !table.hidden;
    plot.hidden = key.hidden = !table.hidden;
    button.setAttribute('aria-expanded', String(!table.hidden));
    button.textContent = table.hidden ? 'Show as a table' : 'Show as a chart';
    if (table.hidden) paint(); else fillTable();
  });
  new ResizeObserver(() => {
    if (plot.clientWidth !== width || (mini && plot.clientHeight !== height)) paint();
  }).observe(plot);

  return (next) => { state = next; paint(); };
}

// ------------------------------------------------------------------ line charts

/**
 * One or more stacked panels sharing an x axis.
 * x: { domain, log, ticks, format, label }
 * panels: [{ height, y: { domain, ticks, format, label }, bands, lines, marks }]
 * shades: [{ from, to, name }]   refs: [{ x, name }]
 * drops: [{ x, y, name }]  a line from a point down to the axis, named there
 * hover: { xs, start, read(i) -> { title, rows } }
 * mini: fill the height of `plot`, with no axis title
 */
function linePlot(plot, tip, { x, panels, shades = [], refs = [], drops = [], hover, alt, mini }) {
  const w = plot.clientWidth;
  const narrow = w < 560;
  const tag = (l) => (narrow && l.short) || l.name;
  const ends = panels.flatMap((p) => p.lines).filter((l) => l.end);
  const left = 13 + Math.max(...panels.flatMap((p) => p.y.ticks.map((t) => textWidth(p.y.format(t)))));
  const right = ends.length ? w - 16 - Math.max(...ends.map((l) => textWidth(tag(l)))) : w - 10;
  const [top, between, foot] = mini ? [22, 0, 21] : [30, 40, 44];
  if (mini) panels[0].height = plot.clientHeight - top - foot;
  const height = top + foot + between * (panels.length - 1)
    + panels.reduce((sum, p) => sum + p.height, 0);
  const X = scale(x, left, right);
  const clip = `clip${linePlot.count = (linePlot.count ?? 0) + 1}`;

  const root = s('svg', {
    width: w, height, viewBox: `0 0 ${w} ${height}`, role: 'img', 'aria-label': alt,
  });
  const base = height - foot;

  for (const d of shades) {
    root.append(
      s('rect', { x: X(d.from), y: top - 8, width: X(d.to) - X(d.from), height: base - top + 8, class: 'shade' }),
      label((X(d.from) + X(d.to)) / 2, top - 14, d.name, { class: 'note', 'text-anchor': 'middle' }));
  }

  let y0 = top;
  const dots = [];
  panels.forEach((p, k) => {
    const y1 = y0 + p.height;
    const Y = scale(p.y, y1, y0);
    p.Y = Y;
    for (const t of p.y.ticks) {
      root.append(s('line', { x1: left, x2: right, y1: Y(t), y2: Y(t), class: 'grid' }),
        label(left - 8, Y(t) + 4, p.y.format(t), { class: 'tick', 'text-anchor': 'end' }));
    }
    if (p.y.label) root.append(label(0, y0 - (mini ? 11 : 14), p.y.label, { class: 'axis' }));
    root.append(s('clipPath', { id: `${clip}-${k}` },
      s('rect', { x: left, y: y0 - 4, width: right - left, height: p.height + 8 })));
    const inside = s('g', { 'clip-path': `url(#${clip}-${k})` });
    const path = (xs, ys) => xs.map((v, i) => `${i ? 'L' : 'M'}${X(v).toFixed(1)} ${Y(ys[i]).toFixed(1)}`).join('');
    for (const b of p.bands ?? []) {
      inside.append(s('path', {
        d: `${path(b.x, b.high)}${path([...b.x].reverse(), [...b.low].reverse()).replace('M', 'L')}Z`,
        fill: b.color, 'fill-opacity': 0.14,
      }));
    }
    for (const l of p.lines) {
      inside.append(s('path', { d: path(l.x, l.y), stroke: l.color, class: l.dashed ? 'line dashed' : 'line' }));
    }
    root.append(inside);
    p.top = y0;
    p.bottom = y1;
    y0 = y1 + between;
  });

  for (const r of refs) {
    const at = X(r.x);
    const name = tag(r);
    const flip = at + 8 + textWidth(name) > right;
    root.append(s('line', { x1: at, x2: at, y1: top - 18, y2: base, class: 'ref' }),
      label(at + (flip ? -7 : 7), top - 9, name, { class: 'note', 'text-anchor': flip ? 'end' : 'start' }));
  }

  for (const d of drops) {
    root.append(s('line', { x1: X(d.x), x2: X(d.x), y1: panels[0].Y(d.y), y2: base + 4, class: 'drop' }));
  }

  for (const p of panels) {
    const tags = p.lines.filter((l) => l.end).map((l) => ({
      l, y: Math.min(p.bottom, Math.max(p.top, p.Y(l.y[l.y.length - 1]))),
    }));
    spread(tags, mini ? 14 : 16, p.top - (mini ? 6 : 0), p.bottom);
    for (const t of tags) {
      if (Math.abs(t.at - t.y) > 2) {
        root.append(s('path', { d: `M${right + 2} ${t.y}L${right + 9} ${t.at}`, class: 'leader' }));
      }
      root.append(label(right + 12, t.at + 4, tag(t.l), { class: 'end' }));
    }
    for (const m of p.marks ?? []) {
      const cx = X(m.x);
      const cy = p.Y(m.y);
      const text = (narrow && m.short) || m.text;
      root.append(s('circle', { cx, cy, r: m.r ?? 5, fill: m.color, class: 'dot' }));
      if (!text) continue;
      if (m.clear) {      // push the text sideways, past the lines, and tie it back to the dot
        root.append(s('path', { d: `M${cx + 8} ${cy}H${cx + m.clear - 4}`, class: 'leader' }),
          label(cx + m.clear, cy + 4, text, { class: 'mark' }));
        continue;
      }
      const wide = textWidth(text);
      const start = cx + 10 + wide <= right || cx - 10 - wide < left;
      const over = m.above ?? true;
      root.append(label(start ? cx + 9 : cx - 9, cy + (over ? -9 : 18), text,
        { class: 'mark', 'text-anchor': start ? 'start' : 'end' }));
    }
  }

  const taken = [];
  const named = [...drops.map((d) => [d.x, d.name, 'end']), ...x.ticks.map((t) => [t, x.format(t), 'tick'])];
  for (const [v, text, look] of named) {
    const half = textWidth(text) / 2;
    const at = Math.min(w - half, Math.max(half, X(v)));
    if (taken.some(([a, b]) => at - half < b + 10 && at + half > a - 10)) continue;
    taken.push([at - half, at + half]);
    if (look === 'tick') root.append(s('line', { x1: X(v), x2: X(v), y1: base, y2: base + 4, class: 'grid' }));
    root.append(label(at, base + (mini ? 17 : 18), text, { class: look, 'text-anchor': 'middle' }));
  }
  if (!mini) root.append(label((left + right) / 2, height - 6, x.label, { class: 'axis', 'text-anchor': 'middle' }));
  plot.append(root);
  if (!hover) return;

  // ---- crosshair: follows the pointer, or the arrow keys when the chart has focus
  const hair = s('line', { y1: top - 8, y2: base, class: 'hair', visibility: 'hidden' });
  root.append(hair);
  for (const p of panels) {
    for (const l of p.lines.filter((d) => !d.dashed)) {
      const c = s('circle', { r: 4, fill: l.color, class: 'dot', visibility: 'hidden' });
      root.append(c);
      dots.push({ c, l, p });
    }
  }
  let at = hover.start ?? 0;
  function show(i, speak) {
    at = Math.max(0, Math.min(hover.xs.length - 1, i));
    const v = hover.xs[at];
    const px = X(v);
    hair.setAttribute('x1', px); hair.setAttribute('x2', px); hair.setAttribute('visibility', 'visible');
    for (const { c, l, p } of dots) {
      const j = nearest(l.x, v);
      const inRange = l.y[j] <= p.y.domain[1] && l.y[j] >= p.y.domain[0];
      c.setAttribute('visibility', inRange ? 'visible' : 'hidden');
      c.setAttribute('cx', X(l.x[j])); c.setAttribute('cy', p.Y(l.y[j]));
    }
    const { title, rows } = hover.read(at);
    tip.show(px, height * 0.42, title, rows, speak);
  }
  function hide() {
    hair.setAttribute('visibility', 'hidden');
    for (const d of dots) d.c.setAttribute('visibility', 'hidden');
    tip.hide();
  }
  const follow = (e) => {
    const px = e.clientX - root.getBoundingClientRect().left;
    let best = 0;
    hover.xs.forEach((v, i) => { if (Math.abs(X(v) - px) < Math.abs(X(hover.xs[best]) - px)) best = i; });
    show(best);
  };
  root.setAttribute('tabindex', 0);
  root.addEventListener('pointermove', follow);
  root.addEventListener('pointerdown', follow);
  root.addEventListener('pointerleave', hide);
  root.addEventListener('blur', hide);
  root.addEventListener('focus', () => { if (root.matches(':focus-visible')) show(at, true); });
  root.addEventListener('keydown', (e) => {
    const step = { ArrowRight: 1, ArrowUp: 1, ArrowLeft: -1, ArrowDown: -1, PageUp: 10, PageDown: -10 }[e.key];
    if (step) { show(at + step, true); e.preventDefault(); }
    if (e.key === 'Escape') hide();
  });
}

function nearest(xs, v) {
  let best = 0;
  xs.forEach((d, i) => { if (Math.abs(d - v) < Math.abs(xs[best] - v)) best = i; });
  return best;
}

/** A row the pointer or the Tab key can land on, bigger than the bar it stands for. */
function hotRow(tip, { x, y, w, h, alt }, heading, rows, ...marks) {
  const g = s('g', { class: 'hot', tabindex: 0, role: 'img', 'aria-label': alt },
    s('rect', { x, y, width: w, height: h, class: 'hit' }), ...marks);
  const on = (px, speak) => tip.show(px, y + h / 2, heading, rows, speak);
  g.addEventListener('pointermove', (e) =>
    on(e.clientX - g.ownerSVGElement.getBoundingClientRect().left));
  g.addEventListener('pointerleave', () => tip.hide());
  g.addEventListener('focus', () => { if (g.matches(':focus-visible')) on(w * 0.4); });
  g.addEventListener('blur', () => tip.hide());
  return g;
}

// ------------------------------------------------------------------ 1. oil lost, before and after

export function lossChart(figure, model) {
  const { years } = model.data.loss;
  const total = (d) => d.parts.reduce((sum, p) => sum + p.kg_yr, 0) * years;
  const headline = (state) => {
    const d = model.loss(state);
    return `${years} years of lost oil: ${fmt.kg(total(d[0]))} down to ${fmt.kg(total(d[3]))}`;
  };
  const step = {
    droplet_dc705: 'Before: the classic design',
    droplet_meph: 'Change only the oil',
    discs_dc705: 'Change only the shape',
    discs_meph: 'After: change both',
  };
  return frame(figure, {
    title: headline,
    brief: headline,
    sub(state) {
      const d = model.loss(state);
      return `Oil lost over ${years} years, cooling ${fmt.kw(state.power)}. The last bar is real, not zero: it is ${fmt.times(total(d[0]) / total(d[3]))} times smaller than the first, so it is magnified below. Thin lines run from the best to the worst case.`;
    },
    legend: () => [
      { color: COLOR.droplet, name: 'Droplet radiator', mark: 'bar' },
      { color: COLOR.discs, name: 'Twin discs', mark: 'bar' },
    ],
    draw(plot, state, tip, name, mini) {
      if (mini) { drawBeforeAfter(plot, tip, name, model.loss(state), total, years); return; }
      const designs = model.loss(state);
      const w = plot.clientWidth;
      const most = Math.max(...designs.map((d) => Math.max(total(d), d.high_kg_yr * years)));
      const room = w - 8 - textWidth('0,000 kg', 14, 700);
      const X = scale({ domain: [0, most] }, 0, room);
      const rowH = 68;
      const top = 6;
      const zoomTop = top + rowH * 4 + 48;
      const parts = designs[3].parts.filter((p) => p.kg_yr > 0);
      const zoomH = 50 + parts.length * 42 + 38;
      const height = zoomTop + zoomH;
      const root = s('svg', { width: w, height, viewBox: `0 0 ${w} ${height}`, role: 'group',
        'aria-label': name });

      // ---- the last bar is far too small to see, so it gets magnified on its own scale
      const foot = top + rowH * 3 + 46;
      const last = designs[3];
      root.append(s('path', { d: `M0 ${foot}H${Math.max(1.5, X(total(last)))}L${w} ${zoomTop}H0Z`, class: 'wedge' }));

      for (const t of ticks(0, most, w < 480 ? 3 : 5)) {
        root.append(s('line', { x1: X(t), x2: X(t), y1: top + 24, y2: top + rowH * 4 - 8, class: 'grid' }),
          label(X(t), top + rowH * 4 + 8, t ? `${digits(t)} kg` : '0', { class: 'tick', 'text-anchor': t ? 'middle' : 'start' }));
      }

      designs.forEach((d, i) => {
        const y = top + i * rowH;
        const kg = total(d);
        const color = d.key.startsWith('discs') ? COLOR.discs : COLOR.droplet;
        const px = Math.max(1.5, X(kg));
        const lo = X(d.low_kg_yr * years);
        const hi = X(d.high_kg_yr * years);
        const name = label(0, y + 15, '', { class: 'name' });
        name.append(s('tspan', {}, d.name), s('tspan', { class: 'dim', dx: 8 }, step[d.key] ?? ''));
        if (textWidth(`${d.name}  ${step[d.key]}`, 14.5, 600) > w) name.lastChild.remove();
        const marks = [name, bar(0, y + 26, px, 20, color)];
        if (hi - lo > 3) marks.push(s('path', { d: `M${lo} ${y + 52}H${hi}M${lo} ${y + 49}v6M${hi} ${y + 49}v6`, class: 'whisker' }));
        marks.push(label(px + 8, y + 41, fmt.kg(kg), { class: 'value' }));
        root.append(hotRow(tip, { x: 0, y, w, h: rowH - 6, alt: `${d.name}: ${fmt.kg(kg)} in ${years} years` },
          d.name, [...d.parts.map((p) => ({ name: p.name, value: fmt.kg(p.kg_yr * years), color })),
            { name: 'best to worst case', value: `${fmt.kg(d.low_kg_yr * years)} to ${fmt.kg(d.high_kg_yr * years)}` }],
          ...marks));
      });

      const pad = 14;
      const biggest = Math.max(...parts.map((p) => p.kg_yr * years));
      const zoomRoom = w - 2 * pad - 8 - textWidth('000 g', 14, 700);
      const Z = scale({ domain: [0, biggest] }, pad, pad + zoomRoom);
      const factor = (zoomRoom / biggest) / (room / most);
      root.append(
        s('rect', { x: 0, y: zoomTop, width: w, height: zoomH, rx: 10, class: 'lens' }),
        label(pad, zoomTop + 25, `The last bar, magnified ${fmt.times(factor)} times`, { class: 'name' }));
      parts.forEach((p, i) => {
        const y = zoomTop + 38 + i * 42;
        const kg = p.kg_yr * years;
        const px = Math.max(1.5, Z(kg) - pad);
        root.append(hotRow(tip, { x: pad, y, w: w - 2 * pad, h: 38, alt: `${p.name}: ${fmt.kg(kg)} in ${years} years` },
          p.name, [{ name: `in ${years} years`, value: fmt.kg(kg), color: COLOR.discs },
            { name: 'a year', value: fmt.kg(p.kg_yr) }],
          label(pad, y + 12, `${p.name}, ${p.key === 'meteoroids' ? 'about ' : ''}${fmt.kg(p.kg_yr)} a year`, { class: 'small' }),
          bar(pad, y + 18, px, 14, COLOR.discs),
          label(pad + px + 8, y + 30, fmt.kg(kg), { class: 'value' })));
      });
      root.append(label(pad, height - 14,
        `Worst case we allow for: ${fmt.kg(last.high_kg_yr * years)} in ${years} years`, { class: 'small' }));
      plot.append(root);
    },
    table: (state) => ({
      head: ['Design', 'Cause', 'kg a year', `kg in ${years} years`],
      rows: model.loss(state).flatMap((d) => [
        ...d.parts.map((p) => [d.name, p.name, tidy(p.kg_yr), tidy(p.kg_yr * years)]),
        [d.name, 'Total', tidy(total(d) / years), tidy(total(d))],
        [d.name, 'Best to worst case', `${tidy(d.low_kg_yr)} to ${tidy(d.high_kg_yr)}`,
          `${tidy(d.low_kg_yr * years)} to ${tidy(d.high_kg_yr * years)}`],
      ]),
    }),
  });
}

/** The small version: before, after, and the after bar magnified. */
function drawBeforeAfter(plot, tip, name, designs, total, years) {
  const [w, height] = [plot.clientWidth, plot.clientHeight];
  const [before, after] = [designs[0], designs[3]];
  const parts = after.parts.filter((p) => p.kg_yr > 0).sort((a, b) => b.kg_yr - a.kg_yr).slice(0, 2);
  const short = { evaporation: 'Evaporation', meteoroids: 'Dust hits', strays: 'Strays' };
  const rows = [
    { name: 'Before: classic spray', kg: total(before), parts: before.parts, color: COLOR.droplet },
    { name: 'After: our discs', kg: total(after), parts: after.parts, color: COLOR.discs, note: 'real, not zero' },
    ...parts.map((p) => ({ name: short[p.key] ?? p.name, kg: p.kg_yr * years, a_year: p.kg_yr, color: COLOR.discs,
      about: p.key === 'meteoroids' ? 'about ' : '' })),
  ];
  const pad = 10;
  const left = pad + 14 + Math.max(...rows.map((d) => textWidth(d.name)));
  const room = w - pad - left - 8 - textWidth('0,000 kg', 14, 700);
  const zoomRoom = room - textWidth('about ', 14, 700);
  const gap = 18;                                  // for the line that says how much it is magnified
  const pitch = (height - gap - 8) / rows.length;
  const thick = Math.min(16, pitch - 9);
  const px = (d, i) => Math.max(1.5, i < 2 ? (d.kg / rows[0].kg) * room : (d.kg / rows[2].kg) * zoomRoom);
  const factor = (zoomRoom / rows[2].kg) / (room / rows[0].kg);
  const lens = 2 * pitch + gap;

  const root = s('svg', { width: w, height, viewBox: `0 0 ${w} ${height}`, role: 'group', 'aria-label': name });
  const foot = 1.5 * pitch + thick / 2;
  root.append(
    s('path', { d: `M${left} ${foot}h1.5L${w} ${lens}H0Z`, class: 'wedge' }),
    s('rect', { x: 0, y: lens, width: w, height: height - lens, rx: 8, class: 'lens' }),
    label(left + 12, lens - 5, `magnified ${fmt.times(factor)} times`, { class: 'note' }));
  rows.forEach((d, i) => {
    const y = i * pitch + (i < 2 ? 0 : gap + 4);
    const mid = y + pitch / 2;
    const long = px(d, i);
    const value = label(left + long + 8, mid + 5, `${d.about ?? ''}${fmt.kg(d.kg)}`, { class: 'value' });
    if (d.note) value.append(s('tspan', { class: 'dim', dx: 8 }, d.note));
    root.append(hotRow(tip, { x: 0, y, w, h: pitch, alt: `${d.name}: ${fmt.kg(d.kg)} in ${years} years` }, d.name,
      [...(d.parts ?? []).filter((p) => p.kg_yr > 0).map((p) => ({ name: p.name, value: fmt.kg(p.kg_yr * years), color: d.color })),
        ...(d.a_year ? [{ name: 'a year', value: fmt.kg(d.a_year), color: d.color }] : [])],
      label(pad, mid + 4.5, d.name), bar(left, mid - thick / 2, long, thick, d.color), value));
  });
  plot.append(root);
}

const tidy = (v) => (v >= 100 ? digits(v) : v === 0 ? '0' : String(Number(v.toPrecision(3))));

// ------------------------------------------------------------------ 2. when discs beat panels

/** Do the discs win, tie or lose against one kind of panel, given how unsure the weights are? */
function verdict({ power_kw: from, odds_at_ai1_percent: odds }) {
  if (!from) return 'lose';
  return odds > 80 ? 'win' : odds < 20 ? 'lose' : 'tie';
}

export function crossoverChart(figure, model) {
  const { power_kw: P, series } = model.data.crossover;
  const panels = series.filter((d) => d.key.startsWith('panel'))
    .sort((a, b) => b.kg_per_kw[0] - a.kg_per_kw[0]);
  const discs = series.find((d) => d.key === 'discs');
  const color = (d) => (d.key === 'discs' ? COLOR.discs : d.key === 'droplet' ? COLOR.droplet
    : d.key.startsWith('panel') ? COLOR.panels : COLOR.quiet);
  const found = panels.map((p) => {
    const mark = model.data.crossover.marks.find((m) => m.vs === p.key);
    return { ...mark, say: nameOf(p, 2), verdict: verdict(mark) };
  });
  const those = (v) => found.filter((f) => f.verdict === v);
  const from = () => fmt.kw(round2(Math.max(...those('win').map((f) => f.power_kw))));
  const names = (v) => list(those(v).map((f) => f.say));

  return frame(figure, {
    title() {
      const wins = those('win');
      if (!wins.length) return 'The flat panels stay lighter at every size';
      return `Above about ${from()}, the discs weigh less than ${wins.length === found.length ? 'all three kinds of panel' : names('win')}`;
    },
    brief() {
      const wins = those('win');
      if (!wins.length) return 'NASA’s panels stay lighter at every size';
      return `Lighter than ${wins.length === found.length ? 'NASA panels' : names('win')} above about ${from()}`;
    },
    sub() {
      const last = those('win').pop();
      const say = ['Radiator weight for each kilowatt of computing. Lower is better.',
        last?.high_kw && `Against ${last.say} the switch could come anywhere from ${digits(last.low_kw)} to ${fmt.kw(last.high_kw)}.`,
        those('tie').length && `Against ${names('tie')} it is too close to call.`,
        those('lose').length && `The discs never beat ${names('lose')}.`];
      return say.filter(Boolean).join(' ');
    },
    legend: () => [
      { color: COLOR.discs, name: 'Twin discs, with the likely range', mark: 'band' },
      { color: COLOR.panels, name: 'Flat panels, three kinds' },
      { color: COLOR.droplet, name: 'Droplet radiator, on paper' },
      { color: COLOR.quiet, name: 'Liquid belt, on paper' },
    ],
    draw(plot, state, tip, name, mini) {
      const heaviest = Math.max(...panels.map((p) => p.kg_per_kw[0]));
      const yMax = Math.ceil(heaviest * 1.25);
      const mine = model.at('system_kg', state) / state.power;
      const here = model.data.headline.power_kw;
      const last = mini && those('win').pop();
      linePlot(plot, tip, {
        mini,
        alt: `${name}. Use the arrow keys to read values.`,
        x: {
          domain: [P[0], P[P.length - 1]], log: true, format: fmt.kw, label: 'Computing power on one satellite',
          ticks: (mini ? [1, 100, 10000] : [1, 10, 100, 1000, 10000]).filter((t) => t >= P[0] * 0.99 && t <= P[P.length - 1] * 1.01),
        },
        panels: [{
          height: plot.clientWidth < 560 ? 270 : 300,
          y: { domain: [0, yMax], ticks: ticks(0, yMax, mini ? 3 : 5), format: (v) => digits(v), label: 'kg per kW' },
          bands: discs.low ? [{ x: P, low: discs.low, high: discs.high, color: COLOR.discs }] : [],
          lines: [...series.filter((d) => d.key !== 'discs'), discs].map((d) => ({
            x: P, y: d.kg_per_kw, color: color(d), end: true, name: nameOf(d), short: nameOf(d, 1),
          })),
          marks: [
            ...found.filter((f) => f.power_kw).map((f) => ({
              x: f.power_kw, y: f.kg_per_kw, color: COLOR.discs, r: mini ? 4 : 5,
              text: mini ? '' : `${f.verdict === 'win' ? 'Lighter' : 'Level'} from ${fmt.kw(round2(f.power_kw))}`,
              short: mini ? '' : fmt.kw(round2(f.power_kw)), above: f.verdict !== 'tie',
            })),
            ...(mine <= yMax && state.touched
              ? [{ x: state.power, y: mine, color: '#eef1fb', r: 4.5, text: mini ? 'Yours' : 'Your design, one pair', above: mine > discs.kg_per_kw[nearest(P, state.power)] }] : []),
          ],
        }],
        refs: [{ x: here, name: `SpaceX AI1, ${fmt.kw(here)}`, short: 'SpaceX AI1' }],
        drops: last ? [{ x: last.power_kw, y: last.kg_per_kw, name: fmt.kw(round2(last.power_kw)) }] : [],
        hover: {
          xs: P, start: nearest(P, state.power),
          read: (i) => ({
            title: `${fmt.kw(P[i])} satellite`,
            rows: [...series].sort((a, b) => b.kg_per_kw[i] - a.kg_per_kw[i]).map((d) => ({
              color: color(d), value: `${digits(d.kg_per_kw[i], 1)} kg/kW`,
              name: d.low ? `${nameOf(d)} (${digits(d.low[i], 1)} to ${digits(d.high[i], 1)})` : nameOf(d),
            })),
          }),
        },
      });
    },
    table: () => ({
      head: ['Power', 'Twin discs, kg/kW', 'Likely range', 'Pairs of discs',
        ...series.filter((d) => d !== discs).map((d) => `${nameOf(d)}, kg/kW`)],
      rows: P.map((p, i) => [fmt.kw(round2(p)), digits(discs.kg_per_kw[i], 2),
        `${digits(discs.low[i], 1)} to ${digits(discs.high[i], 1)}`, digits(discs.pairs[i]),
        ...series.filter((d) => d !== discs).map((d) => digits(d.kg_per_kw[i], 2))])
        .filter((_, i) => i % 4 === 0),
    }),
  });
}

const round2 = (v) => Number(v.toPrecision(2));
const lower = (t) => (/^[A-Z][a-z]/.test(t) ? t[0].toLowerCase() + t.slice(1) : t);
const list = (words) => (words.length < 2 ? words.join('')
  : `${words.slice(0, -1).join(', ')} and ${words[words.length - 1]}`);

// ------------------------------------------------------------------ 3. temperature along the disc

export function temperatureChart(figure, model) {
  return frame(figure, {
    title(state) {
      const { k } = model.film(state);
      return `The film glows at ${fmt.celsius(Math.max(...k))} near the hub and ${fmt.celsius(k[k.length - 1])} at the rim`;
    },
    sub: (state) => `Temperature of the film’s surface, from the axle to the rim of one ${digits(2 * model.at('radius_m', state), 1)} m disc.`,
    draw(plot, state, tip, name) {
      const { r, k } = model.film(state);
      const rim = r[r.length - 1];
      const t = k.map((v) => v - 273.15);
      const lo = Math.floor(Math.min(...t) / 5) * 5;
      const hi = Math.ceil(Math.max(...t) / 5) * 5;
      linePlot(plot, tip, {
        alt: `${name}. Use the arrow keys to read values.`,
        x: { domain: [0, rim], ticks: ticks(0, rim, 5), format: (v) => (v ? `${v} m` : '0'), label: 'Distance from the axle' },
        panels: [{
          height: 200,
          y: { domain: [lo, hi], ticks: ticks(lo, hi, 4), format: (v) => `${v} °C` },
          lines: [{ x: r, y: t, color: COLOR.discs, name: 'Oil film' }],
        }],
        hover: {
          xs: r, start: 0,
          read: (i) => ({ title: `${digits(r[i], 1)} m from the axle`,
            rows: [{ color: COLOR.discs, name: 'oil film', value: `${digits(t[i], 1)} °C` }] }),
        },
      });
    },
    table(state) {
      const { r, k } = model.film(state, 9);
      return { head: ['From the axle, m', 'Oil film, °C', 'Oil film, K'],
        rows: k.map((v, i) => [digits(r[i], 2), digits(v - 273.15, 1), digits(v, 1)]) };
    },
  });
}

// ------------------------------------------------------------------ 4. where the weight goes

export function massChart(figure, model) {
  const items = [...model.data.mass_items].sort((a, b) => b.kg - a.kg);
  const total = items.reduce((sum, d) => sum + d.kg, 0);
  const shown = items.filter((d) => d.kg >= 0.035 * total);
  const rest = items.filter((d) => d.kg < 0.035 * total);
  if (rest.length > 1) shown.push({ name: 'Everything smaller', kg: rest.reduce((a, d) => a + d.kg, 0), rest });
  else shown.push(...rest);
  const panels = model.data.panel_items.map((d) => ({ ...d, name: nameOf(d) })).sort((a, b) => a.kg - b.kg);
  const { power_kw: power } = model.data.headline;

  return frame(figure, {
    title: () => `The heaviest part is the ${lower(items[0].name)}, ${digits(items[0].kg)} of ${fmt.kg(total)}`,
    sub: () => `For ${fmt.kw(power)}. The discs are charged for everything, even the extra satellite that powers their pumps. The panel figures leave out pumps, power and margin.`,
    legend: () => [
      { color: COLOR.discs, name: 'Twin discs', mark: 'bar' },
      { color: COLOR.panels, name: 'Flat panels', mark: 'bar' },
    ],
    draw(plot, _state, tip, name) {
      const w = plot.clientWidth;
      const rows = [
        ...shown.map((d) => ({ ...d, color: COLOR.discs, item: true })),
        { name: 'Twin discs, total', kg: total, color: COLOR.discs, strong: true },
        ...panels.map((d) => ({ ...d, color: COLOR.panels, strong: true })),
      ];
      const above = w < 520;       // on a phone the names go above the bars
      const names = above ? 0 : Math.max(...rows.map((d) => textWidth(d.name, d.strong ? 14.5 : 13, d.strong ? 600 : 400))) + 14;
      const most = Math.max(total, ...panels.map((d) => d.kg));
      const X = scale({ domain: [0, most] }, names, w - 8 - textWidth('0,000 kg', 14, 700));
      const rowH = above ? 42 : 28;
      const lift = above ? 16 : 0;
      const height = rows.length * rowH + 14 + 26;
      const root = s('svg', { width: w, height, viewBox: `0 0 ${w} ${height}`, role: 'group',
        'aria-label': name });
      for (const t of ticks(0, most, w < 480 ? 2 : 4)) {
        root.append(s('line', { x1: X(t), x2: X(t), y1: 0, y2: height - 24, class: 'grid' }),
          label(X(t), height - 6, t ? `${digits(t)} kg` : '0', { class: 'tick', 'text-anchor': t || !above ? 'middle' : 'start' }));
      }
      let from = 0;
      rows.forEach((d, i) => {
        const y = i * rowH + (d.strong ? 8 : 0) + (i > shown.length ? 6 : 0);
        const start = d.item ? from : 0;
        if (d.item) from += d.kg;
        const px = Math.max(1.5, X(start + d.kg) - X(start));
        const marks = [
          label(0, y + (above ? 15 : 18), d.name, { class: d.strong ? 'name' : 'small' }),
          bar(X(start), y + 6 + lift, px, 16, d.color),
          label(X(start) + px + 7, y + 19 + lift, fmt.kg(d.kg), { class: d.strong ? 'value' : 'small' })];
        if (d.item && !above) marks.push(s('line', { x1: X(from), x2: X(from), y1: y + 22, y2: y + rowH + 6, class: 'leader' }));
        const detail = d.rest
          ? d.rest.map((r) => ({ name: r.name, value: fmt.kg(r.kg), color: d.color }))
          : [{ name: `${digits((100 * d.kg) / (d.item || d.kg === total ? total : d.kg))}% of the ${d.item ? 'discs' : 'total'}`, value: fmt.kg(d.kg), color: d.color },
            { name: 'for each kW', value: `${digits(d.kg / power, d.item ? 2 : 1)} kg` }];
        root.append(hotRow(tip, { x: 0, y, w, h: rowH, alt: `${d.name}: ${fmt.kg(d.kg)}` }, d.name,
          d.item || d.rest ? detail : detail.slice(1).concat({ name: 'in all', value: fmt.kg(d.kg), color: d.color }), ...marks));
      });
      plot.append(root);
    },
    table: () => ({
      head: ['Part', 'kg', 'kg for each kW'],
      rows: [...items, { name: 'Twin discs, total', kg: total }, ...panels]
        .map((d) => [d.name, digits(d.kg, d.kg < 10 ? 1 : 0), digits(d.kg / power, 2)]),
    }),
  });
}

// ------------------------------------------------------------------ 5. one trip round the Earth

export function orbitChart(figure, model) {
  const { t_s: seconds, sunlit, period_s: period } = model.data.orbit;
  const min = seconds.map((t) => t / 60);
  const first = sunlit.findIndex((v) => v < 0.5);
  const last = sunlit.length - 1 - [...sunlit].reverse().findIndex((v) => v < 0.5);
  const dip = (run) => {
    const light = Math.max(...run.mean_k);
    return light - Math.min(...run.mean_k);
  };
  return frame(figure, {
    title(state) {
      const run = model.data.orbit[state.eclipse];
      const c = digits(dip(run), dip(run) < 3 ? 1 : 0);
      return state.eclipse === 'full'
        ? `At full power, the shadow cools the discs by only ${c} °C`
        : `Easing off in the shadow cools the discs by ${c} °C`;
    },
    sub: () => `One orbit takes ${digits(period / 60)} minutes, and ${digits(min[last] - min[first])} of them are in Earth’s shadow.`,
    legend: () => [
      { color: COLOR.discs, name: 'Average, with the hub-to-rim range', mark: 'band' },
      { color: COLOR.quiet, name: 'Computing power' },
    ],
    draw(plot, state, tip, name) {
      const run = model.data.orbit[state.eclipse];
      const C = (list) => list.map((k) => k - 273.15);
      const all = [...model.data.orbit.throttled.rim_k, ...model.data.orbit.full.rim_k];
      const lo = Math.floor((Math.min(...all) - 273.15) / 10) * 10;
      const hi = Math.ceil((Math.max(...run.hub_k, ...model.data.orbit.full.hub_k) - 273.15) / 10) * 10;
      const pMax = Math.max(...model.data.orbit.full.power_kw) * 1.12;
      linePlot(plot, tip, {
        alt: `${name}. Use the arrow keys to read values.`,
        x: { domain: [0, period / 60], ticks: ticks(0, period / 60, 5), format: (v) => digits(v), label: 'Minutes into the orbit' },
        shades: [{ from: min[first], to: min[last], name: 'Earth’s shadow' }],
        panels: [
          { height: 170,
            y: { domain: [lo, hi], ticks: ticks(lo, hi, 4), format: (v) => `${v} °C`, label: 'Oil film' },
            bands: [{ x: min, low: C(run.rim_k), high: C(run.hub_k), color: COLOR.discs }],
            lines: [{ x: min, y: C(run.mean_k), color: COLOR.discs, name: 'Average' }] },
          { height: 70,
            y: { domain: [0, pMax], ticks: ticks(0, pMax, 2), format: (v) => `${v} kW`, label: 'Computing power' },
            lines: [{ x: min, y: run.power_kw, color: COLOR.quiet, name: 'Power' }] },
        ],
        hover: {
          xs: min, start: 0,
          read: (i) => ({ title: `${digits(min[i])} min, ${sunlit[i] < 0.5 ? 'in shadow' : 'in sunlight'}`, rows: [
            { color: COLOR.discs, name: 'at the hub', value: fmt.celsius(run.hub_k[i]) },
            { color: COLOR.discs, name: 'average', value: fmt.celsius(run.mean_k[i]) },
            { color: COLOR.discs, name: 'at the rim', value: fmt.celsius(run.rim_k[i]) },
            { color: COLOR.quiet, name: 'computing', value: fmt.kw(run.power_kw[i]) }] }),
        },
      });
    },
    table(state) {
      const run = model.data.orbit[state.eclipse];
      const every = Math.max(1, Math.round(min.length / 24));
      return { head: ['Minutes', 'Sun or shadow', 'Computing, kW', 'Hub, °C', 'Average, °C', 'Rim, °C'],
        rows: min.map((m, i) => [digits(m), sunlit[i] < 0.5 ? 'Shadow' : 'Sun', digits(run.power_kw[i]),
          ...['hub_k', 'mean_k', 'rim_k'].map((k) => digits(run[k][i] - 273.15, 1))]).filter((_, i) => i % every === 0) };
    },
  });
}

// ------------------------------------------------------------------ 6. how fast to spin

export function spinChart(figure, model) {
  const rpm = [];
  const all = model.data.axes.rpm;
  for (let v = all[0]; v <= all[all.length - 1]; v += 1) rpm.push(v);
  const weigh = (state) => rpm.map((v) => model.at('system_kg', { ...state, rpm: v }));
  const best = (kg) => kg.indexOf(Math.min(...kg));
  return frame(figure, {
    title: (state) => `About ${rpm[best(weigh(state))]} rpm is lightest, and close to it is nearly as good`,
    brief: (state) => `About ${rpm[best(weigh(state))]} rpm is the lightest spin rate`,
    sub(state) {
      const kg = weigh(state);
      const good = rpm.filter((_, i) => kg[i] <= 1.02 * Math.min(...kg));
      return `Slower, the oil film gets thick and heavy. Faster, the pumps work harder. Anything from ${good[0]} to ${good[good.length - 1]} rpm is within 2%.`;
    },
    legend: () => [
      { color: COLOR.discs, name: 'Whole radiator' },
      { color: COLOR.quiet, name: 'Oil on board' },
    ],
    draw(plot, state, tip, name, mini) {
      const kg = weigh(state);
      const oil = rpm.map((v) => model.at('oil_kg', { ...state, rpm: v }));
      const watts = rpm.map((v) => model.at('pump_w', { ...state, rpm: v }));
      const top = Math.max(...kg) * (mini ? 1.3 : 1.08);
      const i = best(kg);
      const mine = model.at('system_kg', state);
      linePlot(plot, tip, {
        mini,
        alt: `${name}. Use the arrow keys to read values.`,
        x: { domain: [rpm[0], rpm[rpm.length - 1]], ticks: ticks(rpm[0], rpm[rpm.length - 1], mini ? 3 : 6), format: (v) => `${digits(v)}${mini ? ' rpm' : ''}`, label: 'Turns a minute (rpm)' },
        panels: [{
          height: 210,
          y: { domain: [0, top], ticks: ticks(0, top, mini ? 3 : 4), format: (v) => digits(v), label: 'kg' },
          lines: [
            { x: rpm, y: oil, color: COLOR.quiet, name: 'Oil on board', short: 'Oil', end: true },
            { x: rpm, y: kg, color: COLOR.discs, name: 'Whole radiator', short: 'Total', end: true }],
          marks: [
            { x: state.rpm, y: mine, color: '#eef1fb', r: 4.5, text: Math.abs(state.rpm - rpm[i]) > 3 ? `Set to ${digits(state.rpm)}` : `Set to ${digits(state.rpm)}, lightest at ${rpm[i]}`, short: `Set to ${digits(state.rpm)}` },
            ...(Math.abs(state.rpm - rpm[i]) > 3 ? [{ x: rpm[i], y: kg[i], color: COLOR.discs, text: `Lightest at ${rpm[i]}`, above: false }] : [])],
        }],
        hover: {
          xs: rpm, start: nearest(rpm, state.rpm),
          read: (k) => ({ title: `${rpm[k]} rpm`, rows: [
            { color: COLOR.discs, name: 'whole radiator', value: fmt.kg(kg[k]) },
            { color: COLOR.quiet, name: 'oil on board', value: fmt.kg(oil[k]) },
            { name: 'pump power', value: `${digits(watts[k] / 1000, 1)} kW` }] }),
        },
      });
    },
    table(state) {
      const kg = weigh(state);
      return { head: ['rpm', 'Whole radiator, kg', 'Oil on board, kg', 'Pumps, kW'],
        rows: rpm.map((v, k) => [String(v), digits(kg[k]), digits(model.at('oil_kg', { ...state, rpm: v })),
          digits(model.at('pump_w', { ...state, rpm: v }) / 1000, 2)]).filter((_, k) => k % 5 === 0) };
    },
  });
}

// ------------------------------------------------------------------ 7. turning, one disc or two

export function turnChart(figure, model) {
  const { t_s: t, asked_deg: asked, twin, single } = model.data.turn;
  const h = model.data.headline;
  const reached = (run) => run.q.map(([w, x]) => (2 * Math.atan2(x, w) * 180) / Math.PI);
  const two = reached(twin);
  const one = reached(single);
  return frame(figure, {
    title: () => `Two discs follow the turn. One disc gets stuck at ${digits(h.single_stuck_at_deg)}°`,
    sub: () => `Both satellites are told to turn ${digits(Math.max(...asked))}° with the same steering, one space-station gyro.`,
    legend: () => [
      { color: COLOR.discs, name: 'Twin discs' },
      { color: COLOR.quiet, name: 'One big disc' },
    ],
    draw(plot, _state, tip, name) {
      const top = Math.ceil((Math.max(...asked) + 2) / 5) * 5;
      linePlot(plot, tip, {
        alt: `${name}. Use the arrow keys to read values.`,
        x: { domain: [0, t[t.length - 1]], ticks: ticks(0, t[t.length - 1], 6), format: (v) => `${v} s`, label: 'Time since the turn began' },
        panels: [{
          height: 210,
          y: { domain: [-5, top], ticks: ticks(0, top, 4), format: (v) => `${v}°`, label: 'Angle reached' },
          lines: [
            { x: t, y: one, color: COLOR.quiet, name: 'One disc', short: 'One', end: true },
            { x: t, y: two, color: COLOR.discs, name: 'Twin discs', short: 'Twin', end: true }],
          marks: [{ x: h.single_stuck_after_s, y: one[nearest(t, h.single_stuck_after_s)], color: COLOR.quiet,
            text: 'One disc: steering gyro is full', short: 'Steering gyro full', clear: 48 }],
        }],
        hover: {
          xs: t, start: 0,
          read: (i) => ({ title: `After ${t[i]} s`, rows: [
            { name: 'asked for', value: `${digits(asked[i], 1)}°` },
            { color: COLOR.discs, name: 'twin discs, off target', value: `${digits(twin.error_deg[i], 2)}°` },
            { color: COLOR.quiet, name: 'one disc, off target', value: `${digits(single.error_deg[i], 1)}°` }] }),
        },
      });
    },
    table: () => ({
      head: ['Seconds', 'Asked, °', 'Twin discs off by, °', 'One disc off by, °'],
      rows: t.map((v, i) => [String(v), digits(asked[i], 1), digits(twin.error_deg[i], 2), digits(single.error_deg[i], 1)])
        .filter((_, i) => i % 20 === 0),
    }),
  });
}

// ------------------------------------------------------------------ small pictures for the achievements

const MM = 0.215;                                          // pixels to a millimetre in the oil picture
const DRUM = { kg: 227, wide: 584 * MM, tall: 876 * MM };  // a 208-litre steel drum of the usual oil
const CUP = { kg: 0.25, wide: 86 * MM, tall: 78 * MM };    // a cup

const PICTURES = {
  /** A year of oil lost by the spray cooler, in steel drums. */
  drums(model) {
    const lost = model.data.loss.designs.find((d) => d.key === 'droplet_meph').kg_yr / DRUM.kg;
    const [w, h] = [DRUM.wide, DRUM.tall];
    const drums = Array.from({ length: Math.ceil(lost) }, (_, i) => {
      const x = 2 + i * (w + 14);
      const oil = (h - 10) * Math.min(1, lost - i);
      const ribs = [1 / 3, 2 / 3].map((v) => 2 + h * v);
      return s('g', {},
        s('rect', { x: x + 4, y: h - 3 - oil, width: w - 8, height: oil, rx: 4, fill: COLOR.droplet }),
        s('rect', { x, y: 2, width: w, height: h, rx: 8, class: 'can' }),
        ...ribs.map((y) => s('line', { x1: x - 1.5, x2: x + w + 1.5, y1: y, y2: y, class: 'can' })));
    });
    return [drums.length * (w + 14) - 10, h + 4, ...drums];
  },

  /** And by the discs, in a cup, drawn to the same scale. */
  cup(model) {
    const level = model.data.loss.designs.find((d) => d.key === 'discs_meph').kg_yr / CUP.kg;
    const [w, h, x] = [CUP.wide, CUP.tall, 60];
    const y = DRUM.tall + 2 - h;
    const oil = (h - 3) * level;
    return [140, DRUM.tall + 4,
      s('path', { d: `M${x + w / 2} ${y - 46}v30m-6 -7l6 7l6 -7`, class: 'pointer' }),
      s('rect', { x: x + 1.5, y: y + h - 1.5 - oil, width: w - 3, height: oil, fill: COLOR.discs }),
      s('path', { d: `M${x} ${y}v${h}h${w}v${-h}M${x + w} ${y + 4}h6v6h-6`, class: 'can' })];
  },

  /** One wheel for each space-station gyro. The last one may be only part of a wheel. */
  wheels(model) {
    const n = model.data.headline.single_iss_gyros;
    const wheels = Array.from({ length: Math.ceil(n) }, (_, i) => {
      const x = 24 + i * 52;
      const hidden = 100 * (1 - Math.min(1, n - i));
      const spokes = [0, 60, 120].map((a) => {
        const [dx, dy] = [19 * Math.cos((a * Math.PI) / 180), 19 * Math.sin((a * Math.PI) / 180)];
        return `M${x - dx} ${24 - dy}L${x + dx} ${24 + dy}`;
      });
      return s('g', { style: `clip-path: inset(0 ${hidden}% 0 0)` },
        s('circle', { cx: x, cy: 24, r: 20, class: 'wheel' }),
        s('path', { d: spokes.join(''), class: 'spoke' }),
        s('circle', { cx: x, cy: 24, r: 5, class: 'hub' }));
    });
    return [wheels.length * 52, 48, ...wheels];
  },

  /** How many times faster the usual oil evaporates, in dots, to the nearest hundred. */
  dots(model) {
    const steam = (key) => model.data.loss.designs.find((d) => d.key === key)
      .parts.find((p) => p.key === 'evaporation').kg_yr;
    const n = Math.round(steam('discs_dc705') / steam('discs_meph') / 100) * 100;
    const [across, gap] = [70, 5.8];
    const d = Array.from({ length: n }, (_, i) => (
      `M${3 + (i % across) * gap} ${3 + Math.floor(i / across) * gap}h0`)).join('');
    return [across * gap, Math.ceil(n / across) * gap, s('path', { d, class: 'crumbs' })];
  },
  dot: () => [120, 174,
    s('path', { d: 'M60 104v36m-6 -7l6 7l6 -7', class: 'pointer' }),
    s('circle', { cx: 60, cy: 162, r: 10, class: 'around' }),
    s('path', { d: 'M60 162h0', class: 'crumbs' })],

  /** Earth in a cloud of satellites. A picture, not a count. */
  swarm() {
    const d = Array.from({ length: 330 }, (_, i) => {
      const [r, a] = [27 + 30 * Math.sqrt(i / 330), i * 2.39996];
      return `M${(59 + r * Math.cos(a)).toFixed(1)} ${(59 + r * Math.sin(a)).toFixed(1)}h0`;
    }).join('');
    return [118, 118, s('circle', { cx: 59, cy: 59, r: 19, class: 'earth' }), s('path', { d, class: 'swarm' })];
  },

  /** One tick for each check. */
  ticks(_model, count) {
    const [across, wide, tall] = [15, 28, 29];
    const d = Array.from({ length: count }, (_, i) => (
      `M${5 + (i % across) * wide} ${13 + Math.floor(i / across) * tall}l6 6l11 -13`)).join('');
    return [across * wide, Math.ceil(count / across) * tall, s('path', { d, class: 'tickmarks' })];
  },
};

/** Fill an empty <svg data-draw="drums"> with one of the pictures above. */
export function drawPicture(svg, model) {
  const [w, h, ...shapes] = PICTURES[svg.dataset.draw](model, Number(svg.dataset.count));
  add(svg, { viewBox: `0 0 ${w} ${h}`, width: w, height: h, style: `--wide: ${w}` }, shapes);
}
