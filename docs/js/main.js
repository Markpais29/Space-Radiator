// Page state: sliders, live numbers, charts and the 3D view.
// No physics here. Python solved a grid of designs (data/model.json) and this looks values up.

import {
  crossoverChart, fmt, lossChart, massChart, orbitChart, spinChart, temperatureChart, turnChart,
} from './charts.js';

const LOOK = 'real';     // how the 3D view opens: 'real' (cut open, with labels) or 'heat'

const $ = (q, from = document) => from.querySelector(q);
const $$ = (q, from = document) => [...from.querySelectorAll(q)];
const { digits, kg, kw, celsius } = fmt;

// ------------------------------------------------------------------ the lookup table

/**
 * A smooth curve through solved points that never overshoots them (Steffen's monotone cubic).
 * `value(i)` gives the height at xs[i]. Only the four points around x are read.
 */
function curve(xs, value, x) {
  let i = 0;
  while (i < xs.length - 2 && x > xs[i + 1]) i++;
  const first = Math.max(0, i - 1);
  const X = xs.slice(first, i + 3);
  const Y = X.map((_, k) => value(first + k));
  const wide = (k) => X[k + 1] - X[k];
  const rise = (k) => (Y[k + 1] - Y[k]) / wide(k);
  const slope = (k) => {      // at X[k], from the parabola through it and its neighbours
    const [a, b] = [rise(k - 1), rise(k)];
    const p = (a * wide(k) + b * wide(k - 1)) / (wide(k - 1) + wide(k));
    return (Math.sign(a) + Math.sign(b)) * Math.min(Math.abs(a), Math.abs(b), Math.abs(p) / 2);
  };
  const k = i - first;
  const start = k > 0 ? slope(k) : (3 * rise(k) - slope(k + 1)) / 2;
  const end = k + 2 < X.length ? slope(k + 1) : (3 * rise(k) - slope(k)) / 2;
  const t = Math.min(1, Math.max(0, (x - X[k]) / wide(k)));
  const u = 1 - t;
  return u * u * (1 + 2 * t) * Y[k] + t * t * (3 - 2 * t) * Y[k + 1] + wide(k) * t * u * (u * start - t * end);
}

function createModel(data) {
  const { axes, grid, profile, headline: h } = data;
  const [P, R] = [axes.power_kw.map(Math.log), axes.rpm.map(Math.log)];
  const usual = { power: h.power_kw, rpm: h.rpm, fluid: h.fluid, coating: h.coating };

  /** Look between the solved designs, in log power and log rpm. `read(i)` is one entry of the table. */
  function between(read, { power, rpm, fluid, coating }) {
    const block = axes.coating.indexOf(coating) * axes.fluid.length + axes.fluid.indexOf(fluid);
    const row = (p) => curve(R, (r) => read((block * P.length + p) * R.length + r), Math.log(rpm));
    return curve(P, row, Math.log(power));
  }

  const model = {
    data,
    usual,

    /** Every field is close to a power law, so look up its log. */
    at: (field, state) => Math.exp(between((i) => Math.log(grid[field][i]), state)),

    /** Film temperature (K) at each profile.x, which runs from 0 at the hub to 1 at the rim. */
    temps: (state) => profile.x.map((_, k) => (
      between((i) => profile.temp_k[i * profile.x.length + k], state))),

    /** The same as a smooth line: metres from the axle, and K. */
    film(state, points = 41) {
      const rim = model.at('radius_m', state);
      const known = model.temps(state);
      const share = Array.from({ length: points }, (_, i) => i / (points - 1));
      return { r: share.map((v) => h.hub_radius_m + v * (rim - h.hub_radius_m)),
        k: share.map((v) => curve(profile.x, (i) => known[i], v)) };
    },

    /** The lightest way to share the job between smaller pairs. n pairs are n times one pair. */
    split(state) {
      let best = { pairs: 1, kg: model.at('system_kg', state) };
      for (let n = 2; state.power / n >= axes.power_kw[0]; n++) {
        for (const rpm of axes.rpm) {
          const kg = n * model.at('system_kg', { ...state, rpm, power: state.power / n });
          if (kg < best.kg) best = { pairs: n, kg };
        }
      }
      if (best.pairs > 1 && state.fluid === h.fluid && state.coating === h.coating) {
        const { power_kw: size, series } = data.crossover;       // say what the chart says
        const near = size.reduce((a, b) => (Math.abs(b - state.power) < Math.abs(a - state.power) ? b : a));
        best.pairs = series.find((d) => d.key === 'discs').pairs[size.indexOf(near)];
      }
      return best;
    },

    /** The four designs of the oil-loss chart, rescaled from the default design to the sliders. */
    loss(state) {
      const size = state.power / usual.power;    // droplet sheet area and oil flow follow power
      return ['droplet_dc705', 'droplet_meph', 'discs_dc705', 'discs_meph'].map((key) => {
        const design = data.loss.designs.find((d) => d.key === key);
        if (key.startsWith('droplet')) return rescale(design, () => size);
        const swap = key === 'discs_meph' && state.fluid === 'me2';
        const fluid = swap ? 'me2' : design.fluid;
        const steam = model.at('evaporation_kg_yr', { ...state, fluid })
          / model.at('evaporation_kg_yr', { ...usual, fluid: design.fluid });
        const area = (model.at('radius_m', { ...state, fluid }) / model.at('radius_m', usual)) ** 2;
        const by = { evaporation: steam, meteoroids: area, strays: size };
        const out = rescale(design, (part) => by[part] ?? size);
        return swap ? { ...out, name: `Twin discs, ${data.labels.fluid.me2.name}` } : out;
      });
    },

    /** Weight of each kind of flat panel for the same job, kg. */
    panels: (state) => Object.fromEntries(
      data.panel_items.map((d) => [d.key, (d.kg * state.power) / h.power_kw])),
  };
  return model;
}

function rescale(design, factor) {
  const fields = ['kg_yr', 'low_kg_yr', 'high_kg_yr'];
  const parts = design.parts.map((p) => (
    { ...p, ...Object.fromEntries(fields.map((f) => [f, p[f] * factor(p.key)])) }));
  const sums = fields.map((f) => [f, parts.reduce((sum, p) => sum + p[f], 0)]);
  return { ...design, parts, ...Object.fromEntries(sums) };
}

// ------------------------------------------------------------------ numbers that go into the text

const WORTH_SAYING = 0.05;     // mention smaller pairs once they save this share of the weight

function numbers(model, state) {
  const { headline: h, alternatives: other } = model.data;
  const at = (field) => model.at(field, state);
  const loss = model.loss({ ...state, fluid: h.fluid });
  const yearly = (d) => d.parts.reduce((sum, p) => sum + p.kg_yr, 0);
  const panels = model.panels(state);
  const weight = at('system_kg');
  const split = model.split(state);
  const saves = 1 - split.kg / weight;
  const better = split.pairs > 1 && saves > WORTH_SAYING;
  const { options } = model.data.orbit;
  const { ai1, marks } = model.data.crossover;
  const gyros = at('single_momentum_nms') / (h.single_momentum_nms / h.single_iss_gyros);
  return {
    power: kw(state.power),
    disc: `${digits(2 * at('radius_m'), 1)} m`,
    apart: `${digits(at('gap_m'), 1)} m`,
    weight: kg(weight),
    per_kw: `${digits(weight / state.power, 1)} kg`,
    split: better ? `lighter as ${split.pairs} smaller pairs` : '',
    split_long: better ? `Split into ${split.pairs} smaller pairs, it would weigh ${digits(100 * saves)}% less.` : '',
    vs_station: compare(weight, panels.panel_iss),
    vs_goal: compare(weight, panels.panel_goal),
    wins_from: kw(Number(Math.max(...marks.map((m) => m.power_kw)).toPrecision(2))),
    ai1_weight: kg(ai1.satellite_kg),
    ai1_ratio: `${digits(1000 / ai1.satellite_kg_per_kw)} kW per ton`,
    break_even: `${digits(ai1.break_even_kg_per_m2, 1)} kg/m²`,
    oil: kg(at('oil_kg')),
    evaporation: kg(at('evaporation_kg_yr')),
    film: `${digits(at('film_hub_mm'), 1)} to ${digits(at('film_rim_mm'), 1)} mm`,
    pumps: `${digits(at('pump_w') / 1000, 1)} kW`,
    pump_share: `${digits(at('pump_w') / state.power / 10, 1)}%`,
    droplet_loss: kg(yearly(loss[0])),
    panel_area: `${digits((h.panel_area_m2 * state.power) / h.power_kw)} m²`,
    panel_weight: `${digits(panels.panel_goal)} to ${digits(panels.panel_iss)} kg`,
    panel_temp: celsius(h.panel_temp_k),
    panel_moving: 'Just pumps',
    single_disc: `${digits(2 * at('single_radius_m'), 1)} m`,
    single_spin: `${digits(Number(at('single_momentum_nms').toPrecision(3)))} N·m·s`,
    single_gyros: digits(gyros, gyros < 10 ? 1 : 0),
    axle_twist: `${digits(h.axle_twist_nm)} N·m`,
    twin_error: `${digits(h.twin_worst_error_deg, 1)}°`,
    stuck_at: `${digits(h.single_stuck_at_deg)}°`,
    asked: `${digits(Math.max(...model.data.turn.asked_deg))}°`,
    wobble: `${digits(h.wobble_period_s)} s`,
    oil_temp: celsius((h.t_in_k + h.t_out_k) / 2),
    orbit_min: digits(model.data.orbit.period_s / 60),
    shadow_extra: kg(other.long_shadows.extra_kg),
    shadow_total: kg(other.long_shadows.kg),
    too_cold: `${digits(100 * options.find((d) => !d.safe).share)}%`,
    base_disc: `${digits(h.disc_diameter_m, 1)} m`,
    two_pairs_disc: `${digits(other.two_pairs.disc_diameter_m, 1)} m`,
    two_pairs_less: `${digits(other.two_pairs.lighter_percent)}%`,
  };
}

function compare(mine, theirs) {
  const percent = Math.round(100 * (mine / theirs - 1));
  if (Math.abs(percent) < 4) return 'about as heavy as';
  return `${digits(Math.abs(percent))}% ${percent < 0 ? 'lighter' : 'heavier'} than`;
}

/** The live numbers for each version of the satellite: label, which number, small print. */
const LIVE = {
  twin: [
    ['Each disc', 'disc', (n) => `across,\n${n.apart} apart`],
    ['Radiator weight', 'weight', (n) => `${n.per_kw} per kW${n.split && '\n'}${n.split}`],
    ['Oil evaporated', 'evaporation', (n) => `a year, of ${n.oil} on board`],
    ['Oil film', 'film', () => 'thick, hub to rim'],
    ['Pumps use', 'pumps', (n) => `${n.pump_share} of computing`],
  ],
  single: [
    ['The disc', 'single_disc', () => 'across'],
    ['Stored spin', 'single_spin', (n) => `like ${n.single_gyros} space-station gyros`],
    ['Asked to turn', 'asked', (n) => `gets stuck at ${n.stuck_at}`],
    ['Then it wobbles', 'wobble', () => 'for each swing'],
  ],
  panels: [
    ['Panel area', 'panel_area', () => 'on one side'],
    ['Radiator weight', 'panel_weight', () => 'from NASA’s stretch goal to the space station’s kind'],
    ['Panel temperature', 'panel_temp', () => 'on both faces'],
    ['Moving parts', 'panel_moving', () => 'nothing big spins'],
  ],
};

// ------------------------------------------------------------------ start

const response = await fetch('data/model.json');
const model = createModel(await response.json());
const { axes, labels } = model.data;

const calm = matchMedia('(prefers-reduced-motion: reduce)');
const roomy = matchMedia('(min-width: 1041px)');       // the panels float over the 3D view
const state = {
  ...model.usual, speed: 60, version: 'twin', view: 'close', eclipse: 'throttled',
  look: LOOK, labels: roomy.matches, touched: false,
};

// ---- charts: all drawn at the start, so links land in the right place. After that a chart is
// only redrawn when something changed and it is near the screen.

const makers = {
  loss: lossChart, crossover: crossoverChart, mass: massChart, turn: turnChart,
  orbit: orbitChart, spin: spinChart, temperature: temperatureChart,
};
const charts = $$('figure[data-chart]').map((figure) => (
  { figure, redraw: makers[figure.dataset.chart](figure, model), near: true, stale: true }));
const watcher = new IntersectionObserver((entries) => {
  for (const e of entries) charts.find((c) => c.figure === e.target).near = e.isIntersecting;
  drawCharts();
}, { rootMargin: '300px' });

function drawCharts() {
  for (const c of charts) {
    if (c.near && c.stale) { c.redraw({ ...state }); c.stale = false; }
  }
}

// ---- the 3D view. The rest of the page works without it.

let scene = null;
let shown = { version: 'twin', view: 'close', eclipse: 'throttled', look: LOOK };   // how the scene starts
async function startScene() {
  const box = $('#view');
  try {
    const { createScene } = await import('./scene.js');
    scene = createScene(box, { model: model.data, look: LOOK });
    if (!$('canvas', box)) { scene.dispose(); throw new Error('no WebGL'); }
    scene.onTick(tick);
  } catch (error) {
    console.warn('3D view unavailable:', error);
    document.documentElement.classList.add('no-3d');
    scene = null;
    return;
  }
  for (const node of $$('#heat, .needs-look')) node.hidden = !scene.setLook;
  $('#labels').hidden = !scene.setLabels;
  makeRoom();
  updateScene();
  const watch = new ResizeObserver(makeRoom);
  for (const q of ['#view', '.brief', '.side', '.deck']) watch.observe($(q));
}

/** Tell the 3D view what the panels cover, so the satellite and its labels keep to the open part. */
function makeRoom() {
  if (!scene?.setInsets) return;
  const view = $('#view').getBoundingClientRect();
  const [top, brief, side, deck] = ['.top', '.brief', '.side', '.deck'].map((q) => $(q).getBoundingClientRect());
  const floating = roomy.matches;
  scene.setInsets({
    top: (floating ? top : brief).bottom - view.top,
    right: floating ? view.right - side.left : 0,
    bottom: floating ? view.bottom - deck.top : 0,
    left: 0,
    avoid: floating
      ? [{ left: brief.left - view.left, top: brief.top - view.top, width: brief.width, height: brief.height }] : [],
  });
}

function updateScene() {
  if (!scene) return;
  const design = [state.power, state.rpm, state.fluid, state.coating].join();
  if (design !== shown.design) {
    scene.setDesign({
      radius: model.at('radius_m', state), gap: model.at('gap_m', state), rpm: state.rpm,
      x: model.data.profile.x, temps: model.temps(state),
      filmHubMm: model.at('film_hub_mm', state), filmRimMm: model.at('film_rim_mm', state),
      singleRadius: model.at('single_radius_m', state),
      panelArea: (model.data.headline.panel_area_m2 * state.power) / model.usual.power,
    });
  }
  if (state.look !== shown.look) scene.setLook?.(state.look);
  if (state.labels !== shown.labels) scene.setLabels?.(state.labels);
  if (state.version !== shown.version) scene.setVersion(state.version);
  if (state.view !== shown.view) scene.setView(state.view);
  if (state.speed !== shown.speed) scene.setSpeed(state.speed);
  if (state.eclipse !== shown.eclipse) scene.setEclipseMode(state.eclipse);
  shown = { ...state, design };
}

// ---- turning to the ground station

let turning = false;
const turnButton = $('#turn');
const readout = $('#readout');

function setTurning(on) {
  turning = on;
  if (scene) { if (on) scene.startTurn(); else scene.stopTurn(); }
  turnButton.setAttribute('aria-pressed', String(on));
  turnButton.textContent = on ? 'Stop turning' : 'Turn to ground station';
}

function tick(t) {
  const dark = t.sunlit < 0.5;
  const text = turning && t.asked_deg !== undefined
    ? `Asked for ${digits(t.asked_deg)}°, off by ${digits(t.error_deg, 1)}°`
    : dark ? 'In Earth’s shadow' : 'In sunlight';
  if (readout.textContent !== text) readout.textContent = text;
  readout.classList.toggle('dark', dark);
}

// ---- controls

const span = Math.log(axes.power_kw[axes.power_kw.length - 1] / axes.power_kw[0]);
const fromPower = (p) => (1000 * Math.log(p / axes.power_kw[0])) / span;
function toPower(v) {   // slider position to round-number kW
  const raw = axes.power_kw[0] * Math.exp((v / 1000) * span);
  const step = raw < 250 ? 5 : raw < 500 ? 10 : 25;
  return Math.round(raw / step) * step;
}
function toSpeed(v) {
  const x = 10 ** (v / 100);
  return x < 10 ? Math.round(x) : Math.round(x / 10) * 10;
}

/** Move a slider and say its value. The track is painted up to `--at`; `--home` marks the default. */
function setSlider(id, position, text) {
  const slider = $(`#${id}`);
  slider.value = position;
  const share = (slider.value - slider.min) / (slider.max - slider.min);
  slider.style.setProperty('--at', share);
  if (!slider.style.getPropertyValue('--home')) slider.style.setProperty('--home', share);
  slider.setAttribute('aria-valuetext', text);
  $(`#${id}-out`).textContent = text;
}

for (const [id, words] of [['fluid', labels.fluid], ['coating', labels.coating]]) {
  $(`#${id}`).append(...axes[id].map((key) => new Option(words[key].name, key)));
}
$('#rpm').min = axes.rpm[0];
$('#rpm').max = axes.rpm[axes.rpm.length - 1];

function set(changes) {
  Object.assign(state, changes);
  charts.forEach((c) => { c.stale = true; });
  requestAnimationFrame(render);
}

const read = { power: (v) => toPower(+v), rpm: (v) => +v, speed: (v) => toSpeed(+v), fluid: (v) => v, coating: (v) => v };
document.addEventListener('input', ({ target }) => {
  if (read[target.id]) set({ [target.id]: read[target.id](target.value), touched: state.touched || target.id !== 'speed' });
});
$('#controls').addEventListener('reset', (e) => {
  e.preventDefault();
  set({ ...model.usual, touched: false });
});
document.addEventListener('change', ({ target }) => {
  if (!['version', 'view', 'eclipse'].includes(target.name)) return;
  if (target.name !== 'eclipse' && turning) setTurning(false);
  set({ [target.name]: target.value });
});
turnButton.addEventListener('click', () => setTurning(!turning));
$('#heat').addEventListener('click', () => set({ look: state.look === 'heat' ? 'real' : 'heat' }));
$('#labels').addEventListener('click', () => set({ labels: !state.labels }));

// Buttons in the text that show something in the 3D view, like data-show="version:single turn"
document.addEventListener('click', ({ target }) => {
  const steps = target.closest('[data-show]')?.dataset.show.split(' ');
  if (!steps) return;
  if (turning) setTurning(false);
  set(Object.fromEntries(steps.filter((t) => t.includes(':')).map((t) => t.split(':'))));
  $('#view').scrollIntoView({ behavior: calm.matches ? 'auto' : 'smooth', block: 'start' });
  if (steps.includes('turn')) setTimeout(() => setTurning(true), calm.matches ? 0 : 700);
});

// ---- live numbers

/** Shows text like "3.2 to 0.6 mm": numbers large, words small. New numbers glide from the old. */
function makeValue() {
  const box = document.createElement('dd');
  let text = '';
  let words = null;
  let now = [];
  let nodes = [];
  let frame = 0;
  return {
    box,
    set(next) {
      if (next === text) return;
      text = next;
      cancelAnimationFrame(frame);
      const parts = text.split(/(\d[\d,]*(?:\.\d+)?)/);        // words at even places, numbers at odd
      const numbers = parts.filter((_, i) => i % 2);
      const goal = numbers.map((t) => Number(t.replaceAll(',', '')));
      const places = numbers.map((t) => t.split('.')[1]?.length ?? 0);
      const write = () => nodes.forEach((node, i) => { node.data = digits(now[i], places[i]); });
      const wording = parts.filter((_, i) => i % 2 === 0).join('#');
      if (wording !== words || calm.matches) {
        words = wording;
        now = goal;
        nodes = numbers.map((t) => document.createTextNode(t));
        box.replaceChildren(...(numbers.length ? parts.map((t, i) => {
          if (i % 2) return nodes[(i - 1) / 2];
          const small = document.createElement('small');
          small.textContent = t;
          return small;
        }) : [text]));
        return;
      }
      const from = now;
      let began;
      const step = (ms) => {
        began ??= ms;
        const t = Math.min(1, (ms - began) / 260);
        now = goal.map((v, i) => from[i] + (v - from[i]) * (1 - (1 - t) ** 3));
        write();
        if (t < 1) frame = requestAnimationFrame(step);
      };
      frame = requestAnimationFrame(step);
    },
  };
}

let tiles = { version: null, list: [] };
function drawTiles(n) {
  if (tiles.version !== state.version) {
    tiles = { version: state.version, list: LIVE[state.version].map(([title]) => {
      const [tile, name, note] = ['div', 'dt', 'dd'].map((tag) => document.createElement(tag));
      const value = makeValue();
      name.textContent = title;
      note.className = 'note';
      tile.append(name, value.box, note);
      return { tile, value, note };
    }) };
    $('#live').replaceChildren(...tiles.list.map((t) => t.tile));
  }
  LIVE[state.version].forEach(([, key, small], i) => {
    tiles.list[i].value.set(n[key]);
    tiles.list[i].note.textContent = small(n);
  });
}

// ---- draw everything that isn't the 3D view

const ASIDE = {
  real: 'The orange glow is drawn in so you can see it. Real infrared is invisible.',
  heat: 'Heat vision: the colours show temperature.',
};

function render() {
  const n = numbers(model, state);
  for (const node of $$('[data-n]')) {
    const text = n[node.dataset.n] ?? '';
    if (node.textContent !== text) node.textContent = text;
  }
  drawTiles(n);

  setSlider('power', fromPower(state.power), kw(state.power));
  setSlider('rpm', state.rpm, `${state.rpm} rpm`);
  setSlider('speed', 100 * Math.log10(state.speed), state.speed === 1 ? 'real time' : `${state.speed}×`);
  $('#fluid').value = state.fluid;
  $('#coating').value = state.coating;
  for (const input of $$('input[type="radio"]')) input.checked = input.value === state[input.name];
  $('#heat').setAttribute('aria-pressed', String(state.look === 'heat'));
  $('#labels').setAttribute('aria-pressed', String(state.labels));
  $('#aside').textContent = ASIDE[state.look];

  drawCharts();
  updateScene();
}

await Promise.race([document.fonts.ready, new Promise((done) => { setTimeout(done, 1500); })]);
render();
charts.forEach((c) => watcher.observe(c.figure));
startScene();
