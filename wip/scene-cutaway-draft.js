// The 3D view: the satellite, its two spinning film discs, and the orbit behind it.
//
// Sizes, temperatures, shadow times and attitudes all come from model.json, which the Python
// package writes. This file only decides how they look. Scene units are metres.
//
// There are two looks, and the shapes are the same in both. "real" is a photo of the satellite
// over the real Earth, with one disc cut open so the parts inside show, as in a technical
// drawing. "heat" is a heat camera: colour means temperature.
//
// Axes on the satellite (same as spin.py): x towards the Sun, y along the solar wings,
// z along the disc axle. On screen, up is away from Earth and the satellite flies left.
import {
  ACESFilmicToneMapping, AdditiveBlending, BackSide, BoxGeometry, BufferAttribute,
  BufferGeometry, CanvasTexture, CapsuleGeometry, Color, ConeGeometry, CylinderGeometry,
  Data3DTexture, DataUtils, DirectionalLight, DoubleSide, EffectComposer, FrontSide, Group,
  HalfFloatType, HemisphereLight, InstancedMesh, LatheGeometry, LineBasicMaterial, LineSegments,
  LinearFilter, LinearMipmapLinearFilter, Matrix4, Mesh, MeshBasicMaterial, MeshStandardMaterial,
  NoToneMapping, Object3D, OrbitControls, OutputPass, PMREMGenerator, PerspectiveCamera,
  PlaneGeometry, PointLight, Points, Quaternion, RedFormat, RenderPass, RepeatWrapping,
  RingGeometry, RoundedBoxGeometry, SRGBColorSpace, Scene, ShaderMaterial, SphereGeometry,
  TextureLoader, UnrealBloomPass, Vector2, Vector3, WebGLRenderTarget, WebGLRenderer,
  mergeGeometries,
} from './three.bundle.js';

const EARTH_KM = 6371, ALTITUDE_KM = 600;
const EARTH_SIZE = 2000;    // scene units; only the angle it fills matters, and that is true to life
const EARTH_DROP = EARTH_SIZE * (EARTH_KM + ALTITUDE_KM) / EARTH_KM;
const HORIZON = -Math.sqrt(1 - (EARTH_KM / (EARTH_KM + ALTITUDE_KM)) ** 2);  // sine of its dip

// Size everything is built at. setDesign() scales from here.
const BUILT = { radius: 5.41, hub: 0.30, brace: 0.5, panelArea: 160, wingRoot: 7.5, wing: 30, chord: 8 };
const SPOKES = 8;
const TEMPS = 9;            // film temperatures handed to the shader, hub to rim
const SLOWED = 6;           // the discs are drawn turning this many times slower than life
const HERO_PHASE = 0.95;    // where the close view sits: just before noon, light from above
const TURN_PHASE = 0.25;    // where in the orbit the turn demo happens: Sun on the horizon
const TURN_RATE = 20;       // the turn demo plays this many times faster than life
const LOOK_AWAY = 20 * Math.PI / 180;   // the antenna starts this far off straight down
const FREEZING = 273.15;    // kelvin

// `range` is the temperatures the colour ramp spans, in kelvin. `bloom` is strength, radius, threshold.
const LOOKS = {
  real: { tone: ACESFilmicToneMapping, bloom: [0.34, 0.72, 1.0], range: [262, 344], stars: 1 },
  heat: { tone: NoToneMapping, bloom: [0.30, 0.80, 0.70], range: [FREEZING, FREEZING + 70], stars: 0.45 },
};

// Where the camera stands, seen from the satellite, and how wide it sees.
const VIEWS = {
  close: { from: new Vector3(-0.60, 0.30, 0.74).normalize(), fov: 34 },
  orbit: { from: new Vector3(-0.84, 0.29, 0.455).normalize(), fov: 50 },    // the Sun sets in frame
  turn: { from: new Vector3(-0.36, 0.44, 0.82).normalize(), fov: 64 },
};

// The slice cut out of the near disc, as angles around it. From `bare` to `open` the film is gone
// and the skin shows. From `open` to `end` the skin is gone too. Film and skin are drawn `thicker`
// times life, or nobody could see them.
const CUT = { bare: -0.785, open: -0.07, end: 0.72, thicker: 50, skinMm: 0.3 };

const HALF = Math.PI / 2, FULL = Math.PI * 2;
const zAxis = new Vector3(0, 0, 1);
const ease = (rate, dt) => 1 - Math.exp(-rate * dt);
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
const smooth = (a, b, v) => { const u = clamp((v - a) / (b - a), 0, 1); return u * u * (3 - 2 * u); };

// ---------------------------------------------------------------- shaders

const NOISE = /* glsl */`
uniform sampler3D uNoise;
float noise(vec3 p) { return texture(uNoise, p).r; }
`;

// Colour ramps. t runs from 0 (coldest shown) to 1 (hottest). Output is linear light.
const RAMPS = /* glsl */`
vec3 ember(float t) {
  vec3 c = mix(vec3(0.0), vec3(.020, .004, .003), smoothstep(.0, .28, t));
  c = mix(c, vec3(.12, .012, .003), smoothstep(.20, .50, t));
  c = mix(c, vec3(.42, .058, .006), smoothstep(.46, .72, t));
  c = mix(c, vec3(.92, .215, .022), smoothstep(.68, .87, t));
  return mix(c, vec3(1.45, .52, .085), smoothstep(.84, 1.02, t));
}
vec3 inferno(float t) {   // matplotlib's inferno, eight samples of it in linear light
  vec3 c = mix(vec3(.0), vec3(.0110, .0036, .0529), smoothstep(.0, .14, t));
  c = mix(c, vec3(.0844, .0040, .1500), smoothstep(.12, .30, t));
  c = mix(c, vec3(.3000, .0160, .1410), smoothstep(.27, .46, t));
  c = mix(c, vec3(.6240, .0578, .0612), smoothstep(.43, .62, t));
  c = mix(c, vec3(.8500, .1413, .0185), smoothstep(.59, .75, t));
  c = mix(c, vec3(.9650, .3278, .0018), smoothstep(.72, .87, t));
  c = mix(c, vec3(.9300, .6370, .0470), smoothstep(.85, .96, t));
  return mix(c, vec3(.9740, 1.000, .3710), smoothstep(.95, 1.05, t));
}
vec3 ramp(float t) { return HEAT == 1 ? inferno(t) * (1. + .30 * smoothstep(.75, 1., t)) : ember(t); }
`;

// Radiating faces: the oil film, the painted back of a disc, an AI1-style flat panel, or the
// film's cut edge.
const FACE_VERTEX = /* glsl */`
varying vec3 vPos, vWorld, vNormal2, vE1, vE2;
void main() {
  vPos = position;
  mat3 m = mat3(modelMatrix);
  vNormal2 = normalize(m * normal);
  vE1 = normalize(m * vec3(1., 0., 0.));
  vE2 = normalize(m * vec3(0., 1., 0.));
  vec4 w = modelMatrix * vec4(position, 1.);
  vWorld = w.xyz;
  gl_Position = projectionMatrix * viewMatrix * w;
}`;

const FACE_FRAGMENT = /* glsl */`
precision highp float;
precision highp sampler3D;
varying vec3 vPos, vWorld, vNormal2, vE1, vE2;
uniform vec3 uSun;
uniform float uEarthDay, uTime, uTurn, uPanel;
uniform float uTemps[${TEMPS}];
uniform vec2 uRange;
${NOISE}${RAMPS}
const float RIM = ${BUILT.radius.toFixed(3)}, HUB = ${BUILT.hub.toFixed(3)};

float filmTemperature(float r) {
  float f = clamp((r - HUB) / (RIM - HUB), 0., 1.) * ${(TEMPS - 1).toFixed(1)};
  int i = int(min(f, ${(TEMPS - 2).toFixed(1)}));
  return mix(uTemps[i], uTemps[i + 1], f - float(i));
}

// Height of the oil surface: broad smooth rolls that trail the spin. s is stretched so equal
// steps take the film equal time, which makes them ride outwards at the film's own speed law.
// They are drawn far larger than life. A real film this thin has ripples of a centimetre or two.
float rolls(float x, float th) {
  float s = pow(x, 1.3333);
  vec2 c = vec2(cos(th), sin(th));
  float bend = noise(vec3(c * .13, s * .30 - uTime * .006)) - .5;
  float swell = noise(vec3(c * .20 + .4, s * .55 - uTime * .014));
  float a = s * 64. + 2. * th + bend * 10. - uTime * 2.6;
  float b = s * 101. + 3. * th - bend * 13. - uTime * 3.9;
  return smoothstep(.06, .36, x) * (.30 + .9 * swell) * (.74 * (.5 + .5 * sin(a)) + .26 * (.5 + .5 * sin(b)));
}

// What oil reflects, already blurred by its own ripples: sunlit Earth below, black above.
vec3 softSky(vec3 d) {
  float h = d.y - (${HORIZON.toFixed(4)});
  float sunSide = .5 + .5 * dot(normalize(d.xz + 1e-4), normalize(uSun.xz + 1e-4));
  vec3 ground = vec3(.34, .47, .66) * uEarthDay * (.35 + .65 * sunSide);
  return ground * smoothstep(.30, -.30, h) + vec3(.42, .66, 1.) * exp(-h * h * 22.) * (.30 * uEarthDay + .01);
}

vec3 earthshine(vec3 n) {
  return vec3(.42, .52, .68) * uEarthDay * (.30 + .75 * max(-n.y, 0.)) + vec3(.010, .012, .018);
}

void main() {
  vec3 N = normalize(vNormal2) * (gl_FrontFacing ? 1. : -1.);
  vec3 V = normalize(cameraPosition - vWorld);
  float r = length(vPos.xy), th = atan(vPos.y, vPos.x) - uTurn;    // the pattern turns, the shape needn't
  vec3 col;

#if FACE == 0                                   // oil film
  float x = r / RIM, dx = .006, dt = .010 / max(x, .12);
  float h = rolls(x, th);
  float hr = (rolls(x + dx, th) - h) / dx, ht = (rolls(x, th + dt) - h) / (dt * x);
  vec3 er = (vE1 * vPos.x + vE2 * vPos.y) / r, et = (-vE1 * vPos.y + vE2 * vPos.x) / r;
  vec3 tilt = -(er * hr + et * ht) * .0036;
  vec3 n = normalize(N + tilt);
  float t = (filmTemperature(r) - uRange.x) / (uRange.y - uRange.x);
  float fresnel = .05 + .95 * pow(1. - max(dot(n, V), 0.), 5.);
  vec3 glow = ramp(t);
  #if HEAT
    col = glow * (1. + .10 * (h - .4) + tilt.y * 1.6);
  #else
    vec3 oil = mix(vec3(.84, .68, .48), vec3(.93, .87, .76), smoothstep(.05, .75, x));
    col = oil * earthshine(n) * .10 + glow * (.94 + .16 * h) * (1. + tilt.y * 2.6);
    col += softSky(reflect(-V, n)) * fresnel * .7;
  #endif

#elif FACE == 1                                 // painted back of the disc
  float t = (filmTemperature(r) - 1.5 - uRange.x) / (uRange.y - uRange.x);
  float gore = abs(fract(th / 6.2831853 * 16.) - .5) * 2.;
  float seam = smoothstep(.965, .985, gore + .012 / max(r, .4)) * smoothstep(.4, .9, r);
  float hoop = smoothstep(.985, .995, abs(fract(r * .74 + .2) - .5) * 2.);
  float marks = max(seam, hoop * .8);
  #if HEAT
    col = ramp(t) * (.80 - .12 * marks);
  #else
    vec3 paint = vec3(.80, .82, .85) * (1. - .30 * marks);
    col = paint * earthshine(N) * .20 + ramp(t) * (.70 - .12 * marks);
  #endif

#elif FACE == 3                                 // the film's cut edge
  col = ramp((filmTemperature(r) - uRange.x) / (uRange.y - uRange.x)) * 1.25 + .03;

#else                                           // flat panel: coolant tubes under white paint
  float t = (uPanel - uRange.x) / (uRange.y - uRange.x);
  float tube = exp(-pow((fract(vPos.y * 3.2) - .5) * 5., 2.));
  float cell = max(smoothstep(.985, .995, abs(fract(vPos.x / 3. + .02) - .5) * 2.),
                   smoothstep(.972, .99, abs(vPos.y) / 2.65));
  #if HEAT
    col = ramp(t + (tube - .5) * .05) * (.96 - .4 * cell);
  #else
    vec3 paint = vec3(.80, .82, .85) * (1. - .35 * cell);
    col = paint * earthshine(N) * .22 + ramp(t + (tube - .5) * .05) * (.88 - .5 * cell);
  #endif
#endif
  gl_FragColor = vec4(col, 1.);
}`;

const EARTH_VERTEX = /* glsl */`
varying vec3 vBall, vWorld, vNormal2;
varying vec2 vUv2;
void main() {
  vUv2 = uv;
  vBall = normalize(position);
  vNormal2 = normalize(mat3(modelMatrix) * position);
  vec4 w = modelMatrix * vec4(position, 1.);
  vWorld = w.xyz;
  gl_Position = projectionMatrix * viewMatrix * w;
}`;

const EARTH_FRAGMENT = /* glsl */`
precision highp float;
precision highp sampler3D;
varying vec3 vBall, vWorld, vNormal2;
varying vec2 vUv2;
uniform sampler2D uDay, uLights;
uniform vec3 uSun, uStation;
uniform float uDrift, uBeacon;
uniform vec2 uRange;
${NOISE}${RAMPS}

float cloudAt(vec3 p, vec3 w) {
  return noise(p * 1.15 + w * .42) * .42 + noise(p * 3.9 + w * .9) * .26
       + noise(p * 13. + w * 2.2) * .17 + noise(p * 41. + w * 3.) * .10 + noise(p * 130.) * .05;
}

void main() {
  vec3 N = normalize(vNormal2), V = normalize(cameraPosition - vWorld);
  float up = max(dot(N, V), 0.), mu = dot(N, uSun);
  vec3 p = vBall + vec3(uDrift, 0., uDrift * .6);
  vec3 w = vec3(noise(p * .9), noise(p * .9 + .37), noise(p * .9 + .71)) - .5;
  float lat = vBall.y;
  float band = .045 * exp(-pow(lat * 7., 2.)) + .055 * exp(-pow((abs(lat) - .80) * 5., 2.))
             - .055 * exp(-pow((abs(lat) - .40) * 6., 2.));
  float d = cloudAt(p, w) + band;
  float cloud = smoothstep(.500, .640, d);

#if HEAT                                        // heat camera: warm ground, cold cloud tops
  float t = (290. - 16. * lat * lat - cloud * 10. - (1. - up) * 6. - uRange.x) / (uRange.y - uRange.x);
  gl_FragColor = vec4(inferno(t) * 1.15, 1.);
  return;
#endif

  vec3 day = texture2D(uDay, vUv2).rgb;
  float water = smoothstep(.012, .05, day.b - day.r) * smoothstep(.45, .2, day.r);
  day = mix(day * 1.15, vec3(.004, .017, .046) + day * .42, water);
  float lit = max(mu, 0.);
  vec3 sunCol = mix(vec3(1.25, .50, .20), vec3(1.10, 1.04, .98), smoothstep(.0, .32, mu));

  vec3 col = day * lit * sunCol * 1.35;
  vec3 H = normalize(uSun + V);
  float gl = max(dot(N, H), 0.);
  col += water * sunCol * (pow(gl, 260.) * 1.5 + pow(gl, 40.) * .16) * smoothstep(0., .2, mu) * (1. - cloud);

  float relief = clamp(.72 + (d - cloudAt(p + (uSun - N * mu) * .006, w) - band) * 7., .35, 1.25);
  vec3 cloudCol = vec3(.80, .83, .88) * (lit * sunCol * relief * .98 + smoothstep(-.12, .12, mu) * vec3(.03, .035, .05));
  col = mix(col, cloudCol, cloud * .93);

  // Air between us and the ground: thickest near the edge.
  float haze = pow(1. - up, 3.4);
  float dayAir = smoothstep(-.16, .30, mu);
  vec3 air = mix(vec3(.95, .42, .16), vec3(.20, .42, .86), smoothstep(-.04, .26, mu));
  col = mix(col, air * dayAir * .74, clamp(.045 + haze * .80, 0., .90) * dayAir);

  float dark = smoothstep(.06, -.12, mu);
  float town = texture2D(uLights, vUv2).r;
  town *= .25 + 2.6 * smoothstep(.42, .80, noise(vBall * 170.)) + .7 * noise(vBall * 45.);  // break up the soft picture
  col += vec3(1., .60, .26) * town * 3.4 * dark * (1. - .80 * cloud) * (1. - .8 * haze);
  col += vec3(.010, .014, .026) * dark * (.5 + cloud);

  float away = distance(vBall, uStation);     // ground station marker, in Earth radii
  float ring = smoothstep(.0011, .0, abs(away - .005 - .010 * fract(uBeacon))) * (1. - fract(uBeacon));
  col += vec3(.15, 1., .78) * (smoothstep(.0028, .0016, away) * 1.8 + ring * 1.0);
  gl_FragColor = vec4(col, 1.);
}`;

// The thin bright shell of air at the edge of the Earth, worked out from how low each line of
// sight dips. Drawn about three times deeper than life so it reads at this size.
const AIR_FRAGMENT = /* glsl */`
precision highp float;
varying vec3 vBall, vWorld, vNormal2;
varying vec2 vUv2;
uniform vec3 uSun, uCentre;
${RAMPS}
void main() {
  vec3 ray = normalize(vWorld - cameraPosition), toC = uCentre - cameraPosition;
  vec3 low = ray * dot(ray, toC) - toC;                 // Earth's centre to the closest point
  float b = length(low) / ${EARTH_SIZE.toFixed(1)} - 1.;
  if (b < -.0005) discard;
  float mu = dot(normalize(low), uSun);
  float day = smoothstep(-.20, .22, mu), dusk = exp(-pow((mu + .02) * 7., 2.));
  float thick = exp(-b / .0024), high = exp(-b / .0075);
  vec3 col = (vec3(.50, .74, 1.) * thick * .72 + vec3(.07, .23, .80) * high * .42) * day;
  col += (vec3(1., .36, .08) * exp(-b / .0026) + vec3(.55, .25, .30) * thick * .35) * dusk * .9;
  col += vec3(.05, .20, .10) * exp(-pow((b - .0115) / .0011, 2.)) * .11 * (1. - day);  // airglow
  col += vec3(.02, .05, .13) * exp(-b / .0050) * .30 * (1. - day);
#if HEAT
  col = vec3(.10, .02, .16) * thick * .5;
#endif
  gl_FragColor = vec4(col, 1.);
}`;

const STAR_VERTEX = /* glsl */`
attribute float aSize; attribute vec3 aTint;
varying vec3 vTint;
uniform float uScale;
void main() {
  vTint = aTint;
  gl_Position = projectionMatrix * vec4(mat3(viewMatrix) * mat3(modelMatrix) * position, 1.);
  gl_Position.z = gl_Position.w * .99999;
  gl_PointSize = aSize * uScale;
}`;
const STAR_FRAGMENT = /* glsl */`
precision mediump float;
varying vec3 vTint;
uniform float uBright;
void main() {
  float d = length(gl_PointCoord - .5) * 2.;
  gl_FragColor = vec4(vTint * uBright * smoothstep(1., .1, d), 1.);
}`;

const SUN_VERTEX = /* glsl */`
varying vec2 vAt;
uniform vec3 uSun;
void main() {       // a square that always faces the camera, far off along the Sun line
  vAt = position.xy;
  vec4 v = vec4(mat3(viewMatrix) * uSun, 1.);
  v.xy += position.xy * .22;
  gl_Position = projectionMatrix * v;
  gl_Position.z = gl_Position.w * .99999;
}`;
const SUN_FRAGMENT = /* glsl */`
precision highp float;
varying vec2 vAt;
uniform float uSunlit;
void main() {
  float d = length(vAt);
  float disc = smoothstep(.034, .026, d) * 14.;
  float glare = pow(max(1. - d, 0.), 3.) * .10 + .010 / (d * d * 9. + .02) * smoothstep(1., .2, d);
  gl_FragColor = vec4(mix(vec3(1., .55, .25), vec3(1., .97, .92), uSunlit) * (disc + glare) * uSunlit, 1.);
}`;

// The antenna beam in the turn demo: a line of fixed width on screen, whatever its distance.
const BEAM_VERTEX = /* glsl */`
uniform vec3 uFrom, uTo;
uniform vec2 uPixels;
varying float vAlong, vAcross;
void main() {
  vec4 a = projectionMatrix * viewMatrix * vec4(uFrom, 1.), b = projectionMatrix * viewMatrix * vec4(uTo, 1.);
  vec2 way = normalize((b.xy / b.w - a.xy / a.w) * uPixels + 1e-6);
  gl_Position = mix(a, b, position.x);
  gl_Position.xy += vec2(-way.y, way.x) * position.y * mix(2.2, 5., position.x) / uPixels * 2. * gl_Position.w;
  vAlong = position.x; vAcross = position.y;
}`;
const BEAM_FRAGMENT = /* glsl */`
precision highp float;
varying float vAlong, vAcross;
uniform vec3 uTint;
uniform float uTime;
void main() {
  float soft = pow(1. - abs(vAcross), 1.6), dash = .55 + .45 * sin(pow(vAlong, .3) * 90. - uTime * 9.);
  gl_FragColor = vec4(uTint * soft * dash * 1.5, 1.);
}`;

// Everything that isn't a radiating face, as the heat camera shows it. Parts full of oil are as
// warm as the film at their end of the disc. The rest is drawn cool and dim.
const COOL_VERTEX = /* glsl */`
varying vec3 vN, vW;
varying vec2 vUv2;
void main() {
  vUv2 = uv;
  vN = normalize(mat3(modelMatrix) * normal);
  vec4 w = modelMatrix * vec4(position, 1.);
  vW = w.xyz;
  gl_Position = projectionMatrix * viewMatrix * w;
}`;
const COOL_FRAGMENT = /* glsl */`
precision highp float;
varying vec3 vN, vW;
varying vec2 vUv2;
uniform vec3 uCool;
uniform vec2 uGrid, uRange;
uniform float uTemps[${TEMPS}];
${RAMPS}
void main() {
  vec3 n = normalize(vN) * (gl_FrontFacing ? 1. : -1.), v = normalize(cameraPosition - vW);
  float edge = pow(1. - abs(dot(n, v)), 2.2), top = .5 + .5 * n.y;
  vec2 g = abs(fract(vUv2 * uGrid) - .5) * 2., w = fwidth(vUv2 * uGrid) * 2.;
  float line = max(smoothstep(1. - w.x * 1.2, 1., g.x), smoothstep(1. - w.y * 1.2, 1., g.y)) * step(.5, uGrid.x);
#if OIL >= 0
  gl_FragColor = vec4(ramp((uTemps[OIL] - uRange.x) / (uRange.y - uRange.x)) * (.55 + .20 * top + .30 * edge), 1.);
#else
  gl_FragColor = vec4(uCool * (.34 + .30 * top + 1.5 * edge + line * .55), 1.);
#endif
}`;

// ---------------------------------------------------------------- textures made in code

// Tileable cloud-like noise in a 64 cubed 3D texture. Clouds and ripples both read it, so no
// cloud picture has to be downloaded and nothing pinches at the poles.
function makeNoise(size = 64) {
  let seed = 7;
  const random = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  const out = new Float32Array(size ** 3);
  for (const [cells, weight] of [[8, 0.56], [16, 0.29], [32, 0.15]]) {
    const grid = Float32Array.from({ length: cells ** 3 }, random);
    const lo = new Uint8Array(size), hi = new Uint8Array(size), mix = new Float32Array(size);
    for (let i = 0; i < size; i++) {
      const f = (i / size) * cells, k = Math.floor(f), u = f - k;
      lo[i] = k; hi[i] = (k + 1) % cells; mix[i] = u * u * (3 - 2 * u);
    }
    let n = 0;
    for (let z = 0; z < size; z++) for (let y = 0; y < size; y++) {
      const z0 = lo[z] * cells * cells, z1 = hi[z] * cells * cells;
      const y0 = lo[y] * cells, y1 = hi[y] * cells, fy = mix[y], fz = mix[z];
      for (let x = 0; x < size; x++, n++) {
        const a = lo[x], b = hi[x], f = mix[x];
        const e = (g) => grid[g + a] + (grid[g + b] - grid[g + a]) * f;
        const near = e(z0 + y0) + (e(z0 + y1) - e(z0 + y0)) * fy;
        const far = e(z1 + y0) + (e(z1 + y1) - e(z1 + y0)) * fy;
        out[n] += weight * (near + (far - near) * fz);
      }
    }
  }
  const half = new Uint16Array(out.length);
  for (let i = 0; i < out.length; i++) {
    half[i] = DataUtils.toHalfFloat(Math.min(1, Math.max(0, (out[i] - 0.5) * 1.7 + 0.5)));
  }
  const tex = new Data3DTexture(half, size, size, size);
  tex.format = RedFormat;
  tex.type = HalfFloatType;
  tex.minFilter = LinearMipmapLinearFilter;
  tex.magFilter = LinearFilter;
  tex.wrapS = tex.wrapT = tex.wrapR = RepeatWrapping;
  tex.generateMipmaps = true;
  tex.needsUpdate = true;
  return tex;
}

function canvasTexture(width, height, draw, srgb = true) {
  const c = document.createElement('canvas');
  c.width = width; c.height = height;
  draw(c.getContext('2d'), width, height);
  const t = new CanvasTexture(c);
  if (srgb) t.colorSpace = SRGBColorSpace;
  t.wrapS = t.wrapT = RepeatWrapping;
  t.anisotropy = 8;
  return t;
}

// One fold of the solar wing: rows of cells with clipped corners and silver contacts.
function cellTexture() {
  return canvasTexture(512, 1024, (g, w, h) => {
    g.fillStyle = '#4b5165'; g.fillRect(0, 0, w, h);
    const cols = 8, rows = 22, cw = (w - 20) / cols, ch = (h - 12) / rows;
    for (let i = 0; i < cols; i++) for (let j = 0; j < rows; j++) {
      const x = 10 + i * cw + 1.5, y = 6 + j * ch + 1.5, a = cw - 3, b = ch - 3, k = 7;
      const shade = 0.86 + 0.28 * Math.abs(Math.sin(i * 12.9 + j * 78.2));
      g.fillStyle = `rgb(${17 * shade | 0},${27 * shade | 0},${70 * shade | 0})`;
      g.beginPath();
      g.moveTo(x + k, y); g.lineTo(x + a - k, y); g.lineTo(x + a, y + k); g.lineTo(x + a, y + b - k);
      g.lineTo(x + a - k, y + b); g.lineTo(x + k, y + b); g.lineTo(x, y + b - k); g.lineTo(x, y + k);
      g.fill();
      g.fillStyle = 'rgba(190,204,232,.34)';
      g.fillRect(x + a * 0.33, y, 1.4, b); g.fillRect(x + a * 0.67, y, 1.4, b);
    }
    g.fillStyle = '#12141c'; g.fillRect(0, 0, 5, h); g.fillRect(w - 5, 0, 5, h);
  });
}

function blanketTexture() {     // back of the wing: amber film with wiring
  return canvasTexture(256, 512, (g, w, h) => {
    g.fillStyle = '#7a5a34'; g.fillRect(0, 0, w, h);
    g.strokeStyle = 'rgba(40,26,14,.55)'; g.lineWidth = 2;
    for (let i = 0; i <= 8; i++) { g.beginPath(); g.moveTo(i * w / 8, 0); g.lineTo(i * w / 8, h); g.stroke(); }
    for (let j = 0; j <= 22; j++) { g.beginPath(); g.moveTo(0, j * h / 22); g.lineTo(w, j * h / 22); g.stroke(); }
    g.fillStyle = 'rgba(230,200,150,.35)'; g.fillRect(w * 0.48, 0, 7, h);
  });
}

// Bumps for the gold foil: a net of random heights joined by flat triangles, bent a little so
// the net doesn't show. It repeats without a seam.
function crinkle(size = 256, cells = 11) {
  let seed = 5;
  const heights = Float32Array.from({ length: cells * cells }, () => (seed = (seed * 16807) % 2147483647) / 2147483647);
  const at = (x, y) => heights[((y % cells) + cells) % cells * cells + ((x % cells) + cells) % cells];
  return canvasTexture(size, size, (g) => {
    const picture = g.createImageData(size, size), turn = Math.PI * 2 / size;
    for (let j = 0, n = 0; j < size; j++) for (let i = 0; i < size; i++, n += 4) {
      const x = i / size * cells + 0.55 * Math.sin(j * turn * 2) + 0.35 * Math.sin((i + 2 * j) * turn * 3) + 4;
      const y = j / size * cells + 0.55 * Math.sin(i * turn * 2 + 1) + 0.35 * Math.sin((2 * i - j) * turn * 3) + 4;
      const a = Math.floor(x), b = Math.floor(y), u = x - a, v = y - b;
      const h = u + v < 1 ? at(a, b) * (1 - u - v) + at(a + 1, b) * u + at(a, b + 1) * v
        : at(a + 1, b + 1) * (u + v - 1) + at(a, b + 1) * (1 - u) + at(a + 1, b) * (1 - v);
      picture.data[n] = picture.data[n + 1] = picture.data[n + 2] = h * 255; picture.data[n + 3] = 255;
    }
    g.putImageData(picture, 0, 0);
  }, false);
}

