// The 3D view: the satellite, its two spinning film discs, and the orbit behind it.
//
// Sizes, temperatures, shadow times and attitudes all come from model.json, which the Python
// package writes. This file only decides how they look. Scene units are metres.
//
// Axes on the satellite (same as spin.py): x towards the Sun, y along the solar wings,
// z along the disc axle. On screen, up is away from Earth and the satellite flies left.
import {
  ACESFilmicToneMapping, AdditiveBlending, BackSide, BoxGeometry, BufferAttribute,
  BufferGeometry, CanvasTexture, CapsuleGeometry, Color, ConeGeometry, CylinderGeometry,
  Data3DTexture, DataUtils, DirectionalLight, DoubleSide, EdgesGeometry, EffectComposer,
  FrontSide, Group, HalfFloatType, HemisphereLight, LatheGeometry, LineBasicMaterial,
  LineSegments, LinearFilter, LinearMipmapLinearFilter, Matrix4, Mesh, MeshBasicMaterial,
  MeshStandardMaterial, NeutralToneMapping, NoToneMapping, Object3D, OrbitControls, OutputPass,
  PMREMGenerator, PerspectiveCamera, PlaneGeometry, PointLight, Points, Quaternion, RedFormat,
  RenderPass, RepeatWrapping, RingGeometry, RoundedBoxGeometry, SRGBColorSpace, Scene,
  ShaderMaterial, SphereGeometry, TextureLoader, UnrealBloomPass, Vector2, Vector3,
  WebGLRenderTarget, WebGLRenderer, mergeGeometries,
} from './three.bundle.js';

const EARTH_KM = 6371, ALTITUDE_KM = 600;
const EARTH_SIZE = 2000;    // scene units; only the angle it fills matters, and that is true to life
const EARTH_DROP = EARTH_SIZE * (EARTH_KM + ALTITUDE_KM) / EARTH_KM;
const HORIZON = -Math.sqrt(1 - (EARTH_KM / (EARTH_KM + ALTITUDE_KM)) ** 2);  // sine of its dip

// Size everything is built at. setDesign() scales from here.
const BUILT = { radius: 5.41, hub: 0.30, brace: 0.5, panelArea: 160, wingRoot: 7.5 };
const SPOKES = 8;
const TEMPS = 9;            // film temperatures handed to the shader, hub to rim
const HERO_PHASE = 0.05;    // where the close view sits: just past noon, light from above
const TURN_PHASE = 0.25;    // where in the orbit the turn demo happens: Sun on the horizon
const TURN_RATE = 20;       // the turn demo plays this many times faster than life
const LOOK_AWAY = 20 * Math.PI / 180;   // the antenna starts this far off straight down

// `range` is the temperatures the colour ramp spans, in K. `from` and `fill` set the close view:
// where the camera stands, and how much of an open canvas the discs may fill.
const LOOKS = {
  photo: { id: 0, tone: ACESFilmicToneMapping, exposure: 1.0, bloom: [0.34, 0.72, 1.0],
    range: [262, 344], clear: 0x020308, from: [0.777, 0.329, 0.538], fill: 0.5 },
  infrared: { id: 1, tone: NoToneMapping, exposure: 1.0, bloom: [0.30, 0.80, 0.70],
    range: [276, 343], clear: 0x000002, from: [0.777, 0.329, 0.538], fill: 0.5 },
  cutaway: { id: 2, tone: NeutralToneMapping, exposure: 1.0, bloom: [0.10, 0.5, 1.0],
    range: [262, 344], clear: 0x020308, from: [0.60, 0.30, 0.74], fill: 0.6 },
};

// The cutaway look opens one disc up. Angles run around the disc, in radians: from `from` to
// `skin` nothing is left, from `skin` to `film` the bare skin shows, and the rest keeps its oil.
// Film and skin are drawn `thicker` times life, or nobody could see them. `at` turns the opening
// to where it shows best.
const CUT = { from: 0, skin: 0.785, film: 1.5, thicker: 50, skinMm: 0.3, at: -0.72 };

const HALF = Math.PI / 2;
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
vec3 heat(float t) { return LOOK == 1 ? inferno(t) * (1. + .30 * smoothstep(.75, 1., t)) : ember(t); }
`;

// Radiating faces: the oil film, the bare back of a disc, or an AI1-style flat panel.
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
uniform float uSunlit, uEarthDay, uTime, uGlow, uPanel;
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
  float r = length(vPos.xy), th = atan(vPos.y, vPos.x);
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
  vec3 glow = heat(t);
  #if LOOK == 1
    col = glow * (1. + .10 * (h - .4) + tilt.y * 1.6);
  #else
    vec3 oil = mix(vec3(.84, .68, .48), vec3(.93, .87, .76), smoothstep(.05, .75, x));
    col = oil * earthshine(n) * .10 + glow * uGlow * (.94 + .16 * h) * (1. + tilt.y * 2.6);
    col += softSky(reflect(-V, n)) * fresnel * .7;
    #if LOOK == 2
      col += vec3(1., .96, .90) * smoothstep(.84, .985, dot(reflect(-V, n), vec3(-.5486, .1197, .8279))) * (.12 + fresnel);  // softbox
    #endif
  #endif

#elif FACE == 1                                 // painted back of the disc
  float t = (filmTemperature(r) - 1.5 - uRange.x) / (uRange.y - uRange.x);
  float gore = abs(fract(th / 6.2831853 * 16.) - .5) * 2.;
  float seam = smoothstep(.965, .985, gore + .012 / max(r, .4)) * smoothstep(.4, .9, r);
  float hoop = smoothstep(.985, .995, abs(fract(r * .74 + .2) - .5) * 2.);
  float marks = max(seam, hoop * .8);
  #if LOOK == 1
    col = heat(t) * (.80 - .12 * marks);
  #else
    vec3 paint = vec3(.80, .82, .85) * (1. - .30 * marks);
    col = paint * earthshine(N) * .20 + heat(t) * uGlow * (.70 - .12 * marks);
  #endif

#elif FACE == 3                                 // the film's cut edge, in the cutaway look
  col = heat((filmTemperature(r) - uRange.x) / (uRange.y - uRange.x)) * 1.25 + .03;

#else                                           // flat panel: coolant tubes under white paint
  float t = (uPanel - uRange.x) / (uRange.y - uRange.x);
  float tube = exp(-pow((fract(vPos.y * 3.2) - .5) * 5., 2.));
  float cell = max(smoothstep(.985, .995, abs(fract(vPos.x / 3. + .02) - .5) * 2.),
                   smoothstep(.972, .99, abs(vPos.y) / 2.65));
  #if LOOK == 1
    col = heat(t + (tube - .5) * .05) * (.96 - .4 * cell);
  #else
    vec3 paint = vec3(.80, .82, .85) * (1. - .35 * cell);
    col = paint * earthshine(N) * .22 + heat(t + (tube - .5) * .05) * uGlow * (.88 - .5 * cell);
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

#if LOOK == 1                                   // thermal camera: warm ground, cold cloud tops
  float t = (292. - 16. * lat * lat - cloud * 10. - (1. - up) * 6. - 276.) / 67.;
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
#if LOOK == 1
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

// Studio backdrop for the cutaway look. It fades to the page's own navy at the edges.
const BACKDROP_VERTEX = /* glsl */`
varying vec2 vAt;
void main() { vAt = position.xy; gl_Position = vec4(position.xy, .99999, 1.); }`;
const BACKDROP_FRAGMENT = /* glsl */`
precision highp float;
varying vec2 vAt;
void main() {
  float d = length(vAt * vec2(.80, .92) - vec2(.02, .06));
  vec3 c = mix(vec3(.0140, .0270, .0980), vec3(.0030, .0052, .0176), smoothstep(.0, 1.05, d));
  c += (fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453) - .5) * .0005;   // hides colour bands
  float low = min(c.r, min(c.g, c.b));
  gl_FragColor = vec4(c + sqrt(max(low, 0.) / 6.25) - low, 1.);      // undoes what neutral tone mapping does to darks
}`;

// Everything that isn't a radiator, as the infrared camera shows it: cool and dim.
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
uniform vec2 uGrid;
void main() {
  vec3 n = normalize(vN) * (gl_FrontFacing ? 1. : -1.), v = normalize(cameraPosition - vW);
  float edge = pow(1. - abs(dot(n, v)), 2.2), top = .5 + .5 * n.y;
  vec2 g = abs(fract(vUv2 * uGrid) - .5) * 2., w = fwidth(vUv2 * uGrid) * 2.;
  float line = max(smoothstep(1. - w.x * 1.2, 1., g.x), smoothstep(1. - w.y * 1.2, 1., g.y)) * step(.5, uGrid.x);
  gl_FragColor = vec4(uCool * (.34 + .30 * top + 1.5 * edge + line * .55), 1.);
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

// ---------------------------------------------------------------- building parts

const spot = new Object3D();

// Collects small shapes and merges them into one mesh per material, to keep draw calls low.
class Kit {
  constructor() { this.parts = new Map(); }
  add(material, geometry, { at = [0, 0, 0], turn = [0, 0, 0], size = 1 } = {}) {
    spot.position.set(...at); spot.rotation.set(...turn); spot.scale.setScalar(size);
    spot.updateMatrix();
    const g = (geometry.index ? geometry.toNonIndexed() : geometry.clone()).applyMatrix4(spot.matrix);
    if (!this.parts.has(material)) this.parts.set(material, []);
    this.parts.get(material).push(g);
    return this;
  }
  tube(material, a, b, radius, sides = 10) {      // a straight tube between two points
    const from = new Vector3(...a), to = new Vector3(...b), along = to.clone().sub(from);
    const g = new CylinderGeometry(radius, radius, along.length(), sides, 1, true);
    g.applyQuaternion(new Quaternion().setFromUnitVectors(new Vector3(0, 1, 0), along.normalize()));
    return this.add(material, g, { at: from.add(to).multiplyScalar(0.5).toArray() });
  }
  build(materials) {
    const group = new Group();
    for (const [name, list] of this.parts) {
      group.add(new Mesh(mergeGeometries(list), materials[name]));
    }
    return group;
  }
}

function buildBus() {
  const k = new Kit();
  k.add('dark', new RoundedBoxGeometry(2.36, 2.36, 2.36, 2, 0.05));
  // Compute drawers on the wing sides, foil on the Sun side, plates elsewhere.
  for (const side of [-1, 1]) {
    for (let i = 0; i < 6; i++) {
      k.add('white', new RoundedBoxGeometry(2.16, 0.07, 0.30, 1, 0.02),
        { at: [0, side * 1.2, -0.92 + i * 0.368] });
      k.add('metal', new BoxGeometry(0.5, 0.03, 0.03), { at: [0.55, side * 1.25, -0.92 + i * 0.368] });
    }
    k.add('foil', new RoundedBoxGeometry(2.14, 2.14, 0.08, 1, 0.02), { at: [0, 0, side * 1.2] });
  }
  for (const y of [-0.55, 0.55]) for (const z of [-0.55, 0.55]) {
    k.add('foil', new RoundedBoxGeometry(0.08, 1.04, 1.04, 1, 0.02), { at: [1.2, y, z] });
    k.add('white', new RoundedBoxGeometry(0.08, 1.04, 1.04, 1, 0.02), { at: [-1.2, y, z] });
  }
  // Dish, laser links, star trackers, thrusters.
  const bowl = new LatheGeometry([[0.03, 0], [0.18, 0.025], [0.34, 0.09], [0.46, 0.17], [0.48, 0.18]]
    .map(([a, b]) => new Vector2(a, b)), 40);
  k.add('white', bowl, { at: [-1.55, 0.35, 0.3], turn: [0, 0, HALF] })
    .tube('metal', [-1.2, 0.35, 0.3], [-1.56, 0.35, 0.3], 0.045)
    .tube('metal', [-1.56, 0.35, 0.3], [-1.86, 0.35, 0.3], 0.014);
  for (const z of [-0.7, 0.7]) {
    k.add('dark', new CylinderGeometry(0.19, 0.22, 0.22, 24), { at: [-1.32, -0.62, z], turn: [0, 0, HALF] });
    k.add('glass', new SphereGeometry(0.17, 24, 14), { at: [-1.47, -0.62, z] });
  }
  for (const [y, z] of [[0.8, -0.75], [0.8, 0.1]]) {
    k.add('dark', new CylinderGeometry(0.11, 0.075, 0.34, 18, 1, true), { at: [1.38, y, z], turn: [0, 0.3, -HALF] });
  }
  for (const y of [-1, 1]) for (const z of [-1, 1]) {
    k.add('metal', new ConeGeometry(0.07, 0.15, 14, 1, true), { at: [-1.28, y * 1.02, z * 1.02], turn: [0, 0, -HALF] });
  }
  for (const side of [-1, 1]) {   // wing drive drums
    k.add('metal', new CylinderGeometry(0.27, 0.27, 0.32, 28), { at: [0, side * 1.38, 0] });
    k.add('dark', new CylinderGeometry(0.31, 0.31, 0.06, 28), { at: [0, side * 1.40, 0] });
  }
  return k;
}

// One wing, root at y = 0 and running along +y, cells facing +x. 30 m by 8 m.
function buildWing(materials) {
  const length = 30, chord = 8, folds = 20, group = new Group();
  const blanket = (flip) => {
    const at = [], uv = [], n = folds;
    for (let i = 0; i < n; i++) {
      const y0 = i * length / n, y1 = (i + 1) * length / n;
      const d0 = i % 2 ? 0.055 : -0.055, d1 = -d0, lift = flip ? -0.012 : 0;
      const q = [[d0 + lift, y0, -chord / 2, i / 2, 0], [d0 + lift, y0, chord / 2, i / 2, 1],
        [d1 + lift, y1, chord / 2, (i + 1) / 2, 1], [d1 + lift, y1, -chord / 2, (i + 1) / 2, 0]];
      for (const j of flip ? [0, 1, 2, 0, 2, 3] : [0, 2, 1, 0, 3, 2]) {
        at.push(q[j][0], q[j][1], q[j][2]); uv.push(q[j][3], q[j][4]);
      }
    }
    const g = new BufferGeometry();
    g.setAttribute('position', new BufferAttribute(new Float32Array(at), 3));
    g.setAttribute('uv', new BufferAttribute(new Float32Array(uv), 2));
    g.computeVertexNormals();
    return g;
  };
  group.add(new Mesh(blanket(false), materials.cells), new Mesh(blanket(true), materials.blanket));
  const k = new Kit();
  for (const z of [-chord / 2 - 0.1, chord / 2 + 0.1]) {
    k.tube('metal', [0, 0, z], [0, length, z], 0.055);
    k.tube('metal', [0, 0, z], [0, -2.0, 0], 0.045);
  }
  for (let i = 0; i <= 10; i++) {
    k.tube(i % 10 ? 'dark' : 'white', [-0.05, i * 3, -chord / 2 - 0.1], [-0.05, i * 3, chord / 2 + 0.1],
      i % 10 ? 0.022 : 0.085);
  }
  group.add(k.build(materials));
  return group;
}

function buildTruss(length) {     // the boom from the bus out to a wing root, along +y
  const k = new Kit(), bays = 8, corners = [0, 1, 2].map((i) => {
    const a = i * 2.0944 + 0.5;
    return [Math.cos(a) * 0.17, Math.sin(a) * 0.17];
  });
  corners.forEach(([x, z], i) => {
    const [x2, z2] = corners[(i + 1) % 3];
    k.tube('white', [x, 0, z], [x, length, z], 0.022, 8);
    for (let b = 0; b < bays; b++) {
      const y0 = b * length / bays, y1 = (b + 1) * length / bays;
      k.tube('metal', [x, y0, z], [x2, y1, z2], 0.010, 6).tube('metal', [x, y1, z], [x2, y1, z2], 0.010, 6);
    }
  });
  return k;
}

const gutterProfile = [[-0.055, 0.026], [-0.05, 0.036], [0.045, 0.036], [0.058, 0.024], [0.058, -0.024],
  [0.045, -0.036], [-0.09, -0.036], [-0.095, -0.028]];

// One disc, axle along +z, film on the +z side. Everything here spins together.
function buildDisc(materials, cut) {
  const R = BUILT.radius, hub = BUILT.hub, spin = new Group(), k = new Kit();
  if (cut) spin.add(...openedDisc(materials, cut));
  else {
    const back = new RingGeometry(hub, R - 0.02, 180, 1);
    back.rotateY(Math.PI);
    const film = new Mesh(new RingGeometry(hub, R - 0.02, 180, 1), materials.film), bare = new Mesh(back, materials.bare);
    film.position.z = 0.012; bare.position.z = -0.012;
    spin.add(film, bare);
  }
  k.add('rim', new LatheGeometry(gutterProfile.map(([dr, z]) => new Vector2(R + dr, z)), 200), { turn: [HALF, 0, 0] });
  for (let i = 0; i < SPOKES; i++) {
    const a = (i + 0.5) * Math.PI * 2 / SPOKES, c = Math.cos(a), s = Math.sin(a);
    k.tube('spoke', [c * hub, s * hub, -BUILT.brace], [c * (R - 0.10), s * (R - 0.10), -0.06], 0.024);
    k.add('metal', new CapsuleGeometry(0.052, 0.17, 5, 12), { at: [c * (R - 0.05), s * (R - 0.05), -0.085], turn: [0, 0, a] });
    k.add('metal', new CylinderGeometry(0.045, 0.045, 0.12, 12), { at: [c * (hub + 0.03), s * (hub + 0.03), -BUILT.brace], turn: [0, 0, a - HALF] });
    k.add(i ? 'mark' : 'markBright', new BoxGeometry(0.02, i ? 0.10 : 0.34, 0.05), { at: [c * (R + 0.062), s * (R + 0.062), 0], turn: [0, 0, a] });
  }
  k.add('dark', new CylinderGeometry(hub + 0.05, hub + 0.05, 0.06, 40), { at: [0, 0, -BUILT.brace], turn: [HALF, 0, 0] });
  k.add('metal', new CylinderGeometry(0.17, 0.22, BUILT.brace, 32, 1, true), { at: [0, 0, -BUILT.brace / 2], turn: [HALF, 0, 0] });
  // Oil comes out from under this cap. The spiral makes the spin easy to see, as on a jet engine.
  const cap = [[hub + 0.03, 0.02], [hub + 0.03, 0.05], [0.27, 0.10], [0.19, 0.17], [0.09, 0.22], [0.001, 0.235]];
  k.add('cap', new LatheGeometry(cap.map(([r, z]) => new Vector2(r, z)), 48), { turn: [HALF, 0, 0] });
  const capHeight = (r) => {
    const i = cap.findIndex((q) => q[0] <= r), [r1, z1] = cap[Math.max(i - 1, 1)], [r2, z2] = cap[Math.max(i, 2)];
    return z1 + (z2 - z1) * (r1 - r) / (r1 - r2);
  };
  let before = null;
  for (let i = 0; i <= 28; i++) {
    const u = i / 28, a = u * 5.4, r = 0.02 + u * 0.26, p = [Math.cos(a) * r, Math.sin(a) * r, capHeight(r) + 0.006];
    if (before) k.tube('dark', before, p, 0.016, 6);
    before = p;
  }
  spin.add(k.build(materials));
  return spin;
}

// The disc for the cutaway look, with film and skin peeled back in steps.
function openedDisc(materials, { hubMm, rimMm }) {
  const R = BUILT.radius - 0.02, hub = BUILT.hub, full = Math.PI * 2;
  const skin = CUT.skinMm * 1e-3 * CUT.thicker / 2, power = Math.log(hubMm / rimMm) / Math.log(BUILT.radius / hub);
  const top = (r) => skin + hubMm * 1e-3 * CUT.thicker * (r / hub) ** -power;    // film thins towards the rim
  const radii = Array.from({ length: 33 }, (_, i) => hub + (R - hub) * (i / 32) ** 1.7);

  const surface = new LatheGeometry(radii.map((r) => new Vector2(r, top(r))).reverse(), 220, CUT.film + HALF, full - CUT.film + CUT.from);
  surface.rotateX(HALF);
  const back = new RingGeometry(hub, R, 180, 1, -Math.PI - CUT.from, full - CUT.skin + CUT.from);
  back.rotateY(Math.PI); back.translate(0, 0, -skin);
  const bare = new RingGeometry(hub, R, 40, 1, CUT.skin, CUT.film - CUT.skin);
  bare.translate(0, 0, skin);

  // Flat faces where a layer was cut, from height `low` to `high`.
  const section = (angle, low, high) => {
    const at = [], index = [];
    radii.forEach((r, i) => {
      at.push(r * Math.cos(angle), r * Math.sin(angle), low(r), r * Math.cos(angle), r * Math.sin(angle), high(r));
      if (i) index.push(2 * i - 2, 2 * i, 2 * i - 1, 2 * i - 1, 2 * i, 2 * i + 1);
    });
    const g = new BufferGeometry();
    g.setAttribute('position', new BufferAttribute(new Float32Array(at), 3));
    g.setIndex(index); g.computeVertexNormals();
    return g;
  };
  const under = () => -skin, over = () => skin;
  const lines = [];
  const edge = (angle, height) => {
    for (let i = 1; i < radii.length; i++) for (const r of [radii[i - 1], radii[i]]) {
      lines.push(r * Math.cos(angle), r * Math.sin(angle), height(r));
    }
  };
  edge(CUT.from, top); edge(CUT.from, under); edge(CUT.film, top); edge(CUT.film, over); edge(CUT.skin, over); edge(CUT.skin, under);
  const outline = new BufferGeometry();
  outline.setAttribute('position', new BufferAttribute(new Float32Array(lines), 3));
  return [
    new Mesh(surface, materials.film), new Mesh(back, materials.bare), new Mesh(bare, materials.skin),
    new Mesh(mergeGeometries([section(CUT.film, over, top), section(CUT.from, over, top)]), materials.section),
    new Mesh(mergeGeometries([section(CUT.skin, under, over), section(CUT.from, under, over)]), materials.skinEdge),
    new LineSegments(outline, materials.outline),
  ];
}

// Arrows for the cutaway look: a curved one beside a rim, or a row of small ones to slide along.
function spinArrow(material, radius, from, sweep) {
  const band = new RingGeometry(radius - 0.045, radius + 0.045, 48, 1, from, sweep), tip = from + sweep;
  const head = new BufferGeometry(), at = [];
  for (const [r, a] of [[radius - 0.17, tip], [radius + 0.17, tip], [radius, tip + 0.62 / radius]]) at.push(r * Math.cos(a), r * Math.sin(a), 0);
  head.setAttribute('position', new BufferAttribute(new Float32Array(at), 3));
  band.deleteAttribute('uv'); band.deleteAttribute('normal');
  return new Mesh(mergeGeometries([band.toNonIndexed(), head]), material);
}

// Flat deployable radiator, 30 m by 5.3 m, edge-on to the Sun, unfolding away from it.
function buildPanels(materials) {
  const group = new Group(), length = 30, width = 160 / 30;
  const sheet = new Mesh(new PlaneGeometry(length, width), materials.panel);
  sheet.position.x = -1.5 - length / 2;
  const k = new Kit();
  for (const y of [-width / 2, width / 2]) {
    k.tube('metal', [-1.3, y * 0.4, 0], [-2.0, y, 0], 0.05).tube('metal', [-1.5, y, 0], [-1.5 - length, y, 0], 0.055);
  }
  for (let i = 0; i <= 10; i++) {
    k.add('dark', new BoxGeometry(0.05, width, 0.07), { at: [-1.5 - i * 3, 0, 0] });
    for (const y of [-width / 2, width / 2]) {
      k.add('white', new CylinderGeometry(0.09, 0.09, 0.2, 14), { at: [-1.5 - i * 3, y, 0], turn: [HALF, 0, 0] });
    }
  }
  group.add(sheet, k.build(materials));
  return group;
}

// ---------------------------------------------------------------- materials for each look

function makeMaterials(look, shared) {
  const defines = (face) => ({ LOOK: look.id, FACE: face });
  const face = (f, glow, side = FrontSide) => new ShaderMaterial({ defines: defines(f), vertexShader: FACE_VERTEX,
    fragmentShader: FACE_FRAGMENT, side, uniforms: { ...shared, uGlow: { value: glow } } });
  const m = { film: face(0, 1.0), bare: face(1, 1.0), panel: face(2, 1.0, DoubleSide) };
  if (look.id === 1) {
    const cool = (hex, grid = [0, 0]) => new ShaderMaterial({ vertexShader: COOL_VERTEX, side: DoubleSide,
      fragmentShader: COOL_FRAGMENT, uniforms: { uCool: { value: new Color(hex) }, uGrid: { value: new Vector2(...grid) } } });
    // Colours from the dark end of the same scale, so nothing off the scale is on screen.
    const body = cool(0x5d126e), faint = cool(0x3b0964), bright = cool(0x7c1d6d), wing = cool(0x3b0964, [1, 8]);
    return Object.assign(m, { white: body, dark: faint, foil: body, metal: body, glass: body, rim: bright, axle: body,
      spoke: bright, cap: body, mark: bright, markBright: cool(0xcd4346), cells: wing, blanket: wing });
  }
  const std = (color, roughness, metalness, more) =>
    new MeshStandardMaterial({ color, roughness, metalness, ...more });
  if (look.id === 2) {      // pale clay, thin dark lines, and colour only where there is hot oil
    const clay = (color, roughness = 0.55, metalness = 0, more) =>
      std(color, roughness, metalness, { polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1, ...more });
    const ghost = new MeshBasicMaterial({ color: 0x4a5678, transparent: true, opacity: 0.22, depthWrite: false, side: DoubleSide });
    const white = clay(0xb6c0d8), steel = clay(0xaab6d0, 0.38, 0.35);
    return Object.assign(m, {
      white, dark: clay(0x64708f, 0.6, 0.1, { side: DoubleSide }), metal: steel, foil: clay(0x9ca8c6), glass: clay(0x2b3b6c, 0.15, 0.2),
      rim: clay(0xe9eef9, 0.4, 0.1, { side: DoubleSide }), spoke: clay(0xc3cde2, 0.35, 0.3), axle: clay(0x8c98b8, 0.5, 0.1),
      cap: clay(0xeef2fb, 0.4), mark: white, markBright: white, cells: ghost, blanket: ghost,
      skin: clay(0xeaeffa, 0.62), skinEdge: new MeshBasicMaterial({ color: 0x5a6788, side: DoubleSide }), section: face(3, 1.0, DoubleSide),
      outline: new LineBasicMaterial({ color: 0x0a1024, transparent: true, opacity: 0.55 }),
      arrow: new MeshBasicMaterial({ color: 0xeef1fb, side: DoubleSide }), flow: new MeshBasicMaterial({ color: 0xff8a3d }),
      out: new MeshBasicMaterial({ color: 0xfff3e2, side: DoubleSide }),
    });
  }
  const bumps = crinkle();
  return Object.assign(m, {
    white: std(0xd9dee8, 0.5, 0.05), dark: std(0x262a35, 0.55, 0.45, { side: DoubleSide }), metal: std(0xaeb6c6, 0.44, 0.9),
    foil: std(0xe0a83e, 0.50, 0.95, { bumpMap: bumps, bumpScale: 1.1 }), glass: std(0x0a1228, 0.05, 0.6),
    rim: std(0x343946, 0.32, 0.8, { side: DoubleSide }), spoke: std(0x59607a, 0.35, 0.7),
    axle: std(0x1d2029, 0.4, 0.5), cap: std(0xc9cfdb, 0.32, 0.25), mark: std(0xd8deea, 0.5, 0.0), markBright: std(0xffffff, 0.4, 0.0),
    cells: std(0xffffff, 0.30, 0.55, { map: cellTexture() }), blanket: std(0xffffff, 0.55, 0.25, { map: blanketTexture() }),
  });
}

// What shiny parts reflect: sunlit Earth below, black space above. Baked once.
function makeEnvironment(renderer, look) {
  const s = new Scene();
  s.add(new Mesh(new SphereGeometry(10, 48, 32), new ShaderMaterial({ side: BackSide,
    vertexShader: 'varying vec3 d; void main(){ d = normalize(position); gl_Position = projectionMatrix * modelViewMatrix * vec4(position,1.); }',
    fragmentShader: look.id === 2
      ? `varying vec3 d; void main(){ vec3 n = normalize(d); float soft = smoothstep(.55,.9,dot(n,normalize(vec3(.4,.8,.5))));
          float strip = smoothstep(.93,.97,dot(n,normalize(vec3(-.9,.25,.35))));
          gl_FragColor = vec4(mix(vec3(.05,.07,.13), vec3(.22,.27,.38), .5+.5*n.y) + soft*vec3(2.6,2.6,2.7) + strip*vec3(1.6,1.9,2.6), 1.); }`
      : `varying vec3 d; void main(){ vec3 n = normalize(d); float h = n.y - (${HORIZON.toFixed(4)});
          vec3 e = mix(vec3(.14,.24,.42), vec3(.85,.98,1.15), smoothstep(-.6,0.,h));
          gl_FragColor = vec4(e*smoothstep(.02,-.02,h) + vec3(.5,.8,1.2)*exp(-abs(h)*26.) + vec3(.012,.014,.022), 1.); }` })));
  const pmrem = new PMREMGenerator(renderer), rt = pmrem.fromScene(s, 0.01);
  pmrem.dispose();
  return rt.texture;
}

function makeStars() {
  const n = 2200, at = new Float32Array(n * 3), size = new Float32Array(n), tint = new Float32Array(n * 3);
  let s = 11;
  const rnd = () => (s = (s * 16807) % 2147483647) / 2147483647;
  for (let i = 0; i < n; i++) {
    const z = 2 * rnd() - 1, a = rnd() * 6.2832, q = Math.sqrt(1 - z * z), b = rnd() ** 7;
    at.set([q * Math.cos(a), q * Math.sin(a), z], i * 3);
    size[i] = 1.1 + 2.2 * b;
    const warm = rnd(), k = 0.16 + 0.85 * b;
    tint.set([k * (0.82 + 0.25 * warm), k * 0.9, k * (1.12 - 0.3 * warm)], i * 3);
  }
  const g = new BufferGeometry();
  g.setAttribute('position', new BufferAttribute(at, 3));
  g.setAttribute('aSize', new BufferAttribute(size, 1));
  g.setAttribute('aTint', new BufferAttribute(tint, 3));
  const p = new Points(g, new ShaderMaterial({ vertexShader: STAR_VERTEX, fragmentShader: STAR_FRAGMENT,
    blending: AdditiveBlending, depthWrite: false, depthTest: false,
    uniforms: { uScale: { value: 1 }, uBright: { value: 1 } } }));
  p.frustumCulled = false;
  p.renderOrder = -10;       // sky first, so the satellite always draws over it
  return p;
}

// ---------------------------------------------------------------- labels and the orbit map

const SVG = 'http://www.w3.org/2000/svg';
function svg(tag, attributes, parent) {
  const e = document.createElementNS(SVG, tag);
  for (const k in attributes) e.setAttribute(k, attributes[k]);
  parent?.appendChild(e);
  return e;
}

// Plain HTML on top of the canvas. Each label is pinned to a point on the model.
function makeOverlay(container) {
  const box = document.createElement('div');
  box.style.cssText = 'position:absolute;inset:0;overflow:hidden;pointer-events:none;'
    + 'font:500 13px/1.35 "Red Hat Text",system-ui,sans-serif;color:#eef1fb';
  const lines = svg('svg', { width: '100%', height: '100%', style: 'position:absolute;inset:0' }, box);
  container.appendChild(box);
  const labels = [], at = new Vector3(), out = new Vector3();
  document.fonts?.ready.then(() => { for (const l of labels) l.wide = 0; });    // measure again in the right font
  return {
    box, lines,
    // dx, dy: where the text goes, in pixels from the point. `minWidth`: free width it needs.
    // `front`: hide it when this side of the part faces away.
    label(owner, point, dx, dy, text, { minWidth = 0, front = null, tone = '#c3cce4' } = {}) {
      const el = document.createElement('div'), [title, ...rest] = text.split('\n');
      el.style.cssText = `position:absolute;left:0;top:0;width:max-content;max-width:180px;${dx < 0 ? 'text-align:right;' : ''}`
        + 'text-shadow:0 1px 6px rgba(4,7,18,.9),0 0 2px rgba(4,7,18,.9)';
      const strong = document.createElement('div'), more = document.createElement('div');
      strong.textContent = title; more.textContent = rest.join('\n');
      strong.style.fontWeight = 600; more.style.cssText = 'font-weight:400;color:#b9c3dd;white-space:pre-line';
      el.append(strong, more);
      box.appendChild(el);
      const line = svg('path', { fill: 'none', stroke: tone, 'stroke-width': 1.25, 'stroke-opacity': 0.85 }, lines);
      const dot = svg('circle', { r: 3, fill: tone, stroke: '#0a1024', 'stroke-width': 1.5 }, lines);
      const l = { owner, point: new Vector3(...point), front: front && new Vector3(...front), dx, dy, el, strong, line, dot, minWidth, wide: 0 };
      labels.push(l);
      return l;
    },
    write(l, text) { if (l.strong.textContent !== text) { l.strong.textContent = text; l.wide = 0; } },
    place(camera, size, insets, scale, wanted) {
      const free = size.w - insets.left - insets.right;
      for (const l of labels) {
        let on = wanted && l.owner.visible && l.owner.parent.visible && free >= l.minWidth;
        if (on) {
          at.copy(l.point).applyMatrix4(l.owner.matrixWorld);
          if (l.front) on = out.copy(l.front).transformDirection(l.owner.matrixWorld).dot(at) < out.dot(camera.position);
          at.project(camera);
          on = on && at.z < 1 && Math.abs(at.x) < 1 && Math.abs(at.y) < 1;
        }
        l.el.style.visibility = l.line.style.visibility = l.dot.style.visibility = on ? 'visible' : 'hidden';
        if (!on) continue;
        if (!l.wide) { l.wide = l.el.offsetWidth; l.tall = l.el.offsetHeight / 2 + 10; }
        const x = (at.x + 1) * size.w / 2, y = (1 - at.y) * size.h / 2, side = Math.sign(l.dx);
        const edge = side < 0 ? Math.max(x + l.dx * scale, insets.left + l.wide + 20)
          : Math.min(x + l.dx * scale, size.w - insets.right - l.wide - 20);
        const down = clamp(y + l.dy * scale, insets.top + l.tall, size.h - insets.bottom - l.tall);
        l.line.setAttribute('d', `M${x.toFixed(1)} ${y.toFixed(1)}L${(edge - side * 16).toFixed(1)} ${down.toFixed(1)}h${side * 16}`);
        l.dot.setAttribute('cx', x.toFixed(1)); l.dot.setAttribute('cy', y.toFixed(1));
        l.el.style.transform = `translate(${(edge + side * 7).toFixed(1)}px,${down.toFixed(1)}px) translate(${side < 0 ? '-100%' : '0'},-50%)`;
      }
    },
    remove() { box.remove(); },
  };
}

// The rim cut through, for the cutaway look. Drawn to scale at 1.75 px to the millimetre, except
// the film, skin and walls, which are thinner than a pixel and are thickened to show.
function makeDetail(box, lines) {
  const s = svg('svg', { viewBox: '0 0 268 206', width: 268, height: 206, role: 'img',
    'aria-label': 'Cross-section of the rim: oil slides off the disc into a C-shaped gutter with a catch lip, '
      + 'and a pump returns it through a hollow spoke',
    style: 'position:absolute;filter:drop-shadow(0 2px 12px rgba(4,7,18,.5))' }, box);
  const X = (mm) => 156 + 1.75 * mm, Y = (mm) => 112 - 1.75 * mm;   // mm outward from the rim, mm above the skin
  const wall = { fill: 'none', stroke: '#cdd6ea', 'stroke-width': 3, 'stroke-linecap': 'round', 'stroke-linejoin': 'round' };
  svg('rect', { x: 0.5, y: 0.5, width: 267, height: 205, rx: 12, fill: '#0c1430', 'fill-opacity': 0.86, stroke: '#33406f' }, s);
  const fade = svg('linearGradient', { id: 'sr-film', x1: 0, x2: 1 }, svg('defs', {}, s));
  svg('stop', { offset: 0, 'stop-color': '#ffb45e' }, fade); svg('stop', { offset: 1, 'stop-color': '#f07a2c' }, fade);
  // oil: the film, the pool against the outer wall, and the way back
  svg('path', { d: `M12 ${Y(5)}L${X(31)} ${Y(3.4)}V${Y(29)}H${X(49.5)}V${Y(0)}H12Z`, fill: 'url(#sr-film)' }, s);
  svg('path', { d: `M${X(40.5)} ${Y(0)}V${Y(-20)}Q${X(40.5)} ${Y(-25)} ${X(34)} ${Y(-25)}H12`,
    fill: 'none', stroke: '#f07a2c', 'stroke-width': 1.75 * 16.9 }, s);
  svg('path', { d: `M12 ${Y(0) + 2.5}H${X(0)}`, stroke: '#8e9ab8', 'stroke-width': 5 }, s);
  svg('path', { d: `M${X(-30)} ${Y(23)}L${X(-3)} ${Y(30)}H${X(46)}Q${X(50)} ${Y(30)} ${X(50)} ${Y(26)}V${Y(0) + 1.5}`, ...wall }, s);
  svg('path', { d: `M${X(0)} ${Y(0) + 1.5}H${X(31)}V${Y(-16.6)}H12`, ...wall }, s);
  svg('path', { d: `M12 ${Y(-33.6)}H${X(36)}Q${X(50)} ${Y(-33.6)} ${X(50)} ${Y(-20)}V${Y(0)}`, ...wall }, s);
  for (const x of [66, 150]) {
    svg('path', { ...wall, d: `M${x} ${Y(-25)}h-18m6-5l-6 5l6 5`, stroke: '#0a1024', 'stroke-width': 2 }, s);
  }
  const text = (x, y, t, fill, weight = 400) => {
    svg('text', { x, y, fill, 'font-size': 13, 'font-weight': weight, 'font-family': 'inherit' }, s).textContent = t;
  };
  text(14, 24, 'The rim, cut through', '#eef1fb', 600);
  text(14, 75, 'Catch lip', '#cdd6ea'); text(14, 97, 'Oil film', '#ffc27a');
  text(14, 194, 'Hollow spoke, back to the hub', '#cdd6ea');
  const leader = svg('path', { fill: 'none', stroke: '#c3cce4', 'stroke-width': 1.25, 'stroke-opacity': 0.85 }, lines);
  const ring = svg('circle', { r: 9, fill: 'none', stroke: '#eef1fb', 'stroke-width': 1.5 }, lines), at = new Vector3();
  return {
    // Sits in the free area's lower left corner and points at `point` on `owner`.
    place(owner, point, camera, size, insets) {
      const on = owner && size.w - insets.left - insets.right >= 900 && size.h - insets.top - insets.bottom >= 560;
      for (const e of [s, leader, ring]) e.style.visibility = on ? 'visible' : 'hidden';
      if (!on) return;
      at.copy(point).applyMatrix4(owner.matrixWorld).project(camera);
      const left = insets.left + 20, top = size.h - insets.bottom - 226;
      const x = (at.x + 1) * size.w / 2, y = (1 - at.y) * size.h / 2, tx = left + 134, ty = top, far = Math.hypot(tx - x, ty - y);
      s.style.left = `${left}px`; s.style.top = `${top}px`;
      ring.setAttribute('cx', x.toFixed(1)); ring.setAttribute('cy', y.toFixed(1));
      leader.setAttribute('d', `M${(x + (tx - x) * 9 / far).toFixed(1)} ${(y + (ty - y) * 9 / far).toFixed(1)}L${tx} ${ty}`);
    },
  };
}

// Small map of the orbit, drawn to scale: 600 km really is this close to the ground.
function makeMap(box, dark) {
  const s = svg('svg', { viewBox: '0 0 176 128', width: 176, height: 128, role: 'img', 'aria-label': 'Map of the orbit',
    style: 'position:absolute;border-radius:12px;transition:opacity .4s,right .5s,bottom .5s;filter:drop-shadow(0 2px 10px rgba(4,7,18,.6))' }, box);
  const cx = 84, cy = 64, R = 38, ring = R * (EARTH_KM + ALTITUDE_KM) / EARTH_KM + 3;
  const g = svg('linearGradient', { id: 'sr-shadow', x1: 0, x2: 1 }, svg('defs', {}, s));
  svg('stop', { offset: 0, 'stop-color': '#02040c', 'stop-opacity': 0.92 }, g);
  svg('stop', { offset: 1, 'stop-color': '#02040c', 'stop-opacity': 0 }, g);
  svg('rect', { x: 0.5, y: 0.5, width: 175, height: 127, rx: 12, fill: '#0c1430', 'fill-opacity': 0.72, stroke: '#2a3560' }, s);
  svg('rect', { x: cx, y: cy - R, width: 90, height: 2 * R, fill: 'url(#sr-shadow)' }, s);
  svg('path', { d: `M${cx} ${cy - R}A${R} ${R} 0 0 0 ${cx} ${cy + R}Z`, fill: '#3f7fd0' }, s);
  svg('path', { d: `M${cx} ${cy - R}A${R} ${R} 0 0 1 ${cx} ${cy + R}Z`, fill: '#15224a' }, s);
  const spotAt = (p) => [cx - Math.cos(p * 2 * Math.PI) * ring, cy - Math.sin(p * 2 * Math.PI) * ring];
  const arc = (p, q, stroke, width) => {
    const [x1, y1] = spotAt(p), [x2, y2] = spotAt(q);
    svg('path', { d: `M${x1} ${y1}A${ring} ${ring} 0 ${q - p > 0.5 ? 1 : 0} 1 ${x2} ${y2}`, fill: 'none', stroke, 'stroke-width': width }, s);
  };
  arc(1 - dark - 1, dark, '#ffc27a', 1.5); arc(dark, 1 - dark, '#5b678f', 1.5);
  for (const y of [-18, 0, 18]) svg('path', { d: `M10 ${cy + y}h16m-5-4l5 4l-5 4`, fill: 'none', stroke: '#ffc27a', 'stroke-width': 1.4 }, s);
  const words = svg('g', { 'font-size': 13, 'font-family': 'inherit' }, s);
  svg('text', { x: 10, y: 20, fill: '#ffc27a' }, words).textContent = 'Sun';
  svg('text', { x: 166, y: 20, fill: '#a8b1cc', 'text-anchor': 'end' }, words).textContent = 'Shadow';
  const halo = svg('circle', { r: 7, fill: '#ff8a3d', 'fill-opacity': 0.28 }, s), dot = svg('circle', { r: 3.6, fill: '#ff8a3d' }, s);
  return {
    el: s,
    fit(small) {          // phones get the picture without the words
      s.setAttribute('viewBox', small ? '4 13 128 102' : '0 0 176 128');
      s.setAttribute('width', small ? 116 : 176); s.setAttribute('height', small ? 92 : 128);
      words.style.display = small ? 'none' : '';
    },
    move(p) {
      const [x, y] = spotAt(p);
      for (const c of [halo, dot]) { c.setAttribute('cx', x.toFixed(1)); c.setAttribute('cy', y.toFixed(1)); }
    },
  };
}

// Colour scale for the infrared look.
function makeScale(box, [low, high]) {
  const el = document.createElement('div'), stops = [];
  const hex = ['#000004', '#1b0c41', '#520f6d', '#932667', '#cd4346', '#ed6925', '#fb9b06', '#f7d13d', '#fcffa4'];
  hex.forEach((c, i) => stops.push(`${c} ${(i * 100 / 8).toFixed(1)}%`));
  const bar = `width:12px;height:150px;margin:6px 0;border-radius:6px;background:linear-gradient(to top,${stops})`;
  el.innerHTML = `<div>${high} K</div><div style="${bar}"></div><div>${low} K</div>`;
  el.style.cssText = 'position:absolute;display:flex;flex-direction:column;align-items:flex-end;font-size:13px;color:#cfd6ea';
  box.appendChild(el);
  return el;
}

// ---------------------------------------------------------------- the view itself

// Reads a table of samples taken at rising times t.
function lookup(ts, values, t) {
  let lo = 0, hi = ts.length - 1;
  if (t <= ts[0]) return values[0];
  if (t >= ts[hi]) return values[hi];
  while (hi - lo > 1) { const m = (lo + hi) >> 1; if (ts[m] <= t) lo = m; else hi = m; }
  return values[lo] + (values[hi] - values[lo]) * (t - ts[lo]) / (ts[hi] - ts[lo]);
}

// Fills `container` with the view and returns the controls for it.
//   model      docs/data/model.json, parsed
//   look       'photo', 'infrared' or 'cutaway'. Fixed for the life of the view; to switch,
//              dispose() and create another.
//   textures   folder with the Earth pictures
// Every method can be called at any time, in any order. dispose() hands everything back.
export function createScene(container, { model, look = 'photo', textures = './textures/', noonLongitude = -91 } = {}) {
  const style = LOOKS[look] || LOOKS.photo;
  if (getComputedStyle(container).position === 'static') container.style.position = 'relative';
  const probe = document.createElement('canvas').getContext('webgl2');
  if (!probe) return withoutWebGL(container);
  probe.getExtension('WEBGL_lose_context')?.loseContext();

  const renderer = new WebGLRenderer({ antialias: false, powerPreference: 'high-performance' });
  renderer.setClearColor(style.clear, 1);
  renderer.toneMapping = style.tone;
  renderer.toneMappingExposure = style.exposure;
  renderer.info.autoReset = false;      // so inspect() counts the whole frame, not the last pass
  const canvas = renderer.domElement;
  canvas.style.cssText = 'display:block;width:100%;height:100%;outline:none';
  canvas.setAttribute('role', 'img');
  canvas.setAttribute('aria-label', '3D view of a satellite cooled by two spinning discs of oil');
  container.appendChild(canvas);

  const scene = new Scene();
  const camera = new PerspectiveCamera(34, 1, 0.5, 6000);
  const controls = new OrbitControls(camera, canvas);
  controls.enablePan = false;
  controls.enableDamping = true;
  controls.dampingFactor = 0.06;
  canvas.style.touchAction = 'pan-y';   // swiping up and down still scrolls the page on a phone
  const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;

  const headline = model?.headline ?? {};
  const orbit = readOrbit(model?.orbit, headline);
  const turn = model?.turn;

  // Values every radiating face shares.
  const shared = {
    uNoise: { value: makeNoise() }, uSun: { value: new Vector3(1, 0, 0) }, uSunlit: { value: 1 },
    uEarthDay: { value: 1 }, uTime: { value: 0 }, uTemps: { value: new Float32Array(TEMPS).fill(330) },
    uRange: { value: new Vector2(...style.range) }, uPanel: { value: headline.panel_temp_k || 330.6 },
  };
  const materials = makeMaterials(style, shared);

  // --- the satellite. `craft` holds its attitude; its children use body axes.
  const craft = new Group();
  scene.add(craft);
  const bus = buildBus().build(materials);
  const booms = new Group(), wings = new Group();
  for (const side of [1, -1]) {
    const boom = buildTruss(1).build(materials), wing = buildWing(materials);
    if (side < 0) { boom.rotation.x = Math.PI; wing.rotation.x = Math.PI; }
    booms.add(boom); wings.add(wing);
  }
  const axle = new Kit();
  axle.add('axle', new CylinderGeometry(0.13, 0.13, 1, 28, 1, true), { turn: [HALF, 0, 0] });
  for (const a of [0.7, 0.7 + Math.PI]) {
    axle.add('metal', new CylinderGeometry(0.032, 0.032, 1, 10, 1, true),
      { at: [Math.cos(a) * 0.185, Math.sin(a) * 0.185, 0], turn: [HALF, 0, 0] });
  }
  const axleHalves = [1, -1].map(() => axle.build(materials));
  const housing = [1, -1].map(() => new Kit()
    .add('metal', new CylinderGeometry(0.25, 0.25, 0.20, 32), { turn: [HALF, 0, 0] })
    .add('dark', new CylinderGeometry(0.28, 0.28, 0.05, 32), { turn: [HALF, 0, 0] }).build(materials));

  const opened = style.id === 2, film = { hubMm: headline.film_hub_mm || 3.2, rimMm: headline.film_rim_mm || 0.57 };
  // Discs 0 and 1 are the pair; the second is the first turned over, so the same spin on both
  // comes out counter-rotating. The single-disc version reuses disc 0 at its own size.
  const discs = [0, 1].map((i) => {
    const mount = new Group(), spin = buildDisc(materials, opened && !i ? film : null);
    if (i) mount.rotation.x = Math.PI;
    mount.add(spin);
    return { mount, spin };
  });
  const panels = buildPanels(materials);
  craft.add(bus, booms, wings, panels, ...axleHalves, ...housing, discs[0].mount, discs[1].mount);

  const arrows = [];          // small arrows that show which way the oil goes, cutaway look only
  if (opened) {
    for (const part of [bus, panels]) for (const m of [...part.children]) {
      const l = new LineSegments(new EdgesGeometry(m.geometry, 38), materials.outline);
      l.position.copy(m.position);
      part.add(l);
    }
    for (const [i, from] of [[0, 3.72], [1, 0.72]]) discs[i].mount.add(spinArrow(materials.arrow, BUILT.radius + 0.40, from, 0.80));
    const cone = new ConeGeometry(0.115, 0.34, 16), flat = new BufferGeometry();
    const chevron = [-1, 1].flatMap((x) => [x * 0.15, -0.10, 0, 0, 0.03, 0, 0, 0.13, 0, x * 0.15, -0.10, 0, 0, 0.13, 0, x * 0.15, 0, 0]);
    flat.setAttribute('position', new BufferAttribute(new Float32Array(chevron), 3));
    // Five arrows sliding along a line on the open disc, from radius r1 and height z1 to r2 and z2.
    const row = (material, shape, angle, r1, z1, r2, z2) => {
      const a = new Vector3(r1 * Math.cos(angle), r1 * Math.sin(angle), z1), b = new Vector3(r2 * Math.cos(angle), r2 * Math.sin(angle), z2);
      const way = b.clone().sub(a).normalize(), across = way.clone().cross(zAxis).normalize();
      const m = new Matrix4().makeBasis(across, way, across.clone().cross(way));
      for (let i = 0; i < 5; i++) {
        const mesh = new Mesh(shape, material);
        mesh.quaternion.setFromRotationMatrix(m);
        discs[0].spin.add(mesh);
        arrows.push({ mesh, a, b, u: i / 5 });
      }
    };
    row(materials.flow, cone, Math.PI / SPOKES, BUILT.radius - 0.5, -0.10, BUILT.hub + 0.3, -0.47);
    row(materials.out, flat, CUT.film + 0.2, BUILT.hub + 0.55, 0.14, BUILT.radius - 0.5, 0.06);
  }

  // --- light
  const sun = new DirectionalLight(0xffffff, 3.4);
  const glowBelow = new HemisphereLight(0x0a0d16, 0x9fb8dc, 1);
  scene.add(sun, glowBelow);
  if (style.id !== 1) scene.environment = makeEnvironment(renderer, style);

  // The discs' warmth on nearby parts. Like the glow itself, drawn as if we could see infrared.
  const warmth = style.id === 1 ? [] : [1, -1].map((side) => {
    const l = new PointLight(0xff7a2a, 1, 26, 1.6);
    l.position.z = side;
    craft.add(l);
    return l;
  });

  // --- Earth, air and stars. They follow the camera, so 600 km of height looks like 600 km.
  const far = new Group();
  scene.add(far);
  const stars = makeStars();
  scene.add(stars);
  let backdrop = null;
  if (opened) {
    backdrop = new Mesh(new PlaneGeometry(2, 2), new ShaderMaterial({ vertexShader: BACKDROP_VERTEX,
      fragmentShader: BACKDROP_FRAGMENT, depthTest: false, depthWrite: false }));
    backdrop.renderOrder = -10; backdrop.frustumCulled = false;
    scene.add(backdrop);
  }
  const load = new TextureLoader();
  const big = Math.max(screen.width, screen.height) * Math.min(devicePixelRatio, 2) > 1700;
  const picture = (file) => { const t = load.load(textures + file, wake); t.colorSpace = SRGBColorSpace; t.anisotropy = 8; return t; };
  const uniforms = { ...shared, uDay: { value: picture(big ? 'earth-day.webp' : 'earth-day-small.webp') },
    uLights: { value: picture('earth-lights.webp') }, uDrift: { value: 0 }, uBeacon: { value: 0 },
    uStation: { value: new Vector3(0, 9, 0) }, uCentre: { value: new Vector3() } };
  const earth = new Mesh(new SphereGeometry(EARTH_SIZE, 192, 128), new ShaderMaterial({ defines: { LOOK: style.id },
    vertexShader: EARTH_VERTEX, fragmentShader: EARTH_FRAGMENT, uniforms, depthWrite: false }));
  const air = new Mesh(new SphereGeometry(EARTH_SIZE * 1.07, 96, 64), new ShaderMaterial({ defines: { LOOK: style.id },
    vertexShader: EARTH_VERTEX, fragmentShader: AIR_FRAGMENT, uniforms, side: BackSide,
    blending: AdditiveBlending, depthWrite: false, depthTest: false }));
  earth.renderOrder = -9; air.renderOrder = -8;
  earth.frustumCulled = air.frustumCulled = false;
  far.add(earth, air);
  const flat = { blending: AdditiveBlending, depthTest: false, depthWrite: false, side: DoubleSide };
  const sunDisc = new Mesh(new PlaneGeometry(2, 2), new ShaderMaterial({ ...flat, uniforms: shared,
    vertexShader: SUN_VERTEX, fragmentShader: SUN_FRAGMENT }));
  sunDisc.renderOrder = -9.5; sunDisc.frustumCulled = false;
  scene.add(sunDisc);
  const strip = new PlaneGeometry(1, 2);
  strip.translate(0.5, 0, 0);
  const beam = new Mesh(strip, new ShaderMaterial({ ...flat, depthTest: true, transparent: true,
    vertexShader: BEAM_VERTEX, fragmentShader: BEAM_FRAGMENT,
    uniforms: { uFrom: { value: new Vector3() }, uTo: { value: new Vector3() }, uPixels: { value: new Vector2(1, 1) },
      uTint: { value: new Color() }, uTime: shared.uTime } }));
  beam.frustumCulled = false; beam.visible = false;
  scene.add(beam);

  // --- glow and output
  const target = new WebGLRenderTarget(4, 4, { type: HalfFloatType, samples: 4 });
  const composer = new EffectComposer(renderer, target);
  const bloom = new UnrealBloomPass(new Vector2(4, 4), ...style.bloom);
  composer.addPass(new RenderPass(scene, camera));
  composer.addPass(bloom);
  composer.addPass(new OutputPass());

  // --- state. `goal` is what was asked for, `now` eases towards it.
  const sizes = { radius: headline.disc_diameter_m / 2 || BUILT.radius, gap: headline.gap_m || 8.656,
    singleRadius: headline.single_diameter_m / 2 || 7.19, panel: 1, rpm: headline.rpm || 35 };
  const goal = { ...sizes, twin: 1, single: 0, panels: 0 }, now = { ...goal };
  const profile = new Float32Array(TEMPS), target9 = new Float32Array(TEMPS);
  // Each sample speaks for the ring of film around it, and outer rings have more area.
  const share = Array.from({ length: TEMPS }, (_, i) =>
    (BUILT.hub + (BUILT.radius - BUILT.hub) * i / (TEMPS - 1)) * (i % (TEMPS - 1) ? 1 : 0.5));
  const whole = share.reduce((a, b) => a + b);
  share.forEach((w, i) => { share[i] = w / whole; });
  for (let i = 0; i < TEMPS; i++) profile[i] = target9[i] = 340 - 20 * i / (TEMPS - 1);
  let version = 'twin', view = 'close', eclipse = 'throttled', speed = 60, paused = false;
  let hold = calm;              // set when the system asks for less motion, until someone asks for some
  let phase = HERO_PHASE, angle = 0, ripple = 40, turnTime = null, meanTemp = 330, sunlit = 1, framed = false;
  const ticks = new Set(), info = { t_s: 0, orbitPhase: 0, sunlit: 1, meanTempK: 330, asked_deg: 0, error_deg: 0 };

  // Reused every frame so nothing is allocated while running.
  const frame = new Quaternion(), attitude = new Quaternion(), still = new Quaternion();
  const basis = new Matrix4(), north = new Vector3(), noon = new Vector3(), east = new Vector3();
  const earthTurn = new Quaternion(), v1 = new Vector3(), white = new Color(1, 1, 1), dusk = new Color(1, 0.45, 0.18);

  // --- words and small drawings over the picture
  const overlay = makeOverlay(container), map = makeMap(overlay.box, orbit.dark);
  const scaleBar = style.id === 1 ? makeScale(overlay.box, style.range) : null;
  const around = (angle, r, z) => [Math.cos(angle) * r, Math.sin(angle) * r, z], face = { front: [0, 0, 1] };
  const detail = opened ? makeDetail(overlay.box, overlay.lines) : null, cutPoint = new Vector3(...around(2.98, BUILT.radius + 0.02, 0.04));
  if (opened) {
    const near = discs[0].spin, mm = (v) => v.toFixed(1);
    const { label } = overlay;
    label(near, around(CUT.film + 0.95, 3.1, 0.08), -128, -22,
      `Hot oil film\n${mm(film.hubMm)} mm at the hub,\n${mm(film.rimMm)} mm at the rim`, { minWidth: 560, ...face });
    label(near, around((CUT.skin + CUT.film) / 2, 4.2, 0.01), -12, -184,
      `Disc skin\n${CUT.skinMm} mm of painted carbon`, { minWidth: 700, ...face });
    label(near, around(Math.PI / SPOKES, 4.3, -0.17), 14, -244,
      'Hollow spoke\nPumps push the oil\nback to the hub', { minWidth: 560, ...face });
    label(discs[1].mount, around(0.52, BUILT.radius, 0), 74, -70, 'Second disc\nSpins the other way', { minWidth: 700 });
    label(craft, [1.25, 0.1, -0.35], 150, -282, 'Computers', { minWidth: 700 });
    label(panels, [-13, -2.3, 0], 90, -40, 'Flat radiator\nHot coolant runs through\npipes under white paint', { minWidth: 560 });
  }
  const readings = style.id === 1 ? [
    overlay.label(discs[0].mount, [-0.15, 0.55, 0.1], -120, -118, '', { minWidth: 480 }),
    overlay.label(discs[0].mount, [-3.6, 3.95, 0], -92, 34, '', { minWidth: 480 }),
    overlay.label(panels, [-9, 2.3, 0], -90, -30, '', { minWidth: 480 }),
  ] : [];

  const boresight = new Vector3(), station = new Vector3(), good = new Color(0x2cf0c0), bad = new Color(0xff3d7f);
  const VIEWS = {
    close: { from: new Vector3(...style.from).normalize(), fov: 34 },
    orbit: { from: new Vector3(0.84, 0.29, 0.455).normalize(), fov: 50 },     // the Sun rises in frame
    turn: { from: new Vector3(0.36, 0.44, 0.82).normalize(), fov: 64 },      // keeps the ground station near the middle
  };
  // The page may cover strips of the view with its own panels. Aim at the middle of what is
  // left, and stand far enough back for the satellite to fit there.
  const insets = { left: 0, right: 0, top: 0, bottom: 0 }, held = { ...insets }, size = { w: 1, h: 1 };
  const freeW = () => Math.max(size.w - insets.left - insets.right, 80);
  const freeH = () => Math.max(size.h - insets.top - insets.bottom, 80);
  let shot = 'close', distance = 0, flight = null, sway = 0;

  function standoff() {
    const disc = Math.max(goal.radius, goal.single * goal.singleRadius * 0.86) / BUILT.radius;
    if (shot === 'close') {
      // The pair fills most of the free space. On a big open canvas it stays nearer half the
      // height, so the wings still read as wings.
      const tall = Math.min(0.8 * Math.min(freeW() / 1.08, freeH()), Math.max(300, style.fill * size.h));
      // The flat radiator is 30 m long. It gets the full height, so its size shows too.
      return goal.panels ? 52 * goal.panel * size.h / Math.min(0.9 * freeH(), 1.2 * freeW(), 0.86 * size.h) : 20.1 * disc * size.h / tall;
    }
    const tall = Math.min(0.74 * size.h, freeW() / 0.85, freeH());
    return (shot === 'turn' ? 33 : 45) * size.h / tall * Math.max(goal.panel, disc * 0.6);
  }

  // Until the first picture is drawn, changes simply move the starting point.
  function openingShot() {
    distance = standoff();
    camera.fov = VIEWS[shot].fov;
    camera.position.copy(VIEWS[shot].from).multiplyScalar(distance);
    camera.updateProjectionMatrix();
    quietDrift();
  }

  // Glide to a view. The distance is handled every frame by moveCamera().
  function flyTo(name) {
    shot = name;
    if (!last) { openingShot(); return; }
    controls.autoRotate = false;
    flight = { t: 0, from: camera.position.clone().sub(controls.target).normalize(), fov: camera.fov,
      zoom: camera.position.distanceTo(controls.target) / distance };
  }

  const offset = new Vector3(), aim = new Vector3(), shift = new Vector3();
  function moveCamera(dt) {
    const v = VIEWS[shot], before = distance;
    distance += (standoff() - distance) * ease(4, dt);
    offset.copy(camera.position).sub(controls.target);
    if (flight) {
      flight.t = calm ? 1 : Math.min(flight.t + dt / 1.6, 1);
      const u = smooth(0, 1, flight.t);
      offset.copy(flight.from).lerp(v.from, u).normalize().multiplyScalar(distance * (flight.zoom + (1 - flight.zoom) * u));
      camera.fov = flight.fov + (v.fov - flight.fov) * u;
      camera.updateProjectionMatrix();
      if (flight.t === 1) { flight = null; quietDrift(); }
    } else offset.multiplyScalar(distance / before);
    // The flat radiator hangs far below the bus, so look a little lower for it.
    aim.copy(shared.uSun.value).multiplyScalar(shot === 'close' ? -14.5 * now.panels * now.panel : 0);
    shift.copy(aim).sub(controls.target).multiplyScalar(ease(4, dt));
    controls.target.add(shift);
    camera.position.copy(controls.target).add(offset);
    controls.minDistance = distance * 0.14; controls.maxDistance = distance * 5;
  }

  // While nobody touches it, the close view sways a few degrees either way.
  const quietDrift = () => { sway = 0; controls.autoRotate = !calm && shot === 'close' && !flight; };
  controls.addEventListener('start', () => { flight = null; controls.autoRotate = false; });
  // Let the wheel scroll the page. Pinching, or holding Ctrl, zooms.
  const onWheel = (e) => { if (!e.ctrlKey && !e.metaKey) e.stopImmediatePropagation(); };
  canvas.addEventListener('wheel', onWheel, { capture: true });

  // ------------------------------------------------------------ one frame

  function updateDesign(dt) {
    const k = ease(5, dt);
    for (const key in goal) now[key] += (goal[key] - now[key]) * k;
    for (let i = 0; i < TEMPS; i++) profile[i] += (target9[i] - profile[i]) * k;
    const s = now.radius / BUILT.radius, big = now.singleRadius / BUILT.radius;
    const showTwin = now.twin, showOne = now.single, box = Math.cbrt(now.panel * now.panel);   // bus size
    bus.scale.setScalar(box);
    const size0 = s * showTwin + big * showOne;
    const half = now.gap / 2;
    const reach = Math.max(size0, 0.001);
    discs[0].mount.visible = size0 > 0.02;
    discs[1].mount.visible = showTwin > 0.02;
    discs[0].mount.scale.setScalar(reach);
    discs[1].mount.scale.setScalar(Math.max(s * showTwin, 0.001));
    discs[0].mount.position.z = half; discs[1].mount.position.z = -half;
    for (const i of [0, 1]) {
      const scale = i ? Math.max(s * showTwin, 0.001) : reach, sign = i ? -1 : 1;
      const end = half - (BUILT.brace + 0.16) * scale, on = (i ? showTwin : Math.max(showTwin, showOne)) > 0.02;
      axleHalves[i].visible = housing[i].visible = on;
      axleHalves[i].scale.set(1, 1, Math.max(end - 1.1 * box, 0.01));
      axleHalves[i].position.z = sign * (1.1 * box + end) / 2;
      housing[i].position.z = sign * end;
      housing[i].scale.setScalar(Math.max(Math.min(scale, 1.4), 0.4));
    }
    const p = now.panel;
    panels.visible = now.panels > 0.02;
    panels.scale.set(p * Math.max(now.panels, 0.001), p, p);
    const root = Math.max(BUILT.wingRoot * p, Math.max(s * showTwin, big * showOne) * BUILT.radius + 1.9);
    for (const i of [0, 1]) {
      const sign = i ? -1 : 1;
      wings.children[i].scale.setScalar(p);
      wings.children[i].position.y = sign * root;
      booms.children[i].scale.set(box, root - 2.0 * p - 1.5 * box, box);
      booms.children[i].position.y = sign * 1.5 * box;
    }
  }

  function updateOrbit(dt) {
    const turning = turnTime !== null, length = turn ? turn.t_s[turn.t_s.length - 1] : 0;
    // The orbit is held still during the turn demo. It plays, rests, swings back and repeats.
    if (turning) turnTime = (turnTime + dt * TURN_RATE) % (length + 90);
    else if (view === 'orbit') phase = (phase + dt * speed / orbit.period + 1) % 1;
    else phase += ((HERO_PHASE - phase + 1.5) % 1 - 0.5) * ease(2.2, dt);
    const a = phase * Math.PI * 2;
    frame.setFromAxisAngle(zAxis, HALF - a);        // fixed directions -> screen directions
    shared.uSun.value.set(Math.sin(a), Math.cos(a), 0);
    sunlit = orbit.light(phase);
    shared.uSunlit.value = sunlit;
    const day = smooth(-0.42, 0.55, Math.cos(a));   // how sunlit the ground in view is
    shared.uEarthDay.value = day;

    attitude.identity();
    let asked = 0, off = 0;
    if (turning && turn) {
      const run = version === 'single' ? turn.single : turn.twin, last = turn.t_s.length - 1;
      const now2 = Math.min(turnTime, length), back = 1 - smooth(length + 20, length + 85, turnTime);
      const f = clamp(now2 / (turn.t_s[1] - turn.t_s[0]), 0, last), i = Math.min(Math.floor(f), last - 1), u = f - i;
      const p = run.q[i], q = run.q[i + 1];
      attitude.set(p[1] + (q[1] - p[1]) * u, p[2] + (q[2] - p[2]) * u, p[3] + (q[3] - p[3]) * u, p[0] + (q[0] - p[0]) * u).normalize();
      if (back < 1) attitude.slerp(still, 1 - back);
      asked = lookup(turn.t_s, turn.asked_deg, now2) * back;
      off = lookup(turn.t_s, run.error_deg, now2) * back;
    }
    craft.quaternion.copy(frame).multiply(attitude);

    // Film temperatures: the design's own hub-to-rim profile, moved with the orbit run.
    const run = orbit[eclipse], hub = lookup(orbit.t, run.hub_k, phase * orbit.period);
    const rim = lookup(orbit.t, run.rim_k, phase * orbit.period), moving = view === 'orbit' && turnTime === null;
    const top = headline.t_in_k || 340, low = headline.t_out_k || 320, out = shared.uTemps.value;
    meanTemp = 0;
    for (let i = 0; i < TEMPS; i++) {
      out[i] = moving ? rim + (profile[i] - low) / (top - low) * (hub - rim) : profile[i];
      meanTemp += out[i] * share[i];
    }
    info.t_s = turning ? Math.min(turnTime, length) : phase * orbit.period;
    if (moving) meanTemp = lookup(orbit.t, run.mean_k, phase * orbit.period);
    // The flat panel runs at one temperature. In orbit it warms and cools by as much as the film does.
    shared.uPanel.value = (headline.panel_temp_k || 330.6) + (moving ? meanTemp - orbit.noonMean : 0);
    info.orbitPhase = phase; info.sunlit = sunlit; info.meanTempK = version === 'panels' ? shared.uPanel.value : meanTemp;
    info.asked_deg = asked; info.error_deg = off;
  }

  function updateSky(dt) {
    const day = shared.uEarthDay.value;
    const studio = opened && view === 'close';
    if (studio) {             // from the upper right, near the camera, always the same
      sun.position.set(45, 80, 60); sun.intensity = 2.1; sun.color.copy(white);
      glowBelow.intensity = 0.55; scene.environmentIntensity = 0.75;
    } else {
      sun.position.copy(shared.uSun.value).multiplyScalar(100);
      sun.intensity = 3.4 * sunlit;
      sun.color.copy(dusk).lerp(white, smooth(0.2, 0.95, sunlit));
      glowBelow.intensity = 0.30 + 1.10 * day;
      scene.environmentIntensity = 0.13 + 0.68 * day;
    }
    const warm = clamp((meanTemp - 262) / 70, 0, 1.2);
    for (let i = 0; i < warmth.length; i++) {
      warmth[i].position.z = (i ? -1 : 1) * (now.gap / 2 - 1.6);
      warmth[i].intensity = (studio ? 5 : 26) * warm * warm * (i ? now.twin : now.twin + now.single);
    }
    stars.quaternion.copy(frame);
    stars.material.uniforms.uBright.value = style.id === 1 ? 0.5 : 1.15 - 0.55 * Math.max(sunlit, day);
    stars.visible = far.visible = !studio;
    sunDisc.visible = !studio && style.id !== 1;
    if (backdrop) backdrop.visible = studio;
    far.position.copy(camera.position); far.position.y -= EARTH_DROP;
    earth.material.uniforms.uCentre.value.copy(far.position);
    earth.material.uniforms.uDrift.value += dt * (view === 'orbit' && turnTime === null ? speed : 1) * 2e-7;
    earth.material.uniforms.uBeacon.value += dt * 0.7;
    // Noon-midnight polar orbit: Earth's axis lies almost in the orbit plane.
    north.set(0, 0.9907, -0.1357).applyQuaternion(frame);
    noon.set(1, 0, 0).applyQuaternion(frame);
    east.crossVectors(north, noon);
    const lon = (noonLongitude - 360 * phase * orbit.period / 86164) * Math.PI / 180, c = Math.cos(lon), s = Math.sin(lon);
    v1.copy(noon).multiplyScalar(c).addScaledVector(east, -s);      // longitude 0
    east.multiplyScalar(-c).addScaledVector(noon, -s);              // longitude 90 W
    basis.makeBasis(v1, north, east);
    far.quaternion.setFromRotationMatrix(basis);

    beam.visible = turnTime !== null;
    if (!beam.visible) return;
    // Where the antenna points now, and the ground station it is meant to reach.
    boresight.set(0, -Math.cos(LOOK_AWAY), -Math.sin(LOOK_AWAY)).applyQuaternion(craft.quaternion);
    const wanted = LOOK_AWAY + (turn.asked_deg[turn.asked_deg.length - 1]) * Math.PI / 180;
    v1.set(0, -Math.cos(wanted), -Math.sin(wanted)).applyQuaternion(frame);
    station.copy(v1).multiplyScalar(groundDistance(v1.y)); station.y += EARTH_DROP / EARTH_SIZE;
    earth.material.uniforms.uStation.value.copy(station).applyQuaternion(earthTurn.copy(far.quaternion).invert());
    const u = beam.material.uniforms, hits = groundDistance(boresight.y);
    u.uTo.value.copy(camera.position).addScaledVector(boresight, (hits || 0.6) * EARTH_SIZE);
    u.uTint.value.copy(Math.abs(info.error_deg) < 1 ? good : bad);
  }

  // Distance from the satellite to the ground along a line of sight, in Earth radii. 0 if it misses.
  function groundDistance(down) {
    const d = EARTH_DROP / EARTH_SIZE, k = d * down, q = k * k - d * d + 1;
    return down < 0 && q > 0 ? -k - Math.sqrt(q) : 0;
  }

  function step(dt) {
    for (const side in held) held[side] += (insets[side] - held[side]) * ease(5, dt);
    shiftPicture();
    moveCamera(dt);
    if (controls.autoRotate) { sway += dt; controls.autoRotateSpeed = (opened ? 0.18 : 0.35) * Math.cos(sway * 0.25); }
    controls.update(dt);
    updateDesign(dt);
    const run = paused || hold ? 0 : dt;
    angle = (angle + run * now.rpm * Math.PI / 30) % (Math.PI * 2);
    ripple += run;
    shared.uTime.value = ripple;
    discs[0].spin.rotation.z = opened ? CUT.at : angle;       // held still while it is open
    discs[1].spin.rotation.z = angle + 0.3;
    updateOrbit(turnTime === null ? run : paused ? 0 : dt);     // the turn demo is something you ask for
    updateSky(run);
    scene.updateMatrixWorld();
    if (readings.length) {
      overlay.write(readings[0], `${Math.round(shared.uTemps.value[1])} K at the hub`);
      overlay.write(readings[1], `${Math.round(shared.uTemps.value[TEMPS - 1])} K at the rim`);
      overlay.write(readings[2], `${Math.round(shared.uPanel.value)} K all over`);
      v1.set(-0.93, -0.36, 0).applyQuaternion(camera.quaternion).applyQuaternion(earthTurn.copy(craft.quaternion).invert());
      readings[1].point.set(v1.x, v1.y, 0).normalize().multiplyScalar(BUILT.radius);
    }
    for (const { mesh, a, b, u } of arrows) {
      const v = (u + ripple * 0.07) % 1;
      mesh.position.lerpVectors(a, b, v);
      mesh.scale.setScalar(Math.max(Math.min(v, 1 - v, 0.12) / 0.12, 0.01));
    }
    const words = shot === 'close' || !opened;       // the cutaway's labels are laid out for the close view
    detail?.place(words && discs[0].mount.visible ? discs[0].spin : null, cutPoint, camera, size, insets);
    overlay.place(camera, size, insets, clamp(size.h / 900, 0.7, 1.15), words);
    map.move(phase);
  }

  // ------------------------------------------------------------ running, sizing, stopping

  let request = 0, last = 0, onScreen = true, tickAt = 0, alive = true, slow = 0, sharp = 1;
  function loop(ms) {
    request = 0;
    if (!alive || !framed || !onScreen || document.hidden) return;
    const dt = Math.min((ms - last) / 1000 || 0.016, 0.1);
    last = ms;
    step(dt);
    renderer.info.reset();
    composer.render(dt);
    // Drop resolution a notch if this device can't keep up.
    slow = dt > 0.030 ? slow + 1 : Math.max(0, slow - 2);
    if (slow > 40 && sharp > 0.5) { sharp -= 0.17; slow = 0; resize(); }
    if (ms - tickAt > 100) { tickAt = ms; for (const f of ticks) f(info); }
    wake();
  }
  function wake() { if (alive && !request) request = requestAnimationFrame(loop); }

  function resize() {
    const w = container.clientWidth || 1, h = container.clientHeight || 1;
    size.w = w; size.h = h;
    beam.material.uniforms.uPixels.value.set(w, h);
    const ratio = Math.min(devicePixelRatio || 1, 2) * sharp;
    renderer.setPixelRatio(ratio);
    renderer.setSize(w, h, false);
    composer.setPixelRatio(ratio);
    composer.setSize(w, h);
    bloom.resolution.set(w * ratio / 2, h * ratio / 2);
    stars.material.uniforms.uScale.value = ratio;
    aimPastPanels();
    if (w > 1 && h > 1) framed = true;
    if (!last) openingShot();
    wake();
  }
  // Moves the middle of the picture to the middle of the free area. The satellite stays the
  // point everything turns about.
  function shiftPicture() {
    camera.aspect = size.w / size.h;
    camera.setViewOffset(size.w, size.h, (held.right - held.left) / 2, (held.bottom - held.top) / 2, size.w, size.h);
  }
  function aimPastPanels() {
    if (!last) Object.assign(held, insets);
    shiftPicture();
    map.el.style.right = `${insets.right + 16}px`; map.el.style.bottom = `${insets.bottom + 16}px`;
    map.fit(freeW() < 480);
    if (scaleBar) {
      scaleBar.style.right = `${insets.right + 20}px`; scaleBar.style.top = `${insets.top + 24}px`;
      scaleBar.style.visibility = freeW() < 480 ? 'hidden' : 'visible';
    }
  }
  // Whatever is asked for before the first picture is simply how it starts, with no morphing.
  function settle() {
    if (last) return;
    Object.assign(now, goal); profile.set(target9);
    openingShot();
  }
  const showMap = () => { map.el.style.opacity = view === 'orbit' && turnTime === null ? 1 : 0; };
  showMap();
  const sizer = new ResizeObserver(resize);
  sizer.observe(container);
  const seen = new IntersectionObserver(([e]) => { onScreen = e.isIntersecting; if (onScreen) wake(); });
  seen.observe(container);
  document.addEventListener('visibilitychange', wake);

  return {
    setDesign(d) {
      if (d.radius) goal.radius = d.radius;
      if (d.gap) goal.gap = d.gap;
      if (d.singleRadius) goal.singleRadius = d.singleRadius;
      if (d.panelArea) goal.panel = Math.sqrt(d.panelArea / BUILT.panelArea);
      if (d.rpm) goal.rpm = d.rpm;
      if (d.temps && d.x) for (let i = 0; i < TEMPS; i++) target9[i] = lookup(d.x, d.temps, i / (TEMPS - 1));
      settle(); wake();
    },
    setVersion(v) {
      version = v;
      goal.twin = +(v === 'twin'); goal.single = +(v === 'single'); goal.panels = +(v === 'panels');
      settle(); wake();
    },
    setView(v) { view = v; turnTime = null; flyTo(v); showMap(); wake(); },
    setInsets(i) {              // CSS pixels the page covers on each side
      Object.assign(insets, i);
      aimPastPanels();
      if (!last) openingShot();
      wake();
    },
    setSpeed(x) { speed = x; hold = false; },
    setPaused(p) { paused = p; hold = false; wake(); },
    setEclipseMode(m) { eclipse = m; },
    seek(p) { phase = ((p % 1) + 1) % 1; wake(); },     // jump to a point in the orbit, 0 = noon
    startTurn(at = 0) {         // seconds into the turn
      if (!turn) return;
      view = 'orbit'; phase = TURN_PHASE; turnTime = at;
      flyTo('turn'); showMap(); wake();
    },
    stopTurn() { if (turnTime !== null) { turnTime = null; flyTo(view); showMap(); } },
    onTick(f) { ticks.add(f); return () => ticks.delete(f); },
    inspect: () => ({ camera, controls, info: renderer.info }),     // for tests and screenshots
    dispose() {
      alive = false;
      cancelAnimationFrame(request);
      sizer.disconnect(); seen.disconnect();
      document.removeEventListener('visibilitychange', wake);
      canvas.removeEventListener('wheel', onWheel, { capture: true });
      controls.dispose();
      scene.traverse((o) => { o.geometry?.dispose(); });
      composer.dispose(); renderer.dispose(); renderer.forceContextLoss();
      canvas.remove(); overlay.remove();
    },
  };
}

// Turns the orbit block of model.json into something easy to sample. Phase 0 is noon, 0.5 is
// the middle of the shadow, wherever the table happens to start.
function readOrbit(data, headline) {
  if (!data) {      // no table: a plain cylinder of shadow and steady temperatures
    const flat = { hub_k: [headline.t_in_k || 340], rim_k: [headline.t_out_k || 320], mean_k: [330] };
    const dark = 0.5 - Math.asin(EARTH_KM / (EARTH_KM + ALTITUDE_KM)) / (2 * Math.PI);
    return { period: 5792, dark, t: [0], noonMean: 330, throttled: flat, full: flat,
      light: (p) => 1 - smooth(dark - 0.001, dark + 0.001, p) * smooth(1 - dark + 0.001, 1 - dark - 0.001, p) };
  }
  const period = data.period_s;
  const n = data.t_s.length - (data.t_s[data.t_s.length - 1] >= period ? 1 : 0);   // the last sample repeats the first
  let x = 0, y = 0, shade = 0;
  for (let i = 0; i < n; i++) {
    const a = data.t_s[i] / period * 2 * Math.PI, dark = 1 - data.sunlit[i];
    x += dark * Math.cos(a); y += dark * Math.sin(a); shade += dark / n;
  }
  const shift = ((Math.atan2(y, x) / (2 * Math.PI) - 0.5) * period + 2 * period) % period;
  // Re-order so the table starts at noon and wraps cleanly.
  const order = data.t_s.slice(0, n).map((t, i) => [((t - shift) % period + period) % period, i]).sort((a, b) => a[0] - b[0]);
  const t = order.map((o) => o[0]);
  t.unshift(t[n - 1] - period); t.push(t[1] + period);
  const wrap = (v) => { const w = order.map((o) => v[o[1]]); return [w[n - 1], ...w, w[0]]; };
  const run = (r) => ({ hub_k: wrap(r.hub_k), rim_k: wrap(r.rim_k), mean_k: wrap(r.mean_k) }), lit = wrap(data.sunlit);
  return { period, dark: 0.5 - shade / 2, t, noonMean: lookup(t, wrap(data.full.mean_k), 0),
    throttled: run(data.throttled), full: run(data.full), light: (p) => lookup(t, lit, p * period) };
}

function withoutWebGL(container) {
  const p = document.createElement('p');
  p.textContent = 'This 3D view needs WebGL, which this browser has turned off. Everything else on the page still works.';
  p.style.cssText = 'margin:0;padding:2rem;color:#a8b1cc;text-align:center';
  container.appendChild(p);
  const nothing = () => {};
  return { setDesign: nothing, setVersion: nothing, setView: nothing, setInsets: nothing, setSpeed: nothing, setPaused: nothing, seek: nothing,
    setEclipseMode: nothing, startTurn: nothing, stopTurn: nothing, onTick: () => nothing, dispose: () => p.remove() };
}
