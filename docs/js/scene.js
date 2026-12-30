// The 3D view: the satellite, its cooler, and the orbit behind it.
//
// Sizes, temperatures, shadow times and attitudes all come from model.json, which the Python
// package writes. This file only decides how they look. Scene units are metres.
//
// Two looks share the same shapes. "real" is a photo of the satellite over the real Earth, with
// one disc cut open so the parts inside show, as in a technical drawing. "heat" is a heat
// camera: colour means temperature.
//
// Axes on the satellite (same as spin.py): x towards the Sun, y along the solar wings,
// z along the disc axle. On screen, up is away from Earth and the satellite flies left.
import {
  ACESFilmicToneMapping, AdditiveBlending, BackSide, BoxGeometry, BufferAttribute,
  BufferGeometry, CanvasTexture, CapsuleGeometry, Color, ConeGeometry, CylinderGeometry,
  Data3DTexture, DataUtils, DirectionalLight, DoubleSide, EffectComposer, FrontSide, Group,
  HalfFloatType, HemisphereLight, InstancedBufferAttribute, InstancedMesh, LatheGeometry,
  LineBasicMaterial, LineSegments, LinearFilter, LinearMipmapLinearFilter, Matrix4, Mesh,
  MeshBasicMaterial, MeshStandardMaterial, NoToneMapping, Object3D, OrbitControls, OutputPass,
  PMREMGenerator, PerspectiveCamera, PlaneGeometry, PointLight, Points, Quaternion, RedFormat,
  RenderPass, RepeatWrapping, RingGeometry, RoundedBoxGeometry, SRGBColorSpace, Scene,
  ShaderMaterial, SphereGeometry, TextureLoader, UnrealBloomPass, Vector2, Vector3,
  WebGLRenderTarget, WebGLRenderer, mergeGeometries,
} from './three.bundle.js';

const EARTH_KM = 6371, ALTITUDE_KM = 600;
const EARTH_SIZE = 2000;    // scene units; only the angle it fills matters, and that is true to life
const EARTH_DROP = EARTH_SIZE * (EARTH_KM + ALTITUDE_KM) / EARTH_KM;
const HORIZON = -Math.sqrt(1 - (EARTH_KM / (EARTH_KM + ALTITUDE_KM)) ** 2);  // sine of its dip
const FREEZING = 273.15;    // kelvin

// Size everything is built at, in metres. setDesign() scales from here.
const BUILT = { radius: 5.41, hub: 0.30, brace: 0.5, wingRoot: 7.5, wing: 30, chord: 8, panel: 27, panelArea: 160 };
const SPOKES = 8;
const TEMPS = 9;            // film temperatures handed to the shader, hub to rim

const SLOWED = 8;           // the discs are drawn turning this many times slower than life,
const SLOW_MOTION = 32;     // and slower still while words explain them, so the eye can follow the oil
const HERO_PHASE = 0.85;    // time of day in the close view, as a share of the orbit. 0 is noon.
                            // Mid-morning stands the solar wings upright, clear of the page's text.
const ORBIT_PHASE = 0.04;   // where the orbit view sets off from: just after noon, lit from the front
const TURN_SPEED = 20;      // the turn demo plays this many times faster than life
const TURN_REST = 3;        // seconds it holds the last pose before starting again
const LOOK_AWAY = 22 * Math.PI / 180;   // the antenna starts this far off straight down
const GLIDE = 1.2;          // seconds for a camera move

// `range` is the temperatures the colour ramp spans, in kelvin. `bloom` is strength, radius,
// threshold. `space` is the colour of empty sky, in linear light.
const LOOKS = {
  real: { tone: ACESFilmicToneMapping, bloom: [0.34, 0.72, 1.0], range: [262, 344], space: [0.0078, 0.0118, 0.0314], stars: 1 },
  heat: { tone: NoToneMapping, bloom: [0.24, 0.80, 0.72], range: [FREEZING, FREEZING + 70], space: [0.0016, 0.0009, 0.0052], stars: 0.45 },
};

// Where the camera stands for each shot, seen from the satellite; how wide it sees, in degrees;
// how much of the free part of the view the subject fills; and the time of day, if it has its own.
const SHOTS = {
  hero: { from: [-0.60, 0.29, 0.745], fov: 34, fill: 0.72 },
  film: { from: [-0.50, 0.25, 0.83], fov: 34, fill: 0.76 },
  computers: { from: [-0.52, 0.30, 0.80], fov: 34, fill: 0.62 },
  panels: { from: [-0.52, 0.42, 0.74], fov: 34, fill: 0.86, phase: 0.80 },
  // As the satellite goes round, its wings sweep like clock hands. From this side the near one always
  // swings to the right, away from the page's text, and the Sun rises in frame.
  wide: { from: [0.895, 0.29, 0.335], fov: 54, fill: 0.92 },
  widePanels: { from: [0.72, 0.29, 0.63], fov: 50, fill: 0.92 },    // flat panels look best from here
  turn: { from: [-0.62, 0.62, 0.47], fov: 62, fill: 0.40, phase: 0.295 },    // Sun low, so the ground below is dark
};
for (const s of Object.values(SHOTS)) s.from = new Vector3(...s.from).normalize();

// The slice cut out of the near disc, as angles around it. From `bare` to `open` the oil is gone
// and the disc shows. From `open` to `end` the disc is gone too. Oil and disc are drawn `thicker`
// times life, or nobody could see them.
const CUT = { bare: -0.62, open: -0.20, end: 0.62, thicker: 50, skinMm: 0.3 };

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

// The heat camera's colours: matplotlib's inferno, as a polynomial by Matt Zucker. The shaders and
// the legend both use it, so a colour on the satellite can be read off the scale.
const INFERNO = [[0.00022, 0.00165, -0.01948], [0.10651, 0.56396, 3.93271], [11.60249, -3.97285, -15.94239],
  [-41.70400, 17.43640, 44.35415], [77.16294, -33.40236, -81.80731], [-71.31943, 32.62606, 73.20952], [25.13113, -12.24267, -23.07033]];
const infernoHex = (t) => `rgb(${[0, 1, 2].map((k) => Math.round(255 * clamp(INFERNO.reduceRight((sum, c) => c[k] + t * sum, 0), 0, 1)))})`;

// Colour ramps. t runs from 0 (coldest shown) to 1 (hottest). Output is linear light.
const RAMPS = /* glsl */`
vec3 ember(float t) {
  vec3 c = mix(vec3(0.0), vec3(.020, .004, .003), smoothstep(.0, .28, t));
  c = mix(c, vec3(.12, .012, .003), smoothstep(.20, .50, t));
  c = mix(c, vec3(.42, .058, .006), smoothstep(.46, .72, t));
  c = mix(c, vec3(.92, .215, .022), smoothstep(.68, .87, t));
  return mix(c, vec3(1.45, .52, .085), smoothstep(.84, 1.02, t));
}
vec3 inferno(float t) {
  t = clamp(t, 0., 1.);
  vec3 c = clamp(${INFERNO.map((c) => `vec3(${c.map((v) => v.toFixed(5))})`).reduceRight((sum, c) => `${c} + t * (${sum})`)}, 0., 1.);
  return mix(c / 12.92, pow((c + .055) / 1.055, vec3(2.4)), step(.04045, c));      // to linear light
}
// In Earth's shadow the glow only drops to about 60%, so cool oil must not look nearly black.
vec3 ramp(float t) { return HEAT == 1 ? inferno(t) : ember(max(t, .56 + .2 * t)); }
`;

// Radiating faces: the oil film, the painted back of a disc, a flat panel, or the film's cut edge.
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
    col = glow * (1. + .12 * (h - .35) + tilt.y * 1.6);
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
    col = ramp(t) * (.98 - .14 * marks);
  #else
    vec3 paint = vec3(.80, .82, .85) * (1. - .30 * marks);
    col = paint * earthshine(N) * .20 + ramp(t) * (.70 - .12 * marks);
  #endif

#elif FACE == 3                                 // the film's cut edge
  col = ramp((filmTemperature(r) - uRange.x) / (uRange.y - uRange.x)) * 1.25 + .03;

#else                                           // flat panel in the heat look: warm tubes, cooler seams
  float t = (uPanel - uRange.x) / (uRange.y - uRange.x);
  float tube = exp(-pow((fract(vPos.y * 3.2) - .5) * 5., 2.));
  float seam = max(smoothstep(.965, .985, abs(fract((vPos.x + 1.5) / 3.) - .5) * 2.),
                   smoothstep(.972, .99, abs(vPos.y) / 2.65));
  col = ramp(t + (tube - .35) * .03) * (1. - .45 * seam);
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
  float t = (292. - 9. * lat * lat - cloud * 10. - (1. - up) * 5. - uRange.x) / (uRange.y - uRange.x);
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
varying vec3 vWorld;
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
uniform vec3 uSun;
uniform float uSunlit;
void main() {
  float d = length(vAt);
  float disc = smoothstep(.034, .026, d) * 14.;
  float glare = pow(max(1. - d, 0.), 3.) * .10 + .010 / (d * d * 9. + .02) * smoothstep(1., .2, d);
  vec3 white = mix(vec3(1., .55, .25), vec3(1., .97, .92), uSunlit);
  vec3 gold = mix(white, vec3(1., .58, .26), smoothstep(.50, .08, uSun.y - (${HORIZON.toFixed(4)})));      // as it nears the horizon
  gl_FragColor = vec4((white * disc + gold * glare * 1.25) * uSunlit, 1.);
}`;

// Lines of fixed width on screen, whatever their distance. First the turn demo's: where the
// antenna points, and a fainter dashed one to where it should.
const LINE_WIDTH = /* glsl */`
uniform vec2 uPixels;
// Pushes a point sideways off a line on screen. a and b are two places on the line.
vec4 widen(vec4 at, vec4 a, vec4 b, float side, float pixels) {
  vec2 way = normalize((b.xy / b.w - a.xy / a.w) * uPixels + 1e-6);
  at.xy += vec2(-way.y, way.x) * side * pixels / uPixels * 2. * at.w;
  return at;
}`;
const BEAM_VERTEX = /* glsl */`${LINE_WIDTH}
uniform vec3 uFrom, uTo;
uniform float uWide;
varying float vAlong, vAcross;
void main() {
  vec4 a = projectionMatrix * viewMatrix * vec4(uFrom, 1.), b = projectionMatrix * viewMatrix * vec4(uTo, 1.);
  gl_Position = widen(mix(a, b, position.x), a, b, position.y, uWide * mix(.45, 1., position.x));
  vAlong = position.x; vAcross = position.y;
}`;
const BEAM_FRAGMENT = /* glsl */`
precision highp float;
varying float vAlong, vAcross;
uniform vec3 uTint;
uniform float uTime, uDash;
void main() {
  float soft = pow(1. - abs(vAcross), 1.6);
  float flow = .62 + .38 * sin(pow(vAlong, .3) * 90. - uTime * 9.);         // pulses running down the beam
  float gaps = smoothstep(.0, .25, sin(pow(vAlong, .3) * 230.));            // dashes
  gl_FragColor = vec4(uTint * soft * mix(flow, gaps, uDash) * 1.5, 1.);
}`;

// Heat leaving a warm surface: short wavy lines that drift away from it and fade. Each instance
// starts on the surface with its second axis pointing outwards.
const WAVE_VERTEX = /* glsl */`${LINE_WIDTH}
attribute float aShift;
uniform float uTime, uWaves;
varying float vAcross, vFade;
const float LONG = 5.4, REACH = 15.;
vec4 place(float s, float out_) {        // s runs along the wavy line from tail to head
  float swing = sin(s * 6.2831853 * 3.) * .55 * sin(s * 3.14159265);         // swells in the middle
  return projectionMatrix * viewMatrix * modelMatrix * instanceMatrix * vec4(swing, out_ + s * LONG, 0., 1.);
}
void main() {
  float trip = fract(uTime * .13 + aShift), gone = trip * REACH - LONG * .25;
  vec4 here = place(position.x, gone);
  gl_Position = widen(here, place(position.x - .01, gone), place(position.x + .01, gone), position.y, 4.2);
  vAcross = position.y;
  vFade = smoothstep(0., .12, trip) * (1. - smoothstep(.55, 1., trip)) * smoothstep(0., .35, position.x) * smoothstep(1., .65, position.x) * 1.25
        * smoothstep(-.05, .25, gone + position.x * LONG) * uWaves;
}`;
const WAVE_FRAGMENT = /* glsl */`
precision highp float;
varying float vAcross, vFade;
uniform vec3 uTint;
void main() { gl_FragColor = vec4(uTint * vFade * pow(1. - abs(vAcross), 1.5), 1.); }`;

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
uniform float uPulse;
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
  vec3 c = uCool * (.34 + .30 * top + 1.5 * edge + line * .55);
  #if WARMS                                     // the computers, when they are asked to show their heat
    c = mix(c, ramp(.90) * (.45 + .25 * top + .3 * edge), uPulse);
  #endif
  gl_FragColor = vec4(c, 1.);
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

function panelTexture() {       // one section of a flat panel: white paint over coolant tubes
  return canvasTexture(512, 1024, (g, w, h) => {
    g.fillStyle = '#eef1f6'; g.fillRect(0, 0, w, h);
    for (let i = 0; i < 17; i++) {
      const y = (i + 0.5) * h / 17, tube = g.createLinearGradient(0, y - 15, 0, y + 15);
      tube.addColorStop(0, 'rgba(120,134,168,0)'); tube.addColorStop(0.42, 'rgba(255,255,255,.9)');
      tube.addColorStop(0.62, 'rgba(120,134,168,.42)'); tube.addColorStop(1, 'rgba(120,134,168,0)');
      g.fillStyle = tube; g.fillRect(26, y - 15, w - 52, 30);
    }
    g.fillStyle = '#c4ccdc'; g.fillRect(0, 0, w, 14); g.fillRect(0, h - 14, w, 14);
    g.fillStyle = '#9aa5bd'; g.fillRect(0, 0, 12, h); g.fillRect(w - 12, 0, 12, h);
    g.fillStyle = '#6d7892';
    for (let i = 0; i < 9; i++) for (const x of [19, w - 23]) g.fillRect(x, (i + 0.5) * h / 9, 5, 5);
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

// Meshes carry the name of their material. Changing look means dressing them from another set.
const part = (paint, geometry) => Object.assign(new Mesh(geometry), { userData: { paint } });
const spot = new Object3D();

// Collects small shapes and merges them into one mesh per material, to keep draw calls low.
class Kit {
  constructor() { this.parts = new Map(); }
  add(paint, geometry, { at = [0, 0, 0], turn = [0, 0, 0] } = {}) {
    spot.position.set(...at); spot.rotation.set(...turn);
    spot.updateMatrix();
    const g = (geometry.index ? geometry.toNonIndexed() : geometry.clone()).applyMatrix4(spot.matrix);
    if (!this.parts.has(paint)) this.parts.set(paint, []);
    this.parts.get(paint).push(g);
    return this;
  }
  tube(paint, a, b, radius, sides = 10) {      // a straight tube between two points
    const from = new Vector3(...a), to = new Vector3(...b), along = to.clone().sub(from);
    const g = new CylinderGeometry(radius, radius, along.length(), sides, 1, true);
    g.applyQuaternion(new Quaternion().setFromUnitVectors(new Vector3(0, 1, 0), along.normalize()));
    return this.add(paint, g, { at: from.add(to).multiplyScalar(0.5).toArray() });
  }
  build() {
    const group = new Group();
    for (const [paint, list] of this.parts) group.add(part(paint, mergeGeometries(list)));
    return group;
  }
}

function geometryFrom(points, index) {
  const g = new BufferGeometry();
  g.setAttribute('position', new BufferAttribute(new Float32Array(points), 3));
  if (index) { g.setIndex(index); g.computeVertexNormals(); }
  return g;
}

// The box of computers, about 2.5 m each way.
function buildBus() {
  const k = new Kit();
  k.add('dark', new RoundedBoxGeometry(2.36, 2.36, 2.36, 2, 0.05));
  // Two racks of computers on each disc side, with a gap between them for the axle. The slots
  // behind the drawers are what glows when the computers show their heat.
  for (const side of [-1, 1]) for (const bank of [-1, 1]) {
    k.add('slot', new BoxGeometry(2.16, 0.92, 0.03), { at: [0, bank * 0.66, side * 1.185] });
    for (let i = 0; i < 7; i++) {
      const x = -0.93 + i * 0.31, z = side * 1.215;
      k.add('rack', new RoundedBoxGeometry(0.235, 0.90, 0.07, 1, 0.02), { at: [x, bank * 0.66, z] });
      k.add('dark', new BoxGeometry(0.13, 0.46, 0.02), { at: [x, bank * 0.80, z + side * 0.034] });
      k.add('metal', new BoxGeometry(0.035, 0.12, 0.05), { at: [x, bank * 0.42, z + side * 0.05] });
      for (const j of [0, 1, 2]) {
        k.add('lamp', new BoxGeometry(0.03, 0.03, 0.012), { at: [x + 0.05 - j * 0.05, bank * 0.29, z + side * 0.037] });
      }
    }
  }
  // Plain drawers on the wing sides, foil on the Sun side, white plates on the shaded side.
  for (const side of [-1, 1]) for (let i = 0; i < 6; i++) {
    k.add('white', new RoundedBoxGeometry(2.16, 0.07, 0.30, 1, 0.02), { at: [0, side * 1.2, -0.92 + i * 0.368] });
    k.add('metal', new BoxGeometry(0.5, 0.03, 0.03), { at: [0.55, side * 1.25, -0.92 + i * 0.368] });
  }
  for (const y of [-0.55, 0.55]) for (const z of [-0.55, 0.55]) {
    k.add('foil', new RoundedBoxGeometry(0.08, 1.04, 1.04, 1, 0.02), { at: [1.2, y, z] });
    k.add('white', new RoundedBoxGeometry(0.08, 1.04, 1.04, 1, 0.02), { at: [-1.2, y, z] });
  }
  // Dish, laser links, thrusters.
  const bowl = new LatheGeometry([[0.03, 0], [0.18, 0.025], [0.34, 0.09], [0.46, 0.17], [0.48, 0.18]]
    .map(([a, b]) => new Vector2(a, b)), 40);
  k.add('white', bowl, { at: [-1.55, 0.35, 0.3], turn: [0, 0, HALF] })
    .tube('metal', [-1.2, 0.35, 0.3], [-1.56, 0.35, 0.3], 0.045)
    .tube('metal', [-1.56, 0.35, 0.3], [-1.86, 0.35, 0.3], 0.014);
  for (const z of [-0.7, 0.7]) {
    k.add('dark', new CylinderGeometry(0.19, 0.22, 0.22, 24), { at: [-1.32, -0.62, z], turn: [0, 0, HALF] });
    k.add('glass', new SphereGeometry(0.17, 24, 14), { at: [-1.47, -0.62, z] });
  }
  for (const y of [-1, 1]) for (const z of [-1, 1]) {
    k.add('metal', new ConeGeometry(0.07, 0.15, 14, 1, true), { at: [-1.28, y * 1.02, z * 1.02], turn: [0, 0, -HALF] });
  }
  for (const side of [-1, 1]) {   // wing drive drums
    k.add('metal', new CylinderGeometry(0.27, 0.27, 0.32, 28), { at: [0, side * 1.38, 0] });
    k.add('dark', new CylinderGeometry(0.31, 0.31, 0.06, 28), { at: [0, side * 1.40, 0] });
  }
  return k.build();
}

// A long strip that folds like a paper fan: `folds` flat pieces from (0, 0, 0) along +y, facing
// +x, `width` wide in z. Each piece of a pair shows half the texture, or a whole one if `each`.
function foldedStrip(length, width, folds, depth, { flip = false, each = false } = {}) {
  const at = [], uv = [], lift = flip ? -0.012 : 0, w = width / 2;
  for (let i = 0; i < folds; i++) {
    const y0 = i * length / folds, y1 = (i + 1) * length / folds, d = i % 2 ? depth : -depth;
    const u0 = each ? 0 : i / 2, u1 = each ? 1 : (i + 1) / 2;
    const q = [[d + lift, y0, -w, u0, 0], [d + lift, y0, w, u0, 1], [lift - d, y1, w, u1, 1], [lift - d, y1, -w, u1, 0]];
    for (const j of flip ? [0, 1, 2, 0, 2, 3] : [0, 2, 1, 0, 3, 2]) { at.push(q[j][0], q[j][1], q[j][2]); uv.push(q[j][3], q[j][4]); }
  }
  const g = geometryFrom(at);
  g.setAttribute('uv', new BufferAttribute(new Float32Array(uv), 2));
  g.computeVertexNormals();
  return g;
}

// One solar wing, root at y = 0 and running along +y, cells facing +x. 30 m by 8 m.
function buildWing() {
  const { wing: length, chord } = BUILT, k = new Kit(), group = new Group();
  group.add(part('cells', foldedStrip(length, chord, 20, 0.055)), part('blanket', foldedStrip(length, chord, 20, 0.055, { flip: true })));
  for (const z of [-chord / 2 - 0.1, chord / 2 + 0.1]) {
    k.tube('metal', [0, 0, z], [0, length, z], 0.055).tube('metal', [0, 0, z], [0, -2.0, 0], 0.045);
  }
  for (let i = 0; i <= 10; i++) {
    k.tube(i % 10 ? 'dark' : 'white', [-0.05, i * 3, -chord / 2 - 0.1], [-0.05, i * 3, chord / 2 + 0.1], i % 10 ? 0.022 : 0.085);
  }
  group.add(k.build());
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
  return k.build();
}

// Today's way: ten hinged white panels, 27 m by 5.9 m in all, edge-on to the Sun and hanging
// away from it. With the computers, SpaceX's satellite stands 30 m tall.
function buildPanels() {
  const { panel: length, panelArea } = BUILT, width = panelArea / length, k = new Kit(), group = new Group();
  for (const flip of [false, true]) {
    const sheet = foldedStrip(length, width, 10, 0.07, { flip, each: true });
    sheet.rotateY(-HALF); sheet.rotateZ(HALF); sheet.translate(-1.5, 0, 0);    // length along -x, faces along z
    group.add(part('panel', sheet));
  }
  for (const y of [-width / 2, width / 2]) {
    k.tube('metal', [-1.2, y * 0.38, 0], [-1.5, y, 0], 0.05).tube('metal', [-1.5, y, 0], [-1.5 - length, y, 0], 0.045);
  }
  for (const y of [-0.5, 0.5]) k.tube('pipe', [-1.1, y, 0.16], [-1.7, y, 0.16], 0.05);        // coolant in and out
  for (let i = 0; i <= 10; i++) {
    const x = -1.5 - i * length / 10;
    k.tube('white', [x, -width / 2, 0], [x, width / 2, 0], i % 10 ? 0.045 : 0.08);
    for (const y of [-width / 2, width / 2]) k.add('metal', new CylinderGeometry(0.09, 0.09, 0.22, 14), { at: [x, y, 0], turn: [HALF, 0, 0] });
  }
  group.add(k.build());
  return group;
}

// The gutter, cut through: metres outward from the rim, and up from the disc. Its lip leans in
// over the oil. It is drawn about four times life size, to match the oil.
const gutterProfile = [[-0.10, 0.058], [-0.095, 0.072], [0.055, 0.072], [0.075, 0.052], [0.075, -0.040],
  [0.055, -0.060], [-0.10, -0.060], [-0.105, -0.048]];
const spokeAngle = (i) => (i + 0.5) * FULL / SPOKES;

// One disc, axle along +z, oil on the +z side.
//   spin    gutter, spokes and hub. These turn.
//   whole   oil film and painted back. They are round, so only the pattern on them turns, in the shader.
function buildDisc() {
  const R = BUILT.radius, hub = BUILT.hub, mount = new Group(), spin = new Group(), whole = new Group(), k = new Kit();
  const film = new RingGeometry(hub, R - 0.02, 180, 1), back = new RingGeometry(hub, R - 0.02, 180, 1);
  film.translate(0, 0, 0.012);
  back.rotateY(Math.PI); back.translate(0, 0, -0.012);
  whole.add(part('film', film), part('bare', back));

  k.add('rim', new LatheGeometry(gutterProfile.map(([dr, z]) => new Vector2(R + dr, z)), 200), { turn: [HALF, 0, 0] });
  for (let i = 0; i < SPOKES; i++) {
    const a = spokeAngle(i), c = Math.cos(a), s = Math.sin(a);
    k.tube('spoke', [c * hub, s * hub, -BUILT.brace], [c * (R - 0.10), s * (R - 0.10), -0.06], 0.045);
    k.add('pump', new CapsuleGeometry(0.068, 0.18, 5, 12), { at: [c * (R - 0.04), s * (R - 0.04), -0.12], turn: [0, 0, a] });
    k.add('mark', new BoxGeometry(0.02, i ? 0.12 : 0.40, 0.05), { at: [c * (R + 0.079), s * (R + 0.079), 0], turn: [0, 0, a] });
  }
  k.add('hub', new CylinderGeometry(hub + 0.06, hub + 0.06, 0.07, 40), { at: [0, 0, -BUILT.brace], turn: [HALF, 0, 0] });
  k.add('hub', new CylinderGeometry(0.17, 0.22, BUILT.brace, 32, 1, true), { at: [0, 0, -BUILT.brace / 2], turn: [HALF, 0, 0] });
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
  spin.add(k.build());
  mount.add(spin, whole);
  return { mount, spin, whole };
}

// The same film and disc with a slice taken out in steps, so every layer shows.
function buildCut(hubMm, rimMm) {
  const R = BUILT.radius - 0.02, hub = BUILT.hub, group = new Group();
  const skin = CUT.skinMm * 1e-3 * CUT.thicker / 2, power = Math.log(hubMm / rimMm) / Math.log(BUILT.radius / hub);
  const top = (r) => skin + hubMm * 1e-3 * CUT.thicker * (r / hub) ** -power;    // the film thins towards the rim
  const under = () => -skin, over = () => skin;
  const radii = Array.from({ length: 33 }, (_, i) => hub + (R - hub) * (i / 32) ** 1.7);

  const film = new LatheGeometry(radii.map((r) => new Vector2(r, top(r))).reverse(), 220, CUT.end + HALF, FULL + CUT.bare - CUT.end);
  film.rotateX(HALF);
  const back = new RingGeometry(hub, R, 180, 1, -Math.PI - CUT.open, FULL + CUT.open - CUT.end);
  back.rotateY(Math.PI); back.translate(0, 0, -skin);
  const bare = new RingGeometry(hub, R, 40, 1, CUT.bare, CUT.open - CUT.bare);
  bare.translate(0, 0, skin);

  // Flat faces where a layer was cut, between heights `low` and `high`.
  const face = (angle, low, high) => {
    const at = [], index = [], c = Math.cos(angle), s = Math.sin(angle);
    radii.forEach((r, i) => {
      at.push(r * c, r * s, low(r), r * c, r * s, high(r));
      if (i) index.push(2 * i - 2, 2 * i, 2 * i - 1, 2 * i - 1, 2 * i, 2 * i + 1);
    });
    return geometryFrom(at, index);
  };
  const lines = [];
  for (const [angle, height] of [[CUT.end, top], [CUT.end, under], [CUT.bare, top], [CUT.bare, over], [CUT.open, over], [CUT.open, under]]) {
    const at = (r) => [r * Math.cos(angle), r * Math.sin(angle), height(r)];
    for (let i = 1; i < radii.length; i++) lines.push(...at(radii[i - 1]), ...at(radii[i]));
  }
  group.add(part('film', film), part('bare', back), part('skin', bare),
    part('filmEdge', mergeGeometries([face(CUT.bare, over, top), face(CUT.end, over, top)])),
    part('skinEdge', mergeGeometries([face(CUT.open, under, over), face(CUT.end, under, over)])),
    Object.assign(new LineSegments(geometryFrom(lines)), { userData: { paint: 'outline' } }));
  return group;
}

// A curved arrow beside a rim, with a darker one behind it so it shows up over clouds.
function spinArrow(radius, from, sweep) {
  const group = new Group(), tip = from + sweep;
  for (const [paint, wide, z] of [['arrowEdge', 0.055, -0.03], ['arrow', 0, 0]]) {
    const band = new RingGeometry(radius - 0.045 - wide, radius + 0.045 + wide, 48, 1, from - wide / radius, sweep + wide / radius);
    const head = [[-0.17 - wide * 1.7, tip - wide / radius], [0.17 + wide * 1.7, tip - wide / radius], [0, tip + (0.62 + wide * 2.6) / radius]]
      .flatMap(([r, a]) => [(radius + r) * Math.cos(a), (radius + r) * Math.sin(a), 0]);
    band.deleteAttribute('uv'); band.deleteAttribute('normal');
    const arrow = part(paint, mergeGeometries([band.toNonIndexed(), geometryFrom(head)]));
    arrow.position.z = z;
    group.add(arrow);
  }
  return group;
}

// Small arrows that slide along straight lanes to show which way the oil goes. A lane is a pair
// of points; slide(t) moves the arrows on, one lap for each whole t. They grow in over the first
// part of the lane, `grow`, and shrink away at the end.
function slidingArrows(paint, shape, lanes, each, grow = 0.12) {
  const mesh = new InstancedMesh(shape, undefined, lanes.length * each);
  const at = new Vector3(), size = new Vector3(), m = new Matrix4();
  const paths = lanes.map(([a, b]) => {
    const from = new Vector3(...a), to = new Vector3(...b), way = to.clone().sub(from).normalize();
    const across = way.clone().cross(zAxis).normalize();
    return { from, to, turn: new Quaternion().setFromRotationMatrix(new Matrix4().makeBasis(across, way, across.clone().cross(way))) };
  });
  mesh.userData.paint = paint;
  mesh.frustumCulled = false;
  const slide = (t) => {
    paths.forEach((p, i) => {
      for (let j = 0; j < each; j++) {
        const u = (j / each + t + i * 0.37) % 1;
        const grown = clamp(Math.min(u / grow, (1 - u) / 0.12), 0, 1);
        size.setScalar(grown < 0.2 ? 0 : grown);
        mesh.setMatrixAt(i * each + j, m.compose(at.lerpVectors(p.from, p.to, u), p.turn, size));
      }
    });
    mesh.instanceMatrix.needsUpdate = true;
  };
  return { mesh, slide };
}

// Wavy lines leaving a surface. `starts` are points on it, `out` is the way they go (+1 or -1 in z).
function buildWaves(starts) {
  const strip = new PlaneGeometry(1, 2, 64, 1), m = new Matrix4();
  strip.translate(0.5, 0, 0);
  const mesh = new InstancedMesh(strip, undefined, starts.length), shift = new Float32Array(starts.length);
  starts.forEach(([x, y, out], i) => {
    mesh.setMatrixAt(i, m.makeBasis(new Vector3(0, 1, 0), new Vector3(0, 0, out), new Vector3(1, 0, 0)).setPosition(x, y, 0));
    shift[i] = (i * 0.618) % 1;
  });
  strip.setAttribute('aShift', new InstancedBufferAttribute(shift, 1));
  mesh.userData.paint = 'wave';
  mesh.frustumCulled = false;
  return mesh;
}

// The whole satellite, for all three versions. fit() moves and stretches it to a design.
function buildSatellite(headline) {
  const craft = new Group(), bus = buildBus(), booms = new Group(), wings = new Group(), panels = buildPanels();
  for (const side of [1, -1]) {
    const boom = buildTruss(1), wing = buildWing();
    if (side < 0) { boom.rotation.x = Math.PI; wing.rotation.x = Math.PI; }
    booms.add(boom); wings.add(wing);
  }
  const axles = [1, -1].map(() => {
    const k = new Kit().add('axle', new CylinderGeometry(0.13, 0.13, 1, 28, 1, true), { turn: [HALF, 0, 0] });
    for (const a of [0.7, 0.7 + Math.PI]) {       // oil pipes, there and back
      k.add('pipe', new CylinderGeometry(0.032, 0.032, 1, 10, 1, true), { at: [Math.cos(a) * 0.165, Math.sin(a) * 0.165, 0], turn: [HALF, 0, 0] });
    }
    return k.build();
  });
  const bearings = [1, -1].map(() => new Kit()
    .add('metal', new CylinderGeometry(0.25, 0.25, 0.20, 32), { turn: [HALF, 0, 0] })
    .add('dark', new CylinderGeometry(0.28, 0.28, 0.05, 32), { turn: [HALF, 0, 0] }).build());

  // Disc 1 is disc 0 turned over, so the same spin on both comes out counter-rotating.
  const discs = [buildDisc(), buildDisc()];
  discs[1].mount.rotation.set(Math.PI, 0, 0.3);
  const cut = buildCut(headline.film_hub_mm || 3.2, headline.film_rim_mm || 0.57);
  const arrows = [spinArrow(BUILT.radius + 0.42, 3.35, 0.85), spinArrow(BUILT.radius + 0.42, 4.75, 0.85)];
  discs.forEach((d, i) => d.mount.add(arrows[i]));

  // Oil slides out over the disc, then comes back in through the spokes.
  const lane = (angle, r1, z1, r2, z2) => [[r1 * Math.cos(angle), r1 * Math.sin(angle), z1], [r2 * Math.cos(angle), r2 * Math.sin(angle), z2]];
  const chevron = geometryFrom([-1, 1].flatMap((x) => [x * 0.22, -0.15, 0, 0, 0.045, 0, 0, 0.19, 0, x * 0.22, -0.15, 0, 0, 0.19, 0, x * 0.22, 0, 0]));
  const lanes = [-0.24, -1.15, -2.05, -2.95, -3.85].map((a) => lane(CUT.bare + a, BUILT.hub + 0.5, 0.16, BUILT.radius - 0.35, 0.06));
  const out = slidingArrows('out', chevron, lanes, 5);
  const home = slidingArrows('flow', new ConeGeometry(0.19, 0.55, 14),
    Array.from({ length: SPOKES }, (_, i) => lane(spokeAngle(i), BUILT.radius - 0.5, -0.10, BUILT.hub + 0.35, -0.46)), 4,
    0.45);       // slowly, because near the rim the spoke is too close to the disc for a big arrow
  cut.add(out.mesh);
  discs[0].spin.add(home.mesh);
  discs[0].mount.add(cut);

  // Where heat waves leave: both faces of the flat panel, and the oily face of each disc.
  const waves = [];
  for (let i = 0; i < 14; i++) for (const side of [1, -1]) waves.push([-2.6 - i * 2.14, i % 2 ? 1.4 : -1.4, side]);
  panels.add(buildWaves(waves));
  for (const d of discs) {
    d.mount.add(buildWaves(Array.from({ length: 10 }, (_, i) => {
      const a = i * 2.4, r = BUILT.radius * Math.sqrt((i + 0.8) / 10.5);     // spread evenly, like seeds in a sunflower
      return [Math.cos(a) * r, Math.sin(a) * r, 1];
    })));
  }
  craft.add(bus, booms, wings, panels, ...axles, ...bearings, discs[0].mount, discs[1].mount);

  // `twin` and `panels` run from 0 to 1 as one version turns into the other.
  function fit({ radius, gap, panel, twin, panels: flat }) {
    const box = Math.cbrt(panel * panel), size = Math.max(radius / BUILT.radius * twin, 0.001);
    bus.scale.setScalar(box);
    for (const i of [0, 1]) {
      const sign = i ? -1 : 1, end = gap / 2 - (BUILT.brace + 0.16) * size;
      discs[i].mount.visible = axles[i].visible = bearings[i].visible = size > 0.02;
      discs[i].mount.scale.setScalar(size);
      discs[i].mount.position.z = sign * gap / 2;
      axles[i].scale.set(1, 1, Math.max(end - 1.1 * box, 0.01));
      axles[i].position.z = sign * (1.1 * box + end) / 2;
      bearings[i].position.z = sign * end;
      bearings[i].scale.setScalar(clamp(size, 0.4, 1.4));
    }
    panels.visible = flat > 0.02;
    panels.scale.set(panel * Math.max(flat, 0.001), panel, panel);
    const root = Math.max(BUILT.wingRoot * panel, size * BUILT.radius + 1.9);
    for (const i of [0, 1]) {
      const sign = i ? -1 : 1;
      wings.children[i].scale.setScalar(panel);
      wings.children[i].position.y = sign * root;
      booms.children[i].scale.set(box, root - 2.0 * panel - 1.5 * box, box);
      booms.children[i].position.y = sign * 1.5 * box;
    }
  }
  return { craft, bus, wings, panels, discs, cut, arrows: [...arrows, out.mesh, home.mesh], out, home, fit };
}

// ---------------------------------------------------------------- materials

// One set for each look, under the same names. The cut edges and arrows only show in the real look.
function makeMaterials(look, shared, sky) {
  const HEAT = +(look === 'heat');
  const face = (kind, side = FrontSide) => new ShaderMaterial({ defines: { HEAT, FACE: kind }, side,
    vertexShader: FACE_VERTEX, fragmentShader: FACE_FRAGMENT, uniforms: shared });
  const globe = (fragmentShader, more) => new ShaderMaterial({ defines: { HEAT }, vertexShader: EARTH_VERTEX,
    fragmentShader, uniforms: sky, depthWrite: false, ...more });
  const set = { film: face(0), bare: face(1), earth: globe(EARTH_FRAGMENT),
    air: globe(AIR_FRAGMENT, { side: BackSide, blending: AdditiveBlending, depthTest: false }),
    wave: new ShaderMaterial({ vertexShader: WAVE_VERTEX, fragmentShader: WAVE_FRAGMENT, side: DoubleSide,
      transparent: true, blending: AdditiveBlending, depthWrite: false,
      uniforms: { uTime: shared.uTime, uPixels: shared.uPixels, uWaves: shared.uWaves,
        uTint: { value: HEAT ? new Color(1.1, 0.42, 0.07) : new Color(1.5, 0.62, 0.20) } } }) };

  if (HEAT) {
    const cool = (color, { grid = [0, 0], oil = -1, warms = 0 } = {}) => new ShaderMaterial({ side: DoubleSide,
      defines: { HEAT, OIL: oil, WARMS: warms }, vertexShader: COOL_VERTEX, fragmentShader: COOL_FRAGMENT,
      uniforms: { uTemps: shared.uTemps, uRange: shared.uRange, uPulse: shared.uPulse,
        uCool: { value: new Color(color) }, uGrid: { value: new Vector2(...grid) } } });
    // Colours from the dark end of the same scale, so nothing off the scale is on screen.
    const body = cool(0x5d126e), faint = cool(0x3b0964), box = cool(0x5d126e, { warms: 1 }), wing = cool(0x3b0964, { grid: [1, 8] });
    const atRim = cool(0, { oil: TEMPS - 1 }), atHub = cool(0, { oil: 0 });
    return Object.assign(set, { white: body, foil: body, metal: body, glass: body, axle: body, rack: box, slot: box,
      dark: faint, lamp: faint, mark: faint, cells: wing, blanket: wing, panel: face(2),
      rim: atRim, spoke: atRim, pump: atRim, hub: atHub, pipe: atHub, cap: atHub });
  }

  const std = (color, roughness, metalness, more) => new MeshStandardMaterial({ color, roughness, metalness, ...more });
  const flat = (color, more) => new MeshBasicMaterial({ color, side: DoubleSide, ...more });
  const steel = std(0xaeb6c6, 0.44, 0.9), bright = flat(new Color(0.97, 0.95, 0.90));      // just too dim to glow
  return Object.assign(set, {
    white: std(0xd9dee8, 0.5, 0.05), dark: std(0x262a35, 0.55, 0.45, { side: DoubleSide }), metal: steel, pump: steel, hub: steel, pipe: steel,
    rack: std(0x39415a, 0.42, 0.55), slot: std(0x0b0d14, 0.8, 0, { emissive: 0xff6a1c, emissiveIntensity: 0 }), lamp: flat(0x9fe8ff),
    axle: std(0x1d2029, 0.4, 0.5), foil: std(0xe0a83e, 0.50, 0.95, { bumpMap: crinkle(), bumpScale: 1.1 }), glass: std(0x0a1228, 0.05, 0.6),
    cells: std(0xffffff, 0.30, 0.55, { map: cellTexture() }), blanket: std(0xffffff, 0.55, 0.25, { map: blanketTexture() }),
    panel: std(0xffffff, 0.62, 0, { map: panelTexture(), emissive: 0x6d7a9c, emissiveIntensity: 0.35 }),
    // Drawn lighter than life, so the parts that carry the oil read at a glance.
    rim: std(0xe6ebf6, 0.45, 0.1, { side: DoubleSide, emissive: 0x4a5470 }), spoke: std(0xd3daea, 0.4, 0.2, { emissive: 0x3c4560 }),
    cap: std(0xe6ebf6, 0.35, 0.1, { emissive: 0x3c4560 }), mark: flat(0x141a30),
    skin: std(0xf6f7fa, 0.7, 0, { emissive: 0x858fa9 }), skinEdge: flat(0x39425e), filmEdge: face(3, DoubleSide),
    outline: new LineBasicMaterial({ color: 0x0a1024, transparent: true, opacity: 0.6 }),
    arrow: bright, out: bright, flow: bright, arrowEdge: flat(0x0a1024, { transparent: true, opacity: 0.45 }),
  });
}

// What shiny parts reflect: sunlit Earth below, black space above. Baked once.
function makeEnvironment(renderer) {
  const s = new Scene();
  s.add(new Mesh(new SphereGeometry(10, 48, 32), new ShaderMaterial({ side: BackSide,
    vertexShader: 'varying vec3 d; void main(){ d = normalize(position); gl_Position = projectionMatrix * modelViewMatrix * vec4(position,1.); }',
    fragmentShader: `varying vec3 d; void main(){ vec3 n = normalize(d); float h = n.y - (${HORIZON.toFixed(4)});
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
    const z = 2 * rnd() - 1, a = rnd() * FULL, q = Math.sqrt(1 - z * z), b = rnd() ** 7;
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

// ---------------------------------------------------------------- words over the picture

const SVG = 'http://www.w3.org/2000/svg';
function svg(tag, attributes, parent) {
  const e = document.createElementNS(SVG, tag);
  for (const k in attributes) e.setAttribute(k, attributes[k]);
  parent?.appendChild(e);
  return e;
}
function div(css, parent) {
  const e = document.createElement('div');
  e.style.cssText = css;
  parent?.appendChild(e);
  return e;
}
const PLATE = 'background:rgba(9,14,34,.78);border-radius:9px;box-shadow:0 0 0 1px rgba(150,170,225,.22);';
const FADE = 'opacity:0;transition:opacity .3s;';

// Plain HTML and SVG on top of the canvas. Clicks and drags go through it.
function makeOverlay(container) {
  const box = div('position:absolute;inset:0;overflow:hidden;pointer-events:none;'
    + 'font:600 15px/1.3 "Red Hat Text",system-ui,sans-serif;color:#eef1fb', container);
  return { box, lines: svg('svg', { width: '100%', height: '100%', style: 'position:absolute;inset:0' }, box) };
}

// A few words pinned to a part, with a line to it. `points` are the places on the part the line
// may end. arrange() picks one of them and a spot for the words; draw() glides there.
class Callout {
  constructor({ box, lines }, part, points, text, number) {
    this.part = part;
    this.points = points.map((p) => new Vector3(...p));
    this.seen = [];                                            // the points in view, in pixels: { i, x, y }
    this.el = div(`position:absolute;left:0;top:0;display:flex;gap:8px;width:max-content;padding:5px 11px 6px;${PLATE}${FADE}`, box);
    if (number) {
      div('flex:none;width:20px;height:20px;border-radius:50%;background:#ff8a3d;color:#0a1024;'
        + 'font-size:13px;font-weight:700;line-height:20px;text-align:center', this.el).textContent = number;
    }
    this.words = div('white-space:pre-line', this.el);
    this.mark = svg('g', { style: FADE, fill: 'none', 'stroke-linejoin': 'round' }, lines);
    this.under = svg('path', { stroke: '#0a1024', 'stroke-opacity': 0.55, 'stroke-width': 4.5 }, this.mark);    // shows up over clouds
    this.line = svg('path', { stroke: '#eef1fb', 'stroke-width': 1.6 }, this.mark);
    this.dot = svg('circle', { r: 4, fill: '#eef1fb', stroke: '#0a1024', 'stroke-width': 2 }, this.mark);
    this.spot = null;
    this.write(text);
  }
  write(text) {
    if (this.words.textContent !== text) { this.words.textContent = text; this.wide = 0; }
  }
  measure() {
    if (!this.wide) { this.wide = this.el.offsetWidth; this.tall = this.el.offsetHeight; }
  }
  show(on) {
    if (on === this.shown) return;
    this.el.style.opacity = this.mark.style.opacity = +on;
    this.shown = this.fresh = on;
    this.faded = 0;
  }
  draw(dt, pixels) {             // `pixels` tells where a point of a part is on screen
    const { spot } = this;
    if (!spot || (!this.shown && (this.faded += dt) > 0.5)) return;          // nothing to see
    const to = pixels(this.points[spot.i], this.part), end = this.end ||= { ...to };
    if (this.fresh) { this.left = spot.left; this.top = spot.top; end.x = to.x; end.y = to.y; this.fresh = false; }
    this.left += (spot.left - this.left) * ease(7, dt); this.top += (spot.top - this.top) * ease(7, dt);
    end.x += (to.x - end.x) * ease(10, dt); end.y += (to.y - end.y) * ease(10, dt);
    const { x, y } = end;
    const edge = this.left + spot.edge - spot.left, down = this.top + spot.down - spot.top;
    this.el.style.transform = `translate(${this.left.toFixed(1)}px,${this.top.toFixed(1)}px)`;
    const d = `M${x.toFixed(1)} ${y.toFixed(1)}L${(edge + spot.tick).toFixed(1)} ${down.toFixed(1)}H${edge.toFixed(1)}`;
    this.under.setAttribute('d', d); this.line.setAttribute('d', d);
    this.dot.setAttribute('cx', x.toFixed(1)); this.dot.setAttribute('cy', y.toFixed(1));
  }
}

// A coarse map of the view in 8-pixel squares. Each holds the price of covering it with words:
// nothing for empty sky, a little for a solar wing, far too much for a disc or the page's title.
const SQUARE = 8, NEVER = 1e6, WING = 3;
class Cover {
  clear(w, h) {
    this.cols = Math.ceil(w / SQUARE); this.rows = Math.ceil(h / SQUARE);
    this.price = new Float32Array(this.cols * this.rows);
  }
  // Fills a convex outline given as [x, y, x, y, ...] in pixels.
  fill(outline, cost) {
    const n = outline.length;
    for (let r = 0; r < this.rows; r++) {
      const y = (r + 0.5) * SQUARE;
      let lo = Infinity, hi = -Infinity;
      for (let i = 0; i < n; i += 2) {
        const x1 = outline[i], y1 = outline[i + 1], x2 = outline[(i + 2) % n], y2 = outline[(i + 3) % n];
        if ((y1 > y) === (y2 > y)) continue;
        const x = x1 + (x2 - x1) * (y - y1) / (y2 - y1);
        lo = Math.min(lo, x); hi = Math.max(hi, x);
      }
      for (let c = Math.max(0, Math.floor(lo / SQUARE)); c <= Math.min(this.cols - 1, hi / SQUARE); c++) {
        const i = r * this.cols + c;
        this.price[i] = Math.max(this.price[i], cost);
      }
    }
  }
  box({ left, top, width, height }, cost, edge = 0) {
    const l = left - edge, t = top - edge, r = left + width + edge, b = top + height + edge;
    this.fill([l, t, r, t, r, b, l, b], cost);
  }
  add() {                       // running totals, so any box can be priced with four look-ups
    const w = this.cols + 1, sum = this.sum = new Float64Array(w * (this.rows + 1));
    for (let r = 0; r < this.rows; r++) for (let c = 0; c < this.cols; c++) {
      sum[(r + 1) * w + c + 1] = this.price[r * this.cols + c] + sum[r * w + c + 1] + sum[(r + 1) * w + c] - sum[r * w + c];
    }
  }
  of(left, top, width, height) {
    const w = this.cols + 1, a = clamp(Math.floor(left / SQUARE), 0, this.cols), b = clamp(Math.ceil((left + width) / SQUARE), 0, this.cols);
    const t = clamp(Math.floor(top / SQUARE), 0, this.rows), u = clamp(Math.ceil((top + height) / SQUARE), 0, this.rows);
    return this.sum[u * w + b] - this.sum[t * w + b] - this.sum[u * w + a] + this.sum[t * w + a];
  }
  along(x1, y1, x2, y2) {       // how many pixels of a line run over something important
    const steps = Math.ceil(Math.hypot(x2 - x1, y2 - y1) / SQUARE);
    let over = 0;
    for (let i = 0; i < steps; i++) {
      const c = Math.floor((x1 + (x2 - x1) * i / steps) / SQUARE), r = Math.floor((y1 + (y2 - y1) * i / steps) / SQUARE);
      if (c >= 0 && c < this.cols && r >= 0 && r < this.rows && this.price[r * this.cols + c] >= NEVER) over += SQUARE;
    }
    return over;
  }
}

const side = (ax, ay, bx, by, x, y) => (bx - ax) * (y - ay) - (by - ay) * (x - ax);
const linesCross = (a, b, c, d, e, f, g, h) =>
  side(a, b, c, d, e, f) * side(a, b, c, d, g, h) < 0 && side(e, f, g, h, a, b) * side(e, f, g, h, c, d) < 0;
const lineHits = (x1, y1, x2, y2, { left, top, width, height }, edge = 6) => {
  const l = left - edge, t = top - edge, r = left + width + edge, b = top + height + edge;
  return (x1 > l && x1 < r && y1 > t && y1 < b) || (x2 > l && x2 < r && y2 > t && y2 < b)
    || linesCross(x1, y1, x2, y2, l, t, r, b) || linesCross(x1, y1, x2, y2, l, b, r, t);
};

// Finds every callout a spot that covers nothing that matters, with a short line that crosses no
// other. It lists a few dozen good spots for each one alone, then tries every combination and keeps
// the tidiest. `boxes` are taken already, and so is the spot `taken` with its line.
const LEFT_OUT = 4000;        // what it costs to leave one out
function arrange(callouts, cover, free, boxes, taken) {
  const touch = (a, b) => a.left < b.left + b.width + 10 && b.left < a.left + a.width + 10
    && a.top < b.top + b.height + 10 && b.top < a.top + a.height + 10;
  const clash = (a, b) => touch(a, b) || linesCross(a.x, a.y, a.edge, a.down, b.x, b.y, b.edge, b.down)
    || lineHits(a.x, a.y, a.edge, a.down, b) || lineHits(b.x, b.y, b.edge, b.down, a);
  const options = callouts.map((c) => {
    const list = [], step = free.right - free.left < 480 ? 6 : 12;
    for (let top = free.top + 10; top + c.tall <= free.bottom - 10; top += step) {
      for (let left = free.left + 12; left + c.wide <= free.right - 12; left += step) {
        const price = cover.of(left - 8, top - 8, c.wide + 16, c.tall + 16);
        if (price >= NEVER) continue;
        for (const { i, x, y } of c.seen) {
          // The line meets the words at their near side, with a short level tick, or at their top
          // or bottom edge if they sit right below or above the point.
          const right = left > x + 18, beside = right || left + c.wide < x - 18;
          if (!beside && top < y + 18 && top + c.tall > y - 18) continue;
          const edge = beside ? (right ? left : left + c.wide) : clamp(x, left + 14, left + c.wide - 14);
          const down = beside ? top + Math.min(c.tall / 2, 16) : top > y ? top : top + c.tall;
          list.push({ i, x, y, left, top, width: c.wide, height: c.tall, edge, down, tick: beside ? (right ? -14 : 14) : 0,
            cost: price + Math.hypot(edge - x, down - y) });
        }
      }
    }
    const good = list.sort((a, b) => a.cost - b.cost).slice(0, 700)
      .filter((s) => !boxes.some((b) => lineHits(s.x, s.y, s.edge, s.down, b)) && !(taken && clash(s, taken)));
    for (const s of good) s.cost += 2.5 * cover.along(s.x, s.y, s.edge, s.down);
    const few = [];            // spots that differ by a few pixels are not worth trying twice
    for (const s of good.sort((a, b) => a.cost - b.cost)) {
      if (few.length < 40 && !few.some((o) => Math.abs(o.left - s.left) < 34 && Math.abs(o.top - s.top) < 30)) few.push(s);
    }
    return few;
  });
  const lowest = options.map((o) => Math.min(o[0]?.cost ?? LEFT_OUT, LEFT_OUT)), chosen = [];
  const rest = (k) => lowest.slice(k).reduce((a, b) => a + b, 0);        // the least the others can cost
  let best = [], least = Infinity;
  const fill = (k, cost) => {
    if (cost + rest(k) >= least) return;                    // already worse than the best so far
    if (k === callouts.length) { least = cost; best = [...chosen]; return; }
    for (const s of options[k]) {
      if (cost + s.cost + rest(k + 1) >= least) break;
      if (chosen.some((o) => o && clash(s, o))) continue;
      chosen.push(s); fill(k + 1, cost + s.cost); chosen.pop();
    }
    chosen.push(null); fill(k + 1, cost + LEFT_OUT); chosen.pop();
  };
  fill(0, 0);
  callouts.forEach((c, i) => { c.spot = best[i]; });
}

// The rim cut through. Drawn to scale at 1.5 px to the millimetre, except the oil, disc and
// walls, which are thinner than a pixel and are thickened to show.
const RIM = { width: 236, height: 176 };
function makeRimDrawing({ box, lines }) {
  const s = svg('svg', { viewBox: `0 0 ${RIM.width} ${RIM.height}`, ...RIM, role: 'img',
    'aria-label': 'The rim, sliced open: oil slides off the disc into a C-shaped gutter, and a pump sends it back through a hollow spoke',
    style: `position:absolute;${FADE}font-weight:500` }, box);
  const X = (mm) => 142 + 1.5 * mm, Y = (mm) => 100 - 1.5 * mm;   // mm outward from the disc's edge, mm above the disc
  const wall = { fill: 'none', stroke: '#dfe5f4', 'stroke-width': 3, 'stroke-linecap': 'round', 'stroke-linejoin': 'round' };
  svg('rect', { x: 0.5, y: 0.5, width: RIM.width - 1, height: RIM.height - 1, rx: 10, fill: '#0b1230', 'fill-opacity': 0.88, stroke: '#3a4777' }, s);
  // the oil: a thin layer, the pool against the outer wall, and the way back
  svg('path', { d: `M12 ${Y(5)}L${X(31)} ${Y(3.4)}V${Y(28)}H${X(49.5)}V${Y(0)}H12Z`, fill: '#ff8a3d' }, s);
  svg('path', { d: `M${X(40.5)} ${Y(0)}V${Y(-20)}Q${X(40.5)} ${Y(-25)} ${X(34)} ${Y(-25)}H12`,
    fill: 'none', stroke: '#ff8a3d', 'stroke-width': 1.5 * 16.9 }, s);
  svg('path', { d: `M12 ${Y(0) + 2.5}H${X(0)}`, stroke: '#94a0be', 'stroke-width': 5 }, s);
  svg('path', { ...wall, d: `M${X(-26)} ${Y(23)}L${X(-3)} ${Y(30)}H${X(46)}Q${X(50)} ${Y(30)} ${X(50)} ${Y(26)}V${Y(0) + 1.5}` }, s);
  svg('path', { ...wall, d: `M${X(0)} ${Y(0) + 1.5}H${X(31)}V${Y(-16.6)}H12` }, s);
  svg('path', { ...wall, d: `M12 ${Y(-33.6)}H${X(36)}Q${X(50)} ${Y(-33.6)} ${X(50)} ${Y(-20)}V${Y(0)}` }, s);
  for (const x of [60, 128]) svg('path', { ...wall, d: `M${x} ${Y(-25)}h-18m6-5l-6 5l6 5`, stroke: '#0a1024', 'stroke-width': 2.2 }, s);
  const text = (x, y, t, fill, weight = 500) => {
    svg('text', { x, y, fill, 'font-size': 13, 'font-weight': weight, 'font-family': 'inherit' }, s).textContent = t;
  };
  text(13, 22, 'The rim, sliced open', '#eef1fb', 600);
  text(13, Y(24) + 4, 'Lip', '#dfe5f4'); text(13, Y(9), 'Oil', '#ffc27a'); text(13, RIM.height - 11, 'Back to the middle', '#dfe5f4');
  const mark = svg('g', { style: FADE, fill: 'none', stroke: '#eef1fb', 'stroke-width': 1.6 }, lines);
  const line = svg('path', {}, mark), ring = svg('circle', { r: 9 }, mark);
  return {
    ...RIM,
    // Sits at `spot`, joined to a point on the real rim, in pixels. No spot hides it.
    place(spot, end) {
      s.style.opacity = mark.style.opacity = +!!spot;
      if (!spot) return;
      const { x, y } = end;
      const { edge: tx, down: ty } = spot, far = Math.hypot(tx - x, ty - y) || 1;
      s.style.left = `${spot.left}px`; s.style.top = `${spot.top}px`;
      ring.setAttribute('cx', x.toFixed(1)); ring.setAttribute('cy', y.toFixed(1));
      line.setAttribute('d', `M${(x + (tx - x) * 9 / far).toFixed(1)} ${(y + (ty - y) * 9 / far).toFixed(1)}L${tx.toFixed(1)} ${ty.toFixed(1)}`);
    },
  };
}

// Small map of the orbit, drawn to scale: 600 km really is this close to the ground.
function makeMap({ box }, dark) {
  const s = svg('svg', { role: 'img', 'aria-label': 'Map of the orbit', style: `position:absolute;${FADE}` }, box);
  const cx = 84, cy = 64, R = 38, ring = R * (EARTH_KM + ALTITUDE_KM) / EARTH_KM + 3;
  const g = svg('linearGradient', { id: 'sr-shadow', x1: 0, x2: 1 }, svg('defs', {}, s));
  svg('stop', { offset: 0, 'stop-color': '#02040c', 'stop-opacity': 0.92 }, g);
  svg('stop', { offset: 1, 'stop-color': '#02040c', 'stop-opacity': 0 }, g);
  svg('rect', { x: 0.5, y: 0.5, width: 175, height: 127, rx: 12, fill: '#0c1430', 'fill-opacity': 0.72, stroke: '#2a3560' }, s);
  svg('rect', { x: cx, y: cy - R, width: 90, height: 2 * R, fill: 'url(#sr-shadow)' }, s);
  svg('path', { d: `M${cx} ${cy - R}A${R} ${R} 0 0 0 ${cx} ${cy + R}Z`, fill: '#3f7fd0' }, s);
  svg('path', { d: `M${cx} ${cy - R}A${R} ${R} 0 0 1 ${cx} ${cy + R}Z`, fill: '#15224a' }, s);
  const spotAt = (p) => [cx - Math.cos(p * FULL) * ring, cy - Math.sin(p * FULL) * ring];
  const arc = (p, q, stroke) => {
    const [x1, y1] = spotAt(p), [x2, y2] = spotAt(q);
    svg('path', { d: `M${x1} ${y1}A${ring} ${ring} 0 ${q - p > 0.5 ? 1 : 0} 1 ${x2} ${y2}`, fill: 'none', stroke, 'stroke-width': 1.5 }, s);
  };
  arc(-dark, dark, '#ffc27a'); arc(dark, 1 - dark, '#5b678f');
  for (const y of [-18, 0, 18]) svg('path', { d: `M10 ${cy + y}h16m-5-4l5 4l-5 4`, fill: 'none', stroke: '#ffc27a', 'stroke-width': 1.4 }, s);
  const words = svg('g', { 'font-size': 13, 'font-weight': 500, 'font-family': 'inherit' }, s);
  svg('text', { x: 10, y: 20, fill: '#ffc27a' }, words).textContent = 'Sun';
  svg('text', { x: 166, y: 20, fill: '#a8b1cc', 'text-anchor': 'end' }, words).textContent = 'Shadow';
  const halo = svg('circle', { r: 7, fill: '#ff8a3d', 'fill-opacity': 0.28 }, s), dot = svg('circle', { r: 3.6, fill: '#ff8a3d' }, s);
  return {
    el: s,
    fit(small) {          // phones get the picture without the words
      s.setAttribute('viewBox', small ? '4 13 128 102' : '0 0 176 128');
      this.width = small ? 116 : 176; this.height = small ? 92 : 128;
      s.setAttribute('width', this.width); s.setAttribute('height', this.height);
      words.style.display = small ? 'none' : '';
    },
    move(p) {
      const [x, y] = spotAt(p);
      for (const c of [halo, dot]) { c.setAttribute('cx', x.toFixed(1)); c.setAttribute('cy', y.toFixed(1)); }
    },
  };
}

// What the colours mean in the heat look.
function makeLegend({ box }, [low, high]) {
  const el = div('position:absolute;width:190px;padding:8px 12px 7px;box-sizing:border-box;'
    + `font-size:13px;font-weight:500;color:#dfe5f4;${PLATE}${FADE}`, box);
  div(`height:10px;border-radius:5px;background:linear-gradient(to right,${Array.from({ length: 17 }, (_, i) => infernoHex(i / 16))})`, el);
  const row = div('display:flex;justify-content:space-between;margin-top:4px', el);
  for (const k of [low, (low + high) / 2, high]) div('', row).textContent = `${Math.round(k - FREEZING)} °C`;
  return { el, width: 190, height: 45 };
}

// The turn demo's own marks: a tag at the ground target, and the path the beam has drawn.
function makeTurnMarks({ box, lines }) {
  const tag = div(`position:absolute;left:0;top:0;width:max-content;padding:5px 12px 6px;${PLATE}${FADE}`, box);
  const trail = svg('path', { fill: 'none', 'stroke-width': 2.5, 'stroke-linecap': 'round', 'stroke-linejoin': 'round', style: FADE }, lines);
  const looks = {       // how it stands: words, plate, ink
    seeking: ['Ground target', 'rgba(9,14,34,.78)', '#eef1fb'],
    there: ['\u2713  On target', '#0f8f6b', '#ffffff'],
    lost: ['\u2717  Missed', '#b3263f', '#ffffff'],
  };
  let shown = '';
  return {
    tag, trail,
    say(state) {
      if (state === shown) return;
      const [words, plate, ink] = looks[state];
      tag.textContent = words; tag.style.background = plate; tag.style.color = ink;
      trail.setAttribute('stroke', state === 'lost' ? '#ff5d7a' : '#5be3bd');
      shown = state;
    },
  };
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

// Fills `container` with the view and returns the controls for it. `model` is model.json, parsed;
// `textures` is the folder with the Earth pictures. Everything can be called at any time.
//
//   setVersion('twin' | 'panels')
//   setLook('real' | 'heat')
//   setView('close' | 'orbit')     close holds the time of day still, orbit lets it run
//   focus('hero' | 'film' | 'computers' | 'panels' | 'wide')     glides the camera to a shot
//   setLabels(on), setWaves(on), setPulse(on)     words and map; heat waves; glowing computers
//   setDesign({ radius, gap, rpm, x, temps, panelArea })
//   setInsets({ left, right, top, bottom, avoid: [{ left, top, width, height }] })     what the page covers, in CSS pixels
//   startTurn({ speed, at }), stopTurn()     the turn demo: times life, and seconds in to start from
//   setSpeed(times life), setPaused(on), setEclipseMode('throttled' | 'full'), seek(0 to 1, 0 is noon)
//   onTick(callback) gives { t_s, orbitPhase, sunlit, meanTempK, asked_deg, error_deg } ten times a second
//   dispose()
export function createScene(container, { model, look = 'real', textures = './textures/', noonLongitude = -91 } = {}) {
  if (!LOOKS[look]) look = 'real';
  if (getComputedStyle(container).position === 'static') container.style.position = 'relative';
  const probe = document.createElement('canvas').getContext('webgl2');
  if (!probe) return withoutWebGL(container);
  probe.getExtension('WEBGL_lose_context')?.loseContext();

  const renderer = new WebGLRenderer({ antialias: false, powerPreference: 'high-performance' });
  renderer.info.autoReset = false;      // so inspect() counts the whole frame, not the last pass
  const canvas = renderer.domElement;
  canvas.style.cssText = 'display:block;width:100%;height:100%;outline:none';
  canvas.setAttribute('role', 'img');
  canvas.setAttribute('aria-label', '3D view of a satellite and its cooler, above the Earth');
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

  // Values the shaders share.
  const shared = {
    uNoise: { value: makeNoise() }, uSun: { value: new Vector3(1, 0, 0) }, uSunlit: { value: 1 }, uEarthDay: { value: 1 },
    uTime: { value: 0 }, uTurn: { value: 0 }, uTemps: { value: new Float32Array(TEMPS).fill(330) }, uRange: { value: new Vector2() },
    uPanel: { value: headline.panel_temp_k || 330.6 }, uPulse: { value: 0 }, uWaves: { value: 0 }, uPixels: { value: new Vector2(1, 1) },
  };
  const load = new TextureLoader();
  const picture = (file) => { const t = load.load(textures + file, wake); t.colorSpace = SRGBColorSpace; t.anisotropy = 8; return t; };
  const big = Math.max(screen.width, screen.height) * Math.min(devicePixelRatio, 2) > 1700;
  const sky = { ...shared, uDay: { value: picture(big ? 'earth-day.webp' : 'earth-day-small.webp') },
    uLights: { value: picture('earth-lights.webp') }, uDrift: { value: 0 }, uBeacon: { value: 0 },
    uStation: { value: new Vector3(0, 9, 0) }, uCentre: { value: new Vector3() } };
  const sets = { real: makeMaterials('real', shared, sky), heat: makeMaterials('heat', shared, sky) };

  const ship = buildSatellite(headline), { craft, discs } = ship;
  scene.add(craft);

  // --- light
  const sun = new DirectionalLight(0xffffff, 3.4);
  const glowBelow = new HemisphereLight(0x0a0d16, 0x9fb8dc, 1);
  scene.add(sun, glowBelow);
  scene.environment = makeEnvironment(renderer);
  // Warmth on nearby parts, from the discs or the computers. Drawn as if we could see it.
  const warmth = [1, -1].map(() => { const l = new PointLight(0xff7a2a, 1, 26, 1.6); craft.add(l); return l; });

  // --- Earth, air and stars. They follow the camera, so 600 km of height looks like 600 km.
  const far = new Group(), stars = makeStars();
  const earth = part('earth', new SphereGeometry(EARTH_SIZE, 192, 128)), air = part('air', new SphereGeometry(EARTH_SIZE * 1.07, 96, 64));
  earth.renderOrder = -9; air.renderOrder = -8;
  earth.frustumCulled = air.frustumCulled = false;
  far.add(earth, air);
  const light = { blending: AdditiveBlending, depthWrite: false, side: DoubleSide };
  const sunDisc = new Mesh(new PlaneGeometry(2, 2), new ShaderMaterial({ ...light, depthTest: false, uniforms: shared,
    vertexShader: SUN_VERTEX, fragmentShader: SUN_FRAGMENT }));
  sunDisc.renderOrder = -9.5; sunDisc.frustumCulled = false;
  const strip = new PlaneGeometry(1, 2);
  strip.translate(0.5, 0, 0);
  // The turn demo's two lines: to the ground target, and where the antenna really points.
  const [aimLine, beam] = [[2.4, 1], [7, 0]].map(([wide, dash]) => {
    const m = new Mesh(strip, new ShaderMaterial({ ...light, transparent: true, vertexShader: BEAM_VERTEX, fragmentShader: BEAM_FRAGMENT,
      uniforms: { uFrom: { value: new Vector3() }, uTo: { value: new Vector3() }, uWide: { value: wide }, uDash: { value: dash },
        uTint: { value: new Color(0.42, 0.50, 0.62) }, uTime: shared.uTime, uPixels: shared.uPixels } }));
    m.frustumCulled = m.visible = false;
    scene.add(m);
    return m;
  });
  scene.add(far, stars, sunDisc);

  // --- glow and output
  const composer = new EffectComposer(renderer, new WebGLRenderTarget(4, 4, { type: HalfFloatType, samples: 4 }));
  const bloom = new UnrealBloomPass(new Vector2(4, 4), 0.3, 0.7, 1);
  composer.addPass(new RenderPass(scene, camera));
  composer.addPass(bloom);
  composer.addPass(new OutputPass());

  // --- state. `goal` is the design asked for, `now` eases towards it.
  const goal = { radius: headline.disc_diameter_m / 2 || BUILT.radius, gap: headline.gap_m || 8.656, rpm: headline.rpm || 35,
    panel: 1, twin: 1, panels: 0 }, now = { ...goal };
  const profile = new Float32Array(TEMPS), wanted = new Float32Array(TEMPS);
  for (let i = 0; i < TEMPS; i++) profile[i] = wanted[i] = 340 - 20 * i / (TEMPS - 1);
  // Each sample speaks for the ring of film around it, and outer rings have more area.
  const share = profile.map((_, i) => (BUILT.hub + (BUILT.radius - BUILT.hub) * i / (TEMPS - 1)) * (i % (TEMPS - 1) ? 1 : 0.5));
  const whole = share.reduce((a, b) => a + b);
  let version = 'twin', view = 'close', shot = 'hero', eclipse = 'throttled', speed = 60, paused = false;
  let labels = true, waves = false, pulse = false;
  let hold = calm;              // set when the system asks for less motion, until someone asks for some
  let phase = HERO_PHASE, angle = 0, tempo = 1 / SLOWED, clock = 40, turnTime = null, turnSpeed = TURN_SPEED, meanTemp = 330, sunlit = 1;
  const ticks = new Set(), info = { t_s: 0, orbitPhase: 0, sunlit: 1, meanTempK: 330, asked_deg: 0, error_deg: 0 };

  // Reused every frame so nothing is allocated while running.
  const frame = new Quaternion(), attitude = new Quaternion(), basis = new Matrix4(), v1 = new Vector3(), v2 = new Vector3();
  const north = new Vector3(), noon = new Vector3(), east = new Vector3(), spare = new Quaternion();
  const white = new Color(1, 1, 1), dusk = new Color(1, 0.45, 0.18);
  const pose = (p, q = new Quaternion()) => q.setFromAxisAngle(zAxis, HALF - p * FULL);   // satellite axes -> screen axes

  // Where a point is on screen, in CSS pixels. `p` is on the axes of `part`, or of the scene.
  function pixels(p, part = scene) {
    v1.copy(p).applyMatrix4(part.matrixWorld).project(camera);
    return { x: (v1.x + 1) * size.w / 2, y: (1 - v1.y) * size.h / 2 };
  }
  const within = ({ left, top, width, height }, x, y, edge = 0) =>
    x > left - edge && x < left + width + edge && y > top - edge && y < top + height + edge;

  // Close up, the near disc of the pair is cut open to explain it. Everywhere else it is whole.
  const explains = () => look === 'real' && (shot === 'hero' || shot === 'film'), cutOpen = () => version === 'twin' && explains();
  // Puts on a look: a material for every mesh, the camera's settings, and the parts that show.
  function dress(name = look) {
    const { tone, bloom: b, range, space } = LOOKS[name], open = cutOpen();
    scene.traverse((o) => { const m = sets[name][o.userData.paint]; if (m) o.material = m; });
    shared.uRange.value.set(...range);
    renderer.toneMapping = tone;
    scene.background = new Color(...space);
    [bloom.strength, bloom.radius, bloom.threshold] = b;
    ship.cut.visible = open;
    discs[0].whole.visible = !open;
    const [arrow0, arrow1, out, home] = ship.arrows;      // arrows belong to the words
    arrow0.visible = arrow1.visible = explains() && labels;
    out.visible = home.visible = open && labels;
    sunDisc.visible = name === 'real';
  }

  // ------------------------------------------------------------ camera

  const insets = { left: 0, right: 0, top: 0, bottom: 0, avoid: [] }, size = { w: 1, h: 1 };
  const area = { left: 0, right: 1, top: 0, bottom: 1 };       // the part of the view the page leaves free
  // `stand` is where the shot wants the camera: how far back, the point to look at, how wide to
  // see, and how many pixels to shift the picture. `rig` is where it is now.
  const stand = { far: 40, aim: new Vector3(), fov: 34, x: 0, y: 0 }, rig = { ...stand, aim: new Vector3() };
  let flight = null, sway = 0, framed = false, last = 0;

  const rim = (z, radius) => Array.from({ length: 28 }, (_, i) => new Vector3(Math.cos(i * FULL / 28) * radius, Math.sin(i * FULL / 28) * radius, z));
  const box = (half) => [-1, 1].flatMap((x) => [-1, 1].flatMap((y) => [-1, 1].map((z) => new Vector3(x, y, z).multiplyScalar(half))));

  // The points a shot has to keep in the free area, in satellite axes.
  function subject() {
    const { gap, radius, panel: p } = goal, bus = 1.3 * Math.cbrt(p * p);
    if (shot.startsWith('wide')) return rim(0, 26 * p);
    if (shot === 'computers') return box(bus);
    if (goal.panels && shot !== 'turn') return [...box(bus * 1.4), ...[-1, 1].map((y) => new Vector3(-31.8, y * 2.67, 0).multiplyScalar(p))];
    return [...rim(gap / 2, radius + 0.5), ...rim(-gap / 2, radius + 0.5)];
  }

  // Works out where to stand so the subject fills the free area. Near parts look bigger, so it
  // takes a few rounds to settle.
  function frameShot() {
    const { from, fov, phase: p = HERO_PHASE } = SHOTS[shot], w = Math.max(area.right - area.left, 80), h = Math.max(area.bottom - area.top, 80);
    const fill = SHOTS[shot].fill * (labels && w < 480 && explains() ? 0.84 : 1);         // leaves a phone room for words
    const right = new Vector3(from.z, 0, -from.x).normalize(), up = new Vector3().crossVectors(from, right), turned = pose(p);
    let zoom = size.h / 2 / Math.tan(fov * Math.PI / 360);       // pixels for a slope of one
    // The turn demo needs room for the ground target, off to one side, and for the place the beam
    // starts from, further down. See wider if the free area is small.
    const slope = (v, axis) => v.dot(axis) / -v.dot(from);
    if (shot === 'turn') zoom = Math.min(zoom, 0.60 * w / Math.abs(slope(target, right)), 0.68 * h / Math.abs(slope(antenna, up)));
    const points = subject().map((p) => p.applyQuaternion(turned)), seen = [];
    let back = 60, x = 0, y = 0;
    for (let k = 0; k < 9; k++) {
      let l = Infinity, r = -Infinity, t = Infinity, b = -Infinity;
      points.forEach((p, i) => {
        const depth = Math.max(back - p.dot(from), 1), px = (p.dot(right) - x) / depth * zoom, py = (y - p.dot(up)) / depth * zoom;
        seen[i] = [px, py];
        l = Math.min(l, px); r = Math.max(r, px); t = Math.min(t, py); b = Math.max(b, py);
      });
      if (k === 8) break;
      x += (l + r) / 2 / zoom * back; y -= (t + b) / 2 / zoom * back;
      back *= Math.max((r - l) / w, (b - t) / h) / fill;
    }
    stand.far = back; stand.fov = Math.atan(size.h / 2 / zoom) * 360 / Math.PI;
    stand.aim.copy(right).multiplyScalar(x).addScaledVector(up, y);
    stand.x = (area.left + area.right - size.w) / 2; stand.y = (area.top + area.bottom - size.h) / 2;
    if (shot === 'turn') { stand.x -= slope(target, right) * zoom / 2; stand.y += slope(antenna, up) * zoom / 2 + 0.10 * h; }
    const flat = (p) => [(p.dot(right) - x) / (back - p.dot(from)) * zoom, (y - p.dot(up)) / (back - p.dot(from)) * zoom];
    // The solar wings may run off the screen, but not over the page's text on the left. In orbit
    // they go all the way round, so there it is their whole sweep that has to stay clear.
    if (shot !== 'turn' && area.left > 0) {
      const wide = shot.startsWith('wide'), tip = BUILT.wingRoot + BUILT.wing + 0.2, edges = [];
      for (const z of [-4.2, 4.2]) {
        if (wide) edges.push(...rim(z, tip));
        else for (let y = BUILT.wingRoot; y < tip; y += 1.5) edges.push(new Vector3(0, y, z).applyQuaternion(turned), new Vector3(0, -y, z).applyQuaternion(turned));
      }
      const seenAt = edges.map((p) => flat(p.multiplyScalar(goal.panel))).filter(([, py]) => wide || Math.abs(py + stand.y) < size.h / 2 + 20);
      const least = Math.min(...seenAt.map(([px]) => px)), short = area.left + (wide ? 12 : 34) - (size.w / 2 + stand.x + least);
      if (short > 0) {                       // slide right, but not too near the edge, then step back for the rest
        const slide = Math.min(short, 0.2 * w);
        stand.x += slide; stand.far *= least / (least + short - slide);
      }
    }
    // If the page's title would cover the subject or the start of a wing, slide right or down to
    // clear it, or step back a little if there isn't room for that.
    if (!insets.avoid.length || shot === 'turn') return;
    for (const long of [BUILT.wingRoot, BUILT.wingRoot + 6]) for (const z of [-4, 4]) for (const s of [1, -1]) {
      seen.push(flat(v1.set(0, s * long, z).multiplyScalar(goal.panel).applyQuaternion(turned)));
    }
    const cx = size.w / 2 + stand.x, cy = size.h / 2 + stand.y;
    for (let shrink = 1; shrink > 0.6; shrink -= 0.06) for (let s = 0; s < 260; s += 10) for (const [a, b] of [[1, 0], [0, 1], [0.7, 0.7]]) {
      const clear = seen.every(([px, py], i) => {
        const x = cx + px * shrink + a * s, y = cy + py * shrink + b * s, inside = x < area.right - 6 && y < area.bottom - 6;
        return (inside || i >= points.length) && !insets.avoid.some((t) => within(t, x, y, 14));
      });
      if (clear) { stand.x += a * s; stand.y += b * s; stand.far /= shrink; return; }
    }
  }

  function begin() {            // before the first picture, everything simply starts in place
    Object.assign(now, goal); profile.set(wanted);
    Object.assign(rig, stand, { aim: rig.aim.copy(stand.aim) });
    controls.target.copy(rig.aim);
    camera.position.copy(rig.aim).addScaledVector(SHOTS[shot].from, rig.far);
  }

  // Glides to where the current shot wants to be. With `swing` the camera also comes round to the
  // shot's own side. Without it, the camera stays on whatever side the reader dragged it to, unless
  // it was already on its way round.
  function glide(swing) {
    frameShot();
    if (!last) { begin(); return; }
    if (calm) melt();
    v1.copy(camera.position).sub(controls.target);
    flight = { t: 0, start: { ...rig, aim: rig.aim.clone() }, zoom: v1.length() / rig.far, from: v1.clone().normalize(),
      to: swing || flight?.to ? SHOTS[shot].from : null };
  }

  const way = new Vector3();
  function moveCamera(dt) {
    way.copy(camera.position).sub(controls.target);
    let zoom = way.length() / rig.far;           // the reader's own zooming, on top of the shot's distance
    way.normalize();
    if (flight) {
      flight.t = calm ? 1 : Math.min(flight.t + dt / GLIDE, 1);
      const u = smooth(0, 1, flight.t), s = flight.start;
      rig.far = s.far * (stand.far / s.far) ** u;
      rig.aim.lerpVectors(s.aim, stand.aim, u);
      for (const k of ['fov', 'x', 'y']) rig[k] = s[k] + (stand[k] - s[k]) * u;
      if (flight.to) {
        way.copy(flight.from).lerp(flight.to, u).normalize();
        zoom = flight.zoom + (1 - flight.zoom) * u;
      }
      if (flight.t === 1) { if (flight.to) sway = 0; flight = null; }
    } else {
      const k = ease(5, dt);
      rig.far += (stand.far - rig.far) * k; rig.aim.lerp(stand.aim, k);
      for (const j of ['fov', 'x', 'y']) rig[j] += (stand[j] - rig[j]) * k;
    }
    controls.target.copy(rig.aim);
    camera.position.copy(rig.aim).addScaledVector(way, rig.far * zoom);
    camera.fov = rig.fov; camera.aspect = size.w / size.h;
    camera.setViewOffset(size.w, size.h, -rig.x, -rig.y, size.w, size.h);
    controls.minDistance = rig.far * 0.14; controls.maxDistance = rig.far * 5;
    // Left alone, the view wanders gently from side to side: further when no words need reading.
    controls.autoRotate = !calm && !flight && sway !== null && shot !== 'turn' && !shot.startsWith('wide');
    if (controls.autoRotate) {
      const [degrees, seconds] = shot === 'hero' && !labels ? [30, 64] : [4, 28];
      controls.autoRotateSpeed = degrees * FULL / seconds / 6 * Math.cos(sway * FULL / seconds) * smooth(0, 3, sway);
      sway += dt;
    }
    controls.update(dt);
  }
  controls.addEventListener('start', () => { flight = null; sway = null; });     // the reader takes over
  // Let the wheel scroll the page. Pinching, or holding Ctrl, zooms.
  const onWheel = (e) => { if (!e.ctrlKey && !e.metaKey) e.stopImmediatePropagation(); };
  canvas.addEventListener('wheel', onWheel, { capture: true });

  // A still of the last frame lies over the picture and fades, so big changes melt into each other.
  const still = document.createElement('canvas'), pen = still.getContext('2d');
  still.style.cssText = 'position:absolute;inset:0;width:100%;height:100%;pointer-events:none;opacity:0';
  container.appendChild(still);
  let melting = false;
  function melt() {
    if (!last || melting) return;
    composer.render(0);                        // the canvas only holds its picture until this task ends
    const showing = still.width === canvas.width ? +getComputedStyle(still).opacity : 0;
    if (!showing) { still.width = canvas.width; still.height = canvas.height; }
    pen.globalAlpha = 1 - showing;             // an earlier still may not have faded away yet
    pen.drawImage(canvas, 0, 0);
    still.style.transition = 'none'; still.style.opacity = 1;
    melting = true;                            // loop() starts the fade once the new picture is drawn
  }

  // Moves the time of day. A long way is a dissolve, or the Earth would whirl past.
  const apart = (p, q) => (p - q + 1.5) % 1 - 0.5;
  function setPhase(p) {
    if (Math.abs(apart(p, phase)) > 0.08) { melt(); phase = p; }
  }
  // Changes the shot. Opening or closing the cut disc is a dissolve too.
  function show(name) {
    const before = cutOpen();
    shot = name === 'wide' && version === 'panels' ? 'widePanels' : name;
    if (cutOpen() !== before) melt();
    dress(); glide(true);
  }

  // ------------------------------------------------------------ one frame

  // Where the antenna points in the turn demo, on the screen's axes: before the turn, and once the
  // satellite has turned by `attitude`. The target is where a perfect turn would leave it.
  const antenna = new Vector3(0, -Math.cos(LOOK_AWAY), -Math.sin(LOOK_AWAY)), turnPose = pose(SHOTS.turn.phase), unposed = turnPose.clone().invert();
  const pointing = (q, to) => to.copy(antenna).applyQuaternion(unposed).applyQuaternion(q).applyQuaternion(turnPose);
  const asked = turn ? turn.asked_deg[turn.asked_deg.length - 1] : 30;
  const target = pointing(new Quaternion().setFromAxisAngle(new Vector3(1, 0, 0), asked * Math.PI / 180), new Vector3());

  function updateOrbit(dt, run) {
    const turning = turnTime !== null, end = turn ? turn.t_s[turn.t_s.length - 1] : 0;
    if (turning) {
      turnTime += (paused ? 0 : dt) * turnSpeed;
      if (turnTime > end + TURN_REST * turnSpeed) { melt(); turnTime = 0; trail.length = 0; }
    } else if (view === 'orbit') phase = (phase + run * speed / orbit.period + 1) % 1;
    else phase = (phase + apart(SHOTS[shot].phase ?? HERO_PHASE, phase) * (calm ? 1 : ease(3, dt)) + 1) % 1;
    const a = phase * FULL;
    pose(phase, frame);
    shared.uSun.value.set(Math.sin(a), Math.cos(a), 0);
    sunlit = shared.uSunlit.value = orbit.light(phase);
    shared.uEarthDay.value = smooth(-0.42, 0.55, Math.cos(a));     // how sunlit the ground in view is

    attitude.identity();
    info.asked_deg = info.error_deg = 0;
    if (turning) {
      const t = Math.min(turnTime, end), path = turn.twin;
      const f = t / (turn.t_s[1] - turn.t_s[0]), i = Math.min(Math.floor(f), turn.t_s.length - 2), u = f - i, p = path.q[i], q = path.q[i + 1];
      attitude.set(p[1] + (q[1] - p[1]) * u, p[2] + (q[2] - p[2]) * u, p[3] + (q[3] - p[3]) * u, p[0] + (q[0] - p[0]) * u).normalize();
      info.asked_deg = lookup(turn.t_s, turn.asked_deg, t);
      info.error_deg = lookup(turn.t_s, path.error_deg, t);
    }
    craft.quaternion.copy(frame).multiply(attitude);

    // Film temperatures: the design's own hub-to-rim profile, moved with the orbit run.
    const table = orbit[eclipse], t = phase * orbit.period, moving = view === 'orbit' && !turning;
    const hub = lookup(orbit.t, table.hub_k, t), edge = lookup(orbit.t, table.rim_k, t);
    const top = headline.t_in_k || 340, low = headline.t_out_k || 320, out = shared.uTemps.value;
    meanTemp = 0;
    for (let i = 0; i < TEMPS; i++) {
      out[i] = moving ? edge + (profile[i] - low) / (top - low) * (hub - edge) : profile[i];
      meanTemp += out[i] * share[i] / whole;
    }
    if (moving) meanTemp = lookup(orbit.t, table.mean_k, t);
    // The flat panel runs at one temperature. In orbit it warms and cools by as much as the film does.
    shared.uPanel.value = (headline.panel_temp_k || 330.6) + (moving ? meanTemp - orbit.noonMean : 0);
    info.t_s = turning ? Math.min(turnTime, end) : t;
    info.orbitPhase = phase; info.sunlit = sunlit; info.meanTempK = version === 'panels' ? shared.uPanel.value : meanTemp;
  }

  function updateSky(run) {
    const day = shared.uEarthDay.value;
    sun.position.copy(shared.uSun.value).multiplyScalar(100);
    sun.intensity = 3.4 * sunlit;
    sun.color.copy(dusk).lerp(white, smooth(0.2, 0.95, sunlit));
    const fill = shot === 'turn' ? 1.7 : 1;                         // that shot looks at the shaded side
    glowBelow.intensity = (0.30 + 1.10 * day) * fill;
    scene.environmentIntensity = (0.13 + 0.68 * day) * fill;
    sets.real.panel.emissiveIntensity = 0.04 + 0.31 * day;          // white panels go dark at night
    stars.quaternion.copy(frame);
    stars.material.uniforms.uBright.value = LOOKS[look].stars * (1.15 - 0.55 * Math.max(sunlit, day));
    far.position.copy(camera.position); far.position.y -= EARTH_DROP;
    sky.uCentre.value.copy(far.position);
    sky.uDrift.value += run * (view === 'orbit' && turnTime === null ? speed : 1) * 2e-7;
    sky.uBeacon.value += run * 0.7;
    // Noon-midnight polar orbit: Earth's axis lies almost in the orbit plane.
    north.set(0, 0.9907, -0.1357).applyQuaternion(frame);
    noon.set(1, 0, 0).applyQuaternion(frame);
    east.crossVectors(north, noon);
    const lon = (noonLongitude - 360 * phase * orbit.period / 86164) * Math.PI / 180, c = Math.cos(lon), s = Math.sin(lon);
    v1.copy(noon).multiplyScalar(c).addScaledVector(east, -s);      // longitude 0
    east.multiplyScalar(-c).addScaledVector(noon, -s);              // longitude 90 W
    far.quaternion.setFromRotationMatrix(basis.makeBasis(v1, north, east));
  }

  // Heat waves, and the glow of the computers.
  function updateWarmth(dt) {
    const beat = 0.68 + 0.32 * Math.sin(clock * 1.7), k = ease(4, dt);
    warm.pulse += (pulse - warm.pulse) * k; warm.waves += (waves - warm.waves) * k;
    shared.uPulse.value = warm.pulse * beat; shared.uWaves.value = warm.waves;
    sets.real.slot.emissiveIntensity = 4 * warm.pulse * beat;
    const film = clamp((meanTemp - 262) / 70, 0, 1.2) ** 2, near = Math.min(now.panels + 0.35 * warm.pulse, 1);
    warmth.forEach((l, i) => {
      const side = i ? -1 : 1, out = now.gap / 2 - 1.6;
      l.position.set(0, 0, side * (out + (2.9 - out) * near));
      l.intensity = 4.5 * film * now.twin + 15 * warm.pulse * beat;
    });
    for (const w of wavy) w.visible = warm.waves > 0.01;
    ship.out.slide(clock * 0.13); ship.home.slide(clock * 0.17);
  }
  const warm = { pulse: 0, waves: 0 }, wavy = [];
  craft.traverse((o) => { if (o.userData.paint === 'wave') wavy.push(o); });

  // Distance from the satellite to the ground along a line of sight, in Earth radii. 0 if it misses.
  function groundDistance(down) {
    const d = EARTH_DROP / EARTH_SIZE, k = d * down, q = k * k - d * d + 1;
    return down < 0 && q > 0 ? -k - Math.sqrt(q) : 0;
  }

  // The turn demo: a dashed line to the ground target, a bright beam where the antenna points, the
  // path that beam has drawn, and a tag that says how it went.
  const trail = [], good = new Color(0x2cf0c0), bad = new Color(0xff3d6a), plain = new Color(0xffc27a);
  function updateTurn() {
    const on = turnTime !== null;
    aimLine.visible = beam.visible = on;
    marks.tag.style.opacity = marks.trail.style.opacity = +(on && !flight);
    if (!on) { sky.uStation.value.set(0, 9, 0); return; }
    v1.copy(target);
    pointing(attitude, v2);
    const miss = v1.angleTo(v2) * 180 / Math.PI, state = miss < 1 ? 'there' : info.error_deg > 12 ? 'lost' : 'seeking';
    marks.say(state);
    beam.material.uniforms.uTint.value.copy(state === 'there' ? good : state === 'lost' ? bad : plain);
    if (!trail.length || trail[trail.length - 1].angleTo(v2) > 0.002) trail.push(v2.clone());
    const put = (line, to) => line.material.uniforms.uTo.value.copy(camera.position).addScaledVector(to, (groundDistance(to.y) || 0.6) * EARTH_SIZE);
    put(aimLine, v1); put(beam, v2);
    v1.multiplyScalar(groundDistance(v1.y)); v1.y += EARTH_DROP / EARTH_SIZE;
    sky.uStation.value.copy(v1).applyQuaternion(spare.copy(far.quaternion).invert());

    const onScreen = (to) => pixels(v2.copy(camera.position).addScaledVector(to, 1000));
    marks.trail.setAttribute('d', trail.map((p, i) => { const { x, y } = onScreen(p); return `${i ? 'L' : 'M'}${x.toFixed(1)} ${y.toFixed(1)}`; }).join(''));
    const { x, y } = onScreen(target), { offsetWidth: w, offsetHeight: h } = marks.tag;
    const left = clamp(x - w / 2, area.left + 8, area.right - w - 8), top = clamp(y + 22, area.top + 8, area.bottom - h - 8);
    marks.tag.style.transform = `translate(${left.toFixed(1)}px,${top.toFixed(1)}px)`;
  }

  // ------------------------------------------------------------ words

  const overlay = makeOverlay(container), marks = makeTurnMarks(overlay);
  const map = makeMap(overlay, orbit.dark), legend = makeLegend(overlay, LOOKS.heat.range), rimDrawing = makeRimDrawing(overlay);
  const ring = (a, r, z = 0) => [Math.cos(a) * r, Math.sin(a) * r, z], R = BUILT.radius, near = discs[0].mount;
  // Places a line may end: along an arc on a disc, on the flat panel, on the bus.
  const along = (from, to, n, r, z) => Array.from({ length: n }, (_, i) => ring(from + (to - from) * i / (n - 1), r, z));
  const onPanel = [-26, -20, -14, -8].flatMap((x) => [[x, 2.4, 0], [x, -2.4, 0]]);
  const onBus = [[1.24, 0.3, 0.5], [1.24, -0.4, 0.2], [0.6, -0.8, 1.26], [0.3, 0.8, 1.26], [-0.6, 0.8, 1.26]];
  const onSpokes = along(spokeAngle(0), spokeAngle(SPOKES - 1), SPOKES, 3.1, -0.25);       // one on each
  // What can be said about each look and version, most important first, and in which shots.
  const say = (part, points, text, shots, number) => Object.assign(new Callout(overlay, part, points, text, number), { shots });
  const said = {
    'real twin': [
      say(near, along(CUT.bare - 0.5, CUT.bare - 1.5, 5, 4.1, 0.08), 'Hot oil spreads out', ['hero', 'film'], 1),
      say(near, along(CUT.bare - 1.8, CUT.bare - 3.2, 8, R, 0.07), 'Caught at the rim', ['hero', 'film'], 2),
      say(discs[0].spin, onSpokes, 'Pumped back through\nhollow spokes', ['hero', 'film'], 3),
      say(ship.bus, onBus, 'The computers', ['hero', 'film', 'computers']),
      say(discs[1].mount, along(0, FULL * 0.92, 12, R, 0), 'Second disc,\nspins the other way', ['hero', 'film']),
    ],
    'real panels': [
      say(ship.panels, onPanel, 'Flat panels', ['hero', 'panels']),
      say(ship.bus, [...onBus, [0.6, 0.8, 1.26], [0, 1.1, 1.26]], 'The computers', ['hero', 'computers']),
    ],
    'heat panels': [say(ship.panels, onPanel, '', ['hero', 'panels', 'widePanels'])],
    'heat twin': [
      say(near, along(0, FULL * 0.88, 8, 0.8, 0.05), '', ['hero', 'film', 'wide']),
      say(near, along(0, FULL * 0.92, 12, R - 0.15, 0.02), '', ['hero', 'film', 'wide']),
    ],
  };
  const every = [...new Set(Object.values(said).flat())];
  const rimPoints = along(CUT.end + 0.3, CUT.bare - 0.3 + FULL, 14, R + 0.02, 0.07).map((p) => new Vector3(...p));

  const cover = new Cover(), eye = new Vector3(0, 0, 1);
  const point = new Vector3();
  let busy = 0, think = 0, talking = 0, eyeFar = 1, rimSpot = null;

  // Outline of a part on screen, as [x, y, x, y, ...]. Null if some of it is behind the camera.
  function outline(points, part) {
    const flat = [];
    for (const p of points) {
      if (v1.copy(p).applyMatrix4(part.matrixWorld).sub(camera.position).dot(eye) > -1) return null;
      const { x, y } = pixels(p, part);
      flat.push(x, y);
    }
    return flat;
  }

  // Marks everything words should keep off.
  function survey() {
    cover.clear(size.w, size.h);
    const fill = (points, part, cost) => { const o = outline(points, part); if (o) cover.fill(o, cost); return o; };
    for (const wing of ship.wings.children) for (let long = BUILT.wing; long > 2; long -= 4) {   // as much of it as is in front of the camera
      if (fill([[0, -4], [0, 4], [long, 4], [long, -4]].map(([y, z]) => new Vector3(0, y, z)), wing, WING)) break;
    }
    if (ship.panels.visible) fill([[-1.5, -2.7], [-1.5, 2.7], [-31.6, 2.7], [-31.6, -2.7]].map(([x, y]) => new Vector3(x, y, 0)), ship.panels, NEVER);
    for (const d of discs) if (d.mount.visible) fill(rim(0, R + 0.72), d.mount, NEVER);
    fill(rim(0, 1.9 * ship.bus.scale.x).map((p) => p.applyQuaternion(camera.quaternion)), scene, NEVER);       // the bus, from any side
    for (const a of insets.avoid) cover.box(a, NEVER, 10);
    cover.add();
  }

  // The best corner of the free area for a box: empty, early in `order`, and near one of `ends` if
  // it has a line to draw. Null if every corner would cover something.
  function corner({ width, height }, order, ends) {
    let best = null, least = NEVER;
    order.forEach(([right, low], k) => {
      const left = right ? area.right - width - 14 : area.left + 14, top = low ? area.bottom - height - 14 : area.top + 14;
      const price = cover.of(left - 6, top - 6, width + 12, height + 12) + k * 250;
      for (const { i, x, y } of ends || [{}]) {
        const edge = clamp(x, left + 12, left + width - 12), down = clamp(y, top, top + height);
        const cost = price + (ends ? Math.hypot(edge - x, down - y) + 8 * cover.along(x, y, edge, down) : 0);
        if (cost < least) { least = cost; best = { left, top, width, height, i, x, y, edge, down }; }
      }
    });
    if (best) { cover.box(best, NEVER, 6); cover.add(); }
    return best;
  }

  // Is a point on a part behind a disc? The slice taken out of the near one can be seen through.
  function hidden(p, part) {
    point.copy(p).applyMatrix4(part.matrixWorld);
    return discs.some((d, i) => {
      if (!d.mount.visible) return false;
      basis.copy(d.mount.matrixWorld).invert();
      v1.copy(camera.position).applyMatrix4(basis); v2.copy(point).applyMatrix4(basis);
      if (v1.z * v2.z >= 0) return false;
      v1.lerp(v2, v1.z / (v1.z - v2.z));
      const a = Math.atan2(v1.y, v1.x), slice = i === 0 && ship.cut.visible && a > CUT.open && a < CUT.end;
      return Math.hypot(v1.x, v1.y) < R && !slice;
    });
  }

  // Decides which words show and where they go.
  function placeWords() {
    survey();
    const w = area.right - area.left, h = area.bottom - area.top, quiet = busy > 0 || turnTime !== null, boxes = [...insets.avoid];
    const put = (el, spot) => {
      el.style.opacity = +!!spot;
      if (spot) { el.style.left = `${spot.left}px`; el.style.top = `${spot.top}px`; boxes.push(spot); }
    };
    put(map.el, view === 'orbit' && labels && !quiet && corner(map, [[1, 1], [0, 1], [1, 0]]));
    put(legend.el, look === 'heat' && turnTime === null && corner(legend, [[1, 1], [0, 1], [1, 0], [0, 0]]));
    const roomy = labels && !quiet && shot === 'hero' && look === 'real' && version === 'twin' && w >= 760 && h >= 380;
    const ends = roomy ? rimPoints.map((p, i) => ({ i, ...pixels(p, near) })).filter((e) => !hidden(rimPoints[e.i], near)) : [];
    rimSpot = roomy ? corner(rimDrawing, [[1, 1], [0, 1], [1, 0], [0, 0]], ends) : null;
    if (rimSpot) boxes.push(rimSpot);

    const talk = quiet || !labels ? [] : (said[`${look} ${version}`] || []).filter((c) => {
      if (!c.shots.includes(shot)) return false;
      c.measure();
      c.seen = c.points.map((p, i) => ({ i, ...pixels(p, c.part) })).filter(({ i, x, y }) => x > area.left && x < area.right
        && y > area.top && y < area.bottom && !insets.avoid.some((a) => within(a, x, y)) && !hidden(c.points[i], c.part));
      return c.seen.length;
    }).slice(0, clamp(Math.floor(w * h / 45000), 1, 6));
    // Words that still have a clear spot stay where they are. If the point they were tied to has
    // gone out of sight, the line moves to the nearest one left. That is how it follows the spokes.
    for (const c of talk) if (c.spot && !c.seen.some((s) => s.i === c.spot.i)) {
      const away = (s) => Math.hypot(s.x - c.spot.left, s.y - c.spot.top);
      c.spot = { ...c.spot, i: c.seen.reduce((a, b) => (away(b) < away(a) ? b : a)).i };
    }
    const fine = talk.every((c) => c.shown && c.spot && cover.of(c.spot.left, c.spot.top, c.wide, c.tall) < 200);
    if (!fine || talk.length !== talking) arrange(talk, cover, area, boxes, rimSpot);
    talking = talk.length;
    for (const c of every) c.show(talk.includes(c) && !!c.spot);
  }

  function updateWords(dt) {
    v1.copy(camera.position).sub(controls.target);
    const away = v1.length(), rush = Math.max(v1.normalize().angleTo(eye), Math.abs(Math.log(away / eyeFar))) / Math.max(dt, 0.001);
    eye.copy(v1); eyeFar = away;
    const before = busy;
    busy = flight || rush > 0.7 ? 0.3 : Math.max(0, busy - dt);       // out of the way while the view moves fast
    think -= dt;
    if (think <= 0 || !before !== !busy) { think = 0.4; placeWords(); }

    const temps = shared.uTemps.value, celsius = (k) => `${Math.round(k - FREEZING)} °C`;
    said['heat twin'][0].write(`${celsius(Math.max(temps[0], temps[1]))} near the middle`);
    said['heat twin'][1].write(`${celsius(temps[TEMPS - 1])} at the rim`);
    said['heat panels'][0].write(`${celsius(shared.uPanel.value)} all over`);
    for (const c of every) c.draw(dt, pixels);
    rimDrawing.place(rimSpot, rimSpot && pixels(rimPoints[rimSpot.i], near));
    map.move(phase);
  }

  // ------------------------------------------------------------ running, sizing, stopping

  function step(dt) {
    const run = paused || hold ? 0 : dt, k = ease(5, dt);
    clock += run;
    for (const key in goal) now[key] += (goal[key] - now[key]) * k;
    for (let i = 0; i < TEMPS; i++) profile[i] += (wanted[i] - profile[i]) * k;
    ship.fit(now);
    tempo += ((explains() && labels ? 1 / SLOW_MOTION : 1 / SLOWED) - tempo) * ease(2, dt);
    angle = (angle + run * now.rpm * Math.PI / 30 * tempo) % FULL;
    shared.uTime.value = clock; shared.uTurn.value = angle;
    for (const d of discs) d.spin.rotation.z = angle;
    moveCamera(dt);
    updateOrbit(dt, run);
    updateSky(run);
    updateWarmth(dt);
    scene.updateMatrixWorld();
    updateTurn();
    updateWords(dt);
  }

  let request = 0, onScreen = true, tickAt = 0, alive = true, slow = 0, sharp = 1;
  function loop(ms) {
    request = 0;
    if (!alive || !framed || !onScreen || document.hidden) return;
    const dt = Math.min((ms - last) / 1000 || 0.016, 0.1);
    last = ms;
    step(dt);
    renderer.info.reset();
    composer.render(dt);
    if (melting) {
      melting = false;
      still.getBoundingClientRect();           // makes the browser take the new opacity as a starting point
      still.style.transition = 'opacity .5s'; still.style.opacity = 0;
    }
    // Drop resolution a notch if this device can't keep up.
    slow = dt > 0.030 ? slow + 1 : Math.max(0, slow - 2);
    if (slow > 40 && sharp > 0.5) { sharp -= 0.17; slow = 0; resize(); }
    if (ms - tickAt > 100) { tickAt = ms; for (const f of ticks) f(info); }
    wake();
  }
  function wake() { if (alive && !request) request = requestAnimationFrame(loop); }

  function resize() {
    const w = container.clientWidth || 1, h = container.clientHeight || 1, ratio = Math.min(devicePixelRatio || 1, 2) * sharp;
    size.w = w; size.h = h;
    shared.uPixels.value.set(w, h);
    renderer.setPixelRatio(ratio); renderer.setSize(w, h, false);
    composer.setPixelRatio(ratio); composer.setSize(w, h);
    bloom.resolution.set(w * ratio / 2, h * ratio / 2);
    stars.material.uniforms.uScale.value = ratio;
    freeUp();
    framed = w > 1 && h > 1;
    frameShot();
    if (!last) begin();
    else if (!flight) Object.assign(rig, { x: stand.x, y: stand.y });
    wake();
  }
  function freeUp() {
    Object.assign(area, { left: insets.left, right: size.w - insets.right, top: insets.top, bottom: size.h - insets.bottom });
    const small = area.right - area.left < 480;
    map.fit(small);
    overlay.box.style.fontSize = small ? '13px' : '15px';
    for (const c of every) c.wide = 0;           // measure the words again
    think = 0;
  }
  // Build the other look's shaders in a quiet moment, so the first switch doesn't stutter.
  const warmUp = setTimeout(() => {
    dress(look === 'real' ? 'heat' : 'real');
    renderer.setRenderTarget(composer.renderTarget1);
    renderer.compile(scene, camera);
    renderer.setRenderTarget(null);
    dress();
  }, 1500);

  const sizer = new ResizeObserver(resize);
  sizer.observe(container);
  const seen = new IntersectionObserver(([e]) => { onScreen = e.isIntersecting; if (onScreen) wake(); });
  seen.observe(container);
  document.addEventListener('visibilitychange', wake);
  dress();

  function endTurn() { turnTime = null; trail.length = 0; }
  function change(f) { f(); think = 0; wake(); }

  return {
    setVersion: (v) => change(() => {
      if (v === version) return;
      melt();
      version = v;
      for (const k of ['twin', 'panels']) goal[k] = +(k === v);
      trail.length = 0;
      if (shot.startsWith('wide')) show('wide');
      else { dress(); glide(false); }
    }),
    setLook: (name) => change(() => { if (LOOKS[name] && name !== look) { melt(); look = name; dress(); } }),
    setView: (v) => change(() => {
      if (v !== view || turnTime !== null) setPhase(v === 'orbit' ? ORBIT_PHASE : HERO_PHASE);
      view = v; endTurn();
      show(v === 'orbit' ? 'wide' : 'hero');
    }),
    focus: (name) => change(() => { if (['hero', 'film', 'computers', 'panels', 'wide'].includes(name)) show(name); }),
    setLabels: (on) => change(() => { labels = !!on; dress(); frameShot(); if (!last) begin(); }),
    setWaves: (on) => change(() => { waves = !!on; }),
    setPulse: (on) => change(() => { pulse = !!on; }),
    setDesign: (d) => change(() => {
      for (const k of ['radius', 'gap', 'rpm']) if (d[k]) goal[k] = d[k];
      if (d.panelArea) goal.panel = Math.sqrt(d.panelArea / BUILT.panelArea);
      if (d.temps && d.x) for (let i = 0; i < TEMPS; i++) wanted[i] = lookup(d.x, d.temps, i / (TEMPS - 1));
      frameShot();
      if (!last) begin();
    }),
    setInsets: (i) => change(() => {
      const before = JSON.stringify(insets);
      Object.assign(insets, i, { avoid: i.avoid || [] });
      if (JSON.stringify(insets) === before) return;
      freeUp(); glide(false);
    }),
    startTurn: ({ speed: times = TURN_SPEED, at: from = 0 } = {}) => change(() => {
      if (!turn) return;
      melt();
      phase = SHOTS.turn.phase; turnTime = from; turnSpeed = times; trail.length = 0;
      if (shot !== 'turn') show('turn');
    }),
    stopTurn: () => change(() => {
      if (turnTime === null) return;
      if (view === 'close') setPhase(HERO_PHASE);
      endTurn();
      show(view === 'orbit' ? 'wide' : 'hero');
    }),
    setSpeed: (x) => { speed = x; hold = false; },
    setPaused: (p) => change(() => { paused = p; hold = false; }),
    setEclipseMode: (m) => { eclipse = m; },
    seek: (p) => change(() => { phase = ((p % 1) + 1) % 1; }),
    onTick: (f) => { ticks.add(f); return () => ticks.delete(f); },
    inspect: () => ({ scene, camera, controls, info: renderer.info, step, area }),     // for tests and screenshots
    dispose() {
      alive = false;
      cancelAnimationFrame(request); clearTimeout(warmUp);
      sizer.disconnect(); seen.disconnect();
      document.removeEventListener('visibilitychange', wake);
      canvas.removeEventListener('wheel', onWheel, { capture: true });
      controls.dispose();
      scene.traverse((o) => { o.geometry?.dispose(); });
      composer.dispose(); renderer.dispose(); renderer.forceContextLoss();
      canvas.remove(); still.remove(); overlay.box.remove();
    },
  };
}

// Turns the orbit block of model.json into something easy to sample. Phase 0 is noon, 0.5 is
// the middle of the shadow, wherever the table happens to start.
function readOrbit(data, headline) {
  if (!data) {      // no table: a plain cylinder of shadow and steady temperatures
    const flat = { hub_k: [headline.t_in_k || 340], rim_k: [headline.t_out_k || 320], mean_k: [330] };
    const dark = 0.5 - Math.asin(EARTH_KM / (EARTH_KM + ALTITUDE_KM)) / FULL;
    return { period: 5792, dark, t: [0], noonMean: 330, throttled: flat, full: flat,
      light: (p) => 1 - smooth(dark - 0.001, dark + 0.001, p) * smooth(1 - dark + 0.001, 1 - dark - 0.001, p) };
  }
  const period = data.period_s;
  const n = data.t_s.length - (data.t_s[data.t_s.length - 1] >= period ? 1 : 0);   // the last sample repeats the first
  let x = 0, y = 0, shade = 0;
  for (let i = 0; i < n; i++) {
    const a = data.t_s[i] / period * FULL, dark = 1 - data.sunlit[i];
    x += dark * Math.cos(a); y += dark * Math.sin(a); shade += dark / n;
  }
  const shift = ((Math.atan2(y, x) / FULL - 0.5) * period + 2 * period) % period;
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
  const names = ['setVersion', 'setLook', 'setView', 'focus', 'setLabels', 'setWaves', 'setPulse', 'setDesign', 'setInsets',
    'startTurn', 'stopTurn', 'setSpeed', 'setPaused', 'setEclipseMode', 'seek'];
  return { ...Object.fromEntries(names.map((n) => [n, () => {}])), onTick: () => () => {}, dispose: () => p.remove() };
}
