// Sketchy 1961-style dog and cat mascot, rigged and posed every frame.
// createPet(el, species) returns { setState, state, destroy }. States: idle, run, found, match, watch.
// Each state sets target pose parameters; the rig eases toward them, so every transition blends smoothly.
import { gsap } from 'https://cdn.jsdelivr.net/npm/gsap/+esm';

const INK = '#1F1C19', RED = '#C8102E', WHITE = '#FFFFFF', FAR = '#E6E1D8', FAR_INK = '#3A3632', GROUND = 176;
const NS = 'http://www.w3.org/2000/svg';
const ell = (cx, cy, rx, ry) => `M${cx - rx},${cy} a${rx},${ry} 0 1,0 ${2 * rx},0 a${rx},${ry} 0 1,0 ${-2 * rx},0`;
const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;

function ensureDefs() {
  if (document.getElementById('pet-defs')) return;
  document.body.insertAdjacentHTML('afterbegin', `<svg id="pet-defs" width="0" height="0" style="position:absolute">
    <filter id="rough" x="-15%" y="-15%" width="130%" height="130%"><feTurbulence type="fractalNoise" baseFrequency="0.05" numOctaves="2" seed="1"/><feDisplacementMap in="SourceGraphic" scale="2.6"/></filter>
    <filter id="rough2" x="-15%" y="-15%" width="130%" height="130%"><feTurbulence type="fractalNoise" baseFrequency="0.07" numOctaves="2" seed="7"/><feDisplacementMap in="SourceGraphic" scale="3.4"/></filter>
    <filter id="roughLine" filterUnits="userSpaceOnUse" x="-50" y="-60" width="400" height="320"><feTurbulence type="fractalNoise" baseFrequency="0.05" numOctaves="2" seed="1"/><feDisplacementMap in="SourceGraphic" scale="2.6"/></filter>
  </svg>`);
  if (reduced) return;
  // Line boil: re-seed the noise a few times a second, like redrawn animation frames.
  const t = [...document.querySelectorAll('#pet-defs feTurbulence')];
  let i = 0;
  setInterval(() => { i = (i + 1) % 3; t.forEach((n, k) => n.setAttribute('seed', 1 + i + k * 6)); }, 140);
}

// Offset flat fill plus a roughened ink line and a faint second pass.
function shapes(list) {
  return list.map(({ d, fill, ink = true, w = 2.2 }) =>
    (fill ? `<path d="${d}" fill="${fill}" transform="translate(2 1.5)"/>` : '') +
    (ink ? `<path d="${d}" fill="none" stroke="${INK}" stroke-width="${w}" stroke-linecap="round" stroke-linejoin="round" filter="url(#rough)"/>
            <path d="${d}" fill="none" stroke="${INK}" stroke-width="${w * 0.45}" opacity=".4" filter="url(#rough2)"/>` : '')).join('');
}

// A two-segment leg: thigh rotates at the hip, shin at the knee.
function leg({ x, y, upper, lower, hind, coat, paw, spots = [] }) {
  const t = hind ? 9 : 6;
  // The shin sits behind the thigh and starts above the knee; the thigh has no bottom line, so the knee shows no seam.
  const left = `M${-t},-6 C${-t - 1},${upper * .4} -5,${upper * .8} -4,${upper}`;
  const right = `M5,${upper} C${t},${upper * .7} ${t + 1},${upper * .3} ${t},-6`;
  const thigh = `${left} C-4,${upper + 6} 5,${upper + 6} 5,${upper} ${right.replace(/^M[^C]+/, '')} Z`;
  const shin = `M-4,-6 C-4.5,${lower * .45} -3,${lower * .8} -3,${lower - 2} L4,${lower - 2} C4,${lower * .8} 5.5,${lower * .45} 5,-6 Z`;
  return `<g transform="translate(${x} ${y})"><g class="thigh">
      <g transform="translate(0 ${upper})"><g class="shin">${shapes([{ d: shin, fill: coat }, { d: ell(2.5, lower - 1, 7, 3.5), fill: paw }])}</g></g>
      ${shapes([{ d: thigh, fill: coat, ink: false }, { d: `${left} ${right}` },
        ...spots.map(([cx, cy, r]) => ({ d: ell(cx, cy, r, r * .8), fill: INK, ink: false }))])}
    </g></g>`;
}

const DOG = {
  hips: { back: [86, 106], front: [150, 106] }, farDx: 11, upper: 32, lower: 38,
  coat: WHITE, farCoat: FAR, paw: WHITE, farPaw: FAR,
  legSpots: { back: [[-2, 10, 2.6], [3, 20, 1.8]], front: [[1, 14, 2]] },
  tail: { o: [68, 92], s: [{ d: 'M70,90 C52,84 38,70 30,50 C38,70 50,90 68,99 Z', fill: WHITE }, { d: ell(46, 76, 2.4, 1.8), fill: INK, ink: false }] },
  body: [
    { d: 'M64,92 C66,78 90,74 112,79 C130,83 146,72 163,77 C178,82 180,104 170,118 C162,129 146,128 136,121 C122,115 104,117 92,121 C74,126 61,110 64,92 Z', fill: WHITE },
    { d: ell(92, 88, 6, 4), fill: INK, ink: false }, { d: ell(118, 100, 7, 5), fill: INK, ink: false },
    { d: ell(141, 85, 5, 3.5), fill: INK, ink: false }, { d: ell(80, 106, 4, 3), fill: INK, ink: false },
    { d: ell(156, 104, 4.5, 3.5), fill: INK, ink: false }, { d: ell(104, 112, 3, 2), fill: INK, ink: false },
    { d: ell(128, 112, 2.6, 2), fill: INK, ink: false }],
  collar: [{ d: 'M151,72 C159,68 169,72 175,80 L170,88 C164,81 157,78 148,81 Z', fill: RED }, { d: ell(165, 91, 3.5, 3.5), fill: RED }],
  head: {
    o: [162, 80], scale: 1.2,
    earFar: { o: [196, 36], s: [{ d: 'M190,34 C198,26 210,32 206,46 Z', fill: INK }] },
    s: [{ d: 'M150,62 C148,38 172,26 192,33 C204,38 209,48 209,54 L228,60 C238,63 238,78 227,82 L202,86 C190,93 166,92 156,82 C150,76 150,70 150,62 Z', fill: WHITE },
      { d: ell(172, 76, 3, 2.2), fill: INK, ink: false }, { d: ell(216, 77, 1.6, 1.4), fill: INK, ink: false }, { d: ell(212, 80, 1.2, 1), fill: INK, ink: false },
      { d: ell(229, 66, 6, 4.5), fill: INK }, { d: 'M207,80 C213,85 221,85 227,79', w: 1.8 }],
    eyes: [{ cx: 188, cy: 54, rx: 6.5, ry: 8 }, { cx: 203, cy: 51, rx: 5, ry: 6.5 }],
    brows: ['M181,42 C185,39 191,39 195,42', 'M199,40 C202,38 206,38 208,41'],
    earNear: { o: [164, 40], s: [{ d: 'M166,36 C154,38 142,54 148,74 C156,77 166,64 172,44 Z', fill: INK }] },
    earUp: -38,
  },
  mark: [204, 4],
};

const CAT = {
  hips: { back: [92, 110], front: [146, 110] }, farDx: 10, upper: 28, lower: 36,
  coat: INK, farCoat: FAR_INK, paw: WHITE, farPaw: FAR,
  legSpots: { back: [], front: [] },
  tail: { o: [80, 100], s: [{ d: 'M82,100 C56,98 46,64 58,40 C62,33 71,37 67,45 C58,62 62,88 86,93 Z', fill: INK }, { d: 'M58,40 C62,33 71,37 67,45 C64,44 60,42 58,40 Z', fill: WHITE, ink: false }] },
  body: [
    { d: 'M76,100 C80,84 108,82 130,84 C150,86 162,94 162,110 C162,124 150,129 133,127 C116,125 100,128 88,126 C75,122 73,110 76,100 Z', fill: INK },
    { d: 'M146,92 C160,96 164,118 152,127 C141,123 138,104 146,92 Z', fill: WHITE }],
  collar: [{ d: 'M146,86 C154,82 164,84 170,90 L166,98 C160,92 153,90 144,94 Z', fill: RED }, { d: ell(159, 100, 3.5, 3.5), fill: RED }],
  head: {
    o: [162, 90], scale: 1.32,
    earFar: { o: [200, 46], s: [{ d: 'M190,46 L210,26 L212,58 Z', fill: INK }, { d: 'M197,46 L207,34 L208,51 Z', fill: WHITE, ink: false }] },
    s: [{ d: 'M150,70 C150,50 166,42 182,42 C200,42 214,52 214,68 C214,85 199,94 182,94 C164,94 150,87 150,70 Z', fill: INK },
      { d: 'M168,82 C170,70 196,70 200,82 C199,93 170,94 168,82 Z', fill: WHITE },
      { d: 'M180,77 L189,77 L184.5,82 Z', fill: RED, w: 1.4 },
      { d: 'M184.5,82 C183,87 178.5,87 177,84.5 M184.5,82 C186,87 190.5,87 192,84.5', w: 1.5 },
      { d: 'M168,81 L148,76 M168,84 L149,86 M200,81 L222,76 M200,84 L221,86', w: 1.1 }],
    eyes: [{ cx: 174, cy: 62, rx: 7, ry: 8.5 }, { cx: 196, cy: 62, rx: 7, ry: 8.5 }],
    brows: [],
    earNear: { o: [164, 48], s: [{ d: 'M154,60 L156,28 L178,46 Z', fill: INK }, { d: 'M159,51 L160,36 L171,45 Z', fill: WHITE, ink: false }] },
    earUp: -14,
  },
  mark: [190, 4],
};

function eye({ cx, cy, rx, ry }) {
  return `<g class="eye">
    ${shapes([{ d: ell(cx, cy, rx, ry), fill: WHITE, w: 1.8 }])}
    <g class="pupil"><path d="${ell(cx, cy + 1, rx * .52, ry * .52)}" fill="${INK}"/><circle cx="${cx + 1.6}" cy="${cy - 1.4}" r="1.4" fill="${WHITE}"/></g></g>`;
}

function svg(spec) {
  const h = spec.head, [hx, hy] = h.o;
  const legs = far => ['back', 'front'].map(k => {
    const [x, y] = spec.hips[k];
    return leg({ x: x + (far ? spec.farDx : 0), y: y + (far ? 2 : 0), upper: spec.upper, lower: spec.lower, hind: k === 'back',
      coat: far ? spec.farCoat : spec.coat, paw: far ? spec.farPaw : spec.paw, spots: far ? [] : spec.legSpots[k] });
  }).join('');
  const rot = (cls, p) => `<g class="${cls}" data-o="${p.o.join(' ')}">${shapes(p.s)}</g>`;
  return `<svg viewBox="0 -24 260 214" class="pet-svg" overflow="visible">
    <g class="ground"><path d="M6,${GROUND} L254,${GROUND}" stroke="${INK}" stroke-width="2" stroke-dasharray="16 14" filter="url(#roughLine)" fill="none"/></g>
    <ellipse class="shadow" cx="122" cy="${GROUND}" rx="62" ry="5" fill="${INK}" opacity=".12"/>
    <g class="speed" opacity="0"><path d="M36,86 L8,86 M44,106 L14,106 M38,126 L10,126" stroke="${INK}" stroke-width="2" stroke-linecap="round" fill="none" filter="url(#roughLine)"/></g>
    <g class="upper">
      <g class="legs far">${legs(true)}</g>
      ${rot('tail', spec.tail)}
      <g class="body">${shapes(spec.body)}</g>
      <g class="legs near">${legs(false)}</g>
      <g class="collar">${shapes(spec.collar)}</g>
      <g class="head"><g transform="translate(${hx} ${hy}) scale(${h.scale}) translate(${-hx} ${-hy})">
        ${rot('ear earFar', h.earFar)}
        ${shapes(h.s)}
        ${h.eyes.map(eye).join('')}
        ${h.brows.map(d => shapes([{ d, w: 1.6 }])).join('')}
        ${rot('ear earNear', h.earNear)}
      </g></g>
    </g>
    <g class="mark" opacity="0"><text x="${spec.mark[0]}" y="${spec.mark[1]}" font-family="Gochi Hand, cursive" font-size="36" fill="${RED}">!</text></g>
    <g class="hearts"></g>
  </svg>`;
}

// Pose targets per state. Angles in degrees; positive rotation swings a paw backward.
const BASE = { gait: 0, swing: 0, knee: 0, bob: 0, pitch: 0, breathe: 1, hop: 0, crouch: 0,
  tail: 0, wagAmp: 8, wagHz: .5, ear: 0, earFlop: 0, headTilt: 0, follow: 1, speed: 0 };
const STATES = {
  idle: {},
  run: { gait: 3, swing: 34, knee: 55, bob: 6, pitch: 3, breathe: 0, tail: -26, wagAmp: 6, wagHz: 3, ear: -10, earFlop: 18, follow: 0, speed: 1 },
  found: { tail: -6, wagAmp: 10, wagHz: 2.5, ear: 'up', headTilt: -12, follow: 0 },
  match: { hop: 34, tail: -10, wagAmp: 28, wagHz: 7, ear: 'up', follow: 0, breathe: 0 },
  watch: { crouch: 1, tail: -62, wagAmp: 3, wagHz: .3, breathe: 1.3, headTilt: 6 },
};

export function createPet(el, species = 'dog') {
  ensureDefs();
  const spec = species === 'cat' ? CAT : DOG;
  el.innerHTML = svg(spec);
  const $ = s => el.querySelector(s), $$ = s => [...el.querySelectorAll(s)];
  const q = {
    upper: $('.upper'), head: $('.head'), tail: $('.tail'), body: $('.body'), shadow: $('.shadow'),
    ears: $$('.ear'), eyes: $$('.eye'), pupils: $$('.pupil'), ground: $('.ground path'), speed: $('.speed'), mark: $('.mark'), hearts: $('.hearts'),
    // Diagonal pairs move together (trot): near-back with far-front, far-back with near-front.
    legs: ['far', 'near'].flatMap(side => $$(`.legs.${side} .thigh`).map((th, i) => ({
      th, sh: th.querySelector('.shin'), front: i === 1, phase: (side === 'near') === (i === 1) ? Math.PI : 0 }))),
  };
  const set = (node, tf) => node.setAttribute('transform', tf);

  let target = { ...BASE }, state = null, t = 0, phase = 0, hopT = 0, timers = [];
  const cur = { ...BASE }, earKick = [0, 0];
  const pointer = { x: 0, y: 0, tilt: 0, on: false }, look = { x: 0, y: 0, tilt: 0 };
  const later = (fn, ms) => timers.push(setTimeout(fn, ms));

  const tick = (_, dtMs) => {
    const dt = Math.min(dtMs, 50) / 1000, k = 1 - Math.exp(-dt * 8);
    t += dt; hopT += dt;
    for (const key in target) cur[key] += (target[key] - cur[key]) * k;
    phase += dt * cur.gait * Math.PI * 2;

    // Legs: gait swing with knee lift on the forward stroke, plus crouch and hop poses.
    const hopY = cur.hop * Math.abs(Math.sin(hopT * Math.PI * 1.5));
    const tuck = hopY / 34;
    for (const L of q.legs) {
      const p = phase + L.phase;
      let hip = cur.swing * Math.sin(p), knee = cur.knee * Math.max(0, Math.cos(p)) * (L.front ? 1 : .8);
      hip += cur.crouch * (L.front ? -72 : 72);
      hip += tuck * (L.front ? -40 : -55); knee += tuck * (L.front ? 90 : 100);
      set(L.th, `rotate(${hip})`); set(L.sh, `rotate(${knee})`);
    }

    // Body: bob twice per stride, slight pitch, breathing, crouch and hop.
    const [hipX, hipY] = spec.hips.back;
    const y = -cur.bob * (1 - Math.cos(phase * 2)) / 2 - hopY + cur.crouch * 42;
    set(q.upper, `translate(0 ${y}) rotate(${cur.pitch * Math.sin(phase * 2)} ${hipX + 30} ${hipY})`);
    const br = 1 + .022 * cur.breathe * Math.sin(t * 3.2);
    set(q.body, `translate(0 ${hipY + 20}) scale(1 ${br}) translate(0 ${-(hipY + 20)})`);
    set(q.shadow, `translate(122 ${GROUND}) scale(${1 - hopY / 90} 1) translate(-122 ${-GROUND})`);

    // Tail wag; ears from base pose, stride flop and twitch impulses; head tilt and breathing.
    const [tx, ty] = spec.tail.o;
    set(q.tail, `rotate(${cur.tail + cur.wagAmp * Math.sin(t * cur.wagHz * Math.PI * 2)} ${tx} ${ty})`);
    q.ears.forEach((ear, i) => {
      earKick[i] *= Math.exp(-dt * 6);
      const [ox, oy] = ear.dataset.o.split(' ');
      set(ear, `rotate(${cur.ear + cur.earFlop * Math.sin(phase * 2 + i) + earKick[i] * 14 * Math.sin(t * 38)} ${ox} ${oy})`);
    });
    const following = cur.follow > .5 && pointer.on;
    look.tilt += ((following ? pointer.tilt : 0) - look.tilt) * k;
    const [hx, hy] = spec.head.o;
    set(q.head, `rotate(${cur.headTilt + look.tilt + 2 * Math.sin(phase * 2) * Math.min(1, cur.gait)} ${hx} ${hy}) translate(0 ${-1.2 * cur.breathe * Math.sin(t * 3.2 - .6)})`);

    // Pupils: cursor when following, forward while running, up when found.
    const want = following ? pointer : state === 'run' ? { x: 2.4, y: 0 } : state === 'found' ? { x: .5, y: -1.5 } : { x: 0, y: 0 };
    look.x += (want.x - look.x) * k; look.y += (want.y - look.y) * k;
    q.pupils.forEach(p => set(p, `translate(${look.x} ${look.y})`));

    q.ground.setAttribute('stroke-dashoffset', (t * 200 * cur.speed) % 30);
    q.speed.setAttribute('opacity', cur.speed * (.6 + .4 * Math.sin(t * 20)));
    set(q.speed, `translate(${-4 * Math.sin(t * 20)} 0)`);
  };
  gsap.ticker.add(tick);

  const onMove = e => {
    const r = q.eyes[0].getBoundingClientRect(), dx = e.clientX - (r.left + r.width / 2), dy = e.clientY - (r.top + r.height / 2);
    const m = Math.hypot(dx, dy) || 1, reach = Math.min(2.6, m / 30);
    Object.assign(pointer, { x: dx / m * reach, y: dy / m * reach, tilt: gsap.utils.clamp(-8, 8, dy / 35), on: true });
  };
  addEventListener('pointermove', onMove);

  let blinkTimer = 0;
  const blink = () => {
    gsap.to(q.eyes, { scaleY: .08, transformOrigin: "50% 50%", duration: .07, yoyo: true, repeat: Math.random() < .25 ? 3 : 1, ease: 'power1.in' });
    const [a, b] = state === 'watch' ? [1200, 3000] : [2000, 6000];
    blinkTimer = setTimeout(blink, a + Math.random() * (b - a));
  };
  blinkTimer = setTimeout(blink, 1200);

  const twitch = () => { earKick[Math.random() < .5 ? 0 : 1] = 1; later(twitch, 3000 + Math.random() * 4000); };

  const enter = {
    idle: () => later(twitch, 2500),
    watch: () => later(twitch, 2000),
    found: () => gsap.fromTo(q.mark, { opacity: 0, y: 12, scale: .4, svgOrigin: `${spec.mark[0]} 0` },
      { opacity: 1, y: 0, scale: 1, duration: .4, ease: 'back.out(3)' }),
    match() {
      hopT = 0;
      const burst = () => {
        for (let i = 0; i < 9; i++) {
          const h = document.createElementNS(NS, 'path');
          h.setAttribute('d', 'M0,4 C-8,-4 -4,-10 0,-5 C4,-10 8,-4 0,4 Z');
          h.setAttribute('fill', RED); h.setAttribute('stroke', INK); h.setAttribute('stroke-width', '1');
          q.hearts.appendChild(h);
          const a = -Math.PI / 2 + (Math.random() - .5) * 2.4, d = 60 + Math.random() * 70;
          gsap.fromTo(h, { x: 180, y: 40, scale: .3, rotation: 0 },
            { x: 180 + Math.cos(a) * d, y: 40 + Math.sin(a) * d, scale: 1 + Math.random() * .8, rotation: (Math.random() - .5) * 60,
              opacity: 0, duration: 1.5, ease: 'power2.out', onComplete: () => h.remove() });
        }
        later(burst, 1250);
      };
      burst();
    },
  };

  return {
    species,
    get state() { return state; },
    setState(name) {
      if (name === state) return;
      timers.forEach(clearTimeout); timers = [];
      if (state === 'found') gsap.to(q.mark, { opacity: 0, duration: .2 });
      state = name;
      target = { ...BASE, ...STATES[name] };
      if (target.ear === 'up') target.ear = spec.head.earUp;
      enter[name]?.();
    },
    destroy() {
      timers.forEach(clearTimeout); clearTimeout(blinkTimer);
      gsap.ticker.remove(tick); removeEventListener('pointermove', onMove); el.innerHTML = '';
    },
  };
}
