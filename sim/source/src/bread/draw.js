// ブレッドボードと Arduino Uno、部品の絵。寸法は実物の間隔（2.54mm＝24）に合わせた、自分で描いた絵
const P = 24, I = '#1d1a26';
const C = { red: '#e03131', black: '#34303f', green: '#2f9e44', blue: '#1c7ed6', yellow: '#f5b800', orange: '#f76707', purple: '#9c36b5', white: '#f1f3f5', brown: '#8a5a32', pink: '#f783ac' };
const X = c => 60 + (c - 1) * P;
const Y = { j: 112, i: 136, h: 160, g: 184, f: 208, e: 280, d: 304, c: 328, b: 352, a: 376, 'T+': 40, 'T-': 64, 'B+': 424, 'B-': 448 };
const RAILS = []; for (let c = 2; c <= 30; c++) if ((c - 1) % 6) RAILS.push(c);
const UX = mm => 395 + mm * P / 2.54, UT = 569, UB = 900;
const PINS = { D0: 35.56, D1: 33.02, D2: 30.48, D3: 27.94, D4: 25.4, D5: 22.86, D6: 20.32, D7: 17.78, D8: 13.72, D9: 11.18, D10: 8.64, D11: 6.1, D12: 3.56, D13: 1.02, GND1: -1.52, AREF: -4.06, SDA: -6.6, SCL: -9.14 };
const LOW = { NC: 0, IOREF: 2.54, RESET: 5.08, V33: 7.62, V5: 10.16, GND2: 12.7, GND3: 15.24, VIN: 17.78, A0: 22.86, A1: 25.4, A2: 27.94, A3: 30.48, A4: 33.02, A5: 35.56 };
const r1 = n => Math.round(n * 10) / 10;
const T = (x, y, s, z = 20, o = {}) => `<text x="${r1(x)}" y="${r1(y)}" font-size="${z}" text-anchor="${o.a || 'middle'}" font-weight="${o.w || 700}" fill="${o.f || I}"${o.t ? ` transform="${o.t}"` : ''}>${s}</text>`;
const R = (x, y, w, h, f, o = {}) => `<rect x="${r1(x)}" y="${r1(y)}" width="${r1(w)}" height="${r1(h)}" rx="${o.r ?? 6}" fill="${f}"${o.s === 0 ? '' : ` stroke="${o.c || I}" stroke-width="${o.s || 2.5}"`}/>`;
const O = (x, y, r, f, s = 2.5, c = I) => `<circle cx="${r1(x)}" cy="${r1(y)}" r="${r}" fill="${f}"${s ? ` stroke="${c}" stroke-width="${s}"` : ''}/>`;
const L = (d, c, w) => `<path d="${d}" fill="none" stroke="${c}" stroke-width="${w}" stroke-linecap="round" stroke-linejoin="round"/>`;
const wide = s => [...s].reduce((a, c) => a + (/[ -~]/.test(c) ? .58 : 1), 0);
// 名札。2行目は型番などを小さく
const pill = (x, y, s, sub, z = 21) => { const w = Math.max(wide(s) * z, sub ? wide(sub) * 15 : 0) + 22, h = sub ? z + 34 : z + 13; return R(x - w / 2, y - h / 2, w, h, '#fff', { r: 10, s: 2 }) + T(x, y - h / 2 + z + 2, s, z) + (sub ? T(x, y + h / 2 - 9, sub, 15, { w: 500 }) : ''); };

const pos = p => {
  let m;
  if ((m = /^([a-j])(\d+)$/.exec(p))) return [X(+m[2]), Y[m[1]]];
  if ((m = /^([TB][+-])(\d+)$/.exec(p))) return [X(+m[2]), Y[m[1]]];
  if (p in PINS) return [UX(PINS[p]), UT];
  if (p in LOW) return [UX(LOW[p]), UB];
  return null;
};
function board(part) {
  let s = R(14, 14, 788, 460, '#fbfaf6', { r: 12, s: 3 }) + `<rect x="26" y="236" width="764" height="16" rx="4" fill="#dedbd2"/>`;
  for (const [k, c, y] of [['T+', '#e03131', 26], ['T-', '#1c6fd6', 79], ['B+', '#e03131', 410], ['B-', '#1c6fd6', 463]]) {
    s += `<path d="M62 ${y}H778" stroke="${c}" stroke-width="3.5"/>` + T(38, Y[k] + 8, k[1] === '+' ? '＋' : '−', 24, { f: c });
  }
  let holes = '';
  const hole = (x, y) => `M${x - 4.5} ${y - 4.5}h9v9h-9z`;
  for (const k of ['T+', 'T-', 'B+', 'B-']) for (const c of RAILS) holes += hole(X(c), Y[k]);
  for (const k of 'abcdefghij') { for (let c = 1; c <= 30; c++) holes += hole(X(c), Y[k]); s += T(37, Y[k] + 6, k, 18, { w: 700, f: '#8a8577' }) + T(784, Y[k] + 6, k, 18, { w: 700, f: '#8a8577' }); }
  const h = `<path d="${holes}" fill="#55505f"/>`; return part === 'holes' ? h : s + h;
}
function uno() {
  const l = UX(-28.07), rr = UX(40.77), t = UT - 25, b = UB + 25;
  let s = `<path d="M${l + 8} ${t}H${UX(36.58)}L${UX(38.23)} ${t + 16}V${t + 110}L${rr} ${t + 134}V${b - 50}L${UX(38.23)} ${b - 26}V${b - 8}q0 8 -8 8H${l + 8}q-8 0 -8 -8V${t + 8}q0 -8 8 -8z" fill="#0e8a92" stroke="${I}" stroke-width="3"/>`;
  s += R(l - 58, t + 66, 150, 104, '#cfd4da', { r: 4 }) + `<path d="M${l - 58} ${t + 84}h146M${l - 58} ${t + 152}h146" stroke="#9aa1a9" stroke-width="2.5"/>` + T(l + 16, t + 126, 'USB', 20);
  s += R(l - 18, b - 118, 118, 84, '#2c2934', { r: 5 });
  s += R(l - 10 + 250, b - 178, 320, 62, '#2c2934', { r: 5 }) + `<path d="M${l + 240} ${b - 157}a10 10 0 0 1 0 20" fill="#0e8a92"/>`;
  for (let i = 0; i < 14; i++) s += `<path d="M${l + 254 + i * 22.5} ${b - 178}v-7M${l + 254 + i * 22.5} ${b - 116}v7" stroke="#cfd4da" stroke-width="6"/>`;
  s += T(l + 400, t + 152, 'Arduino Uno', 34, { f: '#fff', w: 900 });
  s += O(l + 118, t + 34, 13, '#cfd4da', 2) + O(l + 118, t + 34, 6, '#e8590c', 0);
  const head = (a, z, y) => R(UX(a) - 13, y - 13, UX(z) - UX(a) + 26, 26, '#25222d', { r: 3, s: 2 });
  s += head(-9.14, 13.72, UT) + head(17.78, 35.56, UT) + head(0, 17.78, UB) + head(22.86, 35.56, UB);
  const nm = { GND1: 'GND', GND2: 'GND', GND3: 'GND', V5: '5V', V33: '3.3V', NC: '', SDA: '', SCL: '', IOREF: '', RESET: '', AREF: '', VIN: 'Vin' };
  const pwm = ['D3', 'D5', 'D6', 'D9', 'D10', 'D11'];
  for (const [set, y, dy] of [[PINS, UT, 1], [LOW, UB, -1]]) for (const k in set) {
    const x = UX(set[k]); s += `<rect x="${r1(x - 4.5)}" y="${y - 4.5}" width="9" height="9" fill="#7b7687"/>`;
    const n = nm[k] ?? (k[0] === 'D' ? (pwm.includes(k) ? '~' : '') + k.slice(1) : k);
    if (n) s += T(x + 5, dy > 0 ? y + 19 : y - 19, n, 14, { f: '#e6fbfc', a: dy > 0 ? 'end' : 'start', w: 700, t: `rotate(-90 ${r1(x + 5)} ${dy > 0 ? y + 19 : y - 19})` });
  }
  return s;
}
// 道順：['y',500,'x',300] は、まず縦に y=500 まで、次に横に x=300 まで
function route(a, b, via = []) {
  const p = [[...a]]; let [x, y] = a;
  for (let i = 0; i < via.length; i += 2) { if (via[i] === 'x') x = via[i + 1]; else y = via[i + 1]; p.push([x, y]); }
  if (Math.abs(x - b[0]) > .6 && Math.abs(y - b[1]) > .6 && !via.free) p.push([b[0], y]);
  p.push([...b]);
  return p.filter((q, i) => !i || Math.hypot(q[0] - p[i - 1][0], q[1] - p[i - 1][1]) > .5);
}
function bend(p, r = 12) {
  let d = `M${r1(p[0][0])} ${r1(p[0][1])}`;
  for (let i = 1; i < p.length - 1; i++) {
    const [a, b, c] = [p[i - 1], p[i], p[i + 1]], u = Math.hypot(b[0] - a[0], b[1] - a[1]), v = Math.hypot(c[0] - b[0], c[1] - b[1]), q = Math.min(r, u / 2, v / 2);
    d += `L${r1(b[0] + (a[0] - b[0]) * q / u)} ${r1(b[1] + (a[1] - b[1]) * q / u)}Q${r1(b[0])} ${r1(b[1])} ${r1(b[0] + (c[0] - b[0]) * q / v)} ${r1(b[1] + (c[1] - b[1]) * q / v)}`;
  }
  const e = p[p.length - 1]; return d + `L${r1(e[0])} ${r1(e[1])}`;
}
const cable = (d, c, w = 6) => `<path class="w" pathLength="1" d="${d}" fill="none" stroke-linecap="round" stroke-linejoin="round" stroke="#fff" stroke-width="${w + 6}"/><path class="w" pathLength="1" d="${d}" fill="none" stroke-linecap="round" stroke-linejoin="round" stroke="${I}" stroke-width="${w + 3}"/><path class="w" pathLength="1" d="${d}" fill="none" stroke-linecap="round" stroke-linejoin="round" stroke="${C[c] || c}" stroke-width="${w}"/>`;
const plug = ([x, y], c) => O(x, y, 8, C[c] || c, 2.5) + O(x, y, 3, '#cfd4da', 0);
const leg = d => L(d, I, 5) + L(d, '#c4cad1', 2.6);

module.exports = { P, I, C, X, Y, RAILS, UX, UT, UB, PINS, LOW, T, R, O, L, pill, pos, board, uno, route, bend, cable, plug, leg, wide, r1 };
