/* ===== nets.js ===== */
// 認識の土台になる2つの学習済みモデル（重みは同梱、ネット接続なし）
//  - 見る：MobileNetV2 1.0 (Keras Applications, Apache-2.0)
//  - 聞く：YAMNet (TensorFlow Models / AudioSet, Apache-2.0)
// 重みは tools/convert.py で BatchNorm を畳み込みに折り込み、チャンネルごとに 8bit 化したもの。
function loadNet(tf, spec, buf) {
  const w = {};
  for (const t of spec) {
    const n = t.shape.reduce((a, b) => a * b, 1), q = new Int8Array(buf, t.k, n), out = new Float32Array(n);
    const s = new Float32Array(buf, t.s, t.bn), last = t.shape[3], third = t.shape[2], dw = t.sshape[2] > 1 || (t.sshape[3] === 1 && last === 1 && third > 1);
    if (dw) for (let i = 0; i < n; i++) out[i] = q[i] * s[i % third];
    else for (let i = 0; i < n; i++) out[i] = q[i] * s[i % last];
    w[t.n] = { k: tf.tensor4d(out, t.shape), b: tf.tensor1d(new Float32Array(buf.slice(t.b, t.b + 4 * t.bn))) };
  }
  return w;
}
function makeEye(tf, w) {
  const conv = (x, l, s) => tf.add(tf.conv2d(x, l.k, s, 'same'), l.b);
  const dw = (x, l, s) => tf.add(tf.depthwiseConv2d(x, l.k, s, 'same'), l.b);
  const r6 = x => tf.clipByValue(x, 0, 6);
  const stride = { 1: 2, 3: 2, 6: 2, 13: 2 };
  // x: [n,224,224,3] 値域 -1..1 → [n,7,7,1280]
  return x => tf.tidy(() => {
    let h = r6(conv(x, w.c1, 2));
    for (let i = 0; i < 17; i++) {
      const inp = h;
      if (i) h = r6(conv(h, w[`b${i}e`], 1));
      h = r6(dw(h, w[`b${i}d`], stride[i] || 1));
      h = conv(h, w[`b${i}p`], 1);
      if (i && inp.shape[3] === h.shape[3] && !stride[i]) h = tf.add(h, inp);
    }
    return r6(conv(h, w.c2, 1));
  });
}
function makeEar(tf, w) {
  const S = { 3: 2, 5: 2, 7: 2, 13: 2 }, relu = tf.relu;
  // x: [n,96,64,1] log-mel → [n,1024]
  return x => tf.tidy(() => {
    let h = relu(tf.add(tf.conv2d(x, w.c1.k, 2, 'same'), w.c1.b));
    for (let i = 2; i <= 14; i++) {
      h = relu(tf.add(tf.depthwiseConv2d(h, w['d' + i].k, S[i] || 1, 'same'), w['d' + i].b));
      h = relu(tf.add(tf.conv2d(h, w['p' + i].k, 1, 'same'), w['p' + i].b));
    }
    return tf.mean(h, [1, 2]);
  });
}

/* ===== mel.js ===== */
// 音の特徴：16kHz の波形 → log-mel（YAMNet と同じ条件：25ms窓・10ms間隔・64帯域）
const SR = 16000, HOP = 160, WIN = 400, NFFT = 512, NMEL = 64;
const MelFB = (() => {
  const mel = f => 1127 * Math.log(1 + f / 700), lo = mel(125), hi = mel(7500), out = [];
  for (let m = 0; m < NMEL; m++) {
    const a = lo + (hi - lo) * m / (NMEL + 1), b = lo + (hi - lo) * (m + 1) / (NMEL + 1), c = lo + (hi - lo) * (m + 2) / (NMEL + 1), w = [];
    for (let k = 1; k <= NFFT / 2; k++) { const f = mel(k * SR / NFFT), v = Math.min((f - a) / (b - a), (c - f) / (c - b)); if (v > 0) w.push(k, v); }
    out.push(w);
  }
  return out;
})();
const HANN = Float32Array.from({ length: WIN }, (_, i) => .5 - .5 * Math.cos(2 * Math.PI * i / WIN));
const FFT = (() => { // 512点の基数2 FFT
  const N = NFFT, cs = new Float32Array(N / 2), sn = new Float32Array(N / 2), rev = new Uint16Array(N);
  for (let i = 0; i < N / 2; i++) { cs[i] = Math.cos(2 * Math.PI * i / N); sn[i] = Math.sin(2 * Math.PI * i / N); }
  for (let i = 0, b = Math.log2(N); i < N; i++) { let r = 0; for (let j = 0; j < b; j++) if (i >> j & 1) r |= 1 << (b - 1 - j); rev[i] = r; }
  const re = new Float32Array(N), im = new Float32Array(N);
  return (x, at) => {
    re.fill(0); im.fill(0);
    for (let i = 0; i < WIN; i++) re[rev[i]] = (x[at + i] || 0) * HANN[i];
    for (let s = 2; s <= N; s <<= 1) for (let i = 0, h = s >> 1, st = N / s; i < N; i += s) for (let j = 0; j < h; j++) {
      const c = cs[j * st], d = -sn[j * st], a = i + j, b = a + h, tr = re[b] * c - im[b] * d, ti = re[b] * d + im[b] * c;
      re[b] = re[a] - tr; im[b] = im[a] - ti; re[a] += tr; im[a] += ti;
    }
    return [re, im];
  };
})();
// x の at から1枠ぶんの log-mel 64個
function melFrame(x, at) {
  const [re, im] = FFT(x, at), o = new Float32Array(NMEL);
  for (let m = 0; m < NMEL; m++) { const w = MelFB[m]; let s = 0; for (let i = 0; i < w.length; i += 2) s += w[i + 1] * Math.hypot(re[w[i]], im[w[i]]); o[m] = Math.log(s + .001); }
  return o;
}

/* ===== tone.js ===== */
// 鈴のような「決まった高さがいくつも同時に鳴り、しばらく続く音」を、まわりがうるさくても聞き取る。
// 全体の音量ではなく、高さの組み合わせ（しるし）を見る。騒音はいろいろな高さに散らばるので、しるしの所だけを見れば鈴が浮かび上がる
const TN = 1024, TH = 256, TB = 500, TLO = 45; // 64ms の窓を 16ms ごと。約 0.7〜7.8kHz を見る
const TFT = (() => { const N = TN, c = new Float32Array(N / 2), s = new Float32Array(N / 2), rv = new Uint16Array(N), w = new Float32Array(N), re = new Float32Array(N), im = new Float32Array(N); for (let i = 0; i < N / 2; i++) { c[i] = Math.cos(2 * Math.PI * i / N); s[i] = Math.sin(2 * Math.PI * i / N); } for (let i = 0; i < N; i++) { w[i] = .5 - .5 * Math.cos(2 * Math.PI * i / N); let r = 0; for (let j = 0; j < 10; j++) if (i >> j & 1) r |= 512 >> j; rv[i] = r; }
  return x => { for (let i = 0; i < N; i++) { re[rv[i]] = x[i] * w[i]; im[i] = 0; } for (let z = 2; z <= N; z <<= 1) for (let i = 0, h = z >> 1, st = N / z; i < N; i += z) for (let j = 0; j < h; j++) { const C = c[j * st], S = -s[j * st], a = i + j, b = a + h, p = re[b] * C - im[b] * S, q = re[b] * S + im[b] * C; re[b] = re[a] - p; im[b] = im[a] - q; re[a] += p; im[a] += q; } const o = new Float32Array(TB); for (let i = 0; i < TB; i++) o[i] = Math.hypot(re[i], im[i]) / 256; return o; }; })();
class Tones {
  constructor() { Object.assign(this, { x: new Float32Array(TN), y: new Float32Array(TN), n: 0, fill: 0, S: [], R: [], base: new Float32Array(TB), seen: 0, models: new Map(), noise: new Map(), learn: false, still: [], cand: null, last: -99, onTone: null, onHit: null }); }
  push(v, ref) { // 1標本ずつ。TH ごとに1コマ
    const i = TN - TH + this.fill; this.x[i] = v; this.y[i] = ref; if (ref > 1e-4 || ref < -1e-4) this.sound = this.n; this.n++; if (++this.fill < TH) return false; this.fill = 0; const A = TFT(this.x), q = this.n - (this.sound ?? -1e9) < TN ? TFT(this.y) : null; this.x.copyWithin(0, TH); this.y.copyWithin(0, TH); this.S.push(A); this.R.push(q); if (this.S.length > 48) { this.S.shift(); this.R.shift(); } return true;
  }
  frame(leak) { // leak：自分の出した音が、差し引いたあとにどれだけ残るか
    const { S, base } = this, L = S.length, A = S[L - 1], t = ++this.seen, a = Math.max(.01, 1 / t); if (L < 12) { for (let b = 0; b < TB; b++) base[b] += (A[b] - base[b]) * a; return; }
    const P = new Float32Array(TB); for (let j = L - 11; j < L - 5; j++) for (let b = 0; b < TB; b++) P[b] += S[j][b] / 6; const cum = new Float32Array(TB + 1); for (let b = 0; b < TB; b++) cum[b + 1] = cum[b] + A[b];
    const F = new Float32Array(TB), rf = leak > 0 ? this.R.slice(-26).filter(Boolean) : []; for (let b = TLO; b < TB; b++) { const l = (cum[b - 4] - cum[Math.max(0, b - 16)]) / 12, r = b + 17 <= TB ? (cum[b + 17] - cum[b + 5]) / 12 : l; F[b] = Math.max(1.25 * Math.min(l, r), 1.25 * base[b], .00035); } // まわりの高さの強さと、ふだんのその高さの強さ
    if (rf.length) for (let b = TLO; b < TB; b++) { let m = 0; for (const q of rf) m = Math.max(m, q[b], q[b - 1]); F[b] = Math.max(F[b], m * leak); }
    for (let b = 0; b < TB; b++) base[b] += (Math.min(A[b], base[b] * 3 + 1e-4) - base[b]) * a; this.A = A; this.F = F; this.P = P; if (this.learn) { this.still.push({ A, F, P }); return; } this.fresh(A, F, P, t); for (const m of this.models.values()) this.track(m, A, F, P, t);
  }
  fresh(A, F, P, t) { // 覚えさせるとき：しるしを知らなくても、細くて続く高い音がいくつか同時に始まったら1回と数える
    const pk = []; for (let b = TLO + 1; b < TB - 1; b++) if (A[b] >= A[b - 1] && A[b] > A[b + 1] && A[b] > 2 * F[b] && A[b] > 2 * P[b]) pk.push(b); (this.pks = this.pks || []).push(pk); if (this.pks.length > 5) this.pks.shift();
    if (this.cand) { const c = this.cand; if (t - c.t < 13) return; this.cand = null; const T = this.signature(c.k, c.P, c.F); if (T) this.onTone?.({ start: this.n - (t - c.t) * TH - TH * 3 - TN / 2, tone: T }); return; }
    if (t - this.last < 14 || this.pks.length < 5) return; let sum = 0, cnt = 0; for (const b of pk) { let c = 0; for (let j = 0; j < 4; j++) if (this.pks[j].some(q => Math.abs(q - b) <= 1)) c++; if (c >= 3) { cnt++; sum += Math.min(2.5, Math.log(A[b] / F[b])); } }
    if (cnt >= 2 && sum > 2.4 || sum > 2.2) { this.last = t; this.cand = { t, k: this.S.length, P: this.S[Math.max(0, this.S.length - 9)].slice(), F: F.slice() }; for (let j = 10; j < 14 && this.S.length - j >= 0; j++) { const q = this.S[this.S.length - j]; for (let b = 0; b < TB; b++) this.cand.P[b] = Math.max(this.cand.P[b], q[b] * .8); } }
  }
  signature(k, P, F) { // 鳴り始めから約0.2秒ぶんを平らし、残った山を強い順に8つまで
    const Y = new Float32Array(TB), J = this.S.slice(-14, -2); for (const s of J) for (let b = 0; b < TB; b++) Y[b] += s[b] / J.length; return peaksOf(Y, P, F);
  }
  model(id, tones) { // 見本のしるしのうち、半分以上に共通する高さだけを残す（混ざった雑音の高さは消える）
    const T = tones.filter(Boolean); this.models.delete(id); if (T.length < Math.max(2, tones.length * .6) || T.filter(a => T.filter(b => b !== a && toneSim(a, b) > .28).length >= (T.length - 1) / 2).length < T.length * .7) return null; // 高さがそろわない見本からは、しるしを作らない
    const G = []; T.forEach((s, i) => s.forEach(([f, a]) => { let g = G.find(g => Math.abs(g.f - f) < tol(f)); if (!g) G.push(g = { f, n: 0, w: 0, at: new Set() }); g.f = (g.f * g.w + f * a) / (g.w + a); g.w += a; g.at.add(i); }));
    let p = G.filter(g => g.at.size >= Math.max(2, T.length * .5)).map(g => [g.f, g.w / T.length]).sort((a, b) => b[1] - a[1]).slice(0, 8); if (!p.length) return null; const all = T.reduce((s, t) => s + t.reduce((q, x) => q + x[1], 0), 0) / T.length, sum = p.reduce((s, x) => s + x[1], 0); if (sum / all < .45) return null; p = p.map(([f, w]) => [f, w / sum]);
    const m = { id, p, need: p.length > 1 ? 2 : 1, th: .5, hist: [], on: false, quiet: 0, lv: T.reduce((s, t) => s + (t.level || 0), 0) / T.length }; if (this.still.length) { // まわりの音だけのときに、しるしがどこまで見えてしまうか。それより高い所に合格の線を引く
      const h = this.still.map(q => this.see(m, q.A, q.F, q.P).s); let mx = 0; for (let i = 3; i < h.length; i++) mx = Math.max(mx, (h[i] + h[i - 1] + h[i - 2] + h[i - 3]) / 4); this.noise.set(id, mx); }
    m.th = clamp((this.noise.get(id) || 0) * 1.15, .5, .75); this.models.set(id, m); return m;
  }
  see(m, A, F, P, Q) { // いまの音に、しるしの高さがどれだけ「新しく」現れているか 0..1（Q：鳴る直前のしるしの所の強さ）
    let v = 0, c = 0, lv = 0, stay = 0; for (let i = 0; i < m.p.length; i++) { const [f, w] = m.p[i], b = Math.round(f), a = Math.max(A[b - 1] || 0, A[b], A[b + 1] || 0), fl = F[b], pv = Q ? Q[i] : Math.max(P[b - 1] || 0, P[b], P[b + 1] || 0), z = clamp(Math.log(a / Math.max(1.35 * fl, 1.2 * pv)) / 1.1); v += w * z; if (z > .3) c++; if (a > 1.7 * fl) stay += w; lv += a * a; }
    return { s: c >= m.need || m.p.length === 1 ? v : v * .4, lv, stay };
  }
  track(m, A, F, P, t) {
    const wait = m.wait, { s, lv, stay } = this.see(m, A, F, wait ? null : P, wait?.P);
    m.lvNow = Math.sqrt(lv); m.hist.push(s); if (m.hist.length > 40) m.hist.shift(); m.now = s;
    if (!wait && s > m.th * .7 && t - (m.fired ?? -99) > 5) m.wait = { t, P: m.p.map(([f]) => { const b = Math.round(f); return Math.max(P[b - 1] || 0, P[b], P[b + 1] || 0); }), v: 0, n: 0 };
    if (m.wait) { const w = m.wait; w.v += s; w.n++; if (w.n >= 4) { const q = w.v / w.n; m.q = q; if (q > m.th && [...this.models.values()].some(o => o !== m && t - (o.fired ?? -99) < 6 && o.q > q)) m.wait = null; else if (q > m.th) { m.fired = t; m.on = true; m.quiet = 0; m.wait = null; this.onHit?.({ type: 'on', id: m.id, level: m.lvNow, score: q, n: this.n }); } else if (w.n >= 7) m.wait = null; } }
    if (m.on) { m.quiet = stay > .35 ? 0 : m.quiet + 1; if (m.quiet > 10) { m.on = false; this.onHit?.({ type: 'off', id: m.id }); } else this.onHit?.({ type: 'hold', id: m.id, level: m.lvNow }); }
  }
  heard(id, sec) { const m = this.models.get(id); if (!m) return 1; return Math.max(0, ...m.hist.slice(-Math.ceil(sec * SR / TH))) / m.th; } // 直前 sec 秒に、しるしがどれだけ見えたか
}
const tol = f => Math.max(1.6, f * .008); // 同じ高さとみなす幅
function peaksOf(Y, P, F) { const o = []; let lv = 0; for (let b = TLO + 1; b < TB - 1; b++) if (Y[b] >= Y[b - 1] && Y[b] > Y[b + 1] && Y[b] > 1.7 * F[b] && Y[b] > 1.7 * P[b]) { const d = (Y[b + 1] - Y[b - 1]) / (2 * (2 * Y[b] - Y[b - 1] - Y[b + 1]) + 1e-9), e = Y[b] - F[b]; o.push([b + clamp(d, -.5, .5), e]); lv += Y[b] ** 2; } o.sort((a, b) => b[1] - a[1]); const q = o.slice(0, 10); if (!q.length) return null; const s = q.reduce((a, x) => a + Math.sqrt(x[1]), 0), T = q.map(([f, e]) => [f, Math.sqrt(e) / s]); T.level = Math.sqrt(lv); return T; }
function toneSim(a, b) { if (!a || !b) return 0; let s = 0; const used = new Set(); for (const [f, w] of a) { let j = -1, d = tol(f); b.forEach(([g], i) => { if (!used.has(i) && Math.abs(g - f) < d) { d = Math.abs(g - f); j = i; } }); if (j >= 0) { used.add(j); s += Math.min(w, b[j][1]); } } return s; } // 0..1 どれだけ同じ高さを共有するか

/* ===== eye.js ===== */
// 物を見分ける：1枚を 7×9 の升に分け、「何もない状態」に似ていない升だけを物とみなして見本と照合する。
// 物の位置や大きさが変わっても、少ない見本で見分けられるようにするため。
const GH = 7, GW = 9, CELL = GH * GW, DIM = 1280, EYE_W = 288, EYE_H = 224, PICK = 12;
function normCells(a) { // 升ごとに長さ1へ
  const o = new Float32Array(a.length);
  for (let c = 0; c < a.length; c += DIM) { let s = 1e-9; for (let i = 0; i < DIM; i++) s += a[c + i] * a[c + i]; s = 1 / Math.sqrt(s); for (let i = 0; i < DIM; i++) o[c + i] = a[c + i] * s; }
  return o;
}
const dotAt = (a, i, b, j) => { let s = 0; for (let k = 0; k < DIM; k++) s += a[i + k] * b[j + k]; return s; };
function maxSim(z, bank, skipFrom = -1, skipTo = -1) { // z の各升について、bank の中でいちばん似ている升との近さ
  const n = z.length / DIM, o = new Float32Array(n);
  for (let i = 0; i < n; i++) { let m = -1; for (let j = 0; j < bank.length; j += DIM) { if (j >= skipFrom && j < skipTo) continue; const s = dotAt(z, i * DIM, bank, j); if (s > m) m = s; } o[i] = m; }
  return o;
}
function poolFg(z, fg) { // 物らしい升だけの平均
  const o = new Float32Array(DIM); let n = 1e-9;
  for (let i = 0; i < fg.length; i++) { const w = Math.max(0, fg[i] - .15) ** 2 + 1e-6; for (let k = 0; k < DIM; k++) o[k] += z[i * DIM + k] * w; }
  for (let k = 0; k < DIM; k++) n += o[k] * o[k]; n = 1 / Math.sqrt(n); for (let k = 0; k < DIM; k++) o[k] *= n; return o;
}
const topMean = (a, k) => { const s = Float32Array.from(a).sort(); let t = 0; k = Math.min(k, s.length); for (let i = 0; i < k; i++) t += s[s.length - 1 - i]; return t / k; };
function eyeScore(simObj, simBg, poolSims) {
  const d = simObj.map((s, i) => s - simBg[i]), a = topMean(d, 4), g = topMean(poolSims, 3);
  return a + g * Math.min(1, Math.max(0, a / .15));
}
// 見本から照合表をつくる。none: 何もない状態の升 [Float32Array(CELL*DIM)…]  shots: 物の見本（同じ形）
async function buildObject(none, shots, pause = () => 0) { // pause: 画面を止めないための息継ぎ
  const F = CELL * DIM, bank = new Float32Array(none.length * F); none.forEach((n, i) => bank.set(n, i * F));
  const cells = new Float32Array(shots.length * PICK * DIM), pools = new Float32Array(shots.length * DIM), bgs = [];
  for (const [i, z] of shots.entries()) {
    await pause(); const bg = maxSim(z, bank), fg = bg.map(v => 1 - v); bgs.push(bg);
    [...fg.keys()].sort((p, q) => fg[q] - fg[p]).slice(0, PICK).forEach((c, j) => cells.set(z.subarray(c * DIM, (c + 1) * DIM), (i * PICK + j) * DIM));
    pools.set(poolFg(z, fg), i * DIM);
  }
  // 目盛り合わせ：見本どうしの近さを1、何もない状態を0にする
  const P = PICK * DIM; let hi = 0, lo = 0;
  for (const [i, z] of shots.entries()) {
    await pause(); const so = maxSim(z, cells, i * P, (i + 1) * P), ps = []; for (let j = 0; j < shots.length; j++) if (j !== i) ps.push(dotAt(pools, i * DIM, pools, j * DIM));
    hi += (shots.length > 1 ? eyeScore(so, bgs[i], ps) : 1.2) / shots.length;
  }
  const T = none.map((_, i) => i).filter(i => i % Math.ceil(none.length / 4) === 0);
  for (const i of T) {
    await pause();
    const z = none[i], bg = maxSim(z, bank, i * F, (i + 1) * F), so = maxSim(z, cells), pz = poolFg(z, bg.map(v => 1 - v)), ps = [];
    for (let j = 0; j < shots.length; j++) ps.push(dotAt(pz, 0, pools, j * DIM)); lo += eyeScore(so, bg, ps) / T.length;
  }
  return { cells, pools, n: shots.length, hi, lo: Math.max(0, lo) };
}
// 動きの速さ（画面の幅／秒）。明暗差の大小に左右されないよう、画像の傾きで割って求める。
// 物の見分けと同じ 9×7 の升ごとに集計し、あとで「その物がいる升」だけを足し合わせられるようにする
function makeSpeed(w = 72, h = 56) {
  let prev = null, pt = 0;
  return (rgba, t) => {
    const g = new Float32Array(w * h), b = new Float32Array(w * h);
    for (let i = 0; i < g.length; i++) g[i] = rgba[i * 4] * .3 + rgba[i * 4 + 1] * .59 + rgba[i * 4 + 2] * .11;
    for (let y = 1; y < h - 1; y++) for (let x = 1; x < w - 1; x++) { const i = y * w + x; b[i] = (g[i] * 4 + (g[i - 1] + g[i + 1] + g[i - w] + g[i + w]) * 2 + g[i - w - 1] + g[i - w + 1] + g[i + w - 1] + g[i + w + 1]) / 16; }
    if (prev && t - pt < .25) { let same = true; for (let i = 0; i < b.length && same; i++) same = b[i] === prev[i]; if (same) return null; } // カメラの新しいコマがまだ来ていない
    const num = new Float32Array(CELL), den = new Float32Array(CELL), cnt = new Float32Array(CELL), dt = t - pt, cw = w / GW, chh = h / GH;
    if (prev && dt > 0 && dt < .5) {
      let mean = 0; for (let i = 0; i < b.length; i++) mean += b[i] - prev[i]; mean /= b.length; // 露出の自動調整ぶんを引く
      for (let y = 2; y < h - 2; y++) for (let x = 2; x < w - 2; x++) {
        const i = y * w + x, d = Math.abs(b[i] - prev[i] - mean); if (d < 5) continue;
        const gx = (b[i + 1] - b[i - 1]) / 2, gy = (b[i + w] - b[i - w]) / 2, m = Math.hypot(gx, gy), c = Math.floor(y / chh) * GW + Math.floor(x / cw); num[c] += d * Math.max(m, 2); den[c] += m * m + 12; cnt[c]++;
      }
    }
    prev = b; pt = t; return { t, num, den, cnt, k: dt > 0 && dt < .5 ? 1 / w / dt : 0 };
  };
}
function speedIn(f, zone) { // zone：升ごとの真偽（省くと画面全体）
  let a = 0, b = 0, n = 0; for (let c = 0; c < CELL; c++) if (!zone || zone[c]) { a += f.num[c]; b += f.den[c]; n += f.cnt[c]; } if (n <= (zone ? 6 : 12)) return 0;
  // 1コマで大きく動くほど小さめに出る癖があるので、いったん実際の移動量に直し、毎秒30コマで見たときの値にそろえる（遅いPCや暗い部屋でも、振る強さが同じに出るように）
  const m = Math.min(2.05, a / b), x = m / (.812 - .347 * m) * f.k * 72 / 30; return .812 * x / (1 + .347 * x) * 30 / 72;
}
// 物ごとの居場所：それぞれの見本に似ている升を取り合う。ほかの物と隣り合う升は、相手の動きが混ざるので使わない。 maps {id: 升ごとの似ぐあい}
function zonesOf(maps, grow = 0) {
  const ids = Object.keys(maps), core = {}, Z = {}; for (const id of ids) { const m = maps[id], top = Math.max(...m); core[id] = Uint8Array.from(m, v => v > Math.max(.06, top * .5) ? 1 : 0); }
  for (let c = 0; c < CELL; c++) { let b = null; for (const id of ids) if (core[id][c] && (!b || maps[id][c] > maps[b][c])) b = id; for (const id of ids) if (id !== b) core[id][c] = 0; }
  const near = (m, c, d) => { const x = c % GW, y = (c - x) / GW; for (let j = Math.max(0, y - d); j <= Math.min(GH - 1, y + d); j++) for (let i = Math.max(0, x - d); i <= Math.min(GW - 1, x + d); i++) if (m[j * GW + i]) return true; return false; };
  for (const id of ids) {
    const mine = Uint8Array.from(core[id], (v, c) => v || grow && near(core[id], c, grow) ? 1 : 0), rest = ids.filter(o => o !== id), pure = mine.map((v, c) => v && !rest.some(o => near(core[o], c, 1)) ? 1 : 0);
    Z[id] = pure.reduce((a, v) => a + v, 0) >= 2 ? pure : mine.map((v, c) => v && !rest.some(o => core[o][c]) ? 1 : 0);
  } return Z;
}

/* ===== motion.js ===== */
// 動き方：1つのオノマトペにつき1つの「動きの式」を持ち、映像の形と音程・音色の両方を同じ式で動かす。
//   power 0..1 … カードの「つよさ」   speed 0..1 … カードの「はやさ」   hit 0..1 … きっかけの強さ
const mix = (a, b, x) => a + (b - a) * x, clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x)), smooth = x => { x = clamp(x); return x * x * (3 - 2 * x); };
const TAIL = speed => mix(4, .5, speed); // 余韻（秒）。遅いほど長く残る

// ぽよん：着地してつぶれ（マイナス）、はね返って伸び（プラス）、揺れながら落ち着く
const poyonHz = speed => 2.3 * 2 ** (speed * 1.5);
function bounce(t, speed) { const f = poyonHz(speed); return t < 0 ? 0 : -Math.sin(2 * Math.PI * f * t) * Math.exp(-t * f / 1.15); }
const poyonLen = speed => 5 / poyonHz(speed);
// とろり：なめらかに下がっていく 0→1
const torori = (t, speed) => smooth(t / mix(4.5, 1.3, speed));
// すーっ：静かに現れる 0→1
const suuRise = speed => mix(2.4, .5, speed);
const suu = (t, speed) => smooth(t / suuRise(speed));

const MOVES = {
  poyon: { name: 'ぽよん', fit: 'contain' },
  torori: { name: 'とろり', fit: 'cover' },
  suu: { name: 'すーっ', fit: 'cover' },
};

/* ---------- 音 ---------- */
// 短い素材を、いちばん響いているところを継ぎ足して伸ばす（音程が揺れる時間をつくるため）
function sustain(ctx, buf, want) {
  const sr = buf.sampleRate, n0 = buf.length, N = Math.ceil(want * sr); if (n0 >= N) return buf;
  const src = buf.getChannelData(0), ch = buf.numberOfChannels > 1 ? buf.getChannelData(1) : null, x = new Float32Array(n0);
  for (let i = 0; i < n0; i++) x[i] = ch ? (src[i] + ch[i]) / 2 : src[i];
  const G = Math.min(Math.round(.09 * sr), n0 >> 1) & ~1, H = G >> 1; if (G < 64) return buf;
  // 立ち上がりのすぐ後の、大きくて安定した区間を探す
  let best = 0, at = 0; const st = Math.max(1, H >> 1);
  for (let i = 0; i + G <= n0; i += st) { let e = 0; for (let j = i; j < i + G; j += 4) e += x[j] * x[j]; if (e > best * 1.0001) { best = e; at = i; } }
  const from = Math.min(at + (H >> 1), n0 - G - 1), room = Math.min(Math.round(.12 * sr), n0 - G - from - 1);
  const ref = Math.sqrt(best / (G / 4)) + 1e-6, y = new Float32Array(N), w = new Float32Array(G);
  for (let i = 0; i < G; i++) w[i] = .5 - .5 * Math.cos(2 * Math.PI * i / G);
  const head = from + H; for (let i = 0; i < head; i++) y[i] = x[i];
  for (let i = 0; i < H; i++) y[from + H + i] = x[from + H + i] * w[H + i];
  let prev = from, flip = 0;
  for (let p = from + H; p < N; p += H) { // 直前のつづきと波形が合う場所を選んで重ねる（音程が保たれる）
    let bi = from, bc = -1e9; const want0 = prev + H, L = H, stp = Math.max(2, L >> 7), step = Math.max(1, Math.round(sr / 12000));
    const jig = room > 400 ? ((flip = (flip * 7 + 3) % 11) / 11) * room * .5 : 0;
    for (let c = from; c <= from + Math.max(0, room); c += step) {
      let s = 0, e = 1e-6; for (let j = 0; j < L; j += stp) { const a = x[want0 + j] || 0, b = x[c + j]; s += a * b; e += b * b; }
      const v = s / Math.sqrt(e) - Math.abs(c - from - jig) / room * .02 * ref; if (v > bc) { bc = v; bi = c; }
    }
    let e = 0; for (let j = 0; j < G; j += 4) e += x[bi + j] ** 2; const g = Math.min(4, ref / (Math.sqrt(e / (G / 4)) + 1e-6));
    for (let j = 0; j < G && p + j < N; j++) y[p + j] += x[bi + j] * w[j] * g;
    prev = bi;
  }
  const out = ctx.createBuffer(1, N, sr); out.copyToChannel(y, 0); return out;
}
function makeRoom(ctx, sec = 3.2) { // すーっ の余韻用の響き
  const sr = ctx.sampleRate, n = Math.round(sec * sr), b = ctx.createBuffer(2, n, sr); let seed = 7;
  for (let c = 0; c < 2; c++) { const d = b.getChannelData(c); let lp = 0; for (let i = 0; i < n; i++) { const t = i / sr; seed = (seed * 16807) % 2147483647; const r = seed / 1073741824 - 1; const k = mix(.7, .12, t / sec); lp += (r - lp) * k; d[i] = lp * Math.exp(-3.2 * t / sec * 1.6) * Math.min(1, t / .03); } }
  return b;
}
const curve = (dur, f, hz = 250) => { const n = Math.max(2, Math.ceil(dur * hz)); return Float32Array.from({ length: n }, (_, i) => f(i / (n - 1) * dur)); };
// 1回ぶんの音を鳴らす。戻り値 {off(when), push(hit), kill()}
function playMove(ctx, out, room, buf, move, at, { power, speed, hit, again, own }) {
  if (buf.by) { const q = playScript(buf, { ctx, out, at, hit }); if (q.off) return q; buf = q; } // スクリプトの音：波形ならふつうの素材として続ける。その場で鳴らすものは、ここで終わり
  if (move === 'own') return playOwn(ctx, out, buf, own, at, { power, speed, hit });
  if (isNew(move)) return playNew(ctx, out, buf, move, at, { power, speed, hit, again });
  const p = clamp(power), loud = mix(.35, 1, hit), src = ctx.createBufferSource(), g = ctx.createGain(), k = ctx.createGain(), lp = ctx.createBiquadFilter(), eq = ctx.createBiquadFilter();
  lp.type = 'lowpass'; lp.Q.value = .8; eq.type = 'peaking'; eq.Q.value = 2.5; src.connect(eq).connect(lp).connect(g).connect(k).connect(out); // g：決まった形の音量変化だけ　k：あとからの強弱・止める操作だけ（同じ所に重ねて予約するとエラーになるため分ける）
  const drive = clamp(p * mix(.6, 1.15, hit)); let ended = false, end = Infinity;
  const stop = t => { if (t < end) { end = t; try { src.stop(t); } catch (e) { } } };
  if (move === 'poyon') {
    const L = poyonLen(speed), short = buf.duration < .9, b = short ? sustain(ctx, buf, L * 1.6 + .2) : buf, semi = mix(2, 11, drive), f = poyonHz(speed); src.buffer = b;
    src.playbackRate.setValueCurveAtTime(curve(L, t => 2 ** (semi * bounce(t, speed) / 12)), at, L);
    lp.frequency.setValueCurveAtTime(curve(L, t => mix(5200, short ? 900 : 5200, smooth((t * f - .9) / 2.2)) * 2 ** (bounce(t, speed) * 1.3 * drive)), at, L); // 最後は「ん」とこもる
    eq.gain.value = 7 * p; eq.frequency.setValueCurveAtTime(curve(L, t => 750 * 2 ** (1.5 * Math.exp(-(((t * f - .42) / .22) ** 2)))), at, L); // 「よ」の口の形
    if (short) g.gain.setValueCurveAtTime(curve(L, t => loud * Math.min(1, t / .004) * Math.exp(-t * f / 1.5) * (1 + .45 * bounce(t, speed)) * smooth((L - t) / (L * .25))), at, L);
    else { g.gain.setValueAtTime(loud, at); }
    src.start(at); stop(at + (short ? L : Math.min(12, b.duration * 1.3 + .1)));
    return { oneShot: true, off() { }, push() { }, kill(t) { k.gain.setTargetAtTime(0, t, .03); stop(t + .2); } };
  }
  const T = TAIL(speed), long = 12, isT = move === 'torori', D = isT ? mix(4.5, 1.3, speed) : suuRise(speed);
  const b = buf.duration < 2.5 ? sustain(ctx, buf, 4) : buf; src.buffer = b; src.loop = true;
  if (b !== buf) { src.loopStart = Math.min(1, b.duration * .3); src.loopEnd = b.duration - .05; }
  let lvl = loud;
  if (isT) {
    const semi = mix(3, 14, drive);
    src.playbackRate.setValueCurveAtTime(curve(D, t => 2 ** ((1 - semi * torori(t, speed) + .35 * p * Math.sin(5 * t)) / 12)), at, D);
    lp.frequency.setValueCurveAtTime(curve(D, t => 6000 * 2 ** (-3.2 * drive * torori(t, speed))), at, D); lp.Q.value = 2.2;
    g.gain.setValueAtTime(0, at); g.gain.linearRampToValueAtTime(lvl, at + .03);
  } else {
    eq.type = 'highpass'; eq.Q.value = .5; eq.frequency.value = mix(60, 420, p); lp.frequency.value = 9000;
    const wet = ctx.createGain(), cv = ctx.createConvolver(); cv.buffer = room; wet.gain.value = mix(.25, 1.1, p); k.connect(cv).connect(wet).connect(out);
    src.playbackRate.setValueCurveAtTime(curve(D * 2, t => 2 ** (-1.2 * p * (1 - suu(t / 2, speed)) / 12)), at, D * 2); lvl *= mix(1, .6, p);
    g.gain.setValueCurveAtTime(curve(D, t => lvl * suu(t, speed)), at, D);
  }
  src.start(at);
  return {
    off(t) { if (ended) return; ended = true; t = Math.max(t, at + (isT ? D : D * 1.05)); k.gain.setTargetAtTime(0, t, T / 3.5); stop(t + T * 1.6); },
    push(h) { if (!ended && ctx.currentTime > at + D) k.gain.setTargetAtTime(mix(.45, 1.1, h), ctx.currentTime, .12); },
    kill(t) { ended = true; k.gain.setTargetAtTime(0, t, .05); stop(t + .4); },
  };
}

/* ===== moves.js ===== */
// 動き方（追加の6つ）。motion.js と同じ考えで、動き方ごとに1つの式を持ち、絵と音の両方を同じ式で動かす。
// 時刻 t はどれも「反応した瞬間」からの秒数
Object.assign(MOVES, {
  furu: { name: 'ふるふる' }, kira: { name: 'きらきら' }, zara: { name: 'ざらざら' }, fuwa: { name: 'ふわふわ' }, bara: { name: 'ばらばら' }, none: { name: 'エフェクトなし' },
});
const isNew = m => m !== 'poyon' && m !== 'torori' && m !== 'suu';
const rnd = (i, k = 0) => { const s = Math.sin(i * 127.1 + k * 311.7 + 74.7) * 43758.5453; return s - Math.floor(s); };

// ふるふる：小刻みな震え。はじめに大きく震え、反応している間は半分くらいの幅で続く
const furuHz = speed => 6 * 2 ** (speed * 1.1), furuAmp = t => t < 0 ? 0 : .5 + .5 * Math.exp(-t * 1.6);
// ふわふわ：ゆっくりした息づかい 0→1→0。1のとき、いちばんぼけて、いちばんこもる
const fuwaHz = speed => mix(.16, .55, speed), fuwa = (t, speed) => .5 - .5 * Math.cos(2 * Math.PI * fuwaHz(speed) * t), fuwaRise = speed => mix(1.1, .25, speed);
// ざらざら：「じゃりっ、じゃりっ」と不規則に波打つ荒れ方 .4〜1。くり返しの長さは約4秒
const zaraHz = speed => mix(3, 9, speed), zaraN = speed => Math.floor(4 * zaraHz(speed));
function zara(t, speed) { const x = Math.max(0, t) * zaraHz(speed), n = zaraN(speed), i = Math.floor(x), v = k => k % n === 0 ? 1 : rnd(k % n, 3); return .4 + .6 * mix(v(i), v(i + 1), smooth(x - i)); }
// ばらばら：12回の刻みで1めぐり。刻みごとに、かけらが順に飛び散り、めぐりの終わりで元に戻る
const CHOPS = 12, baraHz = speed => 4.5 * 2 ** (speed * 1.5);
// きらきら：光の粒1つにつき、高い音が1つ。上にある粒ほど高い音。反応した瞬間に散る粒と、続いている間ぽつぽつ光る粒がある
const KIRA_P = 3, KIRA_NOTES = [0, 2, 4, 7, 9, 12, 14, 16, 19, 21];
const kiraN = speed => Math.round(mix(12, 42, speed));
function sparks(speed) { // {t:生まれる時刻, x,y:-1..1 の向き, size, hz, loop}
  const o = [], n = kiraN(speed), add = (i, t, loop) => { const y = rnd(i, 1) * 2 - 1, a = rnd(i, 2) * 2 - 1; o.push({ t, loop, x: a, y, size: .45 + .55 * rnd(i, 4), life: mix(1.5, .8, speed) * (.7 + .5 * rnd(i, 5)), hz: 1568 * 2 ** (KIRA_NOTES[Math.min(9, Math.floor((y + 1) * 5))] / 12) }); };
  for (let i = 0; i < 18; i++) add(i, i * .018, false); for (let i = 0; i < n; i++) add(i + 40, .35 + (i + .8 * rnd(i, 6)) / n * KIRA_P, true); return o;
}
// 絵がどれだけの時間、最低でも出ているか（一瞬の音でも見せるため）
function minShow(c, pic, snd) { const s = c.speed; return { furu: mix(1.8, .8, s), kira: mix(2.6, 1.3, s), zara: mix(1.6, .8, s), fuwa: mix(3.6, 1.6, s), bara: (CHOPS - 1) / baraHz(s), own: c.move === 'own' ? ownShow(c, s) : 0, none: clamp(Math.max(pic?.video && isFinite(pic.el.duration) ? pic.el.duration : 0, snd ? snd.duration : 0, 1), 0, 12) }[c.move]; }
const tailOf = c => c.move === 'none' ? .5 : TAIL(c.speed);

/* ---------- 音 ---------- */
const memo = new WeakMap(); function keep(o, key, make) { let m = memo.get(o); if (!m) memo.set(o, m = new Map()); if (!m.has(key)) { if (m.size > 24) m.delete(m.keys().next().value); m.set(key, make()); } return m.get(key); }
const CR = 22050; // 揺れの形は、短い波形を繰り返し流して作る（長く続いても、絵とずれない）
function wave(ctx, key, sec, f) { return keep(ctx, key, () => { const n = Math.max(2, Math.round(sec * CR)), b = ctx.createBuffer(1, n, CR), x = b.getChannelData(0); for (let i = 0; i < n; i++) x[i] = f(i / n * sec, i); b.copyToChannel(Float32Array.from(x), 0); return b; }); }
const monoOf = buf => keep(buf, 'mono', () => { const a = buf.getChannelData(0), b = buf.numberOfChannels > 1 ? buf.getChannelData(1) : null; return b ? Float32Array.from(a, (v, i) => (v + b[i]) / 2) : a; });
const pitchiness = buf => keep(buf, 'hz', () => { const x = monoOf(buf); let c = 0, e = 0; for (let i = 1; i < x.length; i++) { const w = Math.abs(x[i]) + Math.abs(x[i - 1]); e += w; if (x[i] > 0 !== x[i - 1] > 0) c += w; } return e ? clamp(c / e * buf.sampleRate / 2, 80, 8000) : 400; }); // 音の明るさのめやす（Hz）
const longer = (ctx, buf) => buf.duration < 2.5 ? keep(buf, 'long', () => sustain(ctx, buf, 4)) : buf;
function chopped(ctx, buf, power, speed) { // 素材を細かく刻み、並びを少し入れ替える。強いほど大きく入れ替わり、すき間も広い
  const pw = Math.round(power * 10) / 10; return keep(buf, `chop${pw}/${speed}`, () => {
    const src = longer(ctx, buf), x = monoOf(src), sr = src.sampleRate, st = Math.round(sr / baraHz(speed)), turns = Math.max(1, Math.round(Math.min(12, buf.duration) * baraHz(speed) / CHOPS)), n = turns * CHOPS, y = new Float32Array(n * st), len = Math.round(st * mix(.78, .42, pw)), ed = Math.round(sr * .004), at0 = buf.duration < 2.5 ? Math.round(sr * Math.min(.5, buf.duration * .3)) : 0;
    let e0 = 0; for (let i = 0; i < len; i++) e0 += (x[i] || 0) ** 2; e0 = Math.sqrt(e0 / len) + .02;
    for (let c = 0; c < n; c++) {
      let from = c === 0 ? 0 : c * st + Math.round((rnd(c, 7) - .5) * pw * .8 * sr); if (buf.duration < 2.5 && c) from = at0 + Math.floor(rnd(c, 8) * Math.max(1, x.length - at0 - len - 1)); from = clamp(Math.floor(from), 0, Math.max(0, x.length - len - 1));
      const rev = rnd(c, 9) < pw * .35 && c > 0, g = c % CHOPS === 0 ? 1.15 : .75 + .35 * rnd(c, 10); for (let i = 0; i < len; i++) y[c * st + i] = (x[from + (rev ? len - 1 - i : i)] || 0) * g * Math.min(1, (c ? i / ed : i / 20 + .05), (len - i) / (ed * 3));
    }
    const o = ctx.createBuffer(1, y.length, sr); o.copyToChannel(y, 0); return o;
  });
}
function chimes(ctx, speed, loop) { // きらきらの高い音だけを並べたもの
  return keep(ctx, `chime${loop}/${speed}`, () => {
    const sr = ctx.sampleRate, n = Math.round((loop ? KIRA_P : 1.6) * sr), x = new Float32Array(n);
    for (const s of sparks(speed)) if (s.loop === loop) { const at = Math.round((loop ? s.t - .35 : s.t) * sr), d = .1 + .22 * s.life, L = Math.round(d * 5 * sr); for (const [m, a, q] of [[1, 1, 1], [2.76, .38, .5], [5.4, .12, .25]]) { if (s.hz * m > sr * .45) continue; const w = 2 * Math.PI * s.hz * m / sr; for (let i = 0; i < L; i++) { const j = at + i; if (!loop && j >= n) break; x[j % n] += Math.sin(w * i) * a * s.size * Math.min(1, i / (sr * .002)) * Math.exp(-i / sr / (d * q)); } } }
    const g = .13; for (let i = 0; i < n; i++) x[i] *= g * (loop ? 1 : Math.min(1, (n - i) / (sr * .1))); const b = ctx.createBuffer(1, n, sr); b.copyToChannel(x, 0); return b;
  });
}
const level = (buf, cv) => { const x = monoOf(buf); let a = 1e-6, b = 1e-6; for (let i = 0; i < x.length; i += 7) { const y = cv[clamp(Math.round((x[i] + 1) * 512), 0, 1024)]; a += x[i] * x[i]; b += y * y; } return Math.min(1, 1.5 * Math.sqrt(a / b)); }; // 荒らしても、もとの素材と同じくらいの大きさに聞こえるように
const gritty = p => Float32Array.from({ length: 1025 }, (_, i) => { const x = i / 512 - 1, k = 1 + p * 7, s = mix(40, 7, p), y = Math.tanh(x * k) / Math.tanh(k); return mix(y, Math.round(y * s) / s, .75); });

function playNew(ctx, out, buf, move, at, { power, speed, hit, again }) {
  const p = clamp(power), loud = move === 'none' ? .85 * (again ? mix(.35, 1, hit) : 1) : mix(.35, 1, hit), drive = clamp(p * mix(.6, 1.15, hit)), subs = [], g = ctx.createGain(), k = ctx.createGain(), src = ctx.createBufferSource(); g.connect(k).connect(out); // g：決まった形　k：あとからの操作だけ
  const lfo = (b, param, depth) => { const s = ctx.createBufferSource(), d = ctx.createGain(); s.buffer = b; s.loop = true; d.gain.value = depth; s.connect(d).connect(param); s.start(at); subs.push(s); return d.gain; };
  const play = (b, loop, to) => { src.buffer = b; src.loop = !!loop; if (loop && b !== buf && loop !== 'all') { src.loopStart = Math.min(1, b.duration * .3); src.loopEnd = b.duration - .05; } subs.push(src); src.connect(to); };
  const rise = sec => { g.gain.setValueAtTime(0, at); g.gain.linearRampToValueAtTime(loud, at + sec); };
  let hold = .05, T = TAIL(speed), over = Infinity;
  if (move === 'none') { // 素材をそのまま、はじめから終わりまで1回
    play(buf, false, g); g.gain.setValueAtTime(loud, at); hold = Math.min(12, buf.duration); T = .5; over = at + buf.duration;
  } else if (move === 'furu') {
    const f = furuHz(speed), sin = wave(ctx, 'sin' + f, 1 / f, t => Math.sin(2 * Math.PI * f * t)), am = ctx.createGain(), dep = mix(.25, .8, drive); play(longer(ctx, buf), true, am); am.connect(g); am.gain.value = 1 - dep / 2;
    const a = lfo(sin, src.playbackRate, 0), b = lfo(sin, am.gain, 0), vib = 2 ** (mix(.35, 2.2, drive) / 12) - 1; // 震えの幅 furuAmp(t) と同じ減り方
    for (const [q, d] of [[a, vib], [b, dep / 2]]) { q.setValueAtTime(d, at); q.setTargetAtTime(d * .5, at, 1 / 1.6); } rise(.006); hold = mix(.9, .4, speed);
  } else if (move === 'kira') {
    const hp = ctx.createBiquadFilter(); hp.type = 'highshelf'; hp.frequency.value = 2600; hp.gain.value = 9 * p; play(longer(ctx, buf), true, hp); hp.connect(g); rise(.004);
    const w = ctx.createGain(); w.gain.value = mix(.25, 1, drive); w.connect(g); const a = ctx.createBufferSource(), b = ctx.createBufferSource(); a.buffer = chimes(ctx, speed, false); b.buffer = chimes(ctx, speed, true); b.loop = true; a.connect(w); b.connect(w); a.start(at); b.start(at + .35); subs.push(a, b); hold = mix(.8, .35, speed);
  } else if (move === 'zara') {
    const n = zaraN(speed), sec = n / zaraHz(speed), sh = ctx.createWaveShaper(), am = ctx.createGain(), hp = ctx.createBiquadFilter(), f = mix(38, 95, speed); sh.curve = gritty(drive); hp.type = 'highpass'; hp.frequency.value = 90; play(longer(ctx, buf), true, sh); sh.connect(am).connect(hp).connect(g);
    // 1秒に数十回の不規則な音量の荒れ（耳が「ざらつき」と感じる速さ）を、絵の荒れ方 zara(t) で強める
    const rough = wave(ctx, 'rough' + speed, sec, t => { const i = Math.floor(t * f), v = rnd(i, 11), q = t * f - i; return -zara(t, speed) * (q < .55 ? 0 : 1) * (.55 + .45 * v); }), dust = wave(ctx, 'dust' + speed, sec, (t, i) => { const v = rnd(i, 12); return (v > .93 ? (v - .965) * 26 : 0) * zara(t, speed); });
    const lv = level(buf, sh.curve); am.gain.value = lv; lfo(rough, am.gain, lv * mix(.45, .97, drive)); const dg = ctx.createGain(), d = ctx.createBufferSource(), bp = ctx.createBiquadFilter(); bp.type = 'bandpass'; bp.frequency.value = 3400; bp.Q.value = .6; d.buffer = dust; d.loop = true; dg.gain.value = mix(.03, .28, drive); d.connect(bp).connect(dg).connect(g); d.start(at); subs.push(d); rise(.004); hold = mix(.8, .35, speed);
  } else if (move === 'fuwa') {
    const f = fuwaHz(speed), br = wave(ctx, 'fuwa' + f, 1 / f, t => fuwa(t, speed)), dr = wave(ctx, 'fuwas' + f, 1 / f, t => Math.sin(2 * Math.PI * f * t)), a = ctx.createBiquadFilter(), b = ctx.createBiquadFilter(), base = clamp(pitchiness(buf) * mix(4, 2.2, p), 300, 7000);
    for (const q of [a, b]) { q.type = 'lowpass'; q.frequency.value = base; q.Q.value = .5; lfo(br, q.detune, -mix(400, 1100, drive)); } play(longer(ctx, buf), true, a); a.connect(b).connect(g); lfo(dr, src.playbackRate, -mix(.006, .03, p)); // こもる深さと、ただようような小さな音程の揺れ
    const up = fuwaRise(speed), loudUp = mix(1.2, 1.9, p); g.gain.setValueCurveAtTime(curve(up, t => loud * loudUp * smooth(t / up)), at, up); hold = up * 1.2;
  } else { // bara
    const b = chopped(ctx, buf, drive, speed); play(b, 'all', g); g.gain.setValueAtTime(loud, at); hold = (CHOPS - 1) / baraHz(speed); T = Math.min(T, 2.5);
  }
  src.start(at); let ended = false, end = over; const stop = t => { if (t < end || end === over) { end = Math.min(end, t); for (const s of subs) try { s.stop(t); } catch (e) { } } };
  return {
    off(t) { if (ended) return; ended = true; t = Math.max(t, at + hold); if (t < over) { k.gain.setTargetAtTime(0, t, T / 3.5); stop(t + T * 1.6); } },
    push(h) { if (!ended && move !== 'none' && ctx.currentTime > at + hold) k.gain.setTargetAtTime(mix(.45, 1.1, h), ctx.currentTime, .12); },
    kill(t) { ended = true; k.gain.setTargetAtTime(0, t, .04); stop(t + .3); },
  };
}

/* ---------- 絵 ---------- */
// 画面に出す1コマぶんの状態。c: カード  t: 最後に反応してからの秒数  hit: いまの強さ
function pose(c, t, hit) {
  const s = c.speed, P = clamp(c.power * mix(.6, 1.15, hit)), L = { power: P, pop: 1, clock: t };
  if (c.move === 'furu') { L.flow = 2 * Math.PI * furuHz(s) * t; L.b1 = furuAmp(t); }
  if (c.move === 'fuwa') { const w = 2 * Math.PI * fuwaHz(s) * t; L.b1 = fuwa(t, s); L.flow = w; L.b2 = smooth(t / fuwaRise(s)); L.dx = Math.sin(w * .62 + .4) * mix(.02, .07, P) - Math.sin(.4) * mix(.02, .07, P); L.dy = Math.sin(w) * mix(.02, .06, P); }
  if (c.move === 'zara') { L.b1 = zara(t, s); L.flow = Math.floor(t * 14); }
  if (c.move === 'kira') L.sparks = sparksAt(t, s, P);
  if (c.move === 'bara') L.chop = t * baraHz(s); return L;
}
const sparkSet = {}; function sparksAt(t, speed, P) { // 光の粒のいまの位置（絵の中心から外へ、少し下へ流れながら消える）
  const key = Math.round(speed * 100), S = sparkSet[key] || (sparkSet[key] = sparks(speed)), o = []; for (const s of S) {
    const ages = s.loop ? [((t - s.t) % KIRA_P + KIRA_P) % KIRA_P] : [t - s.t]; for (const a of ages) { if (t < s.t || a < 0 || a > s.life) continue; const q = a / s.life, go = 1 - Math.exp(-3 * q), r = s.loop ? .75 + .4 * go : .25 + 1.1 * go; o.push({ x: s.x * r, y: s.y * r - .25 * q * q, size: s.size * mix(.55, 1.25, P) * Math.sin(Math.PI * Math.min(1, q * 1.15 + .12)) ** .8, a: (1 - q) ** .7 * (.75 + .25 * Math.sin(a * 34 + s.x * 9)) * mix(.55, 1, P), turn: (s.x + a * .5) }); }
  } return o;
}
const SHARDS = (() => { // 絵を割ったかけら（三角形）。v:3頂点  c:中心  at:何番目の刻みで飛ぶか
  const X = 16, Y = 10, P = []; for (let y = 0; y <= Y; y++) for (let x = 0; x <= X; x++) { const i = y * 17 + x; P.push([(x + (x % X ? (rnd(i, 20) - .5) * .8 : 0)) / X, (y + (y % Y ? (rnd(i, 21) - .5) * .8 : 0)) / Y]); }
  const o = []; for (let y = 0; y < Y; y++) for (let x = 0; x < X; x++) { const a = P[y * 17 + x], b = P[y * 17 + x + 1], c = P[(y + 1) * 17 + x], d = P[(y + 1) * 17 + x + 1]; for (const v of rnd(x, y + 30) > .5 ? [[a, b, c], [b, d, c]] : [[a, b, d], [a, d, c]]) { const i = o.length, m = [0, 1].map(k => (v[0][k] + v[1][k] + v[2][k]) / 3), q = rnd(i, 22); o.push({ v, c: m, at: q < .3 ? 0 : Math.floor((q - .3) / .7 * 6) + 1, vx: (m[0] - .5) * 1.7 + (rnd(i, 23) - .5) * .8, vy: (m[1] - .5) * 1.3 + (rnd(i, 24) - .5) * .8 + .25, spin: (rnd(i, 25) - .5) * 7 }); } }
  return o;
})();
function shardsAt(chop, P, w, h, sr, out) { // 6値ずつ（位置xy・絵の中の位置uv・濃さ）。w,h：絵の半分の大きさ（画面=1）
  const turn = Math.floor(Math.max(0, chop) / CHOPS), q = Math.max(0, chop) - turn * CHOPS, beat = 1 - Math.min(1, (q % 1) * 2.2); let n = 0; for (const s of SHARDS) {
    const go = q - s.at, fly = go > 0 ? 1 - Math.exp(-go * .42) : 0, late = clamp((go - 1.2) / 3.4), al = go > 0 ? (1 - smooth(late)) : 1, home = late >= 1, back = smooth((q - 8.6) / 3); // めぐりの終わりに、元の場所へ静かに戻る
    const f = home ? 0 : fly * mix(.35, 1.5, P), a = home ? back : al; if (a < .01) { continue; } const jit = go <= 0 ? beat * .012 * P * (rnd(s.at, 5) - .3) : 0, an = home ? 0 : s.spin * f, co = Math.cos(an), si = Math.sin(an), cx = (s.c[0] * 2 - 1) * w + s.vx * f * .75 / sr * 1.3 + jit, cy = (s.c[1] * 2 - 1) * h + (s.vy * f - (home ? 0 : 1.15 * Math.max(0, go) ** 2 * .02 * mix(.5, 1.2, P))) * .8, z = home ? 1 : 1 - .25 * fly;
    for (const v of s.v) { const x = (v[0] - s.c[0]) * 2 * w * sr * z, y = (v[1] - s.c[1]) * 2 * h * z; out[n++] = cx + (x * co - y * si) / sr; out[n++] = cy + x * si + y * co; out[n++] = v[0]; out[n++] = v[1]; out[n++] = a; }
  } return n / 5;
}

/* ===== stage.js ===== */
// 作品の画面：反応したカードの絵を、動き方に合わせて変形しながら重ねて描く（WebGL）
const VS = `precision highp float; attribute vec2 a; varying vec2 v; uniform vec2 uS; uniform float uM,uB1,uB2,uP; uniform vec2 uW; 
void main(){ v=a; vec2 p=a*2.-1.; if(uM<.5){ float h=a.y; float b=mix(uB1,uB2,h);           // 上の方が少し遅れて揺れる
  float sy=1.+.62*uP*b, sx=1./sqrt(max(sy,.2)); float bulge=1.-.22*uP*b*(1.-pow(abs(h*2.-1.),2.)); 
  p.x*=sx*bulge*mix(uW.x,uW.y,p.x*p.x); p.y=(h*sy*2.-1.)+max(0.,uB1)*.32*uP; p.y-=.06; }
  gl_Position=vec4(p*uS,0.,1.); }`;
const FS = `precision highp float; varying vec2 v; uniform sampler2D uT; uniform float uM,uA,uP,uR,uF,uMelt,uTime,uB1,uE0,uAsp,uDim; uniform vec2 uC,uD;
float h(vec2 p){ p=fract(p*vec2(123.34,456.21)); p+=dot(p,p+45.32); return fract(p.x*p.y); }
float n(vec2 p){ vec2 i=floor(p),f=fract(p); f=f*f*(3.-2.*f); return mix(mix(h(i),h(i+vec2(1,0)),f.x),mix(h(i+vec2(0,1)),h(i+vec2(1,1)),f.x),f.y); }
float fb(vec2 p){ float s=0.,a=.5; for(int i=0;i<4;i++){ s+=a*n(p); p=p*2.03+17.; a*=.5; } return s; }
vec2 mir(vec2 u){ return 1.-abs(mod(u,2.)-1.); }
vec4 tx(vec2 u){ return texture2D(uT,vec2(u.x,1.-u.y)); }
vec4 tc(vec2 u){ if(uE0>.5) return tx(mir(u)); vec2 e=step(vec2(0.),u)*step(u,vec2(1.)); return tx(clamp(u,0.,1.))*e.x*e.y; } // 切り抜いた物は、絵の外を透明にする
void main(){ vec4 c; float al=uA;
 if(uM<.5){ c=tx(v); }
 else { vec2 u=(v-.5)*uC+.5;
  if(uM<1.5){ // とろり：下へ溶けながら、ゆっくり渦を巻いて流れる
   vec2 q=vec2(fb(v*2.2+vec2(0.,uF*.35)),fb(v*2.2+vec2(5.2,uF*.28+1.3)));
   vec2 r=vec2(fb(v*2.+q*2.+vec2(1.7,9.2)+uF*.12),fb(v*2.+q*2.+vec2(8.3,2.8)-uF*.1));
   float drip=(.35+1.1*pow(fb(vec2(v.x*3.5,uF*.05)),1.5))*uMelt; u+= (r-.5)*uP*uMelt*.9; u.y+=drip*uP*.55*(1.15-v.y*.5); c=tx(mir(u)); }
  else if(uM<2.5){ // すーっ：霧が晴れるように現れ、横へ静かに流れる
   float m=fb(v*vec2(1.4,2.2)+vec2(uF*.12,0.)); float rv=smoothstep(m*.75,m*.75+.45,uR*1.25); u=(u-.5)*(.94-.05*uP)+.5+vec2(uF*.02*(.4+uP),.0);
   float w=.012*uP*(1.6-uR); vec4 s=tx(mir(u)); s+=tx(mir(u+vec2(w,0)))+tx(mir(u-vec2(w,0)))+tx(mir(u+vec2(2.*w,0)))+tx(mir(u-vec2(2.*w,0))); c=s*.2; al*=rv; }
    else if(uM<3.5) c=tx(u); // 背景：そのまま
  else if(uM<4.5) c=tc(u); // エフェクトなし・きらきらの下の絵
  else if(uM<5.5){ // ふるふる：上と下が少しずれて震える。直前の姿を薄く残して、細かい震えを見せる
   float a=uB1*mix(.35,1.,uP)*(uE0>.5?1.:1.8); vec4 s=vec4(0.); for(int i=0;i<3;i++){ float q=uF-float(i)*.75; vec2 w=vec2(sin(q+u.y*2.4)*.034,sin(q*1.+1.4+u.x*2.)*.012)*a; s+=tc((u-.5)*(1.-uE0*.07*a)+.5+w)*(i==0?.6:i==1?.25:.15); } c=s; }
  else if(uM<6.5){ // ざらざら：粒ごとに色を拾う場所がずれ、粒の明るさもばらつく
   float N=mix(210.,95.,uP), g=uB1*mix(.35,1.,uP); vec2 id=floor(v*vec2(uAsp,1.)*N); vec2 r=vec2(h(mod(id,97.)+uF*1.37+.5),h(mod(id,89.)+uF*2.11+7.3)); vec2 r2=vec2(h(mod(id,83.)+3.1),h(mod(id,79.)+9.7));
   vec2 j=mix(r2,r,.45)-.5; c=tc(u+j*uC*g*.085); float d=h(mod(id,71.)+uF*.73+1.9); c.rgb*=mix(1.,.45+1.05*d,g*.85); c*=1.-g*.75*step(.93-.1*g,h(mod(id,67.)+uF*1.91)); c.rgb=min(c.rgb,vec3(c.a)); }
  else { // ふわふわ：小さくした絵を広く混ぜて、やわらかくぼかす
   float R=mix(.018,.066,uP)*mix(.35,1.,uB1); u=(u-.5-vec2(uD.x,uD.y)*uC)*mix(1.,.94,uB1*uP)*(1.-uE0*.1)+.5; vec4 s=vec4(0.); for(int i=0;i<26;i++){ float k=float(i)+.5, q=sqrt(k/26.)*R, a=k*2.39996; s+=tc(u+vec2(cos(a)/uAsp,sin(a))*q*uC); } c=s/26.; c.rgb=min(c.rgb*1.04,vec3(c.a)); } }
 gl_FragColor=vec4(c.rgb*uDim,c.a)*al; }`; // 素材は乗算済みアルファ
const VS2 = `attribute vec2 p,q; attribute float k; varying vec2 v; varying float w; void main(){ v=q; w=k; gl_Position=vec4(p,0.,1.); }`;
// 光の粒は、白い絵の上でも見えるように、まわりを金色にする
const FS2 = `precision highp float; varying vec2 v; varying float w; uniform sampler2D uT; uniform float uA,uK; void main(){ if(uK<.5) gl_FragColor=texture2D(uT,vec2(v.x,1.-v.y))*(w*uA);
 else { vec2 a=abs(v); float r=length(v), s=exp(-r*r*42.)*1.3+exp(-r*r*5.)*.16+(exp(-a.x*34.)*exp(-a.y*3.4)+exp(-a.y*34.)*exp(-a.x*3.4))*.85*smoothstep(1.,.25,max(a.x,a.y)); s=min(1.6,s*smoothstep(1.,.6,r)*w); vec3 col=mix(vec3(1.,.8,.32),vec3(1.),smoothstep(.35,1.,s)); gl_FragColor=vec4(col*s,min(1.,s)*.8)*uA; } }`;
class Stage {
  constructor(canvas) {
    this.cv = canvas; const gl = this.gl = canvas.getContext('webgl', { alpha: false, antialias: true, preserveDrawingBuffer: false }); if (!gl) throw Error('このブラウザでは絵を動かす機能（WebGL）が使えません');
    const sh = (t, s) => { const o = gl.createShader(t); gl.shaderSource(o, s); gl.compileShader(o); if (!gl.getShaderParameter(o, gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(o)); return o; };
    const p = this.p = gl.createProgram(); gl.attachShader(p, sh(gl.VERTEX_SHADER, VS)); gl.attachShader(p, sh(gl.FRAGMENT_SHADER, FS)); gl.linkProgram(p); if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(p)); gl.useProgram(p);
    this.u = {}; for (const k of ['uS', 'uM', 'uB1', 'uB2', 'uP', 'uT', 'uA', 'uR', 'uF', 'uMelt', 'uTime', 'uC', 'uE0', 'uDim', 'uAsp', 'uD', 'uW']) this.u[k] = gl.getUniformLocation(p, k);
    const G = 28, v = []; for (let y = 0; y < G; y++) for (let x = 0; x < G; x++) { const a = x / G, b = y / G, c = (x + 1) / G, d = (y + 1) / G; v.push(a, b, c, b, a, d, c, b, c, d, a, d); }
    this.n = v.length / 2; this.vb = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, this.vb); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(v), gl.STATIC_DRAW);
    // かけら（ばらばら）と光の粒（きらきら）は、コマごとに形を計算して描く
    const p2 = this.p2 = gl.createProgram(); gl.attachShader(p2, sh(gl.VERTEX_SHADER, VS2)); gl.attachShader(p2, sh(gl.FRAGMENT_SHADER, FS2)); gl.linkProgram(p2); if (!gl.getProgramParameter(p2, gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(p2)); this.u2 = { uT: gl.getUniformLocation(p2, 'uT'), uA: gl.getUniformLocation(p2, 'uA'), uK: gl.getUniformLocation(p2, 'uK') }; this.pb = gl.createBuffer(); this.a2 = ['p', 'q', 'k'].map(n => gl.getAttribLocation(p2, n)); this.pts = new Float32Array(SHARDS.length * 15 + 6000);
    const l = this.l = gl.getAttribLocation(p, 'a'); gl.enableVertexAttribArray(l); gl.vertexAttribPointer(l, 2, gl.FLOAT, false, 0, 0);
    gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA); gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true); this.tex = new Map();
  }
  texture(m) { // m: {id, el, w, h, video}
    const gl = this.gl; let t = this.tex.get(m.id); if (t && !m.video && !m.live) return t;
    if (m.video && m.el.readyState < 2) return t;
    const first = !t; if (first) t = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, t);
    if (first) for (const [a, b] of [[gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE], [gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR]]) gl.texParameteri(gl.TEXTURE_2D, a, b);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, m.el); this.tex.set(m.id, t); return t;
  }
  cut(m) { // 背景が透明な絵か（お餅の絵など）。透明なら物として中央に、そうでなければ画面いっぱいに出す
    if (m.cut === undefined) { m.cut = false; if (!m.video) try { const c = newCanvas(24, 24), g = c.getContext('2d'); g.drawImage(m.el, 0, 0, 24, 24); const d = g.getImageData(0, 0, 24, 24).data; let n = 0; for (let i = 3; i < d.length; i += 4) if (d[i] < 128) n++; m.cut = n > 24; } catch (e) { } } return m.cut;
  }
  soft(m) { // ぼかし用に小さくした絵
    const gl = this.gl, id = m.id + '/soft'; let t = this.tex.get(id); if (t && !m.video && !m.live) return t; if (m.video && m.el.readyState < 2) return t; const c = m.sc || (m.sc = newCanvas(96, Math.max(8, Math.round(96 * m.h / m.w)))), g = c.getContext('2d'); g.imageSmoothingQuality = 'high'; g.clearRect(0, 0, c.width, c.height); g.drawImage(m.el, 0, 0, c.width, c.height); return this.texture({ id, el: c, video: m.video && { }, live: m.live, w: c.width, h: c.height });
  }
  free(kind, n, alpha) { // pts に入れた三角形を描く
    const gl = this.gl; gl.useProgram(this.p2); gl.bindBuffer(gl.ARRAY_BUFFER, this.pb); gl.bufferData(gl.ARRAY_BUFFER, this.pts.subarray(0, n * 5), gl.DYNAMIC_DRAW); gl.disableVertexAttribArray(this.l); const [a, b, c] = this.a2; for (const [i, s, o] of [[a, 2, 0], [b, 2, 8], [c, 1, 16]]) { gl.enableVertexAttribArray(i); gl.vertexAttribPointer(i, s, gl.FLOAT, false, 20, o); }
    gl.uniform1i(this.u2.uT, 0); gl.uniform1f(this.u2.uA, alpha); gl.uniform1f(this.u2.uK, kind); gl.drawArrays(gl.TRIANGLES, 0, n);
    for (const i of [a, b, c]) gl.disableVertexAttribArray(i); gl.useProgram(this.p); gl.bindBuffer(gl.ARRAY_BUFFER, this.vb); gl.enableVertexAttribArray(this.l); gl.vertexAttribPointer(this.l, 2, gl.FLOAT, false, 0, 0);
  }
  sheet(W, H) { // 重なり合う絵（かけら・光の粒）は、いったん別の紙に描いてから薄くする。重なった所だけ濃くならないように
    const gl = this.gl; if (!this.fb) { this.fb = gl.createFramebuffer(); this.ft = gl.createTexture(); } gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, this.ft);
    if (this.fw !== W || this.fh !== H) { this.fw = W; this.fh = H; gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, W, H, 0, gl.RGBA, gl.UNSIGNED_BYTE, null); for (const [a, b] of [[gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE], [gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR]]) gl.texParameteri(gl.TEXTURE_2D, a, b); gl.bindFramebuffer(gl.FRAMEBUFFER, this.fb); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this.ft, 0); }
    gl.bindTexture(gl.TEXTURE_2D, null); gl.activeTexture(gl.TEXTURE0); gl.bindFramebuffer(gl.FRAMEBUFFER, this.fb); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT); return true;
  }
  paste(alpha) { // 別の紙に描いたものを、決めた濃さで画面に重ねる
    const gl = this.gl, u = this.u; gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.bindTexture(gl.TEXTURE_2D, this.ft); gl.uniform2f(u.uS, 1, 1); gl.uniform2f(u.uC, 1, -1); gl.uniform1f(u.uM, 3); gl.uniform1f(u.uA, alpha); gl.uniform1f(u.uDim, 1); gl.drawArrays(gl.TRIANGLES, 0, this.n);
  }
  forget(id) { for (const k of [id, id + '/soft']) { const t = this.tex.get(k); if (t) { this.gl.deleteTexture(t); this.tex.delete(k); } } }
  draw(layers, bg = [.07, .065, .09]) {
    const gl = this.gl, W = this.cv.width, H = this.cv.height, u = this.u; gl.viewport(0, 0, W, H); gl.clearColor(...bg, 1); gl.clear(gl.COLOR_BUFFER_BIT);
    let over = 0; // 先に描いた反応の濃さ。何もないときの背景は数えない（不透明度100%なら、背景は透けない）
    // 下にほかの反応の絵があるほど、上の絵を半透明にして、どちらも見えるようにする
    for (const L of layers) {
      if (L.mat.live) L.mat.paint(L.age ?? performance.now() / 1000, L.voice || 0);
      const t = L.move === 'fuwa' ? this.soft(L.mat) : this.texture(L.mat); if (!t) continue; gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, t); gl.uniform1i(u.uT, 0);
      const ar = L.mat.w / L.mat.h, sr = W / H, mode = { poyon: 0, torori: 1, suu: 2, still: 3, none: 4, kira: 4, bara: 4, furu: 5, zara: 6, fuwa: 7 }[L.move];
      if (mode === 0) { let h = .56, w = h * ar / sr; if (w > .62) { h *= .62 / w; w = .62; } const s = L.pop, [b, e] = L.broad || [1, 1], q = L.broad ? Math.min(1, .97 * Math.sqrt(Math.max(.2, 1 + .62 * L.power * L.b1)) / (w * s * Math.max(b, e))) : 1; gl.uniform2f(u.uW, b * q, e * q); gl.uniform2f(u.uS, w * s, h * s); gl.uniform2f(u.uC, 1, 1); }
      else if (mode > 3) { // 追加の動き方：物は中央に、写真や動画は画面いっぱいに。「エフェクトなし」は切らずに全体を見せる
        const cut = this.cut(L.mat), whole = cut || L.move === 'none' && !L.mat.live; let w = 1, h = 1; if (cut) { h = .62; w = h * ar / sr; if (w > .7) { h *= .7 / w; w = .7; } } else if (whole) { w = Math.min(1, ar / sr); h = Math.min(1, sr / ar); } else { w = Math.max(1, ar / sr); h = Math.max(1, sr / ar); }
        L.w = w; L.h = h; gl.uniform2f(u.uS, 1, 1); gl.uniform2f(u.uC, 1 / w, 1 / h); gl.uniform1f(u.uE0, whole ? 0 : 1); gl.uniform1f(u.uAsp, sr); gl.uniform2f(u.uD, L.dx || 0, L.dy || 0); }
      else { gl.uniform2f(u.uS, 1, 1); gl.uniform2f(u.uC, sr > ar ? 1 : sr / ar, sr > ar ? ar / sr : 1); }
      gl.uniform1f(u.uM, mode); gl.uniform1f(u.uB1, L.b1 || 0); gl.uniform1f(u.uB2, L.b2 || 0); gl.uniform1f(u.uP, L.power); const top = L.max ?? 1, group = top < 1 && (L.move === 'bara' || L.sparks) && this.sheet(W, H), al = L.alpha * (group ? 1 : top) * (L.solid ? 1 : mix(1, .74, over)); gl.uniform1f(u.uA, al); gl.uniform1f(u.uDim, L.sparks ? 1 - .2 * L.power : 1); if (!L.backdrop) over = Math.max(over, L.alpha * top); gl.uniform1f(u.uR, L.rise ?? 1); gl.uniform1f(u.uF, L.flow || 0); gl.uniform1f(u.uMelt, L.melt || 0);
      if (L.move === 'bara') { this.free(0, shardsAt(L.chop, L.power, L.w, L.h, sr, this.pts), al); if (group) this.paste(top); continue; }
      gl.drawArrays(gl.TRIANGLES, 0, this.n);
      if (L.sparks) { let n = 0; const P = this.pts, sx = Math.min(1.15, L.w * 1.35), sy = Math.min(1.1, L.h * 1.35); for (const s of L.sparks) { const r = s.size * .34, c = Math.cos(s.turn * .5) * r, i = Math.sin(s.turn * .5) * r; for (const [x, y] of [[-1, -1], [1, -1], [-1, 1], [1, -1], [1, 1], [-1, 1]]) { P[n++] = s.x * sx + (x * c - y * i) / sr; P[n++] = s.y * sy + x * i + y * c; P[n++] = x; P[n++] = y; P[n++] = s.a; } } if (n) this.free(1, n / 5, L.alpha); if (group) this.paste(top); }
    }
  }
}

/* ===== play.js ===== */
// きっかけ → 音と絵。カード1枚の「いま」を持つ
const volOf = c => (c.sndMax ?? 1) ** 2, picOf = c => c.picMax ?? 1; // 素材ごとの最大の音量・不透明度（つまみ 0〜1）。音量は、つまみの動きと耳に聞こえる変化が合うように2乗する
const LAPS = 12; // 重ねるときに、1枚のカードで同時に鳴る数。超えたら、いちばん古い音から短く消す
class Player {
  constructor(card, env) { this.c = card; this.env = env; this.kicks = []; this.voices = []; this.on = false; this.vis = 0; this.flow = 0; this.t0 = 0; this.level = 0; this.offAt = -1e9; this.born = -1e9; this.run = null; this.want = false; this.vk = 0; this.bag = []; this.hits = []; }
  get bus() { // このカードの音の出口。つまみの「音量」が、いちばん大きく鳴ったときの大きさになる
    const { ctx, out } = this.env; if (this.gain?.context !== ctx) { this.gain = ctx.createGain(); this.gain.gain.value = this.lv = this.vol; this.gain.connect(out); } const v = this.vol; if (v !== this.lv) { this.lv = v; this.gain.gain.setTargetAtTime(v, ctx.currentTime, this.c.on === false ? .5 : .03); } return this.gain; }
  get vol() { return this.c.on === false ? 0 : volOf(this.c); } // 無効のカードは鳴らさない（鳴っている途中なら、余韻を残して消える）
  get lag() { const c = this.env.ctx; return (c.outputLatency || c.baseLatency || .02); }
  get again() { return this.c.move === 'none' && !!this.c.again; } // エフェクトなしのまま、振るたびに音を頭から鳴らし直す
  hitOf(s) { return this.c.follow || this.again ? mix(.3, 1, s) : .75; }
  // 組（絵と音の1そろい）を何組か持つカードは、反応のたびに1組を選び、最後まで1回出す。ふるまいが続いていれば、終わってから次の組へ
  get many() { return !!(this.c.many && this.c.set?.length); }
  get picId() { return this.many ? this.now?.pic : this.c.pic; }
  get sndId() { return this.many ? this.now?.snd : this.c.snd; }
  pick() { // 全部の組が1回ずつ出るまで、同じ組は出ない。つづけて同じ組も出ない
    const set = this.c.set; this.bag = this.bag.filter(id => set.some(x => x.id === id)); if (!this.bag.length) { const a = set.map(x => x.id); for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1));[a[i], a[j]] = [a[j], a[i]]; } if (a.length > 1 && a.at(-1) === this.now?.id) a.unshift(a.pop()); this.bag = a; } const id = this.bag.pop(); return this.now = set.find(x => x.id === id);
  }
  fire(s) { if (!this.many) return this.go(s); if (this.c.on === false) return; this.want = true; this.wantS = s; if (this.run && this.env.cut?.(this.c)) { if (!this.env.lap?.(this.c)) { const t = this.env.ctx.currentTime; this.voices.forEach(v => v.kill(t)); this.voices = []; } this.vis = 0; this.offAt = -1e9; this.run = null; } if (!this.run) this.begin(s); } // cut：組の途中でも、反応したら次の組へ
  begin(s) { this.pick(); this.kicks = []; const t = this.env.ctx.currentTime, m = this.env.picture(this.picId), a = this.env.sound(this.sndId), c = this.c; this.run = { end: t + clamp(Math.max(a?.duration || 0, isNew(c.move) ? this.shownFor : c.move === 'poyon' ? poyonLen(c.speed) * .7 : 0, m?.video && isFinite(m.el.duration) ? m.el.duration : 0, m?.live ? 1.8 : 1), 1, 12), done: 0 }; this.go(s); }
  release() { if (!this.many) return this.ease(); this.want = false; }
  step(dt) { // 毎コマ：組の終わりと、次の組へのつなぎ、出力の消え方
    const t = this.env.ctx.currentTime, R = this.run; if (R) { if (!R.done && t >= R.end) { R.done = t; this.ease(); } if (R.done && this.vis <= 0 && t - R.done > .35) { if (!this.want) this.run = null; else if (this.env.sure(this.c.trig)) this.begin(this.wantS); } }
    const last = this.kicks.length ? this.kicks.at(-1).t : -1e9, live = this.c.on !== false && (this.on || t - last < this.least); this.vk = live ? 1 : Math.max(0, this.vk - dt / .35);
  }
  get least() { const c = this.c; return isNew(c.move) ? this.shownFor : c.move === 'poyon' ? poyonLen(c.speed) * .7 : c.move === 'torori' ? mix(4.5, 1.3, c.speed) : suuRise(c.speed) * 1.3; }
  get strength() { // いまの出力の強さ 0〜1（出力ごとの最大の強さは、送るときにかける）。モーターは回り出すまで少しかかるので、音の遅れぶんは待たない
    const c = this.c; if (!c.out || !this.vk || !this.kicks.length) return 0; const t = this.env.ctx.currentTime; if (this.hits.length > 1 && (c.move === 'none' || ownOnce(c))) return clamp(Math.max(...this.hits.map(k => shapeOf(c, t - k.t, k.h, this.env.sound(k.snd), [{ age: t - k.t, h: k.h }]))) * this.vk); return clamp(shapeOf(c, t - this.kicks.at(-1).t, this.level, this.env.sound(this.sndId), this.kicks.map(k => ({ age: t - k.t, h: k.h }))) * this.vk);
  }
  go(s) { // 反応し始め
    if (this.c.on === false) return;
    const { ctx } = this.env, t = ctx.currentTime + .005, h = this.hitOf(s); this.on = true; this.level = h;
    if (t - this.offAt > TAIL(this.c.speed) || this.c.move === 'poyon' && t - this.offAt > .4) { this.t0 = t; if (this.vis < .02) { this.flow = this.c.move === 'torori' ? Math.random() * 40 : 0; this.born = t; } }
    this.kick(t, h);
  }
  get shownFor() { return minShow(this.c, this.env.picture(this.picId), this.env.sound(this.sndId)); } // 最低でも出ている時間（追加の動き方）
  get busy() { if (this.c.on === false) return false; const t = this.env.ctx.currentTime; if (this.on) return true; if (!this.kicks.length) return false; return t - this.offAt < tailOf(this.c) * .6 || isNew(this.c.move) && t - this.kicks.at(-1).t < this.shownFor; }
  kick(t, h) {
    this.kicks.push({ t, h }); if (this.kicks.length > 5) this.kicks.shift(); this.offAt = t; const lap = !!this.env.lap?.(this.c); this.hits = lap ? [...this.hits.slice(-(LAPS - 1)), { t, h, snd: this.sndId }] : [];
    const a = this.env.sound(this.sndId); if (this.again && this.run && !this.run.done) this.run.end = Math.max(this.run.end, t + clamp(a?.duration || 1, 1, 12)); if (!a) return; // 組の途中で鳴らし直したら、その音が終わるまで次の組へ進まない
    this.voices = this.voices.filter(v => v.until > t); while (this.voices.length >= (lap ? LAPS : 3)) this.voices.shift().kill(t);
    const once = this.c.move === 'none' || ownOnce(this.c); if (isNew(this.c.move) && !lap) this.voices.forEach(v => v.kill(t)); else if (this.c.move !== 'poyon' && !(lap && once)) this.voices.forEach(v => v.off(t)); // 重ねるとき：続く音の動き方は、前の音を余韻にして次を出す
    // 追加の動き方は、鳴らし直すたびに頭から
    const near = this.hits.filter(k => t - k.t < clamp(this.env.sound(k.snd)?.duration || 0, .1, 2.5)).length, to = lap ? Math.max(1, near) ** -.25 : 1; if (this.lapG?.context !== this.env.ctx) { this.lapG = this.env.ctx.createGain(); this.lapG.connect(this.bus); } this.lapG.gain.setTargetAtTime(to, t, .02); // 重なった数だけ、全体をほどよく下げる
    const v = playMove(this.env.ctx, this.lapG, this.env.room, a, this.c.move, t, { power: this.c.power, speed: this.c.speed, hit: h, again: this.again, own: this.c.own }); v.until = t + (this.c.move === 'none' ? a.duration + .1 : 30); this.voices.push(v); this.env.onPlay && this.env.onPlay();
  }
  hold(s, shake) { // 反応している間。shake: 振った瞬間
    this.level += (this.hitOf(s) - this.level) * .2; const t = this.env.ctx.currentTime; this.offAt = t;
    if (shake && (this.again || this.c.follow && (this.c.move === 'poyon' || ownOnce(this.c)))) this.kick(t + .005, this.hitOf(s)); else if (this.c.follow) this.voices.forEach(v => v.push(s));
  }
  ease() { if (!this.on) return; this.on = false; const t = this.env.ctx.currentTime; this.offAt = t; this.voices.forEach(v => v.off(t)); }
  stop() { this.on = false; this.run = null; this.want = false; this.vk = 0; const t = this.env.ctx.currentTime; this.voices.forEach(v => v.kill(t)); this.voices = []; this.kicks = []; this.hits = []; this.vis = 0; this.offAt = -1e9; }
  layer(dt) { const L = this.look(dt); if (L && this.many) L.solid = true; if (L?.mat.live) { L.age = Math.max(0, this.env.ctx.currentTime - this.lag - this.kicks.at(-1).t); L.voice = envAt(this.env.sound(this.sndId), L.age); } return L; } // 描いて動く絵（動物）には、声の大きさも渡す
  look(dt) { // 絵の状態。何も見えないときは null
    const c = this.c, t = this.env.ctx.currentTime - this.lag, T = tailOf(c), m = this.env.picture(this.picId), last = this.kicks.length ? this.kicks.at(-1).t : -1e9; if (!m) return null;
    const max = picOf(c), least = isNew(c.move) ? this.shownFor : c.move === 'poyon' ? poyonLen(c.speed) * .7 : c.move === 'torori' ? mix(4.5, 1.3, c.speed) : suuRise(c.speed) * 1.3, show = c.on !== false && (this.on || t - (isNew(c.move) ? last : this.t0) < least && this.kicks.length > 0);
    const target = show ? 1 : 0; this.vis += target > this.vis ? (target - this.vis) * Math.min(1, dt / (c.move === 'poyon' || c.move === 'own' || c.move === 'none' || c.move === 'furu' || c.move === 'bara' || c.move === 'kira' || c.move === 'zara' ? .025 : c.move === 'fuwa' ? .3 : .12)) : -Math.min(this.vis, dt / T);
    if (this.vis < .003) { this.vis = 0; if (!this.on) this.kicks.length = 0; return null; }
    this.flow += dt * mix(.35, 2.6, c.speed) * (c.follow ? mix(.4, 2.2, this.level) : 1);
    if (c.move === 'own') return ownLayer(this, m, t, max);
    if (isNew(c.move)) return { mat: m, move: c.move, max, alpha: smooth(this.vis), ...pose(c, Math.max(0, t - last), this.level) };
    const L = { mat: m, move: c.move, max, power: c.power * mix(.55, 1.1, this.level), alpha: smooth(this.vis), flow: this.flow };
    if (c.move === 'poyon') {
      const f = poyonHz(c.speed); let a = 0, b = 0; for (const k of this.kicks) { a += k.h * bounce(t - k.t, c.speed); b += k.h * bounce(t - k.t - .1 / f, c.speed); }
      L.b1 = clamp(a * 1.25, -1, 1); L.b2 = clamp(b * 1.25, -1, 1); L.power = mix(.25, 1, c.power); const age = (t - this.born) * f; L.pop = age < 0 ? .55 : mix(.55, 1, smooth(age / .22));
    } else if (c.move === 'torori') { L.melt = mix(.12, 1, torori(t - this.t0, c.speed)) * mix(.75, 1.2, this.level); L.pop = 1; }
    else { L.rise = suu(t - this.t0, c.speed); L.pop = 1; }
    return L;
  }
}

/* ===== samples.js ===== */
// はじめから入っている素材。すべてこのプログラムがその場で描く／合成するので、著作権の心配がない
const newCanvas = (w, h) => { const c = document.createElement('canvas'); c.width = w; c.height = h; return c; };
function drawMochi() {
  const c = newCanvas(720, 560), g = c.getContext('2d');
  const body = () => { g.beginPath(); g.moveTo(40, 400); g.bezierCurveTo(28, 190, 190, 60, 360, 60); g.bezierCurveTo(530, 60, 692, 190, 680, 400); g.bezierCurveTo(676, 500, 560, 520, 360, 520); g.bezierCurveTo(160, 520, 44, 500, 40, 400); g.closePath(); };
  body(); let r = g.createRadialGradient(280, 190, 20, 360, 320, 430); r.addColorStop(0, '#ffffff'); r.addColorStop(.45, '#fbf6f2'); r.addColorStop(.8, '#f0dcdc'); r.addColorStop(1, '#d9b6c4'); g.fillStyle = r; g.fill();
  g.save(); body(); g.clip(); r = g.createLinearGradient(0, 380, 0, 530); r.addColorStop(0, 'rgba(214,150,170,0)'); r.addColorStop(1, 'rgba(205,135,160,.55)'); g.fillStyle = r; g.fillRect(0, 380, 720, 160);
  g.fillStyle = 'rgba(255,255,255,.9)'; g.beginPath(); g.ellipse(235, 170, 78, 30, -.55, 0, 7); g.fill(); g.beginPath(); g.ellipse(330, 116, 20, 11, -.2, 0, 7); g.fill();
  let s = 3; for (let i = 0; i < 260; i++) { s = s * 16807 % 2147483647; const x = s % 720; s = s * 16807 % 2147483647; const y = 60 + s % 460; g.fillStyle = i % 2 ? 'rgba(255,255,255,.35)' : 'rgba(190,150,150,.10)'; g.beginPath(); g.arc(x, y, 1 + s % 3, 0, 7); g.fill(); }
  g.restore(); return c;
}
function pixels(w, h, f) { const c = newCanvas(w, h), g = c.getContext('2d'), d = g.createImageData(w, h); for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { const p = f(x / w, y / h), i = (y * w + x) * 4; d.data[i] = p[0]; d.data[i + 1] = p[1]; d.data[i + 2] = p[2]; d.data[i + 3] = 255; } g.putImageData(d, 0, 0); return c; }
const nz = (() => { const h = (x, y) => { let n = Math.sin(x * 127.1 + y * 311.7) * 43758.5453; return n - Math.floor(n); }; const v = (x, y) => { const i = Math.floor(x), j = Math.floor(y); let a = x - i, b = y - j; a = a * a * (3 - 2 * a); b = b * b * (3 - 2 * b); return mix(mix(h(i, j), h(i + 1, j), a), mix(h(i, j + 1), h(i + 1, j + 1), a), b); }; return (x, y, o = 4) => { let s = 0, k = .5; for (let i = 0; i < o; i++) { s += k * v(x, y); x = x * 2.03 + 11; y = y * 2.03 + 7; k *= .5; } return s; }; })();
const ramp = (st, t) => { t = clamp(t) * (st.length - 1); const i = Math.min(st.length - 2, t | 0), f = t - i; return st[i].map((a, k) => a + (st[i + 1][k] - a) * f); };
const drawMarble = () => pixels(640, 360, (x, y) => { x *= 1.78; const a = nz(x * 2.2, y * 2.2), b = nz(x * 2.2 + 5, y * 2.2 + 3), t = nz(x * 1.6 + a * 3.2, y * 1.6 + b * 3.2), v = Math.abs(Math.sin((t * 9 + a * 3) * 1.7)); const c = ramp([[12, 38, 92], [28, 106, 170], [120, 196, 222], [240, 250, 252], [186, 214, 238]], t * 1.15 - .05); const k = v < .12 ? (v / .12) : 1; return c.map((z, i) => z * mix([.35, .5, .8][i], 1, k)); });
const drawIce = () => pixels(640, 360, (x, y) => { x *= 1.78; const a = nz(x * 5, y * 5), r = 1 - Math.abs(2 * nz(x * 3 + a, y * 3.4 + a * .7) - .94) * 2.6, q = 1 - Math.abs(2 * nz(x * 7 + 9 + a, y * 7) - .94) * 3; const e = clamp(r) ** 4 * .75 + clamp(q) ** 6 * .4, d = nz(x * 1.2 + 3, y * 1.2); const s = nz(x * 60, y * 60, 1) > .965 ? .5 : 0; return ramp([[18, 62, 96], [70, 142, 176], [168, 216, 230], [250, 254, 255]], d * .75 + e + s - .08); });
function soundPo(ctx) { // 「ぽ」：口をすぼめて出すような短い音
  const sr = ctx.sampleRate, n = Math.round(.16 * sr), b = ctx.createBuffer(1, n, sr), x = b.getChannelData(0); let p = 0, f1 = 0, f2 = 0, g1 = 0, g2 = 0;
  for (let i = 0; i < n; i++) { const t = i / sr, f = 330 * (1 - .12 * Math.exp(-t / .012)); p += f / sr; let s = 0; for (let k = 1; k < 9; k++) s += Math.sin(6.28318 * p * k) / k ** 1.5; const ex = s * Math.min(1, t / .004) * Math.exp(-t / .09) * smooth((.16 - t) / .03);
    const R = (F, B, u, v) => { const r = Math.exp(-Math.PI * B / sr); return [2 * r * Math.cos(6.28318 * F / sr) * u - r * r * v, r]; }; const [a] = R(480, 90, f1, f2), y1 = ex * .06 + a; f2 = f1; f1 = y1; const [c] = R(880, 110, g1, g2), y2 = ex * .06 + c; g2 = g1; g1 = y2; x[i] = y1 * .8 + y2 * .5 + ex * .12; }
  let m = 0; for (const v of x) m = Math.max(m, Math.abs(v)); for (let i = 0; i < n; i++) x[i] *= .8 / m; return b;
}
function soundGlass(ctx) { // 「しゃらん」：ガラスのような澄んだ響き
  const sr = ctx.sampleRate, n = Math.round(1.8 * sr), b = ctx.createBuffer(1, n, sr), x = b.getChannelData(0);
  [[0, 1318], [.07, 1760], [.13, 2217], [.21, 2637]].forEach(([o, f]) => [[1, 1, .7], [2.01, .35, .4], [2.76, .3, .25], [5.4, .12, .1]].forEach(([m, a, d]) => { for (let i = Math.round(o * sr), t0 = i; i < n; i++) { const t = (i - t0) / sr; x[i] += Math.sin(6.28318 * f * m * t) * a * Math.exp(-t / d) * Math.min(1, t / .002); } }));
  let m = 0; for (const v of x) m = Math.max(m, Math.abs(v)); for (let i = 0; i < n; i++) x[i] *= .7 / m * smooth((n - i) / sr / .2); return b;
}
const drawNight = () => pixels(720, 405, (x, y) => { // 夜の森
  const sky = ramp([[10, 14, 44], [28, 38, 92], [70, 72, 128], [148, 112, 132]], y * 1.25), g = nz(x * 5 + 3, y * 5), mist = clamp(nz(x * 3 + 8, y * 6 + 2) - .35) * 1.3; let c = sky.map((v, i) => v + mist * [40, 44, 60][i]);
  const d = Math.hypot((x - .74) * 1.78, y - .24); if (d < .075) c = [250, 244, 214].map(v => v - g * 26); else c = c.map((v, i) => v + 90 * Math.exp(-(d - .075) * 9) * [1, .95, .8][i]);
  const h = Math.sin(Math.floor(x * 720) * 127.1 + Math.floor(y * 405) * 311.7) * 43758.5453, s = h - Math.floor(h); if (s > .9985 && y < .55 && d > .1) c = [235, 238, 255];
  for (let k = 0; k < 3; k++) { const n = [15, 10, 7][k], u = x * n + k * .37, i = Math.floor(u), q = Math.sin((i + k * 31) * 78.23) * 43758.5, r = q - Math.floor(q), f = Math.abs(u - i - .5) * 2, top = [.5, .56, .62][k] - r * [.16, .2, .26][k], w = ((y - top) / (1 - top)) * 2.6; if (y > top && f < w * (.88 + .12 * Math.sin(y * 90 / (k + 1)))) c = [[34, 44, 84], [20, 27, 56], [8, 11, 28]][k]; } if (y > .93 - nz(x * 6, 1) * .05) c = [6, 8, 20]; return c; });
function soundBreeze(ctx) { // 「そよかぜ」：ゆっくり強弱のつく風の音
  const sr = ctx.sampleRate, n = Math.round(10 * sr), b = ctx.createBuffer(1, n, sr), x = b.getChannelData(0); let s = 11, a = 0, c = 0; for (let i = 0; i < n; i++) { const t = i / sr; s = s * 16807 % 2147483647; const w = s / 1073741824 - 1, g = .5 + .3 * Math.sin(.6283 * t) + .2 * Math.sin(1.885 * t + 1); a += (w - a) * (.012 + .05 * g); c += (a - c) * (.03 + .06 * g); x[i] = c * (.35 + g); }
  let m = 0; for (const v of x) m = Math.max(m, Math.abs(v)); for (let i = 0; i < n; i++) x[i] *= .8 / m; return b;
}

/* ===== aec.js ===== */
const MU = .5, REG = 2e-3, TURN = 2, KEEP = .85; // 学ぶ速さ・小さい音での安定・毎回整える数・清書に写す基準（test-aec.js で選んだ値）
// 自分のスピーカーの音を、マイクの音から引く（エコーキャンセラ）。背景や反応の音が鳴っていても、鈴などを聞き取るため。
// アプリが出した音はそのまま手元にあるので、部屋での響き方（最長 約0.4秒）を学びながら予測して差し引く。周波数領域の適応フィルタ
class EchoOut {
  constructor(N = 256, P = 26) {
    const M = this.M = 2 * N; Object.assign(this, { N, P, k: 0, X: [], W: [], V: [], dv: 1e-6, dw: 1e-6, dm: 1e-6, mic: new Float32Array(N), ref: new Float32Array(M), fill: 0, pow: new Float32Array(M).fill(1e-6) });
    for (let i = 0; i < P; i++) { this.X.push([new Float32Array(M), new Float32Array(M)]); this.W.push([new Float32Array(M), new Float32Array(M)]); this.V.push([new Float32Array(M), new Float32Array(M)]); }
    this.cs = Float32Array.from({ length: N }, (_, i) => Math.cos(2 * Math.PI * i / M)); this.sn = Float32Array.from({ length: N }, (_, i) => Math.sin(2 * Math.PI * i / M)); this.rev = new Uint16Array(M); for (let i = 0, b = Math.log2(M); i < M; i++) { let r = 0; for (let j = 0; j < b; j++) if (i >> j & 1) r |= 1 << (b - 1 - j); this.rev[i] = r; }
  }
  fft(re, im, inv) {
    const { M, rev, cs, sn } = this; for (let i = 0; i < M; i++) { const j = rev[i]; if (j > i) { let t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; } }
    for (let s = 2; s <= M; s <<= 1) for (let i = 0, h = s >> 1, st = M / s; i < M; i += s) for (let j = 0; j < h; j++) { const c = cs[j * st], d = inv ? sn[j * st] : -sn[j * st], a = i + j, b = a + h, tr = re[b] * c - im[b] * d, ti = re[b] * d + im[b] * c; re[b] = re[a] - tr; im[b] = im[a] - ti; re[a] += tr; im[a] += ti; }
    if (inv) for (let i = 0; i < M; i++) { re[i] /= M; im[i] /= M; }
  }
  push(m, r, emit) { this.mic[this.fill] = m; this.ref[this.N + this.fill] = r; if (++this.fill === this.N) { this.fill = 0; emit(this.block()); } }
  est(W) { // いまの響き方の見積もりで、マイクに回り込む音を予測して引く
    const { N, M, P, X, k } = this, yr = new Float32Array(M), yi = new Float32Array(M); for (let p = 0; p < P; p++) { const [a, b] = X[(k + p) % P], [c, d] = W[p]; for (let i = 0; i < M; i++) { yr[i] += a[i] * c[i] - b[i] * d[i]; yi[i] += a[i] * d[i] + b[i] * c[i]; } } this.fft(yr, yi, true);
    const e = new Float32Array(N); let s = 0; for (let i = 0; i < N; i++) { e[i] = this.mic[i] - yr[N + i]; s += e[i] ** 2; } return [e, s];
  }
  block() { // W は常に学びつづける下書き、V は実際に使う清書。下書きのほうがよく引けたときだけ清書に写すので、鈴などの外の音で乱れない
    const { N, M, P, X, W, V, pow } = this, k = this.k = (this.k + P - 1) % P, [xr, xi] = X[k]; let act = 0, mm = 0; for (let i = 0; i < M; i++) { xr[i] = this.ref[i]; xi[i] = 0; if (i >= N) act += this.ref[i] ** 2; } this.ref.copyWithin(0, N); this.fft(xr, xi); for (let i = 0; i < N; i++) mm += this.mic[i] ** 2;
    this.idle = act > N * 1e-8 ? 0 : (this.idle || 0) + 1; if (this.idle > P) return Float32Array.from(this.mic); // 何も鳴らしていない
    pow.fill(0); for (const [a, b] of X) for (let i = 0; i < M; i++) pow[i] += a[i] * a[i] + b[i] * b[i]; // 学ぶ速さは、いま響いている音ぜんぶの強さに合わせる（音楽の鳴り始めで暴れないように）
    const [ev, sv] = this.est(V), [e, sw] = this.est(W), a = .88; this.dv = this.dv * a + sv * (1 - a); this.dw = this.dw * a + sw * (1 - a); this.dm = this.dm * a + mm * (1 - a);
    const er = new Float32Array(M), ei = new Float32Array(M), g = new Float32Array(M); er.set(e, N); this.fft(er, ei); for (let i = 0; i < M; i++) g[i] = MU / (pow[i] + REG * N);
    for (let p = 0; p < P; p++) { const [b, c] = X[(k + p) % P], [u, v] = W[p]; for (let i = 0; i < M; i++) { u[i] += g[i] * (b[i] * er[i] + c[i] * ei[i]); v[i] += g[i] * (b[i] * ei[i] - c[i] * er[i]); } }
    for (let n = 0; n < TURN; n++) { const q = this.turn = ((this.turn || 0) + 1) % P, [c, d] = W[q]; this.fft(c, d, true); for (let i = N; i < M; i++) c[i] = 0; d.fill(0); this.fft(c, d); }
    const copy = (A, B) => A.forEach(([c, d], p) => { B[p][0].set(c); B[p][1].set(d); }); this.age = (this.age || 0) + 1;
    if (this.dw < this.dv * KEEP && sw < sv && this.age > 4) { copy(W, V); this.dv = this.dw; this.age = 0; } else if (this.dw > this.dv * 3 && this.age > 12) { copy(V, W); this.dw = this.dv; this.age = 0; }
    if (this.dv > this.dm * 1.5) { V.forEach(([c, d]) => { c.fill(0); d.fill(0); }); this.dv = this.dm; } // 部屋や音量が変わって予測が外れた
    return ev;
  }
}

/* ===== listen.js ===== */
// 音を聞き分ける：鳴り始めを見つけ、鳴り始めから 0.25秒／0.4秒 の響きを見本と照合する
const CUT = [25, 40]; // 鳴り始めからの枠数（10ms単位）
const EMPTY_MEL = Math.log(.001);
class Listener {
  constructor(ear, tf) {
    Object.assign(this, { ear, tf, sounds: [], noneClips: [], floor: .004, db: -80, buf: new Float32Array(SR * 4), n: 0, hopLeft: 0, frames: [], bg: new Float32Array(NMEL).fill(EMPTY_MEL), ev: null, onEvent: null, outLevel: () => 0, coup: .15, quiet: 0, aec: new EchoOut(), tones: new Tones(), refs: [], late: [], wavs: [], heardTones: [], rs: [], lastOn: {}, leakK: 0, heard: 0, busy: Promise.resolve() });
    this.tones.onTone = e => { this.late.push(e); this.heardTones.push(e); if (this.heardTones.length > 12) this.heardTones.shift(); }; this.tones.onHit = e => this.toneHit(e);
  }
  attach(ctx, stream, tap) { // tap: アプリが出している音（マイクから差し引くため、同じ間隔で受け取る）
    this.detach(); this.skip = SR * .6; // つないだ直後の「プツッ」という音は聞かない。どのブラウザでも動く ScriptProcessor を使う
    const src = ctx.createMediaStreamSource(stream), sp = ctx.createScriptProcessor(1024, 2, 1), mg = ctx.createChannelMerger(2), lp2 = ctx.createBiquadFilter(), lp = ctx.createBiquadFilter(), mute = ctx.createGain(); lp.type = 'lowpass'; lp.frequency.value = 7200; mute.gain.value = 0; lp2.type = 'lowpass'; lp2.frequency.value = 7200;
    src.connect(lp).connect(mg, 0, 0); tap?.connect(lp2).connect(mg, 0, 1); mg.connect(sp).connect(mute).connect(ctx.destination); this.node = sp; this.links = [src, lp, mg, sp, mute]; this.tapLink = tap && [tap, lp2]; let pos = 0, la = 0, lb = 0; const step = ctx.sampleRate / SR;
    sp.onaudioprocess = e => { const x = e.inputBuffer.getChannelData(0), z = e.inputBuffer.getChannelData(1), o = [], q = []; while (pos < x.length) { const i = Math.floor(pos), f = pos - i, a = i ? x[i - 1] : la, b = i ? z[i - 1] : lb; o.push(a + (x[i] - a) * f); q.push(b + (z[i] - b) * f); pos += step; } pos -= x.length; la = x[x.length - 1]; lb = z[z.length - 1]; this.feed(o, q); };
  }
  detach() { // マイクを止める。鳴っている途中の音はそこで終わりにし、反応中のきっかけは「止まった」と知らせる
    if (this.node) { this.node.onaudioprocess = null; for (const x of this.links) x.disconnect(); try { this.tapLink?.[0].disconnect(this.tapLink[1]); } catch (e) { } this.node = null; } const T = this.tones, off = new Set(); if (this.ev?.hit) off.add(this.ev.hit); for (const m of T.models.values()) { if (m.on) off.add(m.id); m.on = false; m.wait = null; m.hist = []; } if (this.ev) this.ev.over = this.ev.hit = true;
    this.ev = null; this.frames = []; this.late = []; this.wavs = []; this.rs = []; this.rise = 0; this.quiet = 0; this.lastR = 1; this.db = -80; T.cand = null; T.S = []; T.R = []; T.pks = []; for (const id of off) this.onEvent?.({ type: 'off', id }); return off;
  }
  feed(o, ref) { if (this.skip > 0) { this.skip -= o.length; return; } if (ref) for (let i = 0; i < o.length; i++) { this.refs.push(ref[i]); this.aec.push(o[i], ref[i], e => this.take(e, this.refs.splice(0, e.length))); } else this.take(o); }
  take(o, ref) { this.noRef = !ref; for (let i = 0; i < o.length; i++) { const v = o[i]; if (this.tones.push(v, ref ? ref[i] : 0)) this.tones.frame(this.leakK); this.buf[this.n % this.buf.length] = v; this.n++; if (++this.hopLeft >= HOP) { this.hopLeft = 0; this.hop(); } } }
  tail(len, back = 0) { const o = new Float32Array(len), L = this.buf.length; for (let i = 0; i < len; i++) { const k = this.n - back - len + i; o[i] = k >= 0 ? this.buf[k % L] : 0; } return o; }
  hop() {
    if (this.n < WIN) return; const w = this.tail(WIN); let s = 0; for (let i = WIN - HOP; i < WIN; i++) s += w[i] * w[i]; const r = Math.sqrt(s / HOP); this.db += (20 * Math.log10(r + 1e-5) - this.db) * (r > 10 ** (this.db / 20) ? .7 : .12);
    const m = melFrame(w, 0); this.frames.push(m); if (this.frames.length > 60) this.frames.shift();
    // 自分のスピーカーから回り込む音の見積もり
    const out = this.outLevel(); if (out > .01) { this.heard++; const q = r / out, young = this.n - (this.playN ?? -1e9) < SR * .7; this.coup = clamp(this.coup + (q - this.coup) * (q < this.coup ? .05 : young ? .25 : .004), .005, 4); }
    const own = this.n - (this.playN ?? -1e9) < SR * .3, leak = out * 2.2 * (own ? Math.max(this.coup, this.heard > 300 ? this.coup * 1.5 : 2) : this.coup), // 鳴らした直後は、回り込みを多めに見積もる
      gate = Math.max(this.floor * 3, .0035, leak);
    this.leakK = out > .002 ? this.noRef ? (r > leak ? 0 : 1e3) : leak / out : 0; this.tones.hidden = this.leakK === 1e3; this.rs.push(r); if (this.rs.length > 400) this.rs.shift();
    while (this.late.length && this.n - this.late[0].start > SR * .5) { const e = this.late.shift(), c = this.clipAt(e.start); if (c) { this.wavs.push([c, e.start]); this.onEvent?.({ type: 'clip', clip: Object.assign(c, { tone: e.tone }), peak: c.peak, start: e.start, tonal: true }); } }
    while (this.wavs.length && this.n - this.wavs[0][1] > SR * .95) { const [c, at] = this.wavs.shift(); c.wav = this.grab(at - SR * .08, 1); } // あとで聞き直すための波形
    if (!this.ev) {
      this.floor += (r - this.floor) * (r < this.floor ? .05 : .002); this.floor = clamp(this.floor, .0002, .05);
      for (let k = 0; k < NMEL; k++) this.bg[k] += (m[k] - this.bg[k]) * .02;
      this.rise = r > gate ? (this.rise || 0) + 1 : 0;
      if (this.rise >= 1 && r > gate && (this.quiet > 5 || r > this.lastR * 2.5)) { this.ev = { at: 1, f: this.frames.slice(-2), peak: r, start: this.n, hit: null, bg: this.bg.slice(), last: 0 }; this.quiet = 0; }
      else this.quiet = r < gate ? this.quiet + 1 : this.quiet;
    } else {
      const E = this.ev; E.at++; if (E.f.length < CUT[1]) E.f.push(m); E.peak = Math.max(E.peak, r); if (r > gate * .7) E.last = E.at; if (E.at === 95) { E.wav = this.grab(E.start - SR * .08, 1); if (E.clip) E.clip.wav = E.wav; } if (E.at === 50) this.send(E, true);
      if (E.at === CUT[0] || E.at === CUT[1]) this.judge(E, E.at === CUT[1]);
      if (E.done && r > gate && r > this.lastR * 3 && E.at > 45) { this.end(E); this.quiet = 9; } // 鳴っている途中でもう一度鳴らされた
      else if (E.at - E.last > 12 && E.at > CUT[1] || E.at > 1500) this.end(E);
    }
    this.lastR = Math.max(r, (this.lastR || 0) * .8);
    if (this.ev && this.ev.hit) this.onEvent?.({ type: 'hold', id: this.ev.hit, s: this.strength(this.ev.hit, r) });
  }
  played() { if (this.n - (this.playN ?? -1e9) > SR * .7) this.playN = this.n; } // 自分が音を出した時刻
  end(E) { this.ev = null; E.over = true; if (E.hit) this.onEvent?.({ type: 'off', id: E.hit }); this.send(E); if (E.clip && !E.wav) this.wavs.push([E.clip, E.start]); }
  send(E, early) { // 見本を渡す。長く響く音もすぐ1回と数えられるよう、鳴り始めから0.5秒でも先に渡す（early）
    if (!E.clip) return; const t = this.heardTones.find(t => Math.abs(t.start - E.start) < SR * .15); if (t) E.clip.tone = t.tone; this.onEvent?.({ type: 'clip', clip: E.clip, peak: E.peak, start: E.start, early });
  }
  toneHit(e) { // しるし（高さの組み合わせ）で気づいた音
    if (this.tones.hidden) return; const s = this.sounds.find(x => x.id === e.id), m = this.tones.models.get(e.id); if (!s) return; const k = e.level ? clamp((20 * Math.log10(e.level / (m.lv || e.level) + 1e-5) + 20) / 26) : 0;
    if (e.type === 'on') { const E = this.ev; if (E && E.hit === e.id && this.n - E.start < SR * .4) return; this.lastOn[e.id] = this.n; this.onEvent?.({ type: 'on', id: e.id, s: k }); } else if (e.type === 'hold') this.onEvent?.({ type: 'hold', id: e.id, s: k }); else if (this.ev?.hit !== e.id) this.onEvent?.({ type: 'off', id: e.id });
  }
  grab(start, sec = .9) { // 直前4秒のうち、start（通し番号）から sec 秒ぶんの音
    const L = this.buf.length, a = Math.round(start), n = Math.min(Math.round(sec * SR), this.n - a); if (a < 0 || n < SR * .3 || this.n - a > L) return null; const o = new Float32Array(n); for (let i = 0; i < n; i++) o[i] = this.buf[(a + i) % L]; return o; }
  clipAt(start) { // 音の記録から見本を作る（全体の音量では気づけなかった音のため）
    const x = this.grab(start - HOP * 32, .32 + CUT[1] * HOP / SR + .03); if (!x || x.length < HOP * (32 + CUT[1]) + WIN) return null; const f = [], bg = new Float32Array(NMEL); for (let i = 0; i < 28; i++) melFrame(x, i * HOP).forEach((v, k) => bg[k] += v / 28); let pk = 0; for (let i = 0; i < CUT[1]; i++) { const at = (31 + i) * HOP; f.push(melFrame(x, at)); let s = 0; for (let j = at; j < at + HOP; j++) s += x[j] ** 2; pk = Math.max(pk, Math.sqrt(s / HOP)); } return { f, bg, peak: pk };
  }
  strength(id, r) { const s = this.sounds.find(x => x.id === id); return s ? clamp((20 * Math.log10(r / s.peak + 1e-5) + 20) / 26) : .5; }
  features(f, bg, n) { // 響きの特徴2種：YAMNet 用の図と、背景を引いた音色の形
    const p = new Float32Array(96 * NMEL).fill(EMPTY_MEL); for (let i = 0; i < n; i++) p.set(f[i], (96 - n + i) * NMEL);
    const sp = new Float32Array(NMEL * 2); for (let i = 0; i < n; i++) for (let k = 0; k < NMEL; k++) sp[k + (i < n * .35 ? 0 : NMEL)] += Math.max(0, Math.exp(f[i][k]) - 1.3 * Math.exp(bg[k]));
    for (const h of [0, NMEL]) { let mx = 1e-6; for (let k = 0; k < NMEL; k++) mx = Math.max(mx, sp[h + k]); for (let k = 0; k < NMEL; k++) sp[h + k] = Math.log(sp[h + k] / mx + .02) - Math.log(.02); }
    return { p, sp };
  }
  async embed(list) {
    const t = this.tf.tidy(() => { const x = new Float32Array(list.length * 96 * NMEL); list.forEach((f, i) => x.set(f.p, i * 96 * NMEL)); return this.ear(this.tf.tensor4d(x, [list.length, 96, NMEL, 1])); });
    const a = await t.data(); t.dispose(); return list.map((f, i) => ({ y: a.slice(i * 1024, i * 1024 + 1024), s: f.sp }));
  }
  judge(E, final) {
    if (final) E.clip = { f: E.f.slice(0, CUT[1]).map(a => Float32Array.from(a)), bg: E.bg, peak: E.peak };
    if (!this.sounds.length || E.hit || E.wait) { if (final) E.done = true; return; }
    const i = final ? 1 : 0; E.wait = true;
    this.busy = this.busy.then(async () => {
      const [q] = await this.embed([this.features(E.f, E.bg, CUT[i])]), r = this.rank(q, i); E.wait = false; this.lastRank = r;
      const [a, b] = r, seen = a && a.id !== 'none' && this.tones.models.has(a.id); if (seen && (this.n - (this.lastOn[a.id] ?? -1e9) < SR * .8 || this.tones.heard(a.id, (this.n - E.start) / SR + .1) < .8)) { E.done = final || E.over; return; } // しるしのある音は、しるしが見えないときは反応しない
      const ok = a && a.d < (final ? 1.9 : 1.5) && a.id !== 'none' && (!b || b.id === a.id || a.sim - b.sim > (final ? .0 : .02));
      if (ok && !E.hit && !E.over) { E.hit = a.id; this.onEvent?.({ type: 'on', id: a.id, s: this.strength(a.id, E.peak) }); }
      else if (ok && E.over) { this.onEvent?.({ type: 'on', id: a.id, s: this.strength(a.id, E.peak) }); this.onEvent?.({ type: 'off', id: a.id }); }
      if (final || E.over) E.done = true; else if (E.at > CUT[1] && !E.hit) this.judge(E, true);
    }).catch(e => { E.wait = false; E.done = true; console.error(e); });
  }
  rank(q, i) { // d: 見本どうしのばらつきを1としたときの遠さ
    const r = this.sounds.map(s => { const v = simTop(q, s.emb[i]); return { id: s.id, sim: v, d: (1 - v) / Math.max(.035, 1 - s.self[i]) }; });
    if (this.none && this.none[i].length) r.push({ id: 'none', sim: simTop(q, this.none[i]), d: 9 }); return r.sort((a, b) => b.sim - a.sim);
  }
  async build(id, clips) { // 見本（鳴り始めから0.4秒）から照合表をつくる。まわりの音が混ざった場合の見本も合成して加え、背景が鳴っていても見分けられるようにする
    const N = this.noneClips, all = clips.map((c, o) => ({ c, o })); if (N.length) clips.forEach((c, o) => { for (const k of [0, 1]) all.push({ c: mixClip(c, N[(o * 2 + k) * 3 % N.length]), o }); });
    const emb = []; for (const n of CUT) emb.push(await this.embed(all.map(({ c }) => this.features(c.f, c.bg, n))));
    const self = emb.map(e => clips.length < 2 ? .9 : e.reduce((a, x, k) => a + simTop(x, e.filter((_, j) => all[j].o !== all[k].o)), 0) / e.length);
    const o = { id, clips, emb, self, peak: clips.reduce((a, c) => a + c.peak, 0) / clips.length }; this.sounds = this.sounds.filter(s => s.id !== id).concat(o); o.tonal = !!this.tones.model(id, clips.map(c => c.tone)); o.like = this.alike(clips, emb[1], o.tonal); return o;
  }
  alike(clips, e, tonal) { // 見本ごとに、ほかの見本とどれだけ似ているか（1＝ほかと同じくらい、0より小さい＝ほかと違う）
    if (clips.length < 3) return clips.map(() => 1);
    const by = (f, w) => { const v = clips.map((_, i) => { const a = clips.map((_, j) => j === i ? null : f(i, j)).filter(x => x !== null).sort((a, b) => a - b); return a[a.length >> 1]; }), m = v.slice().sort((a, b) => b - a)[Math.floor((v.length - 1) / 2)]; return v.map(x => 1 - (m - x) / w); };
    const all = by((i, j) => simTop(e[i], [e[j]]), .13); if (!tonal) return all; const t = by((i, j) => toneSim(clips[i].tone, clips[j].tone), .3); return t.map((v, i) => v < 0 && all[i] > .4 ? all[i] : v); // 高さの組み合わせが拾えなかっただけで、響きは同じ見本には、印を付けない
  }
  async learnNone(sec = 4, tick) { // 何もない状態：まわりの騒音を覚える
    const t0 = this.n; const rs = []; let last = 0; this.learning = true; this.tones.noise.clear(); this.tones.still = []; this.tones.learn = true;
    while (this.n - t0 < sec * SR) { await new Promise(r => setTimeout(r, 60)); tick?.((this.n - t0) / sec / SR); if (++last > sec * 60) { this.tones.learn = false; throw Error('マイクの音が届いていません'); } } this.tones.learn = false;
    const x = this.tail(Math.min(this.buf.length, Math.round(sec * SR))), clips = [], F = []; for (let i = 0; i + WIN <= x.length; i += HOP) { F.push(melFrame(x, i)); let s = 0; for (let j = i; j < i + HOP; j++) s += x[j] * x[j]; rs.push(Math.sqrt(s / HOP)); }
    rs.sort((a, b) => a - b); this.floor = clamp(rs[Math.floor(rs.length * .9)], .0002, .05); this.floor0 = this.floor; const bg = new Float32Array(NMEL); F.forEach(f => f.forEach((v, k) => bg[k] += v / F.length)); this.bg = bg;
    for (let i = 0; i + CUT[1] <= F.length; i += 45) clips.push({ f: F.slice(i, i + CUT[1]), bg: bg.slice(), peak: this.floor }); await this.setNone(clips); this.learning = false; return this.floor;
  }
  async setExtra(clips) { this.extra = clips; if (this.noneClips.length) await this.setNone(this.noneClips); } // 背景の音から作った「反応しない音」
  async setNone(clips) { this.noneClips = clips; const none = [], all = clips.concat(this.extra || []); for (const n of CUT) none.push(await this.embed(all.map(c => this.features(c.f, c.bg, n)))); this.none = none; for (const s of this.sounds.slice()) await this.build(s.id, s.clips); }
}
const cosv = (a, b) => { let s = 0, p = 0, q = 0; for (let i = 0; i < a.length; i++) { s += a[i] * b[i]; p += a[i] * a[i]; q += b[i] * b[i]; } return s / Math.sqrt(p * q + 1e-9); };
const simTop = (q, T) => { const v = T.map(x => .5 * cosv(q.y, x.y) + .5 * cosv(q.s, x.s)).sort((a, b) => b - a); return v.length > 1 ? (v[0] + v[1]) / 2 : v[0]; };
const mixClip = (a, b) => ({ f: a.f.map((f, i) => f.map((v, k) => Math.log(Math.max(.001, Math.exp(v) + Math.exp(b.f[i % b.f.length][k]) - .001)))), bg: a.bg.map((v, k) => Math.log(Math.max(.001, Math.exp(v) + Math.exp(b.bg[k]) - .001))), peak: a.peak });
const clipSim = (a, b) => a.tone && b.tone ? toneSim(a.tone, b.tone) : null;
// 「聞かせる」ボタンのあと、鳴らされた音だけを集める
//  静かな部屋：はっきり聞こえた音は、必ず1回と数える。ほかと違う音には印を付け、その分だけもう1回鳴らしてもらう
//  騒がしい部屋：周りの声や物音が混ざるので、互いに似ているものだけを見本にする（pick）
const HEAR = .0045, LINK = .62; // 1回と数える最小の大きさ／同じ音とみなす似かた
class Collector {
  constructor(l, need = 4, known = []) { 
    const q = l.rs.slice(-300), z = q.slice().sort((a, b) => a - b), at = p => z.length ? z[Math.floor(z.length * p)] : 0, busy = z.length < 100 || at(.8) > .008 || at(.8) > .002 && at(.8) > at(.25) * 4; Object.assign(this, { l, need, all: known, known: known.filter(c => c.tone), items: [], t0: l.n, at: l.n, amb: at(.95), run: busy ? 100 : 60, cap: busy && z.length ? Math.min(.01, Math.max(.002, at(.8) / 2.5, at(.1) * 2.5)) : .01, hist: [], still: 1, top: 0, small: 0 }); if (!busy) this.take(q); // run：これだけ続けて静かなら「静かな部屋」（10ms単位）。直前まで話し声などがしていたら、押したあとに、それより静かな1秒があるかを見る
  }
  take(v) { // 音量の記録を足し、いちばん静かだった0.6〜1秒の大きさ（still）を測り直す。境目はここから決めるので、直前に話していても上がらない
    const H = this.hist; for (const x of v) H.push(x); if (H.length > 800) H.splice(0, H.length - 800); let m = 1; const K = this.run; for (let i = K; i <= H.length; i += 10) { let a = 0; for (let j = i - K; j < i; j++) if (H[j] > a) { a = H[j]; if (a >= m) break; } m = Math.min(m, a); } this.still = m;
  }
  sync() { const k = Math.min(this.l.rs.length, Math.round((this.l.n - this.at) / HOP)); if (k > 0) { this.take(this.l.rs.slice(-k)); this.at = this.l.n; } const H = this.hist; if (this.run === 100 && H.length > 250) { const q = H.slice(-400).sort((a, b) => a - b)[Math.floor(Math.min(400, H.length) * .95)]; if (q < this.amb * .6) this.amb = q; } } // 押したあとのほうがずっと静かなら、大きな音の境目も下げる
  get least() { return Math.max(HEAR, this.still * 2.2); } // これより大きければ、1回と数える
  get calm() { return this.still < this.cap; }
  get ready() { this.sync(); return this.calm || this.l.n - this.t0 > SR * 2; } // 鳴らしてもらってよいか。静かにならない部屋では2秒で始める
  tick() { // 画面の1コマごと。数えるには小さすぎる音が聞こえたら true
    this.sync(); const H = this.hist, n = H.length, now = this.l.n; if (!this.calm || n < 60 || now - this.t0 < SR * .8 || now - this.small < SR * 1.5 || this.l.ev) return false; let a = 0, k = 0; for (let i = n - 40; i < n - 15; i++) if (H[i] > a) { a = H[i]; k = i; }
    if (a < Math.max(.0012, this.still * 1.6) || a >= this.least || Math.max(...H.slice(n - 15)) > a || this.items.some(x => now - x.start < SR * 1.5)) return false; this.small = now; return true;
  }
  add(e) { // e: Listener の clip イベント
    this.sync(); if (e.start < this.t0 + SR * .2) return this.state(); let x = this.items.find(x => Math.abs(x.start - e.start) < SR * .15); const loud = !e.tonal && !e.early && e.peak >= Math.max(.006, this.amb * 1.35), use = loud || !e.early && e.clip.tone; // use：騒がしい部屋の見本の候補（鳴り終わってから決める）
    if (!x) this.items.push(x = { start: e.start, peak: 0 }); x.peak = Math.max(x.peak, e.peak); if (!e.tonal || !x.one) x.one = e.clip; if (!e.tonal && !x.one.tone && x.clip?.tone) x.one.tone = x.clip.tone;
    if (x.clip) { x.loud = x.loud || loud; if (loud) x.clip = Object.assign(e.clip, { tone: e.clip.tone || x.clip.tone }); } else if (use) { x.clip = e.clip; x.loud = loud; x.start = e.start; } this.items = this.items.filter(x => e.start - x.start < SR * 60); return this.state();
  }
  clear() { // はっきり聞こえた音。0.55秒以内に続いた音（振った鈴など）は、合わせて1回
    const o = []; for (const x of this.items.slice().sort((a, b) => a.start - b.start)) if (x.peak >= this.least && !(o.length && x.start - o[o.length - 1].start < SR * .55)) o.push(x); return o;
  }
  get quiet() { return this.calm && this.items.filter(x => x.loud || x.peak >= this.least).length <= this.clear().length * 1.5; }
  state() { // 静かな部屋の「集まった」は、似かたを確かめたあと（judge）で決まる
    if (!this.quiet) { const r = this.pick(); this.top = r.done ? r.n : Math.max(this.top, r.n); return { ...r, n: this.top, noisy: !this.calm, marks: [] }; } const C = this.clear(), good = C.filter(x => !x.odd); return { n: this.top, done: false, items: good, marks: C.map(x => !!x.odd), quiet: true };
  }
  async judge() { // はっきり聞こえた音どうしを比べ、仲間はずれに印を付ける。高さの組み合わせまで同じ仲間は、たまたま似た話し声より優先する
    const s = this.state(); if (!s.quiet) return s; const { l, need } = this, C = this.clear(), A = this.all.slice(-8), todo = C.map(x => x.one).concat(A).filter(c => !c.emb); if (todo.length) (await l.embed(todo.map(c => l.features(c.f, c.bg, CUT[1])))).forEach((v, i) => Object.defineProperty(todo[i], 'emb', { value: v, configurable: true }));
    const V = C.map(x => x.one).concat(A), up = V.map((_, i) => i), root = i => up[i] === i ? i : root(up[i]); for (let i = 0; i < V.length; i++) for (let j = 0; j < i; j++) if (simTop(V[i].emb, [V[j].emb]) > LINK || toneSim(V[i].tone, V[j].tone) > .45) up[root(i)] = root(j);
    const size = new Map(); C.forEach((x, i) => size.set(root(i), (size.get(root(i)) || 0) + 1 + (C.some((y, j) => j < i && root(j) === root(i) && toneSim(x.one.tone, y.one.tone) > .47) ? .7 : 0)));
    let best = -1; C.forEach((_, i) => { const k = root(i); if (best < 0 || size.get(k) >= size.get(best)) best = k; }); const big = C.filter((_, i) => root(i) === best).length, alone = A.length > 1 && need === 1 && big === 1 && !A.some((_, j) => root(C.length + j) === best); // 見本を1つ足すとき：いまの見本と違えば、もう1回だけ確かめる
    if (C.length > 2 || alone) C.forEach((x, i) => { x.odd = big > 1 ? root(i) !== best : alone; }); const good = C.filter(x => !x.odd), mixed = C.length > 2 && big < 2, enough = good.length >= need && !mixed || C.length >= need + 2; // どうしても似ていない音（毎回変わる音）でも、2回余分に鳴らせば終わる
    this.top = Math.max(this.top, Math.min(need, mixed ? Math.min(need - 1, C.length) : good.length)); return { n: enough ? need : this.top, done: enough, items: (good.length >= need ? good : C).slice(-need).map(x => ({ start: x.start, clip: x.one })), marks: C.map(x => !!x.odd), odd: C.filter(x => x.odd).length, mixed, quiet: true };
  }
  pick() { // 騒がしい部屋：同じ高さの組み合わせをもつ音が集まれば、それを選ぶ（鈴など）。集まらないうちに大きな音がそろえば、そちらを選ぶ（手拍子など）
    const end = Math.max(...this.items.map(x => x.start)), I = this.items.filter(x => x.clip && end - x.start < SR * 11), T = I.filter(x => x.clip.tone), L = I.filter(x => x.loud), { need, known } = this, sim = (a, b) => toneSim(a.clip.tone, b.clip.tone); let best = [], score = 0;
    for (const a of T) { const g = T.filter(b => b === a || sim(a, b) > .38 && (!known.length || known.some(k => toneSim(k.tone, b.clip.tone) > .3))), v = g.reduce((s, b) => s + (b === a ? 0 : sim(a, b)), 0); if (v > score || !best.length) { best = g; score = v; } } const tn = best.length, tight = tn > 1 ? score / (tn - 1) : 0;
    if (tn >= need && (tight > .47 || tn > need && tight > .42 || need < 3)) return { n: need, done: true, items: best.slice(-need) };
    if (L.length >= need + (tn > 2 ? 2 : 0) && L.filter(x => !x.clip.tone).length >= L.length * .5 || L.length >= need + 4) return { n: need, done: true, items: L.slice(-need) };
    return { n: Math.min(need - 1, Math.max(tn > 1 ? tn : 0, tn < 3 ? L.length : 0, T.length || L.length ? 1 : 0)), done: false, items: best };
  }
}

/* ===== backdrop.js ===== */
// 「何もないとき」：反応していない間も流れつづける背景。反応は、この上に重なる
const BG_GAIN = .3, BG_DUCK = .38; // 背景の音は小さめに。反応している間は、さらに下げる
function loopable(ctx, buf) { // つなぎ目が目立たない繰り返しにする。短い音は、間をあけて繰り返す
  const sr = buf.sampleRate, x = buf.getChannelData(0), n = x.length; if (n < 2.5 * sr) { const o = ctx.createBuffer(1, Math.round(4 * sr), sr); o.copyToChannel(Float32Array.from(x), 0); return o; }
  const f = Math.min(Math.round(sr * 1.2), n >> 2), m = n - f, y = new Float32Array(m); y.set(x.subarray(0, m)); for (let i = 0; i < f; i++) { const a = i / f; y[i] = x[i] * Math.sqrt(a) + x[m + i] * Math.sqrt(1 - a); }
  const o = ctx.createBuffer(1, m, sr); o.copyToChannel(y, 0); return o;
}
class Backdrop {
  constructor(env) { Object.assign(this, { env, pic: null, snd: null, sndMax: 1, picMax: 1, vis: 0, level: 0, now: null, shown: null }); }
  update(want, busy) { // want: 鳴らしてよいか  busy: 反応しているか
    const { ctx, out } = this.env, id = want ? this.snd : null, t = ctx.currentTime; if ((this.now?.id || null) !== id) {
      if (this.now) { const o = this.now; o.k.gain.setTargetAtTime(0, t, .12); o.src.stop(t + .9); this.now = null; }
      const b = id && this.env.sound(id); if (b) { const live = b.by?.script.live && b.by.run.state === 'run', src = live ? b.by.run.source() : ctx.createBufferSource(), k = ctx.createGain(); if (!live) src.buffer = loopable(ctx, b); src.loop = true; k.gain.value = 0; src.connect(k).connect(out); src.start(t); this.now = { id, src, k, lv: -1 }; }
    }
    if (this.now) { const lv = BG_GAIN * volOf(this) * (busy ? BG_DUCK : 1); if (lv !== this.now.lv) { this.now.k.gain.setTargetAtTime(lv, t, busy ? .06 : .7); this.now.lv = lv; } this.level = lv; } else this.level = 0;
  }
  layer(dt) { const m = this.env.picture(this.pic); if (m !== this.shown) { this.vis = 0; this.shown = m; } if (!m) return null; this.vis = Math.min(1, this.vis + dt / .8); return { mat: m, move: 'still', power: 0, max: picOf(this), alpha: smooth(this.vis), backdrop: true }; }
}
// 背景の音そのものを「反応しない音」の見本にする（鳥の声や物音が入っていても、きっかけと取り違えないように）
function backdropClips(buf, gain) {
  const x = buf.getChannelData(0), r = buf.sampleRate / SR, n = Math.floor(x.length / r), y = new Float32Array(n); for (let i = 0; i < n; i++) { const a = Math.floor(i * r), b = Math.max(a + 1, Math.floor((i + 1) * r)); let s = 0; for (let j = a; j < b; j++) s += x[j]; y[i] = s / (b - a) * gain; }
  const F = [], E = [], bg = new Float32Array(NMEL); for (let i = 0; i + WIN <= n; i += HOP) { F.push(melFrame(y, i)); let s = 0; for (let j = i; j < i + HOP; j++) s += y[j] * y[j]; E.push(Math.sqrt(s / HOP)); } F.forEach(f => f.forEach((v, k) => bg[k] += v / F.length));
  const N = CUT[1], rise = []; for (let i = 3; i + N < F.length; i++) rise.push([E[i] / (Math.max(E[i - 1], E[i - 2], E[i - 3]) + 1e-4), i]); rise.sort((a, b) => b[0] - a[0]); const at = []; for (const [, i] of rise) { if (at.length >= 16) break; if (at.every(j => Math.abs(i - j) > 15)) at.push(i); } for (let i = 0; i + N < F.length && at.length < 26; i += Math.max(60, F.length / 10 | 0)) at.push(i);
  return at.map(i => ({ f: F.slice(i, i + N), bg: bg.slice(), peak: E[i] }));
}

/* ===== intro.js ===== */
// 「はじまり」：見せる画面に入ったとき、最初に1回だけ流す絵・動画・音。世界観や体験のしかたを伝える場面
// 流れている間はカードを反応させない。しばらく反応がなければ待機に戻り、次の人が反応させたら、もう一度流す
const PIC_SEC = 5, AFTER = .8, TWICE = 8, IDLES = [[30, '30秒'], [60, '1分'], [120, '2分'], [300, '5分'], [0, 'しない']]; // 絵だけのときに見せる秒数／終わった直後に反応を止めておく秒数／音の反応が2回つづいたとみなす秒数
class Opening {
  constructor(env) { Object.assign(this, { env, run: null, state: 'off', last: 0, hits: [], seen: new Map(), cool: 0, moved: 0 }); } // state：off つくる画面　live 体験中　wait 待機中
  get playing() { return !!this.run || !!this.soon; }
  get has() { const o = this.env.opening(); return o.on !== false && !!(this.env.picture(o.pic) || this.env.sound(o.snd)); }
  async play(preview) {
    clearTimeout(this.soon); this.soon = 0; this.stop(true); const { env } = this, { ctx, out } = env, o = env.opening(), m = env.picture(o.pic), a = env.sound(o.snd); if (!m && !a || o.on === false) return false;
    const R = this.run = { o, preview, left: 0, vis: 0, end: 0, nodes: [], gain: ctx.createGain(), mat: m, t: performance.now() }, part = () => { R.left++; let once = false; return () => { if (once) return; once = true; if (--R.left === 0 && this.run === R) this.finish(); }; }, all = part(); env.quiet(); R.gain.gain.value = volOf(o); R.gain.connect(out);
    if (m?.video) { // カードの動画（音なしで繰り返す）とは別に、頭から1回だけ流す
      const v = document.createElement('video'), done = part(), talk = o.talk !== false; v.playsInline = true; v.preload = 'auto'; v.muted = !talk; v.src = R.url = URL.createObjectURL(m.blob); R.v = v; R.mat = { id: 'intro', el: v, w: m.w, h: m.h, video: true, blob: m.blob }; v.onended = done; v.onerror = () => { env.say('「はじまり」の動画を流せませんでした'); done(); }; R.done = done;
      if (talk) try { const n = ctx.createMediaElementSource(v); n.connect(R.gain); R.nodes.push(n); } catch (e) { console.error(e); }
      try { await v.play(); } catch (e) { if (this.run !== R) return true; if (e.name === 'NotAllowedError') { v.muted = true; env.say('ブラウザの制限で、動画の音を出せませんでした'); await v.play().catch(done); } else if (e.name !== 'AbortError') { console.error(e); done(); } } if (this.run !== R) return true; R.at = -1; R.moved = performance.now();
    }
    if (a) { const s = ctx.createBufferSource(); s.buffer = a; s.onended = part(); s.connect(R.gain); s.start(); R.nodes.push(s); env.onPlay?.(); } else if (m && !m.video) { const d = part(); R.timer = setTimeout(d, PIC_SEC * 1000); }
    all(); return true;
  }
  finish() { const R = this.run; if (!R || R.end) return; R.end = performance.now(); this.hush(R); } // 絵をゆっくり消しながら「何もないとき」へ
  hush(R) { clearTimeout(R.timer); try { R.v?.pause(); } catch (e) { } R.gain.gain.setTargetAtTime(0, this.env.ctx.currentTime, .06); setTimeout(() => { for (const n of R.nodes) { try { n.stop?.(); } catch (e) { } n.disconnect(); } R.gain.disconnect(); if (R.v) { R.v.onended = R.v.onerror = null; R.v.removeAttribute('src'); R.v.load(); URL.revokeObjectURL(R.url); } }, 400); }
  stop(silent) { const R = this.run; if (!R) return; if (!R.end) this.hush(R); this.run = null; this.env.forget('intro'); if (!silent) this.after(); }
  skip() { if (this.run && !this.run.end) this.finish(); }
  after() { this.cool = performance.now() + AFTER * 1000; this.last = performance.now(); this.hits = []; setTimeout(() => { if (!this.run && this.state !== 'wait') this.env.resume(); }, AFTER * 1000); this.env.changed(); }
  enter() { this.state = 'live'; this.last = performance.now(); this.hits = []; if (this.has) { this.env.quiet(); this.soon = setTimeout(() => this.play(), 500); } } // 見せる画面に入った（全画面に切り替わるのを少し待つ）
  leave() { this.state = 'off'; clearTimeout(this.soon); this.soon = 0; this.stop(true); this.cool = 0; }
  rest() { this.state = 'wait'; this.hits = []; this.seen.clear(); this.moved = 0; this.env.quiet(true); this.env.changed(); }
  hear(type, id, s, kind) { // きっかけが届いた。true を返したら、カードには伝えない
    const now = performance.now(); if (this.playing || now < this.cool) return true; if (this.state === 'live') { if (type === 'on' || type === 'hold' && (kind === 'obj' && s > .2 || kind === 'act')) this.last = now; return false; } if (this.state !== 'wait') return false;
    // 待機中：騒音の誤反応1回では始めない。音は2回、物は少しのあいだ映っているか、動かされたら始める
    if (kind === 'hit') return type === 'on' && this.next(), true; // 一瞬のふるまいは、1回で始める
    if (kind === 'act') { if (type === 'on') { this.seen.set(id, now); this.env.notice(); } else if (type === 'off') this.seen.delete(id); else if (now - (this.seen.get(id) ?? now) > 300) return this.next(); return true; } // つづくふるまいは、0.3秒ほど続いたら始める
    if (type === 'on') { if (kind === 'obj') this.seen.set(id, now); else { this.hits = this.hits.filter(t => now - t < TWICE * 1000).concat(now); if (this.hits.length > 1) return this.next(); this.env.notice(); } } else if (type === 'off') this.seen.delete(id);
    else if (kind === 'obj') { const t = this.seen.get(id); if (t && now - t > 800) return this.next(); this.moved = s > .35 ? this.moved + 1 : 0; if (!t && this.moved > 6) return this.next(); } return true;
  }
  next() { this.state = 'live'; this.play(); return true; }
  tick(now) { const o = this.env.opening(), w = o.idle ?? 60; if (this.state === 'live' && !this.run && w && now - this.last > w * 1000 && this.has) this.rest(); else if (this.state === 'wait' && (!w || !this.has)) { this.state = 'live'; this.last = now; }
    const R = this.run; if (!R) return; const g = volOf(R.o); if (!R.end && g !== R.g) { R.g = g; R.gain.gain.setTargetAtTime(g, this.env.ctx.currentTime, .03); } if (R.v && !R.end && !R.v.ended) { if (R.v.currentTime !== R.at) { R.at = R.v.currentTime; R.moved = now; } else if (now - R.moved > 6000) { console.warn('はじまりの動画が進まない'); R.done(); } } } // 動画が途中で固まっても、体験が止まらないように
  layer(dt) { // いまの絵。null なら絵なし
    const R = this.run; if (!R) return null; if (R.end) { R.vis -= dt / .9; if (R.vis <= 0 || !R.mat && performance.now() - R.end > 300) { this.stop(); return null; } } else if (!R.v || R.v.readyState >= 2) R.vis = Math.min(1, R.vis + dt / .5);
    return R.mat ? { mat: R.mat, move: 'none', power: 0, max: picOf(R.o), alpha: smooth(clamp(R.vis)) } : null;
  }
  get cover() { return this.soon ? !!this.env.picture(this.env.opening().pic) : !!this.run && !!this.run.mat && !this.run.end; } // 絵が出ている間は、背景を出さない。音だけなら背景を見せたまま
}

/* ===== watch.js ===== */
// カメラ：見分ける処理はGPUで行い、画面のなめらかさを保つ
class Watcher {
  constructor(eye, tf) { Object.assign(this, { eye, tf, objects: [], none: [], cv: newCanvas(EYE_W, EYE_H), small: newCanvas(72, 56), speedOf: makeSpeed(), speed: 0, recent: [], state: new Map(), maps: {} }); this.g = this.cv.getContext('2d', { willReadFrequently: true }); this.sg = this.small.getContext('2d', { willReadFrequently: true }); this.sg.imageSmoothingQuality = 'high'; }
  grab(video, cv = this.cv, g = this.g) { // 見えている枠（9:7）と同じ範囲を切り出す
    const vw = video.videoWidth || video.width, vh = video.videoHeight || video.height, r = cv.width / cv.height, w = Math.min(vw, vh * r), h = w / r; g.drawImage(video, (vw - w) / 2, (vh - h) / 2, w, h, 0, 0, cv.width, cv.height);
  }
  input() { const d = this.g.getImageData(0, 0, EYE_W, EYE_H).data, x = new Float32Array(EYE_W * EYE_H * 3); for (let i = 0, j = 0; i < d.length; i += 4) { x[j++] = d[i] / 127.5 - 1; x[j++] = d[i + 1] / 127.5 - 1; x[j++] = d[i + 2] / 127.5 - 1; } return this.tf.tensor4d(x, [1, EYE_H, EYE_W, 3]); }
  async cells() { const t = this.tf.tidy(() => this.eye(this.input())), a = await t.data(); t.dispose(); return normCells(a); } // 見本1枚ぶん
  async shot(video) { this.grab(video); const jpg = this.cv.toDataURL('image/jpeg', .85); return { z: await this.cells(), jpg }; }
  async fromJpg(jpg) { const im = new Image(); im.src = jpg; await im.decode(); this.g.drawImage(im, 0, 0, EYE_W, EYE_H); return { z: await this.cells(), jpg }; }
  async setNone(shots, pause) { this.none = shots; this.bankT?.dispose(); const F = CELL * DIM, b = new Float32Array(shots.length * F); shots.forEach((s, i) => b.set(s.z, i * F)); this.bankT = this.tf.tensor2d(b, [shots.length * CELL, DIM]); for (const o of this.objects) await this.build(o.id, o.shots, pause); }
  async build(id, shots, pause) {
    const old = this.objects.find(o => o.id === id), o = { id, shots }; if (this.none.length && shots.length) { const m = await buildObject(this.none.map(s => s.z), shots.map(s => s.z), pause); o.hi = m.hi; o.lo = m.lo; o.cT = this.tf.tensor2d(m.cells, [m.cells.length / DIM, DIM]); o.pT = this.tf.tensor2d(m.pools, [shots.length, DIM]); }
    this.objects = this.objects.filter(x => x !== old).concat(o); old?.cT?.dispose(); old?.pT?.dispose(); return o;
  }
  remove(id) { const o = this.objects.find(x => x.id === id); this.objects = this.objects.filter(x => x !== o); o?.cT?.dispose(); o?.pT?.dispose(); this.state.delete(id); }
  async look(video) { // いまの1枚に、覚えた物がどれくらい写っているか {id: 0..1+}
    const ob = this.objects.filter(o => o.cT); if (!ob.length || !this.bankT) return {}; this.grab(video); const tf = this.tf;
    const t = tf.tidy(() => {
      let z = tf.reshape(this.eye(this.input()), [CELL, DIM]); z = tf.div(z, tf.add(tf.norm(z, 2, 1, true), 1e-6)); const bg = tf.max(tf.matMul(z, this.bankT, false, true), 1), w = tf.add(tf.square(tf.relu(tf.sub(tf.sub(1, bg), .15))), 1e-6);
      let p = tf.sum(tf.mul(z, tf.expandDims(w, 1)), 0, true); p = tf.div(p, tf.norm(p)); const out = [bg]; for (const o of ob) out.push(tf.max(tf.matMul(z, o.cT, false, true), 1), tf.reshape(tf.matMul(p, o.pT, false, true), [-1])); return tf.concat(out);
    });
    const a = await t.data(); t.dispose(); const bg = a.slice(0, CELL), r = {}, maps = {}; let i = CELL; for (const o of ob) { const s = a.slice(i, i + CELL), q = a.slice(i += CELL, i += o.shots.length); maps[o.id] = s.map((v, c) => v - bg[c]); r[o.id] = (eyeScore(s, bg, q) - o.lo) / Math.max(.05, o.hi - o.lo); } this.maps = maps; return r;
  }
  decide(scores, t) { // 数回ぶんをならして、出た・消えたを決める
    const ev = []; let best = 0; for (const id in scores) { const s = this.state.get(id) || { v: 0, on: false, low: t, speed: 0, hist: [] }; s.v += (clamp(scores[id], -.5, 1.3) - s.v) * .55; this.state.set(id, s); best = Math.max(best, s.v); }
    for (const id in scores) { const s = this.state.get(id), ok = s.v > (s.on ? .33 : .52) && s.v > best - .35; if (ok) s.low = t; if (!s.on && ok) { s.on = true; ev.push({ type: 'on', id }); } else if (s.on && t - s.low > .35) { s.on = false; ev.push({ type: 'off', id }); } } return ev;
  }
  reset() { // カメラを止めたとき：反応中の物の一覧を返し、見えていた状態を忘れる
    const on = [...this.state].filter(([, s]) => s.on).map(([id]) => id); this.state.clear(); this.recent = []; this.speed = 0; this.maps = {}; this.speedOf = makeSpeed(); return on; }
  motion(video, t) { this.grab(video, this.small, this.sg); return this.move(this.sg.getImageData(0, 0, 72, 56).data, t); }
  move(rgba, t) { // 画面全体の動き（メーター用）と、映っている物ごとの動き
    const f = this.speedOf(rgba, t); if (!f) { for (const s of this.state.values()) s.shake = false; return this.speed; } this.recent.push(f); while (t - this.recent[0].t > .7) this.recent.shift(); this.speed = follow(this.speed, force(speedIn(f)));
    const on = [...this.state].filter(([, s]) => s.on).map(([id]) => id), Z = this.zones(on); for (const id of on) {
      const s = this.state.get(id), h = s.hist, v = speedIn(f, Z[id]); h.push(v); if (h.length > 3) h.shift(); s.speed = follow(s.speed, force(v));
      const [a, p, c] = h; s.shake = h.length > 2 && p > .27 && p >= c && p >= a && t - (s.lastShake || 0) > .3; if (s.shake) s.lastShake = t; // 振った瞬間
    } return this.speed;
  }
  zones(ids, grow) { const m = {}; for (const id of ids) if (this.maps[id]) m[id] = this.maps[id]; return zonesOf(m, grow); }
  arrive(id) { // 出てきたときの勢い：その物がいるあたりの、直前の動き
    const ids = [...this.state].filter(([i, s]) => s.on || i === id).map(([i]) => i), z = this.zones(ids, 1)[id], s = this.state.get(id), v = force(Math.max(0, ...this.recent.map(f => speedIn(f, z)))); if (s) { s.hist = []; s.speed = v; } return v;
  }
}
const force = v => clamp((v - .05) / .47) ** .8, follow = (a, s) => a + (s - a) * (s > a ? .6 : .12);

/* ===== store.js ===== */
// 作品の置き場（ブラウザの中の IndexedDB）。作品1つは「組み立て（軽い）」と「部品（素材・見本。重い）」に分けて置き、変わった部品だけを書く。
// 1回の保存は1つのまとまり（トランザクション）なので、途中で閉じられても、前の状態か新しい状態のどちらかが必ず残る
const DB_NAME = 'kankaku-henkan-phone-out', FILE_TAG = 'kankaku-henkan', EXT_TAG = 'kankaku-henkan-ext'; // EXT_TAG：拡張機能を使った作品の印。試作版8までのアプリは、この印の作品を開かず、一覧に残したままにする
const ask = r => new Promise((ok, ng) => { r.onsuccess = () => ok(r.result); r.onerror = () => ng(r.error); }), done_ = tx => new Promise((ok, ng) => { tx.oncomplete = () => ok(); tx.onabort = () => ng(tx.error || Error('保存が中断されました')); tx.onerror = () => 0; });
const partsOf = id => IDBKeyRange.bound(id + '/', id + '/\uffff');
class Shelf {
  static async open(idb = globalThis.indexedDB, name = DB_NAME) {
    if (!idb) throw Error('このブラウザには保存の場所がありません'); const r = idb.open(name, 1); r.onupgradeneeded = () => { const d = r.result; d.createObjectStore('works', { keyPath: 'id' }); d.createObjectStore('docs'); d.createObjectStore('parts'); };
    const s = new Shelf(); s.db = await Promise.race([ask(r), new Promise((_, ng) => setTimeout(() => ng(Error('保存の場所を開けません')), 6000))]); s.db.onversionchange = () => s.db.close(); return s;
  }
  tx(mode, ...stores) { const t = this.db.transaction(stores.length ? stores : ['works', 'docs', 'parts'], mode, { durability: 'strict' }); return t; }
  async list() { return (await ask(this.tx('readonly', 'works').objectStore('works').getAll())).sort((a, b) => b.at - a.at); }
  async read(id) { const t = this.tx('readonly'), P = t.objectStore('parts'), [meta, doc, keys, vals] = await Promise.all([ask(t.objectStore('works').get(id)), ask(t.objectStore('docs').get(id)), ask(P.getAllKeys(partsOf(id))), ask(P.getAll(partsOf(id)))]); if (!meta || !doc) return null; return { meta, doc, parts: new Map(keys.map((k, i) => [k.slice(id.length + 1), vals[i]])) }; }
  async write(meta, doc, add, drop, rev) { // rev：前に自分が書いた版の番号。ほかのタブが先に書いていたら 'conflict' を返し、何も書かない
    const t = this.tx('readwrite'), end = done_(t), W = t.objectStore('works'); let clash = false; const q = W.get(meta.id);
    q.onsuccess = () => { if ((q.result?.rev || 0) !== rev) { clash = true; return; } try { W.put({ ...meta, rev: rev + 1 }); t.objectStore('docs').put(doc, meta.id); const P = t.objectStore('parts'); for (const [k, v] of add) P.put(v, meta.id + '/' + k); for (const k of drop) P.delete(meta.id + '/' + k); } catch (e) { this.err = e; t.abort(); } };
    try { await end; } catch (e) { throw this.err || e; } finally { this.err = null; } return clash ? 'conflict' : rev + 1;
  }
  async rename(id, name) { const t = this.tx('readwrite', 'works'), end = done_(t), W = t.objectStore('works'), m = await ask(W.get(id)); if (m) W.put({ ...m, name }); await end; }
  async copy(id, to, name) { const o = await this.read(id); if (!o) return; const r = await this.write({ ...o.meta, id: to, name, at: Date.now() }, o.doc, o.parts, [], 0); return r; }
  async remove(id) { const t = this.tx('readwrite'), end = done_(t); t.objectStore('works').delete(id); t.objectStore('docs').delete(id); t.objectStore('parts').delete(partsOf(id)); await end; }
}
// 同じ作品を2つのタブで同時に開かないための印。取れなければ null
const LOCK = id => DB_NAME + '/' + id;
function holdWork(id) { const L = globalThis.navigator?.locks; if (!L) return Promise.resolve(() => 0); return new Promise(ok => { L.request(LOCK(id), { ifAvailable: true }, l => l ? new Promise(free => ok(free)) : ok(null)).catch(() => ok(() => 0)); }); }
async function heldWorks() { try { return new Set((await navigator.locks.query()).held.map(l => l.name)); } catch (e) { return new Set(); } }

/* ===== main.js ===== */
const $ = s => document.querySelector(s), el = (tag, props = {}, ...kids) => { const e = document.createElement(tag); for (const k in props) k in e && k !== 'style' ? e[k] = props[k] : e.setAttribute(k, props[k]); e.append(...kids.filter(k => k != null)); return e; };
const countMade = () => S.mats.filter(m => !m.sample).length + 1, uid = () => 'x' + Math.random().toString(36).slice(2, 9), pause = () => new Promise(r => setTimeout(r)), sleep = ms => new Promise(r => setTimeout(r, ms));
const ICON = { eye: 'M2 12s4-7 10-7 10 7 10 7-4 7-10 7S2 12 2 12zM12 9a3 3 0 100 6 3 3 0 000-6z', ear: 'M7 10a5 5 0 0110 0c0 4-4 4.500-4 8a3 3 0 01-5.500 1.500M10 10.500a2 2 0 014 0c0 1.500-1.500 2-1.500 3', play: 'M7 4.500v15l12-7.500z', cam: 'M3 8h4l2-3h6l2 3h4v11H3zM12 10a3.500 3.500 0 100 7 3.500 3.500 0 000-7z', film: 'M3 6h12v12H3zM15 10l6-3v10l-6-3z', mic: 'M12 3a3 3 0 00-3 3v6a3 3 0 006 0V6a3 3 0 00-3-3zM5 11a7 7 0 0014 0M12 18v3', file: 'M4 5h6l2 3h8v11H4z', hand: 'M8 13V5.500a1.500 1.500 0 013 0V11V4a1.500 1.500 0 013 0v7V5.500a1.500 1.500 0 013 0V14c0 4-2 7-6 7-3 0-4.500-1.500-6-4l-2-4a1.500 1.500 0 012.500-1.500z', x: 'M6 6l12 12M18 6L6 18' };
const icon = n => { const s = document.createElementNS('http://www.w3.org/2000/svg', 'svg'), p = document.createElementNS('http://www.w3.org/2000/svg', 'path'); s.setAttribute('viewBox', '0 0 24 24'); s.setAttribute('class', 'i i-' + n); p.setAttribute('d', ICON[n]); s.append(p); return s; };
const newIntro = () => ({ id: 'intro', pic: null, snd: null, picMax: 1, sndMax: 1, talk: true, idle: 60, on: true }); // talk：動画に付いている音も鳴らす　idle：何秒反応がなければ、次の人のために待機へ戻すか（0は戻さない）
const newBg = () => ({ id: 'bg', pic: null, snd: null, picMax: 1, sndMax: 1, on: true });
const S = { ctx: null, watch: null, listen: null, stage: null, video: null, trigs: [], mats: [], cards: [], none: { obj: false, snd: false }, noneWith: {}, bg: newBg(), intro: newIntro(), open: null, back: null, cam: false, mic: false, players: new Map(), live: new Map(), teaching: null };
const trig = id => S.trigs.find(t => t.id === id), mat = id => S.mats.find(m => m.id === id);

function say(msg, bad) { const t = $('#toast'); t.textContent = msg; t.className = bad ? 'bad show' : 'show'; clearTimeout(say.t); say.t = setTimeout(() => t.className = '', bad ? 9000 : 3500); }
window.addEventListener('error', e => say('うまく動かないところがありました：' + e.message, true)); window.addEventListener('unhandledrejection', e => say('うまく動かないところがありました：' + (e.reason?.message || e.reason), true));

/* ---------- はじめる ---------- */
const b64 = id => { const s = atob($('#' + id).textContent.trim()), a = new Uint8Array(s.length); for (let i = 0; i < s.length; i++) a[i] = s.charCodeAt(i); return a.buffer; };
async function start(withDevices) {
  const note = t => { $('#startNote').textContent = t; }; document.body.classList.add('loading');
  try {
    S.ctx?.close?.(); const ctx = S.ctx = new (window.AudioContext || window.webkitAudioContext)({ latencyHint: 'interactive' }); ctx.resume(); buildAudio(ctx); let streams = {};
    if (withDevices) { note('ブラウザの確認が出たら「許可」を押してください'); streams = await openDevices(); }
    note('見分ける力を準備しています…'); await sleep(60); await tf.setBackend('webgl').catch(() => false); if (tf.getBackend() !== 'webgl') { await tf.setBackend('cpu'); say('このPCでは見分ける処理が遅くなります（GPUが使えません）', true); } await tf.ready();
    S.watch = new Watcher(makeEye(tf, loadNet(tf, JSON.parse($('#mnv2-spec').textContent), b64('mnv2-bin'))), tf); await pause();
    S.listen = new Listener(makeEar(tf, loadNet(tf, JSON.parse($('#yam-spec').textContent), b64('yam-bin'))), tf); await pause();
    S.watch.g.fillRect(0, 0, EYE_W, EYE_H); await S.watch.cells(); await S.listen.embed([{ p: new Float32Array(96 * NMEL), sp: null }]); // 準備運動
    S.stage = new Stage($('#stage')); addSamples(ctx); S.back = new Backdrop(env); S.open = new Opening(env); if (!S.cards.length) { note('作品を開いています…'); await startWorks(); }
    S.video = $('#cam'); S.listen.outLevel = outLevel; S.listen.onEvent = onSound; if (streams.video) await camOn(streams.video); if (streams.audio) micOn(streams.audio); showDevices(); document.body.classList.remove('loading'); document.body.classList.add('ready'); requestAnimationFrame(frame); lookLoop(); render(); simAsked();
  } catch (e) { document.body.classList.remove('loading'); note(e.message || String(e)); console.error(e); }
}
/* カメラとマイクのスイッチ：オフの間は、見分けだけでなくカメラ・マイクの使用そのものを止める。覚えた見本は残る */
async function camOn(st) { S.video.srcObject = st; await S.video.play(); S.camAt = performance.now(); S.cam = true; st.getVideoTracks()[0].onended = () => { if (S.video.srcObject === st) { camOff(); say('カメラが切れました。もう一度オンにしてください。', true); } }; }
function camOff() { S.cam = false; for (const t of S.video.srcObject?.getTracks() || []) t.stop(); S.video.srcObject = null; for (const id of S.watch.reset()) signal('off', id); showDevices(); render(); }
function micOn(st) { S.audioStream = st; S.listen.attach(S.ctx, st, S.tap); S.mic = true; st.getAudioTracks()[0].onended = () => { if (S.audioStream === st) { micOff(); say('マイクが切れました。もう一度オンにしてください。', true); } }; }
function micOff() { S.mic = false; S.listen.detach(); for (const t of S.audioStream?.getTracks() || []) t.stop(); S.audioStream = null; showDevices(); render(); }
function showDevices() { document.body.classList.toggle('nocam', !S.cam); document.body.classList.toggle('nomic', !S.mic); for (const [q, on, n] of [['#camsw', S.cam, 'カメラ'], ['#micsw', S.mic, 'マイク']]) { const b = $(q); b.classList.toggle('on', on); b.setAttribute('aria-checked', on); b.title = on ? `${n}を止める` : `${n}を使う`; } }
async function flip(b, kind) { // kind: 'cam' | 'mic'
  if (S[kind]) return kind === 'cam' ? camOff() : micOff(); b.disabled = true; try { const st = await navigator.mediaDevices.getUserMedia(kind === 'cam' ? { video: WANT_V } : { audio: WANT_A }); await (kind === 'cam' ? camOn(st) : micOn(st)); } catch (e) { say(why(e, kind === 'cam' ? 'カメラ' : 'マイク'), true); } finally { b.disabled = false; showDevices(); render(); }
}
$('#camsw').onclick = e => flip(e.currentTarget, 'cam'); $('#micsw').onclick = e => flip(e.currentTarget, 'mic');
const WANT_V = { width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 30 } }, WANT_A = { echoCancellation: false, noiseSuppression: false, autoGainControl: false };
const why = (e, w) => e.name === 'NotAllowedError' ? `${w}が許可されていません。アドレス欄の左のアイコンから許可して、ページを開き直してください。Macでは「システム設定 → プライバシーとセキュリティ → ${w}」でChromeをオンにします。` : e.name === 'NotFoundError' ? `${w}が見つかりません。` : e.name === 'NotReadableError' ? `${w}をほかのアプリ（Zoomなど）が使っています。終了してから、もう一度押してください。` : `${w}：${e.message}`;
async function openDevices() {
  const md = navigator.mediaDevices, out = {}, V = WANT_V, A = WANT_A; if (!md?.getUserMedia) throw Error('このブラウザではカメラが使えません。Google Chrome で開いてください。');
  try { const s = await md.getUserMedia({ video: V, audio: A }); out.video = new MediaStream(s.getVideoTracks()); out.audio = new MediaStream(s.getAudioTracks()); return out; } catch (e) { }
  let ev, ea; try { out.video = await md.getUserMedia({ video: V }); } catch (e) { ev = why(e, 'カメラ'); } try { out.audio = await md.getUserMedia({ audio: A }); } catch (e) { ea = why(e, 'マイク'); }
  if (!out.video && !out.audio) throw Error(ev + ' ' + ea); if (ev || ea) say(ev || ea, true); return out;
}
function buildAudio(ctx) { // 重なっても割れないように、全体の音量を自動で抑える
  const m = S.out = ctx.createGain(), c = ctx.createDynamicsCompressor(), g = ctx.createGain(), an = S.an = ctx.createAnalyser(); m.gain.value = .9; c.threshold.value = -14; c.ratio.value = 12; c.attack.value = .002; c.release.value = .18; g.gain.value = .85; an.fftSize = 1024; const lim = ctx.createWaveShaper(), half = ctx.createGain(), N = 4097, cv = new Float32Array(N); half.gain.value = .5; for (let i = 0; i < N; i++) { const x = (i / (N - 1) * 2 - 1) * 2, a = Math.abs(x); cv[i] = a <= .84375 ? x : Math.sign(x) * (.84375 + .15 * Math.tanh((a - .84375) / .15)); } lim.curve = cv; // 音を重ねても割れないように、大きすぎるところだけ丸める。1つの音はここまで届かない
  m.connect(c).connect(g).connect(half).connect(lim).connect(ctx.destination); lim.connect(an); S.tap = lim; S.room = makeRoom(ctx); S.anBuf = new Float32Array(1024);
}
function outLevel() { const t = performance.now(); if (t - (outLevel.t || 0) > 15) { outLevel.t = t; S.an.getFloatTimeDomainData(S.anBuf); let s = 0; for (const v of S.anBuf) s += v * v; const r = Math.sqrt(s / 1024); outLevel.v = Math.max(r, (outLevel.v || 0) * .93); } return outLevel.v || 0; }
function addSamples(ctx) {
  const pic = (id, name, cv) => S.mats.some(m => m.id === id) || S.mats.push({ id, name, kind: 'pic', el: cv, w: cv.width, h: cv.height, thumb: thumb(cv), sample: true }), snd = (id, name, buf) => S.mats.some(m => m.id === id) || S.mats.push({ id, name, kind: 'snd', buf, thumb: waveThumb(buf), sample: true });
  pic('mochi', 'お餅の絵', drawMochi()); pic('marble', 'マーブル', drawMarble()); pic('ice', '氷', drawIce()); pic('night', '夜の森', drawNight()); snd('po', 'ぽ', soundPo(ctx)); snd('glass', 'しゃらん', soundGlass(ctx)); snd('breeze', 'そよかぜ', soundBreeze(ctx));
}
function thumb(src, w = src.width || src.videoWidth, h = src.height || src.videoHeight) { const c = newCanvas(160, 120), g = c.getContext('2d'), k = Math.min(160 / w, 120 / h); g.drawImage(src, (160 - w * k) / 2, (120 - h * k) / 2, w * k, h * k); return c.toDataURL('image/png'); }
function waveThumb(buf) { const c = newCanvas(160, 120), g = c.getContext('2d'), x = buf.getChannelData(0), n = 26; let mx = 0; const v = Array.from({ length: n }, (_, i) => { let m = 0; for (let j = Math.floor(i / n * x.length), e = Math.floor((i + 1) / n * x.length); j < e; j += 3) m = Math.max(m, Math.abs(x[j])); mx = Math.max(mx, m); return m; }); g.fillStyle = '#1d1a26'; v.forEach((m, i) => { const h = Math.max(4, m / (mx || 1) * 92); g.beginPath(); g.roundRect ? g.roundRect(10 + i * 5.4, 60 - h / 2, 3.6, h, 1.8) : g.rect(10 + i * 5.4, 60 - h / 2, 3.6, h); g.fill(); }); return c.toDataURL('image/png'); }

/* ---------- きっかけ → 反応 ---------- */
function signal(type, id, s, shake) {
  const L = S.live.get(id) || { on: false, s: 0 }; if (type === 'on') { L.on = true; L.s = s; } else if (type === 'off') L.on = false; else L.s = s; S.live.set(id, L); const q = trig(id); if (type === 'on' && q?.kind === 'act') L.hitAt = performance.now(); if (S.teaching?.quiet) return; if (S.cards.some(c => c.trig === id && c.on !== false) ? S.open.hear(type, id, s, q?.kind === 'act' ? actKind(q) : q?.kind) : S.open.playing) return;
  for (const c of S.cards) if (c.trig === id && c.on !== false) { const p = S.players.get(c.id); type === 'on' ? p.fire(s) : type === 'off' ? p.release() : p.on && p.hold(s, shake); }
}
const onSound = e => { if (e.type === 'clip') S.teaching?.onClip?.(e); else signal(e.type, e.id, e.s); };
async function lookLoop() {
  let last = 0; for (; ;) {
    const t = performance.now(); if (t - last < 75) { await sleep(75 - (t - last)); } last = performance.now(); if (!S.cam || S.video.readyState < 2 || S.watch.lock || performance.now() - S.camAt < 900) { // つないだ直後は明るさが落ち着くまで待つ
      await sleep(60); continue; }
    try { const at = S.camAt, sc = await S.watch.look(S.video); if (!S.cam || at !== S.camAt) continue; for (const k in sc) if (!trig(k)) delete sc[k]; S.scores = sc; S.lookMs = performance.now() - last; for (const e of S.watch.decide(sc, performance.now() / 1000)) signal(e.type, e.id, e.type === 'on' ? S.watch.arrive(e.id) : 0); } catch (e) { console.error(e); await sleep(500); }
    if (document.hidden) await sleep(250); else await new Promise(r => requestAnimationFrame(r));
  }
}
let prevT = 0, camT = 0;
function frame(now) { // どこかで失敗しても、画面は止めない
  requestAnimationFrame(frame); try { tick(now); } catch (e) { console.error(e); if (now - (frame.said || -1e9) > 10000) { frame.said = now; say('うまく動かないところがありました：' + e.message, true); } }
}
function tick(now) {
  const dt = Math.min(.05, (now - prevT) / 1000 || .016); prevT = now;
  if (S.cam && now - camT > 31 && S.video.readyState >= 2) { camT = now; S.watch.motion(S.video, now / 1000); for (const [id, st] of S.watch.state) if (st.on && trig(id)) signal('hold', id, st.speed, st.shake); }
  const cv = $('#stage'), r = cv.getBoundingClientRect(), k = Math.min(devicePixelRatio || 1, 2), w = Math.round(r.width * k), h = Math.round(r.height * k); if (w && (cv.width !== w || cv.height !== h)) { cv.width = w; cv.height = h; }
  const busy = S.cards.some(c => S.players.get(c.id).busy); S.back.pic = bgNow('pic'); S.back.snd = bgNow('snd'); S.back.picMax = S.bg.picMax; S.back.sndMax = S.bg.sndMax; for (const c of S.cards) { const p = S.players.get(c.id); if (p.gain) p.bus; p.step(dt); } S.back.update(!S.teaching?.hush && !S.open.playing, busy); S.open.tick(now);
  const layers = [], cover = S.open.cover, under = cover ? (S.back.vis = 0, null) : S.back.layer(dt); if (under) layers.push(under); for (const c of S.cards) { const l = S.players.get(c.id).layer(dt); if (l && !S.open.playing) layers.push(l); } { const l = S.open.layer(dt); if (l) layers.push(l); } if (S.sketch) { const l = S.sketch.layer(dt); layers.length = 0; if (l) layers.push(l); } for (const m of S.mats) if (m.video) { const use = layers.some(l => l.mat === m); if (use) ownVideo(m, layers); if (use && m.el.paused) m.el.play().catch(() => 0); if (!use && !m.el.paused) { m.el.pause(); m.el.currentTime = 0; m.el.playbackRate = 1; } }
  try { S.stage.draw(layers); } catch (e) { if (e.name === 'SecurityError') { const bad = layers.find(l => l.mat.video); if (bad) toDataUrl(bad.mat); } else throw e; } document.body.classList.toggle('playing', layers.length > 0);
  if (S.mic) $('#micbar').style.transform = `scaleX(${clamp((S.listen.db + 62) / 52)})`; $('#movebar').style.transform = `scaleX(${S.cam ? S.watch.speed : 0})`;
  for (const n of document.querySelectorAll('[data-live]')) { const L = S.live.get(n.dataset.live); const on = L?.on || now - (L?.hitAt ?? -1e9) < 350; n.classList.toggle('on', !!on); n.style.setProperty('--s', on ? L.s : 0); } if (S.teaching?.tick) S.teaching.tick(now); extTick(now, dt);
}
async function toDataUrl(m) { if (m.fixing) return; m.fixing = true; const f = new FileReader(); f.onload = () => { m.el.src = f.result; m.el.play(); }; f.readAsDataURL(m.blob); }
const ctxNow = () => S.ctx.currentTime, env = { onPlay: () => S.listen.played(), get ctx() { return S.ctx; }, get out() { return S.out; }, get room() { return S.room; }, sound: id => mat(id)?.buf, picture: id => { const m = mat(id); return m?.el ? m : null; }, opening: () => S.intro, say, forget: id => S.stage?.forget(id),
  quiet: soft => { for (const c of S.cards) { const p = S.players.get(c.id); soft ? p.release() : p.stop(); } playClip.src?.stop(); }, // カードの音と絵を止める
  resume: () => { for (const c of S.cards) { const L = S.live.get(c.trig), t = trig(c.trig); if (L?.on && (t?.kind === 'obj' || t?.kind === 'act') && c.on !== false && !S.teaching?.quiet) S.players.get(c.id).fire(L.s); } }, // はじまりの間に見せられて、いまも映っている物には反応する
  lap: c => lapOf(c), cut: c => cutOf(c), sure: id => trig(id)?.kind === 'act' ? S.dev.sure(id) : trig(id)?.kind === 'obj' && !!S.live.get(id)?.on, // 次の組へ進んでよいか：いまも確かに反応が続いているか
  notice: () => { const n = $('#notice'); n.classList.remove('go'); void n.offsetWidth; n.classList.add('go'); }, changed: () => { const b = $('#introTry'); if (b) b.lastChild.textContent = S.open.playing ? '止める' : 'ためす'; } };
function addCard(o = {}) { const c = { id: uid(), trig: null, pic: null, snd: null, move: 'poyon', power: .6, speed: .5, follow: true, picMax: 1, sndMax: 1, on: true, ...o }; if (c.set) c.set = c.set.map(x => ({ ...x })); ownCard(c); if (!MOVES[c.move] && c.move !== 'own') c.move = 'poyon'; S.cards.push(c); S.players.set(c.id, new Player(c, env)); return c; }

/* ---------- つくる画面 ---------- */
function render() {
  S.redraw = false; const box = $('#cards'); box.replaceChildren(introView(), bgView(), ...S.cards.map(cardView)); $('#add').hidden = S.cards.length >= 6;
}
// 機器やスマホからの知らせで描き直すときに使う。カードを作り直すと、開いている色の画面や選択欄は閉じ、つまみも手から離れる。
// そこで、カードの欄を使っている間と、どこかを押している間は待ち、手が離れてから1回だけ描き直す
function renderSoon() { if (usingCard()) S.redraw = true; else render(); }
let held = false, usedUp = null; const usingCard = () => { const a = document.activeElement; return held || a !== usedUp && $('#cards').contains(a) && a.matches('input:not([type=checkbox]),select'); }, drawLater = () => { if (S.redraw) setTimeout(() => S.redraw && renderSoon()); };
document.addEventListener('pointerdown', () => { held = true; usedUp = null; }, true); document.addEventListener('keydown', () => { usedUp = null; }, true); for (const k of ['pointerup', 'pointercancel']) document.addEventListener(k, () => { held = false; drawLater(); }, true); document.addEventListener('pointermove', e => { if (held && !e.buttons) { held = false; drawLater(); } }, true); // 選択欄を開くと、離した合図が届かないことがある
document.addEventListener('focusin', () => { usedUp = null; }); document.addEventListener('focusout', drawLater); document.addEventListener('change', e => { held = false; if (e.target.type !== 'color') usedUp = e.target; drawLater(); }); // 色の画面は、色を変えても開いたままのことがあるので、ほかへ移るまで待つ
function introView() { // 「はじまり」：見せる画面で最初に1回だけ流す
  const o = S.intro, m = mat(o.pic), any = o.pic || o.snd, a = el('article', { className: 'card fix intro' + (any ? '' : ' slim') + (o.on === false ? ' off' : '') }), tile = (k, m, empty) => el('button', { className: 'tile ' + k, onclick: () => { S.open.stop(); matDialog(o, k); } }, m ? el('img', { src: m.thumb, alt: '' }) : el('span', { className: 'none', textContent: 'なし' }), el('small', { textContent: m ? m.name : empty }));
  const c3 = el('div', { className: 'cell c3' }); if (!any) c3.append(el('p', { textContent: '「作品を見せる」を押したとき、最初に1回だけ流れます。世界観や遊び方を伝える場面です。' })); else {
    const go = el('button', { className: 'try', id: 'introTry', disabled: o.on === false, onclick: () => { if (o.on === false) return; S.ctx.resume(); S.open.playing ? S.open.stop() : S.open.play(true); env.changed(); } }, icon('play'), S.open.playing ? '止める' : 'ためす'), sel = el('select', {}, ...IDLES.map(([v, t]) => el('option', { value: v, textContent: t, selected: v === (o.idle ?? 60) }))); sel.onchange = () => { o.idle = +sel.value; render(); };
    if (m?.video) { const f = el('input', { type: 'checkbox', checked: o.talk !== false }); f.onchange = () => { S.open.stop(); o.talk = f.checked; render(); }; c3.append(el('label', { className: 'follow' }, f, el('span', { textContent: '動画の音も鳴らす' }))); }
    c3.append(el('label', { className: 'idle' }, el('span', { textContent: '反応がないとき、次の人に流し直す' }), sel)); if (o.idle ?? 60) c3.append(el('p', { textContent: S.bg.on === false ? '待っている間は、「何もないとき」が無効なので、何も出ません。' : '待っている間は「何もないとき」が流れます。何をすれば始まるかを、そこに入れておくと伝わります。' })); c3.append(go);
  }
  a.append(el('div', { className: 'cell c1' }, frameSwitch(o, 'intro', () => S.open.stop()), el('b', { textContent: 'はじまり' })), el('div', { className: 'cell c2' }, tile('pic', m, '絵・動画'), tile('snd', mat(o.snd), '音'), maxKnob(o, 'pic'), maxKnob(o, 'snd', null, m?.video && o.talk !== false)), c3);
  a.ondragover = e => { e.preventDefault(); a.classList.add('drop'); }; a.ondragleave = () => a.classList.remove('drop'); a.ondrop = async e => { e.preventDefault(); e.stopPropagation(); a.classList.remove('drop'); for (const f of e.dataTransfer.files) { const m = await importFile(f); if (m) o[m.kind] = m.id; } render(); }; return a;
}
function bgView() { // 「何もないとき」：いちばん上に固定した、素材を入れるだけの枠
  const b = S.bg, any = b.pic || b.snd, a = el('article', { className: 'card fix bg' + (any ? '' : ' slim') + (b.on === false ? ' off' : '') }), tile = (k, m, empty) => el('button', { className: 'tile ' + k, onclick: () => matDialog(b, k) }, m ? el('img', { src: m.thumb, alt: '' }) : el('span', { className: 'none', textContent: 'なし' }), el('small', { textContent: m ? m.name : empty }));
  const again = ['obj', 'snd'].filter(k => S.none[k] && !sameBack(k)).map(k => S.trigs.find(t => t.kind === k)).filter(Boolean), c3 = el('div', { className: 'cell c3' });
  if (again.length) c3.append(el('p', { textContent: '背景が変わりました。いまの背景のまま「何もない状態」を覚え直すと、反応が安定します。' }), el('div', { className: 'row' }, ...again.map(t => el('button', { className: 'btn', onclick: () => teach(S.cards.find(c => c.trig === t.id) || S.cards[0], t, t.kind, 'none') }, icon(t.kind === 'obj' ? 'eye' : 'ear'), t.kind === 'obj' ? 'カメラ' : 'マイク'))));
  else c3.append(el('p', { textContent: any ? '反応している間も残り、絵や音はこの上に重なります。' : 'きっかけがない間、背景として流れます。' }));
  a.append(el('div', { className: 'cell c1' }, frameSwitch(b, 'bg', bgSound), el('b', { textContent: '何もないとき' })), el('div', { className: 'cell c2' }, tile('pic', mat(b.pic), '絵・動画'), tile('snd', mat(b.snd), '音'), maxKnob(b, 'pic'), maxKnob(b, 'snd', bgSound)), c3);
  a.ondragover = e => { e.preventDefault(); a.classList.add('drop'); }; a.ondragleave = () => a.classList.remove('drop'); a.ondrop = async e => { e.preventDefault(); e.stopPropagation(); a.classList.remove('drop'); for (const f of e.dataTransfer.files) { const m = await importFile(f); if (m) { b[m.kind] = m.id; if (m.kind === 'snd') await bgSound(); } } render(); }; return a;
}
async function tuneEcho(T) { // 小さな「サー」という音で、この部屋でのスピーカーの響き方を先に学ぶ。背景が音楽でも、よく差し引けるようになる
  const { ctx } = S, n = Math.round(2 * ctx.sampleRate), b = ctx.createBuffer(1, n, ctx.sampleRate), x = b.getChannelData(0); let p = 0; for (let i = 0; i < n; i++) { p += (Math.random() - .5 - p) * .25; x[i] = p * .2 * Math.min(1, i / 2000, (n - i) / 2000); }
  T.hush = true; await sleep(700); const s = ctx.createBufferSource(); s.buffer = b; s.connect(S.out); s.start(); await sleep(2100); T.hush = false; await sleep(1500);
}
async function bgSound() { const m = mat(bgNow('snd')); await S.listen.setExtra(m ? backdropClips(m.buf, BG_GAIN * volOf(S.bg) * S.listen.coup) : []); }
function maxKnob(o, kind, done, also) { // 素材ごとの「最大」：音は音量、絵・動画は不透明度
  const k = kind + 'Max', name = kind === 'snd' ? '音量' : '不透明度', v = el('b'), i = el('input', { type: 'range', min: 0, max: 1, step: .05, value: o[k] ?? 1, disabled: !o[kind] && !also }), show = () => { v.textContent = Math.round(i.value * 100) + '%'; }; i.setAttribute('aria-label', name + 'の最大'); i.oninput = () => { o[k] = +i.value; show(); }; i.onchange = () => done?.(); show();
  return el('label', { className: 'max' + (o[kind] || also ? '' : ' off'), title: `いちばん${kind === 'snd' ? '大きく鳴った' : '濃く出た'}ときの${name}` }, el('span', {}, name, v), i);
}
const bgNow = k => S.bg.on === false ? null : S.bg[k] || null; // いま実際に出している背景
const sameBack = k => { const now = bgNow(k === 'obj' ? 'pic' : 'snd'), was = S.noneWith[k] || null; return now === was || !now && S.bg.on === false; }; // 「何もない状態」を覚えたときと、背景が同じか。無効にしただけなら、覚え直さなくてよい
function onSwitch(on, a, b, name) { const q = el('button', { className: 'sw' + (on ? ' on' : ''), title: on ? a : b }, el('i'), el('span', { textContent: on ? '有効' : '無効' })); q.setAttribute('role', 'switch'); q.setAttribute('aria-checked', on); q.setAttribute('aria-label', name); return q; }
function frameSwitch(o, cls, then) { // 「はじまり」「何もないとき」の有効・無効。無効にしても、素材とつまみは残る
  const b = onSwitch(o.on !== false, 'この枠を休ませる', 'この枠をまた使う', (cls === 'bg' ? '何もないとき' : 'はじまり') + 'を使う'); b.onclick = () => { o.on = o.on === false; then(); render(); $('.' + cls + ' .sw').focus(); }; return b;
}
function powerSwitch(c, p, upd) { // カードの有効・無効。無効にしても、見本・素材・つまみはそのまま残る。見分けの候補にも残すので、ほかの物や音と取り違えにくい
  const on = c.on !== false, b = onSwitch(on, 'このカードを休ませる', 'このカードをまた使う', 'このカードを使う');
  b.onclick = () => { c.on = !on; if (c.on) { p.stop(); const L = S.live.get(c.trig); if (L?.on) p.fire(L.s); } else p.release(); upd().querySelector('.sw').focus(); }; return b;
}
function cardView(c) {
  const t = trig(c.trig), a = el('article', { className: 'card' + (c.on === false ? ' off' : '') }), upd = () => { const n = cardView(c); a.replaceWith(n); return n; }, p = S.players.get(c.id);
  const c1 = el('div', { className: 'cell c1' }, powerSwitch(c, p, upd)); if (t?.kind === 'act') actView(c, t, c1); else if (t) { if (c.on !== false) c1.dataset.live = t.id; c1.append(el('button', { className: 'who', onclick: () => trigDialog(c), title: 'きっかけを変える・見本を足す' }, el('span', { className: 'face' }, t.kind === 'obj' ? el('img', { src: t.thumb, alt: '' }) : icon('ear')), el('b', { textContent: t.name }), el('small', { textContent: t.kind === 'obj' ? S.cam ? 'が見えたら' : 'カメラがオフです' : S.mic ? 'が鳴ったら' : 'マイクがオフです' })), el('i', { className: 'meter' })); if (!S.none[t.kind]) c1.append(el('button', { className: 'link', onclick: () => teach(c, t, t.kind, 'none'), textContent: 'あと1つ：「何もない状態」を覚えさせる' })); }
  else c1.append(el('button', { className: 'big', onclick: () => trigDialog(c, 'obj') }, icon('eye'), '物を覚えさせる'), el('button', { className: 'big', onclick: () => trigDialog(c, 'snd') }, icon('ear'), '音を覚えさせる'), ...(hasDev() ? [el('button', { className: 'big', onclick: () => trigDialog(c, 'act') }, icon('hand'), 'ふるまいを覚えさせる')] : []), ...(S.trigs.length ? [el('button', { className: 'link', onclick: () => trigDialog(c), textContent: '覚えたものから選ぶ' })] : []));
  const tile = (k, m, empty) => el('button', { className: 'tile ' + k, onclick: () => matDialog(c, k) }, m ? el('img', { src: m.thumb, alt: '' }) : el('span', { className: 'none', textContent: 'なし' }), el('small', { textContent: m ? m.name : empty }));
  const c2 = el('div', { className: 'cell c2' }, tile('pic', mat(c.pic), '絵・動画'), tile('snd', mat(c.snd), '音'), maxKnob(c, 'pic', () => test()), maxKnob(c, 'snd', () => test()), el('span', { className: 'ga', textContent: 'が' })); if (hasDev()) extMats(c, c2, p, upd, () => test());
  const range = (k, label, lo, hi) => { const i = el('input', { type: 'range', min: 0, max: 1, step: .01, value: c[k] }); i.setAttribute('aria-label', label); i.oninput = () => { c[k] = +i.value; }; i.onchange = () => p.kick && test(); return el('label', { className: 'range' }, el('span', { textContent: label }), i); };
  const test = () => { if (c.on === false) return; S.ctx.resume(); p.stop(); p.fire(.75); setTimeout(() => p.release(), c.move === 'poyon' || ownOnce(c) ? 350 : 1400); if (p.again) [[450, .35], [900, 1]].forEach(([ms, s]) => setTimeout(() => p.on && p.again && p.hold(s, true), ms)); };
  const words = el('div', { className: 'words' }, ...Object.entries(MOVES).map(([k, m]) => { const b = el('button', { className: 'word w-' + k + (c.move === k ? ' sel' : ''), textContent: m.name.replace('トなし', 'ト\u200bなし') }); b.onclick = () => { p.stop(); c.move = k; upd(); setTimeout(test); }; b.setAttribute('aria-pressed', c.move === k); return b; }), ...ownWords(c, p, upd, test));
  const none = c.move === 'none', f = el('input', { type: 'checkbox', checked: none ? !!c.again : c.follow }), fit = el('label', { className: 'follow' }, f, el('span', { textContent: t?.kind === 'snd' ? '鳴らす強さに合わせる' : t?.kind === 'act' ? 'ふるまいの強さに合わせる' : t ? '振る強さに合わせる' : 'きっかけの強さに合わせる' })); f.onchange = () => { if (!none) return c.follow = f.checked; if (f.checked) c.again = true; else delete c.again; upd().querySelector('.follow input[aria-describedby]').focus(); setTimeout(test); }; // 前の作品の「エフェクトなし」は、チェックなしで開く
  const c3 = el('div', { className: 'cell c3' }, words, none ? el('div', { className: 'knobs' }, el('p', { className: 'asis', id: 'as' + c.id, textContent: c.again ? `絵も音も、そのまま出します。${t?.kind === 'snd' ? '鳴らす' : t?.kind === 'act' ? '反応する' : t ? '振る' : '反応する'}たびに、音を頭から鳴らし直します。` : '絵も音も、そのまま出します。音が終わるまで消えません。' }), (f.setAttribute('aria-describedby', 'as' + c.id), fit)) : el('div', { className: 'knobs' }, range('power', 'つよさ'), range('speed', 'はやさ'), fit), el('button', { className: 'try', onclick: test, disabled: c.on === false, title: 'きっかけなしで、いまの動きを見る' }, icon('play'), 'ためす'));
  a.append(c1, c2, c3); if (S.cards.length > 1) a.append(el('button', { className: 'del', title: 'このカードを消す', onclick: () => { p.stop(); S.cards = S.cards.filter(x => x !== c); S.players.delete(c.id); render(); } }, icon('x')));
  a.ondragover = e => { e.preventDefault(); a.classList.add('drop'); }; a.ondragleave = () => a.classList.remove('drop'); a.ondrop = async e => { e.preventDefault(); e.stopPropagation(); a.classList.remove('drop'); if (c.many) await dropPairs(c, e.dataTransfer.files); else for (const f of e.dataTransfer.files) { const m = await importFile(f); if (m) c[m.kind] = m.id; } upd(); };
  return a;
}
function openDialog(cls, ...kids) { S.open?.stop(); const d = $('#dlg'); d.className = cls; d.replaceChildren(el('button', { className: 'close', title: '閉じる', onclick: () => d.close() }, icon('x')), ...kids); if (!d.open) simOn() ? d.show() : d.showModal(); simShade(); return d; }

/* ---------- 覚えさせる ---------- */
function trigDialog(c, kind, asking) { // asking：消してよいか確かめている候補
  if (kind) return teach(c, null, kind); const t = trig(c.trig), pick = x => { S.players.get(c.id).stop(); c.trig = x.id; $('#dlg').close(); render(); }, again = ask => trigDialog(c, null, ask);
  const d = openDialog('pick', el('h2', { textContent: 'きっかけ' }), el('div', { className: 'grid' }, ...S.trigs.map(x => trigItem(x, x === t, x === asking, pick, again)), ...(S.trigs.length ? [] : [el('p', { className: 'trg-ask', textContent: '覚えたきっかけは、まだありません。' })])), ...[undoBar(again)].filter(Boolean),
    el('div', { className: 'row' }, t ? el('button', { className: 'btn', onclick: () => teach(c, t, t.kind), textContent: t.kind === 'act' ? `「${t.name}」を調整する・例を足す` : `「${t.name}」の見本を足す` }) : null, t && t.kind !== 'act' ? el('button', { className: 'btn', onclick: () => teach(c, t, t.kind, 'none'), textContent: '「何もない状態」を覚え直す' }) : null, el('button', { className: 'btn', onclick: () => teach(c, null, 'obj') }, icon('eye'), '新しい物'), el('button', { className: 'btn', onclick: () => teach(c, null, 'snd') }, icon('ear'), '新しい音'), hasDev() ? el('button', { className: 'btn', onclick: () => teach(c, null, 'act') }, icon('hand'), '新しいふるまい') : null)); d.onclose = () => { if (d.open) return; d.onclose = null; undoToast(); }; (d.querySelector('.trg-ask .btn:not(.danger)') || d.querySelector('.undo .btn'))?.focus();
}
const SHOTS = 10, HITS = 4;
function teach(c, t, kind, step) {
  if (kind === 'act') return teachAct(c, t, step);
  const obj = kind === 'obj'; if (obj ? !S.cam : !S.mic) { $('#dlg').open && $('#dlg').close(); return say(obj ? 'カメラがオフです。画面の左下の「カメラ」をオンにしてから、覚えさせてください。' : 'マイクがオフです。画面の左下の「マイク」をオンにしてから、覚えさせてください。', true); }
  const isNew = !t; t = t || { id: uid(), kind, name: '', shots: [], clips: [] }; const T = S.teaching = { quiet: true }, view = el('video', { muted: true, playsInline: true, className: 'big-cam' }), wave = el('canvas', { width: 640, height: 498, className: 'big-cam' }), dots = el('div', { className: 'dots' }), h = el('h2'), p = el('p'), act = el('div', { className: 'row' }), film = el('div', { className: 'film' }), badge = el('div', { className: 'badge' }), side = el('div', { className: 'side' }, h, p, film, act);
  const d = openDialog('teach', el('div', { className: 'viewer' }, obj ? view : wave, badge, dots), side); if (obj) { view.srcObject = S.video.srcObject; view.play().catch(() => 0); }
  const hist = []; if (!obj) T.tick = () => { hist.push(clamp((S.listen.db + 62) / 52)); if (hist.length > 80) hist.shift(); const g = wave.getContext('2d'); g.fillStyle = '#ffd94a'; g.fillRect(0, 0, 640, 498); g.fillStyle = '#1d1a26'; hist.forEach((v, i) => { const y = Math.max(6, v * 420); g.fillRect(i * 8 + 1, 249 - y / 2, 5, y); }); };
  let alive = true; d.onclose = () => { alive = false; S.teaching = null; S.watch.lock = false; view.srcObject = null; d.onclose = null; render(); };
  const setDots = (n, of, marks = []) => { const odd = marks.filter(Boolean).length, a = odd ? marks : []; dots.replaceChildren(...Array.from({ length: odd ? Math.max(marks.length, of + odd) : of }, (_, i) => el('i', { className: a[i] ? 'x' : i < (odd ? marks.length : n) ? 'f' : '' }))); }, btn = (txt, fn, cls = 'btn main') => { const b = el('button', { className: cls, textContent: txt }); b.onclick = () => fn(b); return b; };
  const drop = async s => { // 見本を1つ外す
    const k = obj ? 'shots' : 'clips', least = obj ? 3 : 2; if (t[k].length <= least) return say(`見本は${least}${obj ? '枚' : 'つ'}以上残してください。${obj ? '' : '録り直すときは、先に「見本を足す」を押します。'}`); t[k] = t[k].filter(q => q !== s); showFilm(); await rebuild(); showFilm(); if (!obj && T.now === 'test') steps.test(); };
  const likes = () => { const s = S.listen?.sounds.find(x => x.id === t.id); return t.clips.map(c => { const i = s ? s.clips.indexOf(c) : -1; return i < 0 ? 1 : s.like[i]; }); };
  const heard = () => { const L = likes(); return t.clips.map((c, i) => { // 音の見本：押すと聞ける、×で外せる、ほかと似ていないものに印
    const odd = L[i] < 0, n = i + 1, p = el('button', { className: 'smp-play', disabled: !c.wav, title: c.wav ? '聞いてみる' : '前の版で録った見本は、聞き直せません' }, c.wav ? el('img', { src: c.th || (c.th = waveThumb({ getChannelData: () => c.wav })), alt: '' }) : icon('ear'), icon('play')); p.setAttribute('aria-label', `見本${n}を聞く` + (odd ? '（ほかと似ていません）' : '')); p.onclick = () => playClip(c, p);
    const x = el('button', { className: 'smp-del', title: 'この見本を外す' }, icon('x')); x.setAttribute('aria-label', `見本${n}を外す`); x.onclick = () => drop(c); return el('div', { className: 'smp' + (odd ? ' odd' : '') }, p, x, odd ? el('small', { textContent: '似ていない' }) : null); }); };
  const showFilm = () => { film.classList.toggle('snd', !obj); film.replaceChildren(...(obj ? t.shots.slice(-12).map(s => { const x = el('button', { title: 'この見本を外す' }, el('img', { src: s.jpg, alt: '' })); x.onclick = () => drop(s); return x; }) : heard())); }, say2 = (a, b) => { h.textContent = a; p.textContent = b; };
  const rebuild = async () => { S.watch.lock = true; try { if (obj) { const o = await S.watch.build(t.id, t.shots, pause); t.sep = o.hi - o.lo; } else await S.listen.build(t.id, t.clips); } finally { S.watch.lock = false; } };
  async function shoot(n, onShot) { S.watch.lock = true; await sleep(80); try { for (let i = 0; i < n && alive; i++) { const w = sleep(430), s = await S.watch.shot(S.video); onShot(s); setDots(i + 1, n); view.classList.remove('flash'); void view.offsetWidth; view.classList.add('flash'); await w; } } finally { S.watch.lock = false; } }
  const name = el('input', { type: 'text', maxLength: 12, value: t.name, placeholder: obj ? '例：お餅' : '例：鈴' }); name.setAttribute('aria-label', '名前');
  const steps = {
    show() { // 1. 見本（音の見本は、背景の音を止めて録る）
      T.now = 'show'; T.onClip = null; p.classList.remove('tip'); film.classList.remove('busy', 'now'); T.quiet = true; T.hush = !obj; badge.textContent = ''; setDots(0, obj ? SHOTS : HITS); showFilm();
      if (obj) { say2(isNew && !t.shots.length ? 'この物を見せて覚えさせる' : '見本を足す', 'ボタンを押したら、カメラに近づけて、ゆっくり向きや場所を変えてください。4秒ほどで10枚撮ります。'); act.replaceChildren(name, btn('撮る', async b => { b.disabled = true; b.textContent = '向きを変えて…'; await shoot(SHOTS, s => { t.shots.push(s); showFilm(); }); if (!alive) return; t.shots = t.shots.slice(-30); t.name = name.value.trim() || t.name || '物' + (S.trigs.length + 1); t.thumb = t.shots[Math.floor(t.shots.length / 2)].jpg; keep(); S.none.obj && t.tested !== 'none' ? (await done('覚えています…'), steps.test()) : steps.none(); })); }
      else {
        const need = t.clips.length && t.clips.length < HITS ? HITS - t.clips.length : HITS; setDots(0, need); say2(isNew && !t.clips.length ? 'この音を鳴らして覚えさせる' : '見本を足す', need === 1 ? 'ボタンを押したら、同じ音を1回鳴らしてください。' : `ボタンを押したら、同じ音を${need}回、1回ずつ間をあけて鳴らしてください。`);
        act.replaceChildren(name, btn('聞かせる', b => {
          b.disabled = true; film.classList.add('busy'); const col = new Collector(S.listen, need, t.clips), once = p.textContent.replace(/^ボタンを押したら、/, ''), tick0 = T.tick; let go = false, st = { n: 0, marks: [] }, shown = '', until = 0, line = Promise.resolve();
          const heardNow = () => { const C = col.clear(), k = st.quiet ? C.map(x => (x.odd ? 'x' : '') + (x.one.wav ? 'w' : '')).join() : ''; if (k === shown) return; shown = k; if (!k && !C.length) return; film.classList.remove('busy'); film.classList.add('now'); film.replaceChildren(...C.map(x => el('div', { className: 'smp' + (x.odd ? ' odd' : '') }, el('span', { className: 'smp-play' }, x.one.wav ? el('img', { src: x.one.th || (x.one.th = waveThumb({ getChannelData: () => x.one.wav })), alt: '' }) : icon('ear')), x.odd ? el('small', { textContent: '違う音' }) : null))); }; // いま鳴らした音を並べ、違う音に印を付ける
          const word = () => { setDots(st.n, need, st.marks); b.textContent = go ? `鳴らしてください（${st.n}／${need}）` : '静かに…'; if (performance.now() < until) return; p.classList.toggle('tip', !!(st.odd || st.mixed || st.noisy && go)); p.textContent = !go ? 'まわりの音の大きさを測っています。' : st.odd ? `${st.odd === 1 ? '1つは' : st.odd + 'つは'}違う音のようです。もう1回、同じ音を鳴らしてください。` : st.mixed ? '毎回ちがう音に聞こえます。同じ鳴らし方で、もう1回鳴らしてください。' : col.calm || !go ? once : 'まわりがにぎやかです。マイクに近づけて、1回ずつ間をあけて鳴らしてください。ほかの音と混ざると、数が増えないことがあります。'; }; word();
          T.tick = n => { tick0?.(n); if (T.onClip !== hear) return; if (!go && col.ready) { go = true; word(); } if (col.tick()) { until = performance.now() + 2500; p.classList.add('tip'); p.textContent = '聞こえましたが、小さすぎました。もう少し近くで鳴らしてください。'; setTimeout(() => T.onClip === hear && word(), 2600); } heardNow(); };
          const hear = T.onClip = e => { col.add(e); line = line.then(async () => { if (T.onClip !== hear) return; const n = st.n; st = await col.judge(); if (T.onClip !== hear) return; if (st.n > n || st.odd) until = 0; word(); heardNow(); if (st.done) await finish(st); }).catch(e => { console.error(e); say('うまく覚えられませんでした。もう一度「聞かせる」を押してください。', true); if (alive) steps.show(); }); };
          const finish = async r => { T.onClip = null; T.tick = tick0; p.classList.remove('tip'); const got = r.items.map(x => x.clip); say2('覚えています…', ''); act.replaceChildren(); for (let i = 0; i < 15 && got.some(c => !c.wav); i++) await sleep(100); if (!alive) return; film.classList.remove('busy', 'now'); t.clips = t.clips.concat(got).slice(-12); t.name = name.value.trim() || t.name || '音' + (S.trigs.length + 1); keep(); await done('覚えています…'); S.none.snd ? steps.test() : steps.none(); };
        }));
      }
      if (isNew && !t.name) setTimeout(() => name.focus(), 50);
    },
    none() { // 2. 何もない状態（必須）。背景は流したまま覚える
      T.now = 'none'; T.quiet = true; T.hush = false; badge.textContent = ''; film.replaceChildren(); setDots(0, obj ? SHOTS : 1);
      if (obj) { say2('「何もない状態」を覚えさせる', '物を置いて、空の手を動かしたり、体を少し動かしたりしてください。手や背景に反応しなくなります。'); act.replaceChildren(btn('撮る', async b => { b.disabled = true; b.textContent = '手だけ動かして…'; const a = []; await shoot(SHOTS, s => a.push(s)); if (!alive) return; const old = step === 'none' ? [] : S.watch.none; say2('覚えています…', ''); act.replaceChildren(); S.watch.lock = true; try { await S.watch.setNone(old.concat(a).slice(-20), pause); } finally { S.watch.lock = false; } S.none.obj = true; S.noneWith.obj = bgNow('pic'); await rebuild(); steps.test(); })); }
      else { say2('「何もない状態」を覚えさせる', bgNow('snd') ? 'はじめに「サー」と小さく鳴り、続けて背景の音が流れます。8秒ほど、音を立てずに待ってください。背景の音とまわりの騒音に、反応しないようにします。' : '4秒間、音を鳴らさずにそのまま待ってください。まわりの騒音を覚えて、反応しないようにします。'); act.replaceChildren(btn('まわりの音を聞かせる', async b => { b.disabled = true; b.textContent = '静かに…'; if (bgNow('snd')) await tuneEcho(T); await S.listen.learnNone(4, x => setDots(x >= 1 ? 1 : 0, 1)); if (!alive) return; S.none.snd = true; S.noneWith.snd = bgNow('snd'); steps.test(); })); }
    },
    test() { // 3. ためす
      T.now = 'test'; T.onClip = null; T.quiet = false; T.hush = false; showFilm(); dots.replaceChildren(); const weak = obj && t.sep < .22; say2('試してみる', weak ? '背景と見分けにくいようです。もっと近づけるか、明るい所で見本を足してください。' : obj ? `「${t.name}」を見せたり隠したりしてください。反応が悪ければ、見本を足します。` : likes().some(v => v < 0) ? '「似ていない」見本があります。押して聞いてみて、別の音なら×で外してください。' : `「${t.name}」を鳴らしてください。見本は、押すと聞けます。違う音が入っていたら×で外します。`);
      act.replaceChildren(btn('これでよし', () => d.close()), btn('見本を足す', () => { t.tested = 'ok'; steps.show(); }, 'btn'), btn(obj ? '空の状態を足す' : '空の状態を覚え直す', () => steps.none(), 'btn')); const base = T.tick; T.tick = n => { base?.(n); const L = S.live.get(t.id); badge.textContent = L?.on ? t.name : ''; badge.classList.toggle('on', !!L?.on); };
    },
  };
  const done = async m => { say2(m, ''); act.replaceChildren(); await pause(); await rebuild(); }, keep = () => { if (!S.trigs.includes(t)) S.trigs.push(t); c.trig = t.id; };
  steps[step || 'show']();
}

/* ---------- 素材 ---------- */
function matDialog(c, kind, then) {
  const isBg = c === S.bg, isIn = c === S.intro, sec = isIn ? 60 : 5, set = m => { S.players.get(c.id)?.stop(); c[kind] = m ? m.id : null; $('#dlg').close(); render(); if (isBg && kind === 'snd') bgSound(); then?.(); }, file = el('input', { type: 'file', accept: kind === 'pic' ? 'image/*,video/*' : 'audio/*,video/*', hidden: true }); file.onchange = async () => { const m = await importFile(file.files[0], kind); if (m) set(m); };
  const live = el('div', { className: 'live' }), row = el('div', { className: 'row' }), b = (ic, txt, fn) => { const x = el('button', { className: 'btn' }, icon(ic), txt); x.onclick = () => fn(x); return x; };
  if (kind === 'pic') row.append(...[S.cam && b('cam', '写真を撮る', () => capture(live, false, set, sec)), S.cam && window.MediaRecorder && b('film', '動画を撮る', () => capture(live, true, set, sec, isIn))].filter(Boolean)); else if (S.mic && window.MediaRecorder) row.append(b('mic', '録音する', x => recordSound(x, set, sec))); row.append(b('file', 'ファイルを選ぶ', () => file.click()), file); scriptRow(c, kind, set, row, b);
  openDialog('pick', el('h2', { textContent: isIn ? kind === 'pic' ? '最初に見せる絵・動画' : '最初に流す音' : isBg ? kind === 'pic' ? '背景にする絵・動画' : '背景に流す音' : kind === 'pic' ? '動かす絵・動画' : '鳴らす音' }), el('div', { className: 'grid' }, ...S.mats.filter(m => m.kind === kind && (!m.ext || hasDev())).map(m => el('button', { className: 'tile' + (c[kind] === m.id ? ' sel' : ''), onclick: () => { if (kind === 'snd' && !isBg) playRaw(m.buf); set(m); } }, el('img', { src: m.thumb, alt: '' }), el('small', { textContent: m.name }))), el('button', { className: 'tile' + (c[kind] ? '' : ' sel'), onclick: () => set(null) }, el('span', { className: 'none', textContent: 'なし' }), el('small', { textContent: '使わない' }))), live, row);
}
function playClip(c, b) { // 見本を聞く。小さく録れた見本も聞こえる大きさにそろえる
  playClip.src?.stop(); const o = S.ctx.createBuffer(1, c.wav.length, SR); let mx = 0; for (const v of c.wav) mx = Math.max(mx, Math.abs(v)); o.copyToChannel(Float32Array.from(c.wav, (v, i) => v * Math.min(30, .6 / (mx + 1e-4)) * Math.min(1, i / 200, (c.wav.length - i) / 800)), 0);
  const s = playClip.src = S.ctx.createBufferSource(); s.buffer = o; s.connect(S.out); S.listen.played(); s.start(); b?.classList.add('on'); s.onended = () => b?.classList.remove('on');
}
const playRaw = buf => { const s = S.ctx.createBufferSource(); s.buffer = buf; s.connect(S.out); s.start(); };
async function capture(box, video, set, sec = 5, talk) { // talk：「はじまり」の動画だけは、マイクの音も一緒に録る
  const v = el('video', { muted: true, playsInline: true }); v.srcObject = S.video.srcObject; await v.play().catch(() => 0); const go = el('button', { className: 'btn main', textContent: video ? `撮りはじめる（${sec}秒まで）` : 'シャッター' }); box.replaceChildren(v, go);
  go.onclick = async () => {
    if (!video) { const k = newCanvas(v.videoWidth, v.videoHeight); k.getContext('2d').drawImage(v, 0, 0); k.toBlob(async bl => set(await addPicture(bl, '写真' + countMade())), 'image/jpeg', .92); return; }
    const old = S.teaching; if (talk && S.mic) S.teaching = { quiet: true, hush: true }; const { stop, result } = record(new MediaStream([...S.video.srcObject.getVideoTracks(), ...(talk && S.mic ? S.audioStream.getAudioTracks() : [])])); go.textContent = '止める'; const tm = setTimeout(stop, sec * 1000); go.onclick = () => { clearTimeout(tm); stop(); }; const bl = await result; S.teaching = old; set(await addVideo(bl, '動画' + countMade()));
  };
}
function record(stream) { const r = new MediaRecorder(stream), q = []; r.ondataavailable = e => q.push(e.data); const result = new Promise(ok => r.onstop = () => ok(new Blob(q, { type: r.mimeType }))); r.start(); return { stop: () => r.state !== 'inactive' && r.stop(), result }; }
async function recordSound(b, set, sec = 5) { S.teaching = { quiet: true, hush: true }; await sleep(350); const { stop, result } = record(S.audioStream); b.lastChild.textContent = `止める（${sec}秒まで）`; b.classList.add('rec'); const tm = setTimeout(stop, sec * 1000); b.onclick = () => { clearTimeout(tm); stop(); }; const bl = await result; S.teaching = null; try { set(await addSound(bl, '録音' + countMade())); } catch (e) { say('録音を読み込めませんでした', true); } }
async function importFile(f, want) {
  try { const name = f.name.replace(/\.[^.]+$/, '').slice(0, 14); if (/^image\//.test(f.type) || /\.(heic|heif)$/i.test(f.name)) return await addPicture(f, name); if (/^video\//.test(f.type) && want !== 'snd') return await addVideo(f, name); return await addSound(f, name); }
  catch (e) { console.error(e); say(/\.(heic|heif)$/i.test(f.name) ? 'iPhoneのHEIC写真はまだ開けません。JPEGに変えてから入れてください。' : `「${f.name}」は開けない形式でした。`, true); return null; }
}
async function addPicture(blob, name, id = uid()) { // 大きすぎる写真は縮める
  const sc = await scriptIn(blob); if (sc) return addScript(sc, name, id, blob);
  let im; try { im = await createImageBitmap(blob, { imageOrientation: 'from-image' }); } catch (e) { im = new Image(); im.src = URL.createObjectURL(blob); await im.decode(); } const w0 = im.width, h0 = im.height, k = Math.min(1, 1600 / Math.max(w0, h0)), c = newCanvas(Math.round(w0 * k), Math.round(h0 * k)); c.getContext('2d').drawImage(im, 0, 0, c.width, c.height);
  const m = { id, name, kind: 'pic', el: c, w: c.width, h: c.height, thumb: thumb(c), blob }; S.mats.push(m); return m;
}
async function addVideo(blob, name, id = uid()) {
  const v = el('video', { muted: true, loop: true, playsInline: true, preload: 'auto' }); v.src = URL.createObjectURL(blob); await new Promise((ok, ng) => { v.onloadeddata = ok; v.onerror = () => ng(Error('動画を開けません')); setTimeout(() => ng(Error('動画を開けません')), 8000); }); const m = { id, name, kind: 'pic', video: true, el: v, w: v.videoWidth, h: v.videoHeight, blob }; const c = newCanvas(m.w, m.h); c.getContext('2d').drawImage(v, 0, 0); m.thumb = thumb(c); S.mats.push(m); return m;
}
async function addSound(blob, name, id = uid()) { // 前後の無音を切り、音量をそろえる
  const sc = await scriptIn(blob); if (sc) return addScript(sc, name, id, blob);
  const b = await S.ctx.decodeAudioData(await blob.arrayBuffer()), sr = b.sampleRate, x = new Float32Array(b.length); for (let c = 0; c < b.numberOfChannels; c++) { const d = b.getChannelData(c); for (let i = 0; i < x.length; i++) x[i] += d[i] / b.numberOfChannels; }
  let mx = 0; for (const v of x) mx = Math.max(mx, Math.abs(v)); if (mx < .002) throw Error('音が入っていません'); let a = 0, z = x.length - 1; while (Math.abs(x[a]) < mx * .06) a++; while (Math.abs(x[z]) < mx * .03) z--; a = Math.max(0, a - Math.round(.008 * sr)); z = Math.min(x.length, z + Math.round(.05 * sr), a + 300 * sr); if (x.length - a > 301 * sr) say(`「${name}」は長いので、はじめの5分だけを使います`);
  const y = x.slice(a, z), F = Math.min(y.length >> 1, Math.round(.004 * sr)); for (let i = 0; i < y.length; i++) y[i] *= .8 / mx * Math.min(1, i / F, (y.length - i) / F); const o = S.ctx.createBuffer(1, y.length, sr); o.copyToChannel(y, 0); const m = { id, name, kind: 'snd', buf: o, thumb: waveThumb(o), blob }; S.mats.push(m); return m;
}

/* ---------- 保存・開く・見せる ---------- */
const toB64 = b => new Promise(r => { const f = new FileReader(); f.onload = () => r(f.result); f.readAsDataURL(b); }), fromB64 = u => { const [h, d] = u.split(','), s = atob(d), a = new Uint8Array(s.length); for (let i = 0; i < s.length; i++) a[i] = s.charCodeAt(i); return new Blob([a], { type: /:(.*?);/.exec(h)[1] }); };
const packClip = c => ({ f: c.f.map(a => Array.from(a, v => +v.toFixed(2))), bg: Array.from(c.bg, v => +v.toFixed(2)), peak: c.peak, tone: c.tone && { p: c.tone.map(v => v.map(x => +x.toFixed(3))), level: c.tone.level }, wav: c.wav && wavTo64(c.wav) });
const unClip = c => { const o = { f: c.f.map(a => Float32Array.from(a)), bg: Float32Array.from(c.bg), peak: c.peak }; if (c.tone) { o.tone = c.tone.p; o.tone.level = c.tone.level; } if (c.wav) o.wav = wavFrom64(c.wav); return o; };
const wavTo64 = x => { const b = new Uint8Array(Int16Array.from(x, v => clamp(v, -1, 1) * 32767).buffer); let s = ''; for (let i = 0; i < b.length; i += 8192) s += String.fromCharCode(...b.subarray(i, i + 8192)); return btoa(s); }, wavFrom64 = t => { const s = atob(t), b = new Uint8Array(s.length); for (let i = 0; i < s.length; i++) b[i] = s.charCodeAt(i); return Float32Array.from(new Int16Array(b.buffer), v => v / 32767); };
async function saveWork() {
  const o = { app: FILE_TAG, v: 1, name: W.cur?.name, ...ownDoc(), ...extDoc(), intro: S.intro, bg: S.bg, noneWith: S.noneWith, cards: S.cards, mats: [], trigs: S.trigs.map(t => t.kind === 'act' ? { ...t } : ({ id: t.id, kind: t.kind, name: t.name, thumb: t.thumb, shots: t.shots?.map(s => s.jpg), clips: t.clips?.map(packClip) })), noneObj: S.watch.none.map(s => s.jpg), noneSnd: S.listen.noneClips.map(packClip), floor: S.listen.floor0 ?? S.listen.floor, toneNoise: [...S.listen.tones.noise] }; for (const m of S.mats) if (m.blob) o.mats.push({ id: m.id, name: m.name, kind: m.kind, video: !!m.video, data: await toB64(m.blob) }); return o;
}
async function loadWork(o) {
  if (o.app !== FILE_TAG && o.app !== EXT_TAG) throw Error('このアプリの作品ファイルではありません'); S.watch.lock = true; S.loading = true; try {
    const lost = S.lost; clearWork(); S.lost = lost; S.players.forEach(p => p.stop()); S.cards = []; S.players.clear(); S.trigs = []; S.live.clear(); S.watch.objects.slice().forEach(x => S.watch.remove(x.id)); S.listen.sounds = []; S.listen.tones.models.clear(); S.mats = S.mats.filter(m => m.sample); S.bg.pic = o.bg?.pic || null; S.bg.snd = o.bg?.snd || null; S.bg.picMax = o.bg?.picMax ?? 1; S.bg.sndMax = o.bg?.sndMax ?? 1; S.bg.on = o.bg?.on !== false; Object.assign(S.intro, newIntro(), o.intro); await extLoad(o); S.noneWith = o.noneWith || {}; S.none = { obj: false, snd: false }; S.listen.noneClips = []; S.listen.none = null;
    for (const m of o.mats) { const b = m.blob || fromB64(m.data); try { const x = await (m.kind === 'snd' ? addSound : m.video ? addVideo : addPicture)(b, m.name, m.id); if (m.key) setKey(x, m.key); } catch (e) { console.error(e); if (!m.key) throw e; S.lost.push({ id: m.id, name: m.name, kind: m.kind, video: m.video, key: m.key }); say(`素材「${m.name}」をこのブラウザで開けませんでした。作品の中には残してあります。`, true); } } await bgSound(); if (o.noneObj.length) { const a = []; for (const j of o.noneObj) a.push(await shotOf(j)); await S.watch.setNone(a, pause); S.none.obj = true; }
    const un = c => c.f[0] instanceof Float32Array ? c : unClip(c); S.listen.tones.still = []; S.listen.tones.noise = new Map(o.toneNoise || []); if (o.noneSnd.length) { await S.listen.setNone(o.noneSnd.map(un)); S.listen.floor = S.listen.floor0 = o.floor; S.none.snd = true; }
    for (const t of o.trigs) { if (t.kind === 'act' || t.kind === 'sen') { S.trigs.push(actTrig(t)); continue; } const q = { ...t, shots: [], clips: (t.clips || []).map(un) }; for (const j of t.shots || []) q.shots.push(await shotOf(j)); S.trigs.push(q); try { if (!(q.kind === 'obj' ? q.shots : q.clips).length) throw Error('見本がない'); if (q.kind === 'obj') { const r = await S.watch.build(q.id, q.shots, pause); q.sep = r.hi - r.lo; } else await S.listen.build(q.id, q.clips); } catch (e) { console.error(e); say(`「${q.name}」の見本を読み込めませんでした。見本を足すと、また使えます。`, true); } }
    ownLoad(o); for (const c of o.cards) addCard(oldCard(c)); render();
  } finally { S.watch.lock = false; S.loading = false; }
}
const shotOf = async j => typeof j === 'string' ? S.watch.fromJpg(j) : setKey(await S.watch.fromJpg(j.jpg), j.key);
async function download() { W.taken = JSON.stringify(outline().doc); const bl = new Blob([JSON.stringify(await saveWork())], { type: 'application/json' }), a = el('a', { href: URL.createObjectURL(bl), download: `CrossCue_${(W.cur?.name || '作品').replace(/[\\/:*?"<>|]/g, '_')}.json` }); document.body.append(a); a.click(); a.remove(); say('作品を1つのファイルに書き出しました'); }
function show(on) { const was = document.body.classList.contains('show'); document.body.classList.toggle('show', on); document.body.classList.toggle('hasintro', on && S.open.has); layoutSim(); if (on && !was) S.open.enter(); else if (!on && was) S.open.leave(); if (on) document.documentElement.requestFullscreen?.().catch(() => 0); else if (document.fullscreenElement) document.exitFullscreen(); }
$('#go').onclick = () => start(true); $('#goless').onclick = () => start(false); $('#add').onclick = () => { addCard({ pic: 'marble', snd: 'glass', move: 'torori' }); render(); $('#cards').lastChild.scrollIntoView({ behavior: 'smooth', block: 'nearest' }); };
$('#openf').onchange = async e => { const f = e.target.files[0]; e.target.value = ''; if (!f) return; $('#dlg').open && $('#dlg').close(); say('読み込んでいます…'); try { if (await importWork(f)) say('読み込みました。この作品もブラウザの中に保存されます'); } catch (x) { console.error(x); say('この作品ファイルは開けませんでした', true); } };
$('#show').onclick = () => { S.ctx.resume(); show(true); }; $('#again').onclick = () => S.open.play(); $('#skip').onclick = () => S.open.skip(); $('#leave').onclick = () => show(false);
// 見せる画面：マウスを動かすと、係の人用のボタンが少しの間だけ出る
document.addEventListener('pointermove', e => { if (!document.body.classList.contains('show') || Math.abs(e.movementX) + Math.abs(e.movementY) < 2) return; document.body.classList.add('peek'); clearTimeout(S.peek); S.peek = setTimeout(() => document.body.classList.remove('peek'), 2500); });
document.addEventListener('keydown', e => { if (!document.body.classList.contains('show') || e.repeat || e.metaKey || e.ctrlKey) return; if (e.code === 'KeyR') S.open.play(); if (e.code === 'KeyS') S.open.skip(); }); document.addEventListener('fullscreenchange', () => { if (!document.fullscreenElement) show(false); }); document.addEventListener('keydown', e => { if (e.key === 'Escape' && document.body.classList.contains('show')) show(false); }); document.addEventListener('dragover', e => e.preventDefault()); document.addEventListener('drop', e => e.preventDefault());

/* ===== act.js ===== */
// ふるまいの見分け（画面には触れない計算だけ）。名前も数も決めていない値をいくつでも同時に受け取り、やってみせた例から見分ける
//   値はどれも、何もないときの値を0、そのときの揺れや例での動きの幅を1として、単位や大きさの違いをそろえる
//   つづく動き（keep）……直前の 0.24／0.44／0.8秒 の窓で、値ごとの「ずれ」「揺れの大きさ」「細かさ」と、値どうしの「連れ立ち方」を見る
//   一瞬の動き（hit）……動き出しを見つけ、そこから決まった長さの形を見る
//   どちらも、例のばらつきから「これくらいは同じ」とみなす範囲を決め、その外は、教えていない動きとして反応しない
const ACT_HZ = 50, WINS = [12, 22, 40], quant = (a, q) => { if (!a.length) return 0; const s = Float64Array.from(a).sort(); return s[Math.min(s.length - 1, Math.floor(q * s.length))]; };

/* ---------- 値を、同じ間隔の列にそろえる ---------- */
class Grid { // 届く間隔も順番もばらばらの値を、1秒50コマにそろえる。途中から来た名前も受け付ける
  constructor(fn, max = 16) { this.fn = fn; this.max = max; this.clear(); }
  clear() { this.names = []; this.v = []; this.sum = []; this.cnt = []; this.tk = null; }
  push(pairs, t) {
    const k = Math.floor(t * ACT_HZ); if (this.tk === null) this.tk = k; if (k > this.tk) { if (k - this.tk > ACT_HZ * .5) { this.tk = k; this.fn(null, t); } while (this.tk < k) { this.emit(this.tk / ACT_HZ); this.tk++; } }
    for (const [n, v] of pairs) { let i = this.names.indexOf(n); if (i < 0) { if (this.names.length >= this.max) continue; i = this.names.push(n) - 1; this.v[i] = v; this.sum[i] = this.cnt[i] = 0; } this.sum[i] += v; this.cnt[i]++; }
  }
  emit(t) { for (let i = 0; i < this.v.length; i++) if (this.cnt[i]) { this.v[i] = this.sum[i] / this.cnt[i]; this.sum[i] = this.cnt[i] = 0; } if (this.v.length) this.fn(this.v.slice(), t, this.names); }
}
// 記録（take）：{ names, rows:[[…],…] }

/* ---------- 大きさをそろえる ---------- */
function scaleOf(rests, takes) {
  const names = [...new Set([...rests, ...takes].flatMap(t => t.names))], C = names.length, base = new Float64Array(C), fl = new Float64Array(C), span = new Float64Array(C), col = (t, n) => { const i = t.names.indexOf(n); return i < 0 ? [] : t.rows.map(r => r[i]); };
  names.forEach((n, c) => {
    const R = rests.map(t => col(t, n)), all = R.flat(); base[c] = all.length ? quant(all, .5) : quant(takes.flatMap(t => col(t, n)), .5); let s = 0, k = 0, q = Infinity;
    for (const r of R) for (let i = 1; i < r.length; i++) { const d = Math.abs(r[i] - r[i - 1]); if (d > 0) q = Math.min(q, d); const m = r.slice(Math.max(0, i - 25), i + 25); s += (r[i] - m.reduce((a, b) => a + b, 0) / m.length) ** 2; k++; }
    const noise = Math.max(Math.sqrt(s / Math.max(1, k)), quant(all.map(v => Math.abs(v - base[c])), .9) / 1.6, isFinite(q) ? q * .2 : 0), dev = takes.map(t => quant(col(t, n).map(v => Math.abs(v - base[c])), .97)); span[c] = Math.max(0, ...dev); fl[c] = Math.max(noise * 1.5, span[c] * .02, Math.abs(base[c]) * 1e-4, 1e-6);
  }); return { names, C, base, fl, ref: Float64Array.from(span, (s, c) => Math.max(1, s / fl[c] * .15)) };
}
function norm(t, S, skip) { const map = S.names.map(n => skip?.includes(n) ? -1 : t.names.indexOf(n)); return t.rows.map(r => Float64Array.from(map, (i, c) => i < 0 || r[i] === undefined ? 0 : (r[i] - S.base[c]) / S.fl[c])); }

/* ---------- 特徴 ---------- */
function pairsOf(Ys, C) { // 連れ立ち方を見る値の組。よく動く6つまで
  const e = Array.from({ length: C }, (_, c) => [c, Math.max(0, ...Ys.map(Y => { let m = 0, s = 0; for (const y of Y) m += y[c]; m /= Y.length || 1; for (const y of Y) s += (y[c] - m) ** 2; return s / (Y.length || 1); }))]).filter(x => x[1] > 4).sort((a, b) => b[1] - a[1]).slice(0, 6).map(x => x[0]).sort((a, b) => a - b), o = []; for (let i = 0; i < e.length; i++) for (let j = i + 1; j < e.length; j++) o.push([e[i], e[j]]); return o;
}
const at = (Y, x, c) => { const i = Math.floor(x), f = x - i; return i < 0 ? Y[0][c] : i >= Y.length - 1 ? Y[Y.length - 1][c] : Y[i][c] + (Y[i + 1][c] - Y[i][c]) * f; };
function keepFeat(Y, a, L, G, k = 1, r = 1) { // a から L コマ。k 大きさ　r 速さ（例を増やすときに変える）
  const { C, ref, pairs } = G, o = new Float64Array(C * 3 + pairs.length), z = Array.from({ length: C }, () => new Float64Array(L)), sd = new Float64Array(C);
  for (let c = 0; c < C; c++) { const v = z[c]; let m = 0; for (let i = 0; i < L; i++) m += v[i] = r === 1 ? Y[a + i][c] * k : at(Y, a + i * r, c) * k; m /= L; let s = 0, d = 0; for (let i = 0; i < L; i++) { v[i] -= m; s += v[i] * v[i]; if (i) d += (v[i] - v[i - 1]) ** 2; } s = sd[c] = Math.sqrt(s / L); d = Math.sqrt(d / (L - 1)); o[c * 3] = Math.asinh(m / ref[c]); o[c * 3 + 1] = Math.log(s + .8); o[c * 3 + 2] = Math.log(d + .8); }
  pairs.forEach(([i, j], p) => { let s = 0; for (let t = 0; t < L; t++) s += z[i][t] * z[j][t]; o[C * 3 + p] = .7 * s / L / (sd[i] * sd[j] + 2); }); return o;
}
const BINS = 4;
function hitFeat(Y, a, L, G, k = 1, r = 1) { // 動き出し a から L コマを4つに分け、向きのあるずれと、向きを問わない大きさを見る
  const { C, ref } = G, W = BINS * 2 + 1, o = new Float64Array(C * W), b = new Float64Array(BINS), e = new Float64Array(BINS), q = new Float64Array(BINS); for (let c = 0; c < C; c++) { b.fill(0); e.fill(0); q.fill(0); const y0 = at(Y, a - 2, c) * k; let d = 0, p = y0; for (let i = 0; i < L; i++) { const v = at(Y, a + i * r, c) * k, j = Math.min(BINS - 1, Math.floor(i / L * BINS)); b[j] += v - y0; e[j] += (v - y0) ** 2; q[j]++; d += (v - p) ** 2; p = v; } for (let j = 0; j < BINS; j++) { const n = q[j] || 1; o[c * W + j] = Math.asinh(b[j] / n / ref[c]); o[c * W + BINS + j] = .7 * Math.log(Math.sqrt(e[j] / n) + 1); } o[c * W + BINS * 2] = Math.log(Math.sqrt(d / L) + .8); } return o;
}

/* ---------- 動き出し ---------- */
class Onset { // 値がすっと変わり始めた所を見つける
  constructor(th) { this.th = th; this.reset(); }
  reset() { this.slow = null; this.up = 0; this.low = 9; this.arm = true; this.peak = 0; this.dip = 0; this.a = 0; }
  push(y) { // 動き出したら true（2コマ前が始まり）
    if (!this.slow) { this.slow = Float64Array.from(y); this.e = new Float64Array(y.length); return false; } let a = 0; for (let c = 0; c < y.length; c++) { const d = y[c] - this.slow[c]; this.e[c] += (d * d - this.e[c]) * .5; a = Math.max(a, this.e[c]); this.slow[c] += d * .05; } a = this.a = Math.sqrt(a);
    if (!this.arm) { this.peak = Math.max(this.peak, a); this.dip = Math.min(this.dip, a); this.low = a < this.th * .7 ? this.low + 1 : 0; if (this.low >= 4) { this.arm = true; this.up = 0; } else if (this.dip < this.peak * .4 && a > this.dip * 2.2 + this.th) { this.peak = this.dip = a; return true; } return false; }
    this.up = a > this.th ? this.up + 1 : 0; if (this.up >= 2) { this.arm = false; this.peak = this.dip = a; this.low = 0; return true; } return false;
  }
}
const loud = Y => { const o = new Onset(1e9), a = []; for (const y of Y) { o.push(y); a.push(o.a); } return a; };

/* ---------- 例のばらつきから、それらしさを測る ---------- */
class Bell { // 平均と広がり。距離（d）と、それらしさの対数（ll）
  constructor(mu, cov) { const D = mu.length, L = new Float64Array(D * D); this.mu = mu; this.D = D; let ld = 0; for (let j = 0; j < D; j++) { let s = cov[j * D + j]; for (let k = 0; k < j; k++) s -= L[j * D + k] ** 2; const p = Math.sqrt(Math.max(s, 1e-9)); L[j * D + j] = p; ld += Math.log(p); for (let i = j + 1; i < D; i++) { let q = cov[i * D + j]; for (let k = 0; k < j; k++) q -= L[i * D + k] * L[j * D + k]; L[i * D + j] = q / p; } } this.L = L; this.ld = ld; }
  dist(x) { const { D, L, mu } = this, z = new Float64Array(D); let s = 0; for (let i = 0; i < D; i++) { let v = x[i] - mu[i]; for (let k = 0; k < i; k++) v -= L[i * D + k] * z[k]; s += (z[i] = v / L[i * D + i]) ** 2; } return s; }
}
const statOf = X => { const D = X[0].length, m = new Float64Array(D), q = new Float64Array(D * D); for (const x of X) for (let i = 0; i < D; i++) { m[i] += x[i]; for (let j = 0; j <= i; j++) q[i * D + j] += x[i] * x[j]; } for (let i = 0; i < D; i++) { m[i] /= X.length; for (let j = 0; j <= i; j++) q[j * D + i] = q[i * D + j] /= X.length; } return { m, q }; };
const joinStat = A => { const D = A[0].m.length, m = new Float64Array(D), q = new Float64Array(D * D); for (const a of A) { for (let i = 0; i < D; i++) m[i] += a.m[i] / A.length; for (let i = 0; i < D * D; i++) q[i] += a.q[i] / A.length; } for (let i = 0; i < D; i++) for (let j = 0; j < D; j++) q[i * D + j] -= m[i] * m[j]; return { m, c: q, k: A.length }; };
const TOL = { act: .22, rest: .12, no: .25 }; // 例のばらつきに、いつも足しておくゆとり（対数の目盛りで。0.2なら約2割の違い）
class Sorter { // 種類ごとの広がりを比べ、いちばん近いものを選ぶ。例から遠ければ、どれでもないとする
  constructor(groups) { // groups：[{ id, kind:'act'|'rest'|'no', sets:[[特徴,…],…] }]　sets は記録1つぶんずつ
    this.g = groups.filter(g => g.sets.some(s => s.length)).map(g => { const sets = g.sets.filter(s => s.length), st = sets.map(statOf); return { id: g.id, kind: g.kind, sets, st, all: joinStat(st) }; }); if (!this.g.length) return; this.D = this.g[0].st[0].m.length; const acts = this.g.filter(g => g.kind !== 'rest'), P = this.pool(acts.map(g => g.all));
    for (const g of this.g) { g.bell = this.bell(g, g.all, P); if (g.kind !== 'act') continue; const d = []; if (g.st.length > 1) g.st.forEach((_, i) => { const a = joinStat(g.st.filter((_, j) => j !== i)), B = this.bell(g, a, this.pool(acts.map(h => h === g ? a : h.all))); for (const x of g.sets[i]) d.push(B.dist(x)); }); g.th = d.length ? clamp(quant(d, .93) * 1.25, this.D * 1.3, this.D * 5) : this.D * 2.5; }
  }
  pool(A) { const D = this.D, c = new Float64Array(D * D); for (const a of A) for (let i = 0; i < D * D; i++) c[i] += a.c[i] / A.length; return c; }
  bell(g, a, P) { const D = this.D, b = g.kind === 'rest' ? 0 : Math.max(.4, 2 / (a.k + 2)), c = new Float64Array(D * D), t = TOL[g.kind] ** 2; for (let i = 0; i < D * D; i++) c[i] = (1 - b) * a.c[i] + b * P[i]; for (let i = 0; i < D; i++) c[i * D + i] += t; return new Bell(a.m, c); }
  rank(x, ok = () => true) { const o = []; for (const g of this.g || []) { if (!ok(g)) continue; const d = g.bell.dist(x); o.push({ g, id: g.id, d, ll: -.5 * d - g.bell.ld, q: g.th ? d / g.th : 0 }); } return o.sort((a, b) => b.ll - a.ll); }
}
const VARY = [[1, 1], [.55, 1], [1.6, 1], [1, .78], [1, 1.28], [.7, 1.2], [1.4, .82]]; // 例を、弱く・強く・ゆっくり・はやくした形でも覚える

/* ---------- 覚える ---------- */
// acts：[{ id, type:'keep'|'hit'|null, takes:[記録], skip:[使わない値の名前] }]　rests：何もない状態の記録　nots：反応してほしくない動きの記録　shakes：[{lv, take}] 出力を動かしたときの映り込み
async function learnActs(acts, rests, nots = [], shakes = [], breath = () => 0) { // breath：重い計算の合間に、画面を動かす時間をあける
  acts = acts.filter(a => a.takes.length); if (!acts.length || !rests.length) return null; const every = acts.flatMap(a => a.takes), S = scaleOf(rests, every), G = { ...S, pairs: [] }, R = rests.map(t => norm(t, S)), skip = S.names.filter(n => acts.every(a => a.skip?.includes(n))), Y = acts.map(a => a.takes.map(t => norm(t, S, skip))), N = nots.map(t => norm(t, S, skip)); if (skip.length) R.forEach(r => r.forEach(y => skip.forEach(n => y[S.names.indexOf(n)] = 0))); G.skip = skip; G.pairs = pairsOf(Y.flat(), S.C);
  const peaks = Y.map(A => quant(A.map(y => Math.max(0, ...loud(y))), .5)), rq = quant(R.flatMap(r => loud(r).slice(5)), .995), th = G.th = Math.max(3, rq * 1.5, Math.min(...peaks) * .1), big = y => { let m = 0; for (const v of y) m = Math.max(m, Math.abs(v)); return m; }, still = Math.max(2.5, quant(R.flatMap(r => r.map(big)), .99) * 1.4, th * .6), M = { G, acts: [], th };
  // 例の中の、動いている所
  const busy = y => { const a = loud(y), on = y.map((v, i) => a[i] > th || big(v) > still), seg = []; let s = -1, gap = 0; on.forEach((b, i) => { if (b) { if (s < 0) s = i; gap = 0; } else if (s >= 0 && ++gap > 5) { seg.push([s, i - gap + 1]); s = -1; } }); if (s >= 0) seg.push([s, y.length]); return seg.filter(([p, q]) => q - p >= 2); };
  acts.forEach((a, i) => { const seg = Y[i].map(busy), len = seg.flat().map(([p, q]) => q - p), med = quant(len, .5), full = seg.map((s, j) => s.reduce((n, [p, q]) => n + q - p, 0) / Y[i][j].length); const auto = len.length && med <= 60 && quant(full, .5) < .78 ? 'hit' : 'keep'; M.acts.push({ id: a.id, auto, type: a.type || auto, seg, y: Y[i], len: med, empty: seg.filter(s => !s.length).length }); });
  const keeps = M.acts.filter(a => a.type === 'keep'), hits = M.acts.filter(a => a.type === 'hit'), starts = (y, th2 = th) => { const o = new Onset(th2), r = []; y.forEach((v, i) => o.push(v) && r.push(Math.max(0, i - 2))); return r; };
  const slide = (y, seg, L, vary, step = 4) => { const o = []; for (const [p, q] of seg) for (const [k, r] of vary) for (let a = p; a + Math.ceil(L * r) <= q; a += step) o.push(keepFeat(y, a, L, G, k, r)); return o; }, one = [[1, 1]], whole = y => [[0, y.length]];
  for (const a of hits) { a.on = a.y.map(y => starts(y)); a.n = a.on.flat().length; }
  for (const a of hits) a.L = clamp(Math.round(a.len) + 3, 8, 50); // 動き出しから、この長さで決める
  const cuts = [...new Set(hits.map(a => a.L))].sort((a, b) => a - b).filter((L, i, A) => !i || L - A[i - 1] > 3); for (const a of hits) a.L = cuts.find(L => L >= a.L - 3 && L >= Math.min(a.L, cuts[cuts.length - 1])) || cuts[cuts.length - 1]; const T = cuts[cuts.length - 1] || 0; for (const L of [...cuts]) { const h = Math.round(L * .5); if (h >= 8 && !cuts.some(x => Math.abs(x - h) < 4)) cuts.push(h); } cuts.sort((a, b) => a - b); // 半分の長さでも、はっきりしていれば先に決める
  if (keeps.length) { M.keep = []; for (const L of WINS) { await breath(); M.keep.push(new Sorter([...keeps.map(a => ({ id: a.id, kind: 'act', sets: a.y.map((y, j) => { const s = a.seg[j].map(([p, q]) => q - p > L + 14 ? [p + 5, q - 5] : [p, q]), v = slide(y, s, L, VARY); return v.length ? v : slide(y, whole(y), L, one); }) })), { id: 'rest', kind: 'rest', sets: R.map(y => slide(y, whole(y), L, one, 3)) },
    ...hits.map(a => ({ id: '-' + a.id, kind: 'no', sets: a.y.map((y, j) => a.on[j].flatMap(s => { const o = []; for (let b = s - L + 6; b <= s + a.len; b += 3) if (b >= 0 && b + L <= y.length) for (const [k] of VARY.slice(0, 3)) o.push(keepFeat(y, b, L, G, k)); return o; })) })), { id: 'no', kind: 'no', sets: N.map(y => slide(y, busy(y), L, VARY.slice(0, 3))) }, ...shakes.map((s, i) => ({ id: 'shake' + i, kind: 'rest', shake: s.lv, sets: [slide(norm(s.take, S, skip), whole(s.take.rows), L, one, 2)] }))])); } }
  if (hits.length) { const cut = (y, s, L) => VARY.flatMap(([k, r]) => [-1, 0, 1].flatMap(j => s + j - 2 >= 0 && s + j + L * r <= y.length + 3 ? [hitFeat(y, s + j, L, G, k, r)] : [])); M.cuts = cuts;
    M.hit = []; for (const L of cuts) { await breath(); M.hit.push(new Sorter([...hits.map(a => ({ id: a.id, kind: 'act', sets: a.n > 1 && a.y.length < 2 ? a.on[0].map(s => cut(a.y[0], s, L)) : a.y.map((y, j) => a.on[j].flatMap(s => cut(y, s, L))) })), { id: 'no', kind: 'no', sets: N.map(y => starts(y).flatMap(s => cut(y, s, L))) }, ...keeps.map(a => ({ id: '-' + a.id, kind: 'no', sets: a.y.map(y => starts(y).flatMap(s => cut(y, s, L))) }))])); } }
  // 強さの目安：例のまん中を0.6とする
  for (const a of keeps) { const m = [], d = []; a.y.forEach((y, j) => a.seg[j].forEach(([p, q]) => { for (let i = p; i + 15 <= q; i += 5) { const [x, z] = sizeOf(y, i, 15, G); m.push(x); d.push(z); } })); a.move = quant(m, .5) > quant(d, .5) * .3; a.ref = Math.max(1, quant(a.move ? m : d, .5)); }
  for (const a of hits) a.ref = Math.max(1, quant(a.y.flatMap((y, j) => a.on[j].map(s => peakOf(y, s, a.L))), .5));
  M.still = keeps.some(a => !a.move);
  if (shakes.length) { await breath(); // 出力の震えが映り込んでも、手の動きと取り違えず、手の動きも見失わないか。例に震えを足して確かめておく
    const sh = shakes.map(s => norm(s.take, S, skip)); M.hitSafe = Math.max(0, ...sh.map(y => quant(loud(y).slice(6), .98))) < th * .8; if (keeps.length) { let bad = 0, n = 0, good = 0, m = 0; for (const w of [1, 2]) { const Q = M.keep[w], L = WINS[w], ok = f => { const r = Q.rank(f)[0]; return r.g.kind === 'act' && r.q < 1 ? r.id : null; }; for (const y of sh) for (let a = 0; a + L <= y.length; a += 5) { n++; if (ok(keepFeat(y, a, L, G))) bad++; } for (const A of keeps) A.y.forEach((y, j) => { const z = sh[j % sh.length], mixd = y.map((v, i) => v.map((x, c) => x + z[i % z.length][c])); for (const [p, q] of A.seg[j]) for (let a = p; a + L <= q; a += 9) { m++; if (ok(keepFeat(mixd, a, L, G)) === A.id) good++; } }); } M.safe = n > 0 && bad / n < .03 && m > 0 && good / m > .6; M.shake = { bad: bad / Math.max(1, n), good: good / Math.max(1, m) }; } else M.safe = true; } return M;
}
function sizeOf(Y, a, L, G) { let s = 0, d = 0; for (let c = 0; c < G.C; c++) { let m = 0; for (let i = 0; i < L; i++) m += Y[a + i][c]; m /= L; let v = 0; for (let i = 0; i < L; i++) v += (Y[a + i][c] - m) ** 2; s = Math.max(s, Math.sqrt(v / L) / G.ref[c]); d = Math.max(d, Math.abs(m) / G.ref[c]); } return [s * 20, d * 20]; } // 揺れの大きさ／ずれの大きさ
const peakOf = (Y, s, L) => { let p = 0; const y0 = Y[Math.max(0, s - 2)]; for (let i = s; i < Math.min(Y.length, s + L); i++) for (let c = 0; c < y0.length; c++) p = Math.max(p, Math.abs(Y[i][c] - y0[c])); return p; };

/* ---------- いま、どのふるまいか ---------- */
class Judge {
  constructor(M, sense = () => .5) { this.M = M; this.sense = sense; this.O = new Onset(M.G.th); this.Y = []; this.reset(); }
  reset() { this.Y.length = 0; this.n = 0; this.since = 0; this.on = null; this.run = null; this.low = 0; this.hit = null; this.O.reset(); this.drift = null; this.s = 0; this.sure = -1e9; this.calm = 0; }
  push(v, names, t, blind, deaf) { // 1コマ。返り値：[{type:'on'|'hold'|'off', id, s}]
    const { M } = this, { G } = M, Y = this.Y, y = new Float64Array(G.C); if (this.names !== names || this.nn !== names.length) { this.names = names; this.nn = names.length; this.map = G.names.map(n => G.skip.includes(n) ? -1 : names.indexOf(n)); }
    this.drift ||= new Float64Array(G.C); for (let c = 0; c < G.C; c++) { const i = this.map[c]; y[c] = i < 0 ? 0 : (v[i] - G.base[c]) / G.fl[c] - this.drift[c]; } Y.push(y); if (Y.length > 100) Y.shift(); this.n++; this.since++; const ev = [], th = id => 2 ** (((this.sense(id) ?? .5) - .5) * 3.2);
    if (blind) { this.Y.length = 0; this.run = null; this.low = 6; this.hit = null; this.O.reset(); this.since = this.on ? 0 : 2; return this.on ? [{ type: 'hold', id: this.on, s: this.s }] : ev; }
    const was = this.O.arm; if (this.O.push(y)) { if (!this.on && was) this.since = 2; if (M.hit && !deaf) this.hit = { at: 2 }; }
    if (deaf) this.hit = null; const H = this.hit; if (H) { H.at++; const e = M.cuts.indexOf(H.at); if (e >= 0 && Y.length >= H.at + 3) { const s = Y.length - H.at, r = M.hit[e].rank(hitFeat(Y, s, H.at, G)), a = r[0], b = r[1], A = M.acts.find(x => x.id === a.id); this.lastHit = r; if (a.g.kind === 'act') { const full = A.L <= H.at; if (a.q < (full ? 1 : .6) * th(a.id) && (!b || a.ll - b.ll > (full ? 0 : 8))) { ev.push({ type: 'on', id: a.id, s: clamp(.6 * (peakOf(Y, s, H.at) / A.ref) ** .8, .15, 1) }, { type: 'off', id: a.id, s: 0 }); this.hit = null; this.sure = t; } } } if (this.hit && H.at >= M.cuts[M.cuts.length - 1]) this.hit = null; }
    if (M.keep && this.n % 2 === 0) this.look(t, ev, th); this.settle(y); if (this.on) ev.push({ type: 'hold', id: this.on, s: this.s }); return ev;
  }
  look(t, ev, th) {
    const { M, Y } = this, { G } = M, see = (w, slack, gap) => { const L = WINS[w]; if (Y.length < L) return null; const r = M.keep[w].rank(keepFeat(Y, Y.length - L, L, G)), a = r[0], b = r[1]; if (w === 2 || !this.last) this.last = r; if (!a || a.g.kind !== 'act') return null; return a.q < slack * th(a.id) && (!b || a.ll - b.ll > gap) ? a : null; };
    const w = this.on ? 1 : this.since >= WINS[2] ? 2 : this.since >= WINS[1] ? 1 : this.since >= WINS[0] ? 0 : -1; if (w < 0 || this.on && Y.length < WINS[1]) return; const a = this.on ? see(1, 1.6, 0) : see(w, w ? 1 : .8, w ? 1 : 3), id = a?.id;
    if (this.on) { if (id === this.on) { this.low = 0; this.run = null; this.sure = t; const A = M.acts.find(x => x.id === id), z = sizeOf(Y, Y.length - 15, 15, G)[A.move ? 0 : 1]; this.s += (clamp(.6 * (z / A.ref) ** .8) - this.s) * .35; } else { this.low++; if (id) { this.run = this.run?.id === id ? { id, n: this.run.n + 1 } : { id, n: 1 }; } if (this.run?.n >= 5 || this.low > 9) { ev.push({ type: 'off', id: this.on, s: 0 }); this.on = null; this.since = Math.max(this.low * 2, 0); this.low = 0; } } }
    if (!this.on && id) { this.run = this.run?.id === id ? { id, n: this.run.n + 1 } : { id, n: 1 }; if (this.run.n >= 3) { const A = M.acts.find(x => x.id === id), z = sizeOf(Y, Y.length - 12, 12, G)[A.move ? 0 : 1]; this.on = id; this.s = clamp(.6 * (z / A.ref) ** .8); this.run = null; this.low = 0; this.sure = t; ev.push({ type: 'on', id, s: this.s }); } } else if (!id) this.run = null;
  }
  settle(y) { // 何も起きていない間に、基準のゆっくりしたずれについていく。動きだけを見る作品なら、置き直して向きが変わっても、静かになれば今の値を基準にする
    this.calm = !this.on && !this.hit && this.O.a < this.M.th * .5 ? this.calm + 1 : 0; if (this.calm < 40) return; let m = 0; for (const v of y) m = Math.max(m, Math.abs(v)); const k = m < 4 ? .02 / 8 : this.M.still ? .02 / 60 : .04; for (let c = 0; c < y.length; c++) this.drift[c] += y[c] * k;
  }
  off() { this.run = this.hit = null; this.low = 0; if (!this.on) return null; const id = this.on; this.on = null; return { type: 'off', id, s: 0 }; }
}

const SETTLE = .35, GAP_AFTER = 4, GAP = 1.1; // 震えが止まってから値が落ち着くまで／手の動きが読めないまま続いたら、確かめのために止めるまでと、止める長さ（秒）
class Guard { // 自分の出した震えを、手の動きと取り違えないための番人
  constructor() { this.at = -1e9; this.busy = 0; this.gap = -1e9; this.last = null; }
  look(t, level, M, on) { const dt = this.last === null ? 0 : clamp(t - this.last, 0, .2); this.last = t; if (level > .03) this.at = t; this.shaky = t - this.at < SETTLE; this.blind = this.shaky && !M?.safe; this.deaf = t - this.at < SETTLE && !M?.hitSafe; if (on) this.busy += dt; else if (t > this.gap) this.busy = 0; if (this.busy > GAP_AFTER) { this.busy = 0; this.gap = t + GAP; } return this.blind; }
  get pause() { return this.last !== null && this.last < this.gap; } // true の間は、出力を止める
}

/* ---------- 値が線を超えたら（1つの値だけを見る、単純な使い方） ---------- */
class Gate { // q.line：{ ch, at, below, far }　far：いちばん強いとみなす値
  // x：線の上で0、いちばん強い所で1。出力が動いている間（shaky）は、値の細かな震えの幅を測り、その外まで動いたときだけ「押した」「離した」とみなす。手の動きは読みつづけるので、連打にも遅れない
  constructor() { this.on = false; this.h = []; this.up = this.low = this.n = 0; this.vague = false; this.top = this.dip = this.foot = 0; } // n：切りかわってからのコマ数
  push(v, q, shaky, btn) {
    if (btn) return this.press(v, q.line);
    const l = q.line, far = l.far ?? l.at, w = Math.max(Math.abs(far - l.at), 1e-6), x = (v - l.at) * (l.below ? -1 : 1) / w, H = this.h; H.push(x); if (H.length > 13) H.shift(); let m = 0; if (shaky && H.length > 4) { const e = H.slice(2).map((y, i) => Math.abs(y - 2 * H[i + 1] + H[i])).sort((a, b) => a - b); m = Math.min(1.1 * e[Math.floor(e.length * .3)], 1); }
    const z = H.slice(-6), a = ++this.n < 6 || z.length < 6 ? null : z.reduce((p, y) => p + y, 0) / 6, dn = Math.max(.06, m); this.up = x > m ? this.up + 1 : 0; this.low = x < -dn ? this.low + 1 : 0; const s = clamp(.25 + .75 * Math.max(x, H.at(-2) ?? x)); // m：震えの幅。1コマだけのとびは数えない。震えが大きいときは、ならした値でも見る
    if (!this.on && (this.up >= 2 || m > .06 && a !== null && a > m / 2)) { this.on = true; this.low = this.n = 0; this.top = x; this.dip = 0; return { type: 'on', s }; } if (this.on && (this.low >= 2 || m > .06 && a !== null && a < -Math.max(.06, m / 2))) return this.drop(); this.vague = this.on && (m > .25 || (a ?? x) < .35); if (!this.on) return null;
    const y = H.at(-2) ?? x, lo = Math.min(x, y), hi = Math.max(x, y), far2 = Math.max(.15, 3 * m); if (!this.dip) { this.top = Math.max(this.top, lo); if (hi < this.top * .55 && this.top - hi > far2) { this.dip = 1; this.foot = hi; } } else { this.foot = Math.min(this.foot, hi); if (lo > this.foot + Math.max(far2, .35 * this.top)) { this.dip = 0; this.top = lo; return { type: 'on', s, re: true }; } if (++this.dip > 20) { this.dip = 0; this.top = lo; } } // 0.4秒以内に、大きく下がってまた上がったら、押し直した
    return { type: 'hold', s };
  }
  press(v, l) { // ボタン：0か1か。押したらすぐ、離したらは2コマ続いてから（接点のばたつきを数えない）。押している間に、振ったのと同じ合図は出さない（still）
    const p = Math.abs(v - (l.idle || 0)) >= .5; this.low = p ? 0 : this.low + 1; this.vague = false;
    if (l.below) { if (p) this.dip = 1; if (this.on) { this.on = false; return { type: 'off', s: 0 }; } if (!p && this.dip && this.low >= 2) { this.dip = 0; this.on = true; return { type: 'on', s: 1 }; } return null; }
    if (p && !this.on) { this.on = true; return { type: 'on', s: 1 }; } return !this.on ? null : this.low >= 2 ? this.drop() : { type: 'hold', s: 1, still: true };
  }
  drop() { this.up = this.low = this.n = 0; this.vague = false; if (!this.on) return null; this.on = false; return { type: 'off', s: 0 }; }
}

/* ===== pad.js ===== */
// つもりの機器：機器がなくても、画面の中の物をマウスで押したり動かしたりすると、センサの値になって届く。
// s1 は物を押さえる圧力、ax・ay は物の加速度（横・縦）。Nキーを押している間は、物をつかんで左右に動かしつづける
class Pad {
  constructor(rand = Math.random) { this.r = rand; this.x = this.y = this.vx = this.vy = 0; this.tx = this.ty = 0; this.down = 0; this.p = 0; this.t = 0; this.key = 0; }
  grab(on) { this.held = !!on; if (on) { this.down = 1; this.least = this.t + (this.t - (this.least ?? -1) < .25 ? .05 : .09); } } // ちょんと押しただけでも、0.09秒（連打の間は0.05秒）は押したことにする
  next(dt) { // 1コマ進めて、機器から届くのと同じ形の値を返す
    this.t += dt; if (this.held === false && this.t >= (this.least || 0)) { this.down = 0; this.held = null; } const auto = this.key, dn = auto || this.down, tx = auto ? 90 * Math.sin(this.t * 2 * Math.PI * 2.4) : dn ? this.tx : 0, ty = auto ? 26 * Math.cos(this.t * 2 * Math.PI * 2.4) : dn ? this.ty : 0, k = dn ? 900 : 260, c = dn ? 52 : 26, n = () => (this.r() + this.r() - 1);
    const ax = (tx - this.x) * k - this.vx * c, ay = (ty - this.y) * k - this.vy * c; this.vx += ax * dt; this.vy += ay * dt; this.x += this.vx * dt; this.y += this.vy * dt; const v = Math.hypot(this.vx, this.vy); this.p += ((dn ? 430 + Math.min(260, v * .16) : 0) - this.p) * (1 - Math.exp(-dt / .02));
    return [['s1', Math.round(clamp(12 + this.p + n() * (4 + v * .03), 0, 1023))], ['ax', Math.round(clamp(ax * .06, -2000, 2000) + n() * 9)], ['ay', Math.round(clamp(ay * .06, -2000, 2000) + n() * 9)]];
  }
}
// 見本の作品と、何もない状態のための、つもりの記録。手の動きを式で作り、同じ物の計算に通す
const TRY = { // t 秒での、手の [触れているか, 横, 縦]
  rub: (a, f) => t => [1, 70 * a * Math.sin(6.283 * 1.95 * f * t), 16 * a * Math.sin(6.283 * 1.1 * f * t)],
  shake: (a, f) => t => [1, 90 * a * Math.sin(6.283 * 2.85 * f * t), 30 * a * Math.cos(6.283 * 2.85 * f * t)],
  tap: () => t => [(t % 1.05) < .09, 0, 0],
  press: () => () => [1, 0, 0],
};
function tryTake(move, sec = 3, seed = 7) { let s = seed; const p = new Pad(() => (s = s * 16807 % 2147483647) / 2147483647), rows = [], g = new Grid(v => v && rows.push(v)); let t = 0; const n = Math.round(sec * 100); for (let i = 0; i < 40; i++) p.next(.01); for (let i = 0; i < n; i++) { const u = i / 100 - .3; if (move && u >= 0) { const [d, x, y] = move(u); p.down = +d; p.tx = x; p.ty = y; } g.push(p.next(.01), t += .01); } return { names: ['s1', 'ax', 'ay'], rows, src: 'try' }; }
const TRY_VARY = { rub: [[1, 1], [.85, .8], [1.15, 1.35], [1, .84, 'shake'], [.85, 1, 'shake']], shake: [[1, 1], [.8, .8], [1.2, 1.2]] }, tryTakes = kind => (TRY_VARY[kind] || [[1, 1], [1, 1], [1, 1]]).map(([a, f, as], i) => tryTake(TRY[as || kind](a, f), 3, 11 + i * 7));

/* ===== shape.js ===== */
// 動き方 → 出力。絵と音を動かしている式を、そのまま出力の強さ（0〜1）にする。モーターでも、サーボでも、明かりでも同じ
const ENV_HZ = 100;
const envOf = buf => keep(buf, 'env', () => { // 音の大きさの移り変わり。いちばん大きい所が1
  const x = monoOf(buf), st = Math.max(1, Math.round(buf.sampleRate / ENV_HZ)), n = Math.ceil(x.length / st), e = new Float32Array(n); let mx = 1e-6; for (let i = 0; i < n; i++) { let s = 0, c = 0; for (let j = i * st; j < Math.min(x.length, (i + 1) * st); j += 2) { s += x[j] * x[j]; c++; } e[i] = Math.sqrt(s / Math.max(1, c)); mx = Math.max(mx, e[i]); }
  let p = 0; for (let i = 0; i < n; i++) { const v = (e[i] / mx) ** .7; p = v > p ? v : p + (v - p) * .25; e[i] = p; } return e; });
const envAt = (buf, t) => { if (!buf || t < 0) return 0; const e = envOf(buf), i = t * ENV_HZ, k = Math.floor(i); return k >= e.length - 1 ? 0 : mix(e[k], e[k + 1], i - k); };
function shapeOf(c, t, hit, buf, kicks) { // t：反応してからの秒数　kicks：ぽよんの、鳴らし直しの重なり [{age, h}]
  const s = c.speed, P = mix(.35, 1, c.power) * mix(.6, 1, hit); if (t < 0) return 0;
  switch (c.move) {
    case 'none': return (buf ? envAt(buf, t) : .6) * (c.again ? mix(.35, 1, kicks?.length ? kicks.at(-1).h : hit) : 1); // 音の大きさのとおり。音がなければ一定
    case 'own': return ownVibe(c, t, hit); // 描いた線の、まん中からの離れ方
    case 'poyon': { let b = 0; for (const k of kicks || [{ age: t, h: hit }]) b += k.h * bounce(k.age, s); return clamp((b < 0 ? -b : b * .35) * 1.35 * mix(.5, 1, c.power)); } // 着地でつぶれた瞬間に強く、はね上がりは弱く
    case 'torori': return P * (.3 + .6 * torori(t, s)) * (.8 + .2 * Math.sin(2 * Math.PI * .7 * t));
    case 'suu': return P * .5 * suu(t, s) * mix(1, .6, smooth(t / (suuRise(s) * 3)));
    case 'furu': return P * furuAmp(t) * (.5 + .5 * Math.sin(2 * Math.PI * furuHz(s) * t));
    case 'fuwa': return P * .75 * fuwa(t, s);
    case 'zara': return P * zara(t, s) * (rnd(Math.floor(t * 22), 13) > .35 ? 1 : .25);
    case 'bara': { const q = t * baraHz(s), i = Math.floor(q); return P * (q - i < .5 ? .65 + .35 * rnd(i % CHOPS, 10) : 0); } // 刻みごとに、こつこつ
    case 'kira': { let v = 0; for (const k of sparks(s)) { const a = k.loop ? ((t - k.t) % KIRA_P + KIRA_P) % KIRA_P : t - k.t; if (t >= k.t && a >= 0 && a < .05) v = Math.max(v, k.size); } return P * v * .8; } // 光の粒1つに、短い1打
  } return 0;
}

/* ===== animals.js ===== */
// 見本の作品「なでると鳴く毛布」の素材。毛布の絵も、動物の絵と声も、すべてこのプログラムがその場で描き、合成する（仮の素材。写真や録音に差し替えられる）
const AW = 960, AH = 540;
function drawFur(w, h, { deep = [196, 140, 118], tip = [255, 244, 228], from = 0, len = 40, clear = false, seed = 4 } = {}) { // 毛並み：奥から手前へ、短い毛を重ねて描く
  const c = newCanvas(w, h), g = c.getContext('2d'); let s = seed; const r = () => (s = s * 16807 % 2147483647) / 2147483647, k = w / 960; if (!clear) { g.fillStyle = `rgb(${deep})`; g.fillRect(0, 0, w, h); } g.lineCap = 'round';
  for (let y = from; y < h + 40 * k; y += 8 * k) for (let x = -20 * k; x < w + 20 * k; x += 6.5 * k) {
    const px = x + (r() - .5) * 9 * k, py = y + (r() - .5) * 12 * k, a = (nz(px / k / 260 + 3, py / k / 200) - .45) * 3.6 + (r() - .5) * .55, L = (len * (.6 + .6 * r())) * k, q = clamp(.18 + .75 * r() + (nz(px / k / 150, py / k / 120 + 9) - .47) * 1.1), col = deep.map((v, i) => Math.round(mix(v, tip[i], q)));
    const ex = px + Math.sin(a) * L, ey = py - Math.cos(a) * L * .85; g.strokeStyle = `rgb(${col})`; g.lineWidth = (1.4 + 2 * r()) * k; g.beginPath(); g.moveTo(px, py); g.quadraticCurveTo(px + Math.sin(a * .4) * L * .5, py - L * .5, ex, ey); g.stroke();
  } return c;
}
function drawGuide() { // 「なでてみると…」の案内
  const c = drawFur(1280, 720), g = c.getContext('2d'), F = '"Maru","Hiragino Maru Gothic ProN","BIZ UDPGothic",sans-serif'; g.textAlign = 'center'; g.lineJoin = 'round';
  const put = (t, y, z) => { g.font = `900 ${z}px ${F}`; g.lineWidth = z * .26; g.strokeStyle = '#fffaf2'; g.strokeText(t, 640, y); g.fillStyle = '#4a2c2a'; g.fillText(t, 640, y); }; put('なでてみると', 262, 92); put('いろんな動物の声が', 372, 62); put('聞こえるよ', 456, 62);
  g.translate(640, 590); g.rotate(-.12); g.scale(.86, .86); g.fillStyle = '#ffd9c2'; g.strokeStyle = '#4a2c2a'; g.lineWidth = 9; g.beginPath(); // 手
  g.moveTo(-96, 34); g.bezierCurveTo(-120, 6, -92, -20, -70, 0); g.lineTo(-52, 14); g.bezierCurveTo(-60, -30, -34, -62, 8, -62); g.lineTo(104, -60); g.bezierCurveTo(134, -58, 134, -30, 106, -28); g.lineTo(118, -28); g.bezierCurveTo(146, -24, 142, 4, 114, 4); g.bezierCurveTo(136, 10, 128, 34, 102, 32); g.bezierCurveTo(116, 46, 102, 62, 80, 58); g.lineTo(-20, 62); g.bezierCurveTo(-60, 62, -78, 52, -96, 34); g.closePath(); g.fill(); g.stroke();
  g.lineWidth = 7; for (const [y, x] of [[-28, 44], [4, 50], [32, 46]]) { g.beginPath(); g.moveTo(x, y); g.lineTo(x + 58, y); g.stroke(); }
  g.lineCap = 'round'; for (const d of [-1, 1]) for (let i = 0; i < 2; i++) { g.beginPath(); g.ellipse(d * (168 + i * 32), 6, 16, 40 + i * 10, 0, d > 0 ? -.9 : Math.PI - .9, d > 0 ? .9 : Math.PI + .9); g.stroke(); } return c;
}
const INK = '#3a2430', oval = (g, x, y, a, b, f, r = 0) => { g.beginPath(); g.ellipse(x, y, a, b, r, 0, 7); g.fillStyle = f; g.fill(); }, pair = f => { f(-1); f(1); };
const eyes = (g, x, y, r, shut) => pair(d => { if (shut) { g.strokeStyle = INK; g.lineWidth = 7; g.lineCap = 'round'; g.beginPath(); g.arc(d * x, y + 2, r * .9, Math.PI * 1.1, Math.PI * 1.9); g.stroke(); } else { oval(g, d * x, y, r, r * 1.12, INK); oval(g, d * x - r * .3, y - r * .4, r * .34, r * .34, '#fff'); } });
const mouth = (g, x, y, w, o, inside = '#8c2f45') => { if (o < .06) { g.strokeStyle = INK; g.lineWidth = 6; g.lineCap = 'round'; pair(d => { g.beginPath(); g.arc(x + d * w * .5, y - 4, w * .5, .15, Math.PI - .15); g.stroke(); }); return; } g.save(); g.beginPath(); g.moveTo(x - w, y); g.quadraticCurveTo(x, y - w * .2, x + w, y); g.bezierCurveTo(x + w * .95, y + w * 1.9 * o, x - w * .95, y + w * 1.9 * o, x - w, y); g.closePath(); g.fillStyle = inside; g.fill(); g.clip(); oval(g, x, y + w * 1.55 * o, w * .7, w * .7 * o, '#f08a94'); g.restore(); g.strokeStyle = INK; g.lineWidth = 6; g.stroke(); };
const cheeks = (g, x, y, c = 'rgba(244,120,120,.42)') => pair(d => oval(g, d * x, y, 26, 18, c));
// v：声の大きさ 0〜1（口の開き・耳の動きに使う）　t：出てからの秒数
const FACES = {
  dog(g, v, t) { oval(g, 0, 190, 128, 150, '#c98a4e'); oval(g, 0, 0, 158, 142, '#d99a5b'); pair(d => { g.save(); g.translate(d * 128, -72); g.rotate(d * (-.35 - .5 * v)); oval(g, d * 14, 66, 46, 92, '#8a5530'); g.restore(); }); oval(g, 62, -28, 50, 56, '#8a5530'); oval(g, 0, 58, 84, 62, '#fff3e2'); eyes(g, 62, -24, 19, v > .75); mouth(g, 0, 66, 32, v); oval(g, 0, 28, 28, 20, INK); cheeks(g, 112, 40); },
  cat(g, v, t) { oval(g, 0, 190, 118, 150, '#7d8494'); pair(d => { g.fillStyle = '#8f97a8'; g.beginPath(); g.moveTo(d * 138, -30); g.lineTo(d * 122, -178 - 8 * v); g.lineTo(d * 34, -118); g.closePath(); g.fill(); g.fillStyle = '#f4b6bd'; g.beginPath(); g.moveTo(d * 122, -62); g.lineTo(d * 114, -146 - 8 * v); g.lineTo(d * 62, -108); g.closePath(); g.fill(); }); oval(g, 0, 0, 156, 130, '#8f97a8'); g.strokeStyle = '#5d6473'; g.lineWidth = 13; g.lineCap = 'round'; for (const x of [-34, 0, 34]) { g.beginPath(); g.moveTo(x, -116); g.lineTo(x * .85, -80); g.stroke(); } oval(g, 0, 52, 62, 44, '#f3f3f6'); eyes(g, 64, -10, 20, v > .6); mouth(g, 0, 56, 22, v); oval(g, 0, 32, 14, 10, '#e8828f'); g.strokeStyle = '#f3f3f6'; g.lineWidth = 5; pair(d => { for (const a of [-.12, .06, .24]) { g.beginPath(); g.moveTo(d * 78, 44 + a * 60); g.lineTo(d * 178, 40 + a * 150 - 10 * v); g.stroke(); } }); cheeks(g, 104, 40); },
  cow(g, v, t) { oval(g, 0, 200, 150, 150, '#fbf7f2'); oval(g, -90, 190, 60, 60, '#3d3538'); pair(d => { g.strokeStyle = '#e9d7a8'; g.lineWidth = 26; g.lineCap = 'round'; g.beginPath(); g.moveTo(d * 74, -112); g.quadraticCurveTo(d * 128, -128, d * 118, -178); g.stroke(); g.save(); g.translate(d * 146, -56); g.rotate(d * (.35 + .25 * Math.sin(t * 5) * v)); oval(g, d * 34, 0, 58, 30, d < 0 ? '#3d3538' : '#fbf7f2'); oval(g, d * 34, 4, 34, 16, '#f4b6bd'); g.restore(); }); oval(g, 0, -10, 140, 142, '#fbf7f2'); oval(g, -72, -46, 62, 70, '#3d3538', .3); oval(g, 0, 82, 116, 72, '#f6c0c0'); pair(d => { oval(g, d * 66, -28, 25, 28, '#fff'); }); eyes(g, 66, -26, 18, v > .8); pair(d => oval(g, d * 38, 62, 13, 17, '#a95c68')); mouth(g, 0, 98, 42, v * .9); },
  sheep(g, v, t) { const wool = '#fffaf0'; oval(g, 0, 190, 160, 140, wool); pair(d => { g.save(); g.translate(d * 112, 0); g.rotate(d * (.45 + .3 * v)); oval(g, d * 38, 0, 58, 26, '#5b4650'); g.restore(); }); oval(g, 0, 26, 104, 124, '#6d5560'); for (let i = 0; i < 11; i++) { const a = Math.PI * (1 + i / 10), j = 1 + .04 * Math.sin(t * 40 + i) * v; oval(g, Math.cos(a) * 112 * j, -22 + Math.sin(a) * 92 * j, 46, 46, wool); } oval(g, 0, -92, 78, 50, wool); pair(d => oval(g, d * 44, 14, 22, 24, '#fff')); eyes(g, 44, 16, 15, v > .8); pair(d => oval(g, d * 13, 72, 5, 7, INK)); mouth(g, 0, 92, 26, v, '#c44d62'); },
  frog(g, v, t) { oval(g, 0, 190, 150, 130, '#5da24c'); pair(d => { oval(g, d * 82, -104, 54, 54, '#6fb95a'); oval(g, d * 82, -108, 38, 38, '#fff'); oval(g, d * 80, -106, 17, 21, INK); }); oval(g, 0, 0, 172, 122, '#6fb95a'); oval(g, 0, 110, 84 + 46 * v, 44 + 44 * v, '#e8f4c8'); g.strokeStyle = INK; g.lineWidth = 7; g.lineCap = 'round'; if (v < .1) { g.beginPath(); g.moveTo(-104, 22); g.quadraticCurveTo(0, 74, 104, 22); g.stroke(); } else { g.beginPath(); g.moveTo(-104, 22); g.quadraticCurveTo(0, 60, 104, 22); g.quadraticCurveTo(0, 74 + 70 * v, -104, 22); g.fillStyle = '#a63a4c'; g.fill(); g.stroke(); } pair(d => oval(g, d * 14, -22, 5, 6, '#3d6e32')); cheeks(g, 132, 30); },
  chick(g, v, t) { oval(g, 0, 180, 130, 130, '#ffd23e'); pair(d => { g.save(); g.translate(d * 118, 150); g.rotate(d * (-.3 - 1.1 * v)); oval(g, d * 24, 30, 34, 66, '#f5b81f'); g.restore(); }); oval(g, 0, 0, 142, 132, '#ffdc56'); g.strokeStyle = '#f5b81f'; g.lineWidth = 11; g.lineCap = 'round'; for (const a of [-.35, 0, .35]) { g.beginPath(); g.moveTo(0, -126); g.quadraticCurveTo(a * 40, -160, a * 110, -176 - 10 * v); g.stroke(); } eyes(g, 58, -16, 17); const o = 26 * v; g.fillStyle = '#e8801c'; g.beginPath(); g.moveTo(-34, 24 + o * .3); g.lineTo(0, 46 + o * 1.7); g.lineTo(34, 24 + o * .3); g.closePath(); g.fill(); g.fillStyle = '#ff9d2e'; g.beginPath(); g.moveTo(-38, 24); g.quadraticCurveTo(0, -14 - o, 38, 24); g.quadraticCurveTo(0, 38 - o * .4, -38, 24); g.fill(); cheeks(g, 98, 28); },
};
function animalMat(id, name, face, back, front) { // 毛布の中から、ひょこっと顔を出す
  const cv = newCanvas(AW, AH), g = cv.getContext('2d'), m = { id, name, kind: 'pic', el: cv, w: AW, h: AH, live: true, sample: true, ext: true, cut: false };
  m.paint = (t, v) => { const up = t < 0 ? 0 : 1 - Math.exp(-t * 9) * Math.cos(t * 13), jig = 1 + .05 * v; g.drawImage(back, 0, 0); g.save(); g.translate(AW / 2 + Math.sin(t * 2.2) * 8, 262 + (1 - up) * 340); g.rotate(Math.sin(t * 3.1) * .035 + Math.sin(t * 24) * .012 * v); g.scale(1.12 / jig, 1.12 * jig); FACES[face](g, v, t); g.restore();
    if (v > .12) { g.strokeStyle = `rgba(74,44,42,${Math.min(1, v * 1.3)})`; g.lineCap = 'round'; pair(d => { for (let i = 0; i < 3; i++) { const r = 250 + i * 48 + 26 * v, a = .34 - i * .03; g.lineWidth = 13 - i * 2; g.beginPath(); g.arc(AW / 2, 280, r, d > 0 ? -a : Math.PI - a, d > 0 ? a : Math.PI + a); g.stroke(); } }); } g.drawImage(front, 0, 0); };
  m.paint(.8, .7); m.thumb = thumb(cv); return m;
}

/* ---------- 声 ---------- */
// のどの音（ぎざぎざの波）を、口の形にあたる響きの帯に通す。f0,amp,F は時刻 0..1 の関数
function voice(ctx, dur, { f0, amp, F, noise = 0, rough = 0, am = null, seed = 9 }) {
  const sr = ctx.sampleRate, n = Math.round(dur * sr), b = ctx.createBuffer(1, n, sr), x = b.getChannelData(0), st = F(0).map(() => [0, 0]); let p = 0, s = seed, lp = 0, jit = 0; const r = () => (s = s * 16807 % 2147483647) / 1073741824 - 1; let C = null;
  for (let i = 0; i < n; i++) { const u = i / n, t = i / sr; if (i % 64 === 0) { jit += (r() * rough - jit) * .3; C = F(u).map(([f, bw, a]) => { const q = Math.exp(-Math.PI * bw / sr); return [2 * q * Math.cos(2 * Math.PI * f / sr), -q * q, (1 - q) * a]; }); }
    const f = f0(u, t) * (1 + jit), d = f / sr; p += d; if (p >= 1) p -= 1; let w = 2 * p - 1; if (p < d) { const z = p / d; w -= z + z - z * z - 1; } else if (p > 1 - d) { const z = (p - 1) / d; w -= z * z + z + z + 1; } lp += (w - lp) * .35; const e = (lp * (1 - noise) + r() * noise) * amp(u) * (am ? am(t) : 1); let y = 0;
    for (let k = 0; k < C.length; k++) { const [c1, c2, a] = C[k], v = e * a + c1 * st[k][0] + c2 * st[k][1]; st[k][1] = st[k][0]; st[k][0] = v; y += v * (k % 2 ? -1 : 1); } x[i] = y; }
  return finish(b);
}
function finish(b) { const x = b.getChannelData(0), n = x.length; let m = 1e-9; for (const v of x) m = Math.max(m, Math.abs(v)); for (let i = 0; i < n; i++) x[i] *= .8 / m * Math.min(1, i / 60, (n - i) / 400); return b; }
const path = pts => u => { let i = 0; while (i < pts.length - 2 && u > pts[i + 1][0]) i++; const [a, va] = pts[i], [b, vb] = pts[i + 1], k = smooth((u - a) / (b - a)); return Array.isArray(va) ? va.map((q, j) => q.map((z, l) => mix(z, vb[j][l], k))) : mix(va, vb, k); };
function rows(ctx, total, parts) { const sr = ctx.sampleRate, b = ctx.createBuffer(1, Math.round(total * sr), sr), x = b.getChannelData(0); for (const [at, q, g] of parts) { const y = q.getChannelData(0), o = Math.round(at * sr); for (let i = 0; i < y.length && o + i < x.length; i++) x[o + i] += y[i] * g; } return finish(b); }
const VOICES = {
  dog(ctx) { const one = k => voice(ctx, .24, { f0: path([[0, 330 * k], [.22, 640 * k], [1, 210 * k]]), amp: path([[0, 0], [.08, 1], [.35, .8], [1, 0]]), F: path([[0, [[420, 120, 1], [900, 160, .8], [2500, 300, .3]]], [.3, [[950, 150, 1], [1450, 180, .9], [2800, 300, .4]]], [1, [[500, 130, 1], [1000, 170, .5], [2500, 300, .15]]]]), noise: .22, rough: .12 }); return rows(ctx, .95, [[0, one(1), 1], [.42, one(.94), .92]]); },
  cat(ctx) { return voice(ctx, .95, { f0: path([[0, 470], [.3, 760], [.55, 700], [1, 430]]), amp: path([[0, 0], [.15, .5], [.4, 1], [.75, .7], [1, 0]]), F: path([[0, [[320, 90, 1], [1900, 160, .5], [2900, 250, .3]]], [.35, [[1000, 130, 1], [1750, 160, .8], [3100, 250, .4]]], [.7, [[820, 130, 1], [1300, 160, .7], [2900, 250, .3]]], [1, [[420, 100, 1], [950, 150, .5], [2700, 250, .1]]]]), noise: .05, rough: .02 }); },
  cow(ctx) { return voice(ctx, 1.9, { f0: path([[0, 98], [.25, 142], [.6, 128], [1, 88]]), amp: path([[0, 0], [.12, .4], [.35, 1], [.8, .8], [1, 0]]), F: path([[0, [[230, 60, 1], [800, 120, .25], [2100, 250, .06]]], [.35, [[480, 80, 1], [880, 110, .7], [2300, 250, .15]]], [.8, [[430, 80, 1], [800, 110, .6], [2200, 250, .1]]], [1, [[280, 70, 1], [700, 120, .3], [2100, 250, .05]]]]), noise: .04, rough: .05 }); },
  sheep(ctx) { return voice(ctx, 1.25, { f0: (u, t) => path([[0, 300], [.2, 345], [1, 285]])(u) * (1 + .035 * Math.sin(2 * Math.PI * 8 * t)), amp: path([[0, 0], [.08, .8], [.4, 1], [.85, .7], [1, 0]]), F: path([[0, [[300, 90, 1], [1500, 200, .4], [2600, 250, .2]]], [.15, [[640, 110, 1], [1850, 180, .8], [2700, 250, .5]]], [1, [[580, 110, 1], [1750, 180, .6], [2600, 250, .3]]]]), noise: .12, rough: .05, am: t => .62 + .38 * Math.sin(2 * Math.PI * 8 * t) }); },
  frog(ctx) { const one = k => voice(ctx, .27, { f0: path([[0, 200 * k], [.4, 255 * k], [1, 170 * k]]), amp: path([[0, 0], [.12, 1], [.42, .35], [.55, 1], [1, 0]]), F: path([[0, [[750, 100, 1], [1900, 160, .8], [2900, 250, .3]]], [.45, [[620, 100, 1], [1500, 160, .7], [2700, 250, .3]]], [1, [[480, 90, 1], [1000, 140, .6], [2500, 250, .1]]]]), noise: .08, rough: .04, am: t => .55 + .45 * Math.sin(2 * Math.PI * 42 * t) }); return rows(ctx, 1.35, [[0, one(1), .9], [.36, one(1.05), 1], [.72, one(1), .95]]); },
  chick(ctx) { const sr = ctx.sampleRate, one = k => { const n = Math.round(.15 * sr), b = ctx.createBuffer(1, n, sr), x = b.getChannelData(0); let p = 0; const f = path([[0, 2700 * k], [.35, 4300 * k], [1, 2500 * k]]); for (let i = 0; i < n; i++) { const u = i / n; p += 2 * Math.PI * f(u) / sr; x[i] = (Math.sin(p) + .18 * Math.sin(2 * p)) * Math.sin(Math.PI * u) ** .8; } return b; }; return rows(ctx, 1.25, [[0, one(1), .8], [.27, one(1.06), 1], [.54, one(1), .85], [.81, one(1.08), 1]]); },
};
const ANIMALS = [['dog', 'いぬ'], ['cat', 'ねこ'], ['cow', 'うし'], ['sheep', 'ひつじ'], ['frog', 'かえる'], ['chick', 'ひよこ']];
async function addAnimals(ctx) {
  try { await Promise.all([document.fonts?.load('900 60px Maru', 'なでてみると')]); } catch (e) { } if (!S.mats.some(m => m.id === 'nadete')) { const g = drawGuide(); S.mats.push({ id: 'nadete', name: 'なでてみると', kind: 'pic', el: g, w: g.width, h: g.height, thumb: thumb(g), sample: true, ext: true }); }
  const back = drawFur(AW, AH), front = drawFur(AW, AH, { from: 448, len: 62, clear: true, seed: 21 }); for (const [id, name] of ANIMALS) { if (!S.mats.some(m => m.id === id)) S.mats.push(animalMat(id, name, id, back, front)); if (!S.mats.some(m => m.id === id + 'v')) { const buf = VOICES[id](ctx); S.mats.push({ id: id + 'v', name: name + 'の声', kind: 'snd', buf, thumb: waveThumb(buf), sample: true, ext: true }); } await pause(); }
}

/* ===== link.js ===== */
// 機器との線（Web Serial）。1行ずつ読み、強さは新しいものだけを送る
const MAKERS = [0x0d28, 0x2341, 0x2a03, 0x1a86, 0x0403, 0x10c4, 0x239a, 0x2e8a, 0x2886, 0x303a].map(usbVendorId => ({ usbVendorId })); // micro:bit、Arduino、CH340・FTDI・CP210x（互換機の変換IC）、Adafruit、Raspberry Pi Pico、Seeed、Espressif
class SerialLink {
  constructor({ line, change }) { this.line = line; this.change = change; this.state = 'off'; this.port = null; this.box = new Map(); this.keep = false; // state：off / opening / on / lost
    this.known = new WeakSet(); this.use(globalThis.navigator?.serial); }
  use(sp) { // つなぐ口を替える。本物は navigator.serial、模擬は小窓の中にある同じ形の口
    this.api = sp; if (!sp || this.known.has(sp)) return; this.known.add(sp); sp.addEventListener?.('connect', e => { if (this.api === sp && this.keep && this.state !== 'on') setTimeout(() => this.again(e.target?.getInfo ? e.target : null), 400); }); sp.addEventListener?.('disconnect', e => { if (e.target === this.port) this.drop(); }); }
  set(s, why) { this.state = s; this.why = why || ''; this.change(s); }
  async ask(all) { const p = await this.api.requestPort(all ? {} : { filters: MAKERS }); await this.open(p); }
  async again(p) { // 前に許可した機器へ、確認なしでつなぎ直す（抜き差し、ページの開き直し）
    if (this.state === 'on' || this.state === 'opening') return; const L = await this.api.getPorts().catch(() => []); p = p && L.includes(p) ? p : L.find(q => { const i = q.getInfo(); return this.id && i.usbVendorId === this.id.usbVendorId && i.usbProductId === this.id.usbProductId; }) || (this.id ? null : L[0]); if (p) await this.open(p).catch(e => console.warn(e));
  }
  async open(p) {
    if (this.port) await this.close(); this.set('opening'); try { await p.open({ baudRate: 115200, bufferSize: 4096 }); } catch (e) { this.set(this.keep ? 'lost' : 'off'); throw e; }
    this.port = p; this.id = p.getInfo?.() || null; this.keep = true; await p.setSignals?.({ dataTerminalReady: true, requestToSend: true }).catch(() => 0); this.box.clear(); this.writer = p.writable.getWriter(); this.set('on'); this.done = this.read(p);
  }
  async read(p) {
    const L = new Lines(this.line), dec = new TextDecoder(); while (p.readable && this.port === p && !this.quit) { const rd = this.reader = p.readable.getReader(); try { for (; ;) { const { value, done } = await rd.read(); if (done) break; L.push(dec.decode(value, { stream: true })); } } catch (e) { console.warn('serial', e.message); } finally { rd.releaseLock(); } if (this.quit) break; await sleep(20); } // 文字化けなど軽い失敗は、読み直せば続く
    if (this.port === p && !this.quit) this.drop();
  }
  put(name, v) { this.box.set(name, v); if (!this.busy) { this.busy = true; queueMicrotask(() => this.flush()); } } // 同じコマの分を1行にまとめる。ボードは、行と行の間に NeoPixel へ色を送る
  async flush() { this.busy = true; try { while (this.box.size && this.writer) { const s = [...this.box].map(([k, v]) => k + ':' + v).join(',') + '\n'; this.box.clear(); await this.writer.write(new TextEncoder().encode(s)); } } catch (e) { console.warn('serial write', e.message); } this.busy = false; }
  drop() { const p = this.port; if (!p) return; this.port = null; try { this.writer?.releaseLock(); } catch (e) { } this.writer = null; p.close?.().catch(() => 0); this.set('lost'); }
  async close() { const p = this.port; this.keep = false; if (!p) return this.set('off'); this.quit = true; try { await this.reader?.cancel(); await this.done; this.writer?.releaseLock(); this.writer = null; await p.close(); } catch (e) { console.warn(e); } this.quit = false; this.port = null; this.set('off'); }
}

// 機器の世話役：届いた値を1秒50コマにそろえ、ふるまいを見分けてきっかけに変え、カードの出力をまとめて送る。本物の機器と「つもりの機器」を同じように扱う
const QUIET_MS = 1500;
class Device {
  constructor() {
    this.mode = 'try'; this.chans = new Map(); this.outs = new Map(); this.gates = new Map(); this.force = null; this.lineAt = -1e9; this.pad = new Pad(); this.guard = new Guard(); this.M = this.J = null; this.heard = new Map(); this.began = new Map(); this.mute = new Set(); this.inKind = new Map();
    this.grid = new Grid((v, t, n) => this.beat(v, t, n)); this.usb = new SerialLink({ line: s => s[0] === '#' ? this.told(s) : this.hear(readLine(s)), change: () => this.changed() }); this.tryRest = [tryTake(null, 4)]; this.addPhone(); setInterval(() => this.imitate(), 10);
  }
  get real() { return this.mode === 'usb'; } // mode：try つもり　usb
  get alive() { return !this.real || (this.usb.state === 'on' || this.phone.state === 'on') && performance.now() - this.lineAt < QUIET_MS; }
  get status() { if (!this.real) return ['つもりの機器', '左の物を、マウスで押したり動かしたりできます。Nキーでも動きます。']; const s = this.usb.state, p = this.phone.state, name = this.via ? this.via.name : '機器'; if (p === 'lost') return ['スマホが切れました', 'スマホの画面が消えていたら、つけてください。自動でつながり直します。']; if (p === 'on' && s === 'lost') return [name + 'が切れました', 'スマホからは値が届いています。']; if (p === 'on' && this.alive) return s === 'on' ? ['つながっています', name + 'とスマホから値が届いています。'] : ['スマホとつながっています', 'スマホから値が届いています。']; if (this.via && s === 'lost') return ['USBが抜けています', '模擬のボードの差し込み口を押すと、また挿さります。']; return s === 'on' ? this.alive ? [(this.via ? this.via.name + 'と' : '') + 'つながっています', '機器から値が届いています。'] : ['値が来ていません', '機器にプログラムが入っているか、確かめてください。'] : s === 'opening' ? ['つないでいます…', ''] : s === 'lost' ? ['切れました', 'USBケーブルを挿し直すと、自動でつながります。'] : ['つながっていません', '']; }
  changed() { if (this.usb.state !== 'on' && this.phone.state !== 'on') this.off(); this.view?.(); }
  use(mode) { if (mode === this.mode) return; this.off(); this.zero(); this.mode = mode; this.clock = null; this.chans.clear(); this.inKind.clear(); this.grid.clear(); this.view?.(); this.learn(); }
  zero() { for (const [k, o] of this.outs) { o.v = 0; if (this.real && !/^(hue|phone.*)$/.test(outDef(k)?.kind)) this.usb.put(k, Math.round(100 * (outDef(k)?.rest || 0))); } S.hue?.rest(); this.phoneStop(); }
  imitate() { // つもりの機器
    if (this.real || !hasDev()) return; const now = performance.now(), n = Math.min(20, Math.floor((now - (this.preAt ?? now - 10)) / 10)); if (n < 1) return; this.preAt = now; this.pad.key = this.key ? 1 : 0; for (let i = 0; i < n; i++) this.hear(this.pad.next(.01), (now - (n - 1 - i) * 10) / 1000);
  }
  hear(pairs, t) { // 1行ぶん
    if (!pairs.length || !hasDev()) return; if (!this.alive) this.wake = true; this.lineAt = performance.now(); if (t === undefined) t = this.stamp(this.lineAt / 1000);
    for (const [k, v] of pairs) { let c = this.chans.get(k); if (!c) { if (this.chans.size >= 16) { this.full(k); continue; } this.chans.set(k, c = { v, hist: [], lo: v, hi: v, n0: 0, n1: 0 }); this.view?.(); } c.v = v; if (v % 1) c.frac = true; if (v === 0) c.n0++; else if (v === 1) c.n1++; else if (!c.other) { c.other = true; this.odd(k); } } this.grid.push(pairs, t); if (this.wake) { this.wake = false; this.view?.(); }
  }
  odd(ch) { // ボタンだと思っていた値に、0と1以外が届いた
    if (S.teaching || !S.trigs.some(t => t.how === 'line' && t.line?.ch === ch && lineLost(t.line) && t.line.src === this.mode)) return; say(`「${ch}」に、0と1以外の値が届きました。ボタンではないので、線を決め直してください。`, true); renderSoon();
  }
  told(s) { // 機器から「# out o1=pwm,o2=switch」と届いたら、出力の種類を合わせる。手で選び直した出力（hand）は変えない
    const q0 = /^#\s*in\s+(.+)$/i.exec(s.trim()); if (q0) { for (const x of q0[1].split(/[,\s]+/)) { const q = /^([A-Za-z_]\w{0,11})[=:](button|value)$/i.exec(x); if (q && this.inKind.size < 16) this.inKind.set(q[1], q[2].toLowerCase() === 'button' ? 'btn' : 'num'); } return; } // 「# in a=button,s1=value」：値の種類
    const m = /^#\s*out\s+(.+)$/i.exec(s.trim()); if (!m || !hasDev()) return; let n = 0; for (const x of m[1].split(/[,\s]+/)) { const q = /^([A-Za-z_]\w{0,11})[=:](\w+)$/.exec(x), k = q && { pwm: 'motor', motor: 'motor', switch: 'switch', servo: 'servo', light: 'light', led: 'light', neopixel: 'neopixel', stepper: 'stepper', stepangle: 'stepangle', other: 'other' }[q[2].toLowerCase()]; if (!k) continue; const d = OUT_KIND[k]; let o = S.act.outs.find(y => y.n === q[1]); if (!o) { if (S.act.outs.length >= 6) continue; S.act.outs.push(o = { n: q[1] }); } else if (o.hand || o.kind === k) continue; Object.assign(o, { kind: k, rest: d.rest, lo: d.lo, hi: d.hi, told: true }); n++; }
    if (n) { this.relist?.(); renderSoon(); }
  }
  beat(v, t, names) { // 1コマぶん
    if (!v) { this.off(); this.J?.reset(); return; } names.forEach((n, i) => { const c = this.chans.get(n); if (!c) return; c.hist.push(v[i]); if (c.hist.length > 250) c.hist.shift(); }); if (this.rec) { this.rec(v, names); return; }
    const on = this.J?.on; this.guard.look(t, this.real ? Math.max(this.level, this.phoneShakes ? 1 : 0) : 0, this.M, this.guard.blind && !!on || this.guard.shaky && [...this.gates.values()].some(g => g.on && g.vague), this.softShake, this.J?.on ? this.J.sure : undefined); this.now = t;
    if (this.J) for (const e of this.J.push(v, names, t, this.guard.blind, this.guard.deaf)) this.tell(e, t);
    for (const q of S.trigs) if (q.kind === 'act' && q.how === 'line' && q.line) { const i = names.indexOf(q.line.ch); let g = this.gates.get(q.id); if (!g) this.gates.set(q.id, g = new Gate()); if (i < 0 || lineLost(q.line)) continue; const e = g.push(v[i], q, this.guard.shaky, btnOf(q.line)); if (e) this.tell({ ...e, id: q.id }, t); if (g.on) g.sure = t; }
  }
  tell(e, t) { // きっかけを出す。つづいている間は、ときどき「振った」のと同じ合図も出す（ぽよんが弾み直す）
    const w = trig(e.id)?.wait || 0, free = t - (this.began.get(e.id) ?? -1e9) >= w; if (e.re && !free) e = { ...e, type: 'hold' }; if (e.type === 'on' && !free) { this.mute.add(e.id); return; } if (this.mute.has(e.id)) { if (e.type === 'off') this.mute.delete(e.id); if (e.type === 'off' || !free) return; this.mute.delete(e.id); if (e.type === 'hold') e = { ...e, type: 'on' }; } if (e.type === 'on') this.began.set(e.id, t); // 「次に反応するまで」の間は、新しい反応を始めない。まだ続いていれば、時間が来たところで始める
    let again = e.type === 'on'; if (e.type === 'hold' && !e.still && !this.guard.blind && e.s > .3 && t - (this.heard.get(e.id) ?? 0) > Math.max(.7, w)) again = true; if (again) this.heard.set(e.id, t); signal(e.type, e.id, e.s, again);
  }
  sure(id) { const at = this.J?.on === id ? this.J.sure : this.gates.get(id)?.on ? this.gates.get(id).sure : -1e9; return at > this.guard.at && performance.now() / 1000 - at < .4; } // 自分の震えが止まったあとも、確かにつづいているか
  off() { this.mute.clear(); const e = this.J?.off(); if (e) signal('off', e.id); for (const [id, g] of this.gates) if (g.drop()) signal('off', id); }
  fresh() { this.off(); this.J?.reset(); this.gates.clear(); }
  stamp(now) { // 行はまとめて届くので、送られた間隔に並べ直す。間隔は50行ごとに測る
    const c = this.clock ||= { t: now, iv: .02, n: 0, at: now }; if (++c.n >= 50) { c.iv = clamp((now - c.at) / c.n, .001, .25); c.n = 0; c.at = now; } c.t += c.iv; const e = now - c.t; if (Math.abs(e) > .3) { c.t = now; c.n = 0; c.at = now; } else c.t += e * .08; return c.t;
  }
  /* 覚える：いまのつなぎ方（つもり／USB）で録った例だけを使う */
  mine(list) { return (list || []).filter(p => p.src === this.mode).map(unpackTake); }
  get rests() { return this.real ? this.mine(S.act.rest) : this.tryRest; }
  takesOf(t) { return this.mine(t.takes); }
  ready(t) { return t.how === 'line' ? !!t.line && !lineLost(t.line) && (!t.line.src || t.line.src === this.mode) : this.takesOf(t).length > 0 && this.rests.length > 0; }
  async learn() { // 例が変わったら、まとめて覚え直す。途中でまた変わったら、最後のものだけを使う
    const n = this.job = (this.job || 0) + 1, acts = S.trigs.filter(t => t.kind === 'act' && t.how !== 'line').map(t => ({ id: t.id, type: t.type || null, takes: this.takesOf(t), skip: S.act.skip })); let M = null; try { M = await learnActs(acts, this.rests, this.mine(S.act.no), S.act.shake.filter(s => s.src === this.mode).map(s => ({ lv: s.lv, take: unpackTake(s) })), pause); } catch (e) { console.error(e); say('ふるまいを覚えられませんでした：' + e.message, true); } if (n !== this.job) return; this.off(); this.M = M; this.J = M ? new Judge(M, id => trig(id)?.sense) : null; this.view?.(); return M;
  }
  relay(k) { const m = this.relays ||= new Map(); if (!m.has(k)) m.set(k, new Relay()); return m.get(k); }
  get level() { let m = 0; for (const [k, o] of this.outs) if (!isLamp(k)) m = Math.max(m, outDef(k)?.kind === 'phonebuzz' && !this.canBuzz ? 0 : o.v); return m; } // センサに響くおそれのある出力の、いまの強さ。明かりは数えない
  tick(now) { // カードの出力を名前ごとにまとめ、変わったときだけ送る。止まるときは念のため3回送る
    const alive = this.alive; if (alive !== this.was) { this.was = alive; if (!alive) this.off(); this.view?.(); } const want = new Map(), by = new Map(), add = (c, v) => { for (const [k, max] of outsOn(c)) if (outDef(k).kind === 'switch') { if (this.relay(k).over(c.id, v, cutIn(c, k))) want.set(k, 1); } else if (v * max > (want.get(k) || 0)) { want.set(k, v * max); by.set(k, c); } }; if (this.force) for (const k in this.force) want.set(k, this.force[k]); else if (S.sketch) { if (S.sketch.c.out) add(S.sketch.c, S.sketch.vib); } else if (!document.hidden && !S.teaching?.quiet && !S.open.playing) for (const c of S.cards) add(c, S.players.get(c.id).strength);
    if (!this.force && this.guard.pause && performance.now() / 1000 - this.now < .5) for (const k of [...want.keys()]) if (!isLamp(k) && outDef(k)?.kind !== 'switch') want.delete(k); // 震えに埋もれて手の動きが読めないまま続いたら、少しだけ止めて確かめる
    for (const o of S.act.outs) if (!this.outs.has(o.n)) this.outs.set(o.n, { v: 0, sent: -1, at: 0, rest: 0 }); for (const k of want.keys()) if (!this.outs.has(k)) this.outs.set(k, { v: 0, sent: -1, at: 0, rest: 0 });
    for (const [k, o] of this.outs) { const d = outDef(k) || OUT_KIND.motor; o.v = clamp(want.get(k) || 0); if (o.v < .02) o.v = 0; if (d.kind === 'switch') o.v = this.relay(k).step(o.v > 0, now / 1000, d) ? 1 : 0; if (/^phone/.test(d.kind)) { this.phoneStep(d, o.v, by.get(k) || (o.v ? S.cards.find(c => outsOn(c).some(([q]) => q === k)) : null), now); continue; } if (d.kind === 'neopixel') { S.pix.step(d, o.v, by.get(k) || (o.v ? S.cards.find(c => outsOn(c).some(([q]) => q === k)) : null), now, S.hue.blinks, (n, part, hex) => { if (this.real && this.usb.state === 'on') { this.usb.put(pixName(n), hex); this.usb.put(n, part); } }); continue; } if (d.kind === 'hue' || now - o.at < 25) continue; const p = Math.round(100 * (o.v ? mix(d.lo, d.hi, o.v) : d.rest)); if (p !== o.sent) o.rest = 3; else if (p ? now - o.at < 150 : o.rest <= 0) continue; if (!p) o.rest--; o.sent = p; o.at = now; if (this.real && this.usb.state === 'on') this.usb.put(k, p); }
    this.phoneSend(now);
    if (S.hue) { const tint = new Map(); for (const o of hueOuts()) if (want.get(o.n) > 0) { const c = by.get(o.n) || S.cards.find(c => outsOn(c).some(([k]) => k === o.n)); tint.set(o.n, { col: hueColOf(c), lit: litOf(c && outsOf(c)[o.n]) }); } S.hue.step(now / 1000, want, tint); hueLamps(); paintLamps(); paintStrips(); }
  }
  flash(n, ms = 900) { clearTimeout(this.ft); this.force = { [n]: 1 }; this.ft = setTimeout(() => this.force = null, ms); } // 1つの出力を、少しだけ動かしてみる
}
// 出力の種類：何もないとき（rest）、いちばん弱いとき（lo）、いちばん強いとき（hi）に送る値。0〜1（送るときは 0〜100）
const OUT_KIND = { motor: { name: '強さ（振動モーター・DCモーター・ペルチェなど）', short: '強さの出力', rest: 0, lo: .3, hi: 1 }, switch: { name: '入/切（リレー・SSRなど）', short: '入/切の出力', rest: 0, lo: 0, hi: 1 }, servo: { name: 'サーボ', rest: 0, lo: 0, hi: 1 }, light: { name: 'LED・明かり', rest: 0, lo: .02, hi: 1 }, neopixel: { name: 'NeoPixel（色の変わるテープ）', short: 'NeoPixel', rest: 0, lo: .1, hi: .6 }, hue: { name: 'Philips Hueの電球', short: 'Hueの電球', rest: 0, lo: .1, hi: 1 }, stepper: { name: 'ステッピングモーター（回転）', short: 'ステッピング回転', rest: 0, lo: 0, hi: 1 }, stepangle: { name: 'ステッピングモーター（角度）', short: 'ステッピング角度', rest: 0, lo: 0, hi: 1 }, phonebuzz: { name: 'スマホの振動', rest: 0, lo: 1, hi: 1 }, phonescreen: { name: 'スマホの画面の色', short: 'スマホの画面', rest: 0, lo: .15, hi: 1 }, other: { name: 'そのほか', rest: 0, lo: 0, hi: 1 } };
const ON_MIN = .1, ON_MAX = 10, CUT_IN = .3, cutIn = (c, k) => outsOf(c)[k]?.at ?? CUT_IN; // 入/切：最短の入り時間（秒）、つけっぱなしの上限（秒）、入る強さ
class Relay { // 入/切の出力1つ。強さが線を超えたら入り、線の7割を下回ったら切る（線の近くでばたつかないように）
  constructor() { this.who = new Set(); this.on = false; this.at = -9; this.tired = false; }
  over(id, v, line) { const y = v > 0 && v >= line * (this.who.has(id) ? .7 : 1); this.who[y ? 'add' : 'delete'](id); return y; }
  step(want, t, o) { // 入ったら最短の時間は切らない。上限まで続いたら切り、いちど反応が終わるまで入れない
    const past = t - this.at; if (!want) this.tired = false; if (this.on) { const long = past >= (o.max ?? ON_MAX); if (long || !want && past >= (o.min ?? ON_MIN)) { this.on = false; this.at = t; this.tired = long && want; } } else if (want && !this.tired && past >= .05) { this.on = true; this.at = t; } return this.on;
  }
}
const outDef = k => S.act.outs.find(o => o.n === k), isLamp = k => /^(light|hue|neopixel|phonescreen)$/.test(outDef(k)?.kind); // 明かりは、センサに響かない
/* ---------- 記録を小さくまとめて、作品と一緒に保存する ---------- */
/* ---------- カードと出力。1枚のカードから、いくつでも同時に動かせる ---------- */
function outsOf(c) { return c.outs || (c.out ? { [c.outCh || S.act.outs[0]?.n]: { on: true, max: c.outMax ?? 1 } } : {}); } // 前の版の作品は、選んでいた1つだけがオン
const outsOn = c => c.out ? Object.entries(outsOf(c)).filter(([k, q]) => q.on && outDef(k)).map(([k, q]) => [k, q.max ?? 1]) : [];
function setOut(c, n, q) { // 出力を1つ変える。前の版で開いたときのために、オンの1つめを out・outCh・outMax にも書いておく
  c.outs = { ...outsOf(c) }; if (q) c.outs[n] = { max: 1, ...c.outs[n], ...q }; else delete c.outs[n]; const f = S.act.outs.find(o => c.outs[o.n]?.on); c.out = !!f; if (f) { c.outCh = f.n; c.outMax = c.outs[f.n].max; } else { delete c.outCh; delete c.outMax; }
}
const takeCache = new WeakMap();
function packTake(t, src) { const C = t.names.length, n = t.rows.length, lo = [], k = [], a = new Int16Array(C * n); for (let c = 0; c < C; c++) { let p = Infinity, q = -Infinity; for (const r of t.rows) { p = Math.min(p, r[c] ?? 0); q = Math.max(q, r[c] ?? 0); } const s = (q - p) / 60000 || 1; lo.push(+p.toFixed(4)); k.push(+s.toPrecision(5)); for (let i = 0; i < n; i++) a[i * C + c] = Math.round(((t.rows[i][c] ?? 0) - p) / s) - 30000; } const b = new Uint8Array(a.buffer); let z = ''; for (let i = 0; i < b.length; i += 8192) z += String.fromCharCode(...b.subarray(i, i + 8192)); return { src, names: t.names.join(','), n, lo, k, d: btoa(z) }; }
function unpackTake(p) { let t = takeCache.get(p); if (t) return t; const names = p.names.split(','), C = names.length, z = atob(p.d), b = new Uint8Array(z.length); for (let i = 0; i < z.length; i++) b[i] = z.charCodeAt(i); const a = new Int16Array(b.buffer); t = { names, rows: Array.from({ length: p.n }, (_, i) => names.map((_, c) => (a[i * C + c] + 30000) * p.k[c] + p.lo[c])), src: p.src }; takeCache.set(p, t); return t; }

/* ---------- 文字の決まり ---------- */
// 機器 → パソコン　1行に「名前:値」。カンマや空白で区切って、いくつでも1行に並べてよい（16個まで）。数字だけの行は s1、s2… とみなす。# で始まる行は読みとばす
// パソコン → 機器　1行に「名前:強さ」。強さは 0〜100
// 1つの値を、ボタン（0か1）として扱うか。手で選んだもの（as）→ 機器からの知らせ → 届いた値が0と1だけか、の順
const isBtn = (ch, L) => { if (L?.as) return L.as === 'btn'; const k = S.dev.inKind.get(ch), c = S.dev.chans.get(ch); return k ? k === 'btn' : !!c && c.n0 + c.n1 >= 10 && !c.other; };
const btnOf = L => !!L && (L.as || S.dev.inKind.has(L.ch) ? isBtn(L.ch, L) : !!L.btn && !S.dev.chans.get(L.ch)?.other);
const lineLost = L => !!L?.btn && L.at === .5 && L.far === 1 && !btnOf(L); // ボタンのつもりで決めたが、ちがった
function readLine(line) { line = line.trim(); if (!line || line[0] === '#') return []; const w = line.replace(/:\s+/g, ':').split(/[,;\s]+/).filter(Boolean); if (w.every(x => /^-?\d+(\.\d+)?$/.test(x))) return w.slice(0, 16).map((x, i) => ['s' + (i + 1), +x]); const o = []; for (const x of w) { const m = /^([A-Za-z_]\w{0,11}):(-?\d+(?:\.\d+)?)$/.exec(x); if (m) o.push([m[1], +m[2]]); } return o; }
class Lines { constructor(fn) { this.b = ''; this.fn = fn; } push(s) { this.b += s; let i; while ((i = this.b.search(/[\r\n]/)) >= 0) { const l = this.b.slice(0, i); this.b = this.b.slice(i + 1); if (l.length < 400) this.fn(l); } if (this.b.length > 800) this.b = ''; } }

/* ===== phone.js ===== */
// アプリに入れる部品：スマホ入力1.3の受け取り側（qrcode-generator 2.0.4 MIT、jsQR 1.4.0 Apache-2.0 入り）
const { PhoneLink, joinBox } = (() => {
var qrcode=(function(){var P=function(x,w){var g=236,l=17,n=x,s=O[w],t=null,r=0,h=null,i=[],v={},_=function(a,f){r=n*4+17,t=(function(e){for(var u=new Array(e),o=0;o<e;o+=1){u[o]=new Array(e);for(var d=0;d<e;d+=1)u[o][d]=null}return u})(r),B(0,0),B(r-7,0),B(0,r-7),E(),T(),m(a,f),n>=7&&N(a),h==null&&(h=nr(n,s,i)),U(h,f)},B=function(a,f){for(var e=-1;e<=7;e+=1)if(!(a+e<=-1||r<=a+e))for(var u=-1;u<=7;u+=1)f+u<=-1||r<=f+u||(0<=e&&e<=6&&(u==0||u==6)||0<=u&&u<=6&&(e==0||e==6)||2<=e&&e<=4&&2<=u&&u<=4?t[a+e][f+u]=!0:t[a+e][f+u]=!1)},y=function(){for(var a=0,f=0,e=0;e<8;e+=1){_(!0,e);var u=k.getLostPoint(v);(e==0||a>u)&&(a=u,f=e)}return f},T=function(){for(var a=8;a<r-8;a+=1)t[a][6]==null&&(t[a][6]=a%2==0);for(var f=8;f<r-8;f+=1)t[6][f]==null&&(t[6][f]=f%2==0)},E=function(){for(var a=k.getPatternPosition(n),f=0;f<a.length;f+=1)for(var e=0;e<a.length;e+=1){var u=a[f],o=a[e];if(t[u][o]==null)for(var d=-2;d<=2;d+=1)for(var c=-2;c<=2;c+=1)d==-2||d==2||c==-2||c==2||d==0&&c==0?t[u+d][o+c]=!0:t[u+d][o+c]=!1}},N=function(a){for(var f=k.getBCHTypeNumber(n),e=0;e<18;e+=1){var u=!a&&(f>>e&1)==1;t[Math.floor(e/3)][e%3+r-8-3]=u}for(var e=0;e<18;e+=1){var u=!a&&(f>>e&1)==1;t[e%3+r-8-3][Math.floor(e/3)]=u}},m=function(a,f){for(var e=s<<3|f,u=k.getBCHTypeInfo(e),o=0;o<15;o+=1){var d=!a&&(u>>o&1)==1;o<6?t[o][8]=d:o<8?t[o+1][8]=d:t[r-15+o][8]=d}for(var o=0;o<15;o+=1){var d=!a&&(u>>o&1)==1;o<8?t[8][r-o-1]=d:o<9?t[8][15-o-1+1]=d:t[8][15-o-1]=d}t[r-8][8]=!a},U=function(a,f){for(var e=-1,u=r-1,o=7,d=0,c=k.getMaskFunction(f),p=r-1;p>0;p-=2)for(p==6&&(p-=1);;){for(var b=0;b<2;b+=1)if(t[u][p-b]==null){var C=!1;d<a.length&&(C=(a[d]>>>o&1)==1);var A=c(u,p-b);A&&(C=!C),t[u][p-b]=C,o-=1,o==-1&&(d+=1,o=7)}if(u+=e,u<0||r<=u){u-=e,e=-e;break}}},H=function(a,f){for(var e=0,u=0,o=0,d=new Array(f.length),c=new Array(f.length),p=0;p<f.length;p+=1){var b=f[p].dataCount,C=f[p].totalCount-b;u=Math.max(u,b),o=Math.max(o,C),d[p]=new Array(b);for(var A=0;A<d[p].length;A+=1)d[p][A]=255&a.getBuffer()[A+e];e+=b;var R=k.getErrorCorrectPolynomial(C),I=K(d[p],R.getLength()-1),S=I.mod(R);c[p]=new Array(R.getLength()-1);for(var A=0;A<c[p].length;A+=1){var X=A+S.getLength()-c[p].length;c[p][A]=X>=0?S.getAt(X):0}}for(var Z=0,A=0;A<f.length;A+=1)Z+=f[A].totalCount;for(var J=new Array(Z),Q=0,A=0;A<u;A+=1)for(var p=0;p<f.length;p+=1)A<d[p].length&&(J[Q]=d[p][A],Q+=1);for(var A=0;A<o;A+=1)for(var p=0;p<f.length;p+=1)A<c[p].length&&(J[Q]=c[p][A],Q+=1);return J},nr=function(a,f,e){for(var u=Y.getRSBlocks(a,f),o=G(),d=0;d<e.length;d+=1){var c=e[d];o.put(c.getMode(),4),o.put(c.getLength(),k.getLengthInBits(c.getMode(),a)),c.write(o)}for(var p=0,d=0;d<u.length;d+=1)p+=u[d].dataCount;if(o.getLengthInBits()>p*8)throw"code length overflow. ("+o.getLengthInBits()+">"+p*8+")";for(o.getLengthInBits()+4<=p*8&&o.put(0,4);o.getLengthInBits()%8!=0;)o.putBit(!1);for(;!(o.getLengthInBits()>=p*8||(o.put(g,8),o.getLengthInBits()>=p*8));)o.put(l,8);return H(o,u)};v.addData=function(a,f){f=f||"Byte";var e=null;switch(f){case"Numeric":e=$(a);break;case"Alphanumeric":e=W(a);break;case"Byte":e=V(a);break;case"Kanji":e=q(a);break;default:throw"mode:"+f}i.push(e),h=null},v.isDark=function(a,f){if(a<0||r<=a||f<0||r<=f)throw a+","+f;return t[a][f]},v.getModuleCount=function(){return r},v.make=function(){if(n<1){for(var a=1;a<40;a++){for(var f=Y.getRSBlocks(a,s),e=G(),u=0;u<i.length;u++){var o=i[u];e.put(o.getMode(),4),e.put(o.getLength(),k.getLengthInBits(o.getMode(),a)),o.write(e)}for(var d=0,u=0;u<f.length;u++)d+=f[u].dataCount;if(e.getLengthInBits()<=d*8)break}n=a}_(!1,y())},v.createTableTag=function(a,f){a=a||2,f=typeof f>"u"?a*4:f;var e="";e+='<table style="',e+=" border-width: 0px; border-style: none;",e+=" border-collapse: collapse;",e+=" padding: 0px; margin: "+f+"px;",e+='">',e+="<tbody>";for(var u=0;u<v.getModuleCount();u+=1){e+="<tr>";for(var o=0;o<v.getModuleCount();o+=1)e+='<td style="',e+=" border-width: 0px; border-style: none;",e+=" border-collapse: collapse;",e+=" padding: 0px; margin: 0px;",e+=" width: "+a+"px;",e+=" height: "+a+"px;",e+=" background-color: ",e+=v.isDark(u,o)?"#000000":"#ffffff",e+=";",e+='"/>';e+="</tr>"}return e+="</tbody>",e+="</table>",e},v.createSvgTag=function(a,f,e,u){var o={};typeof arguments[0]=="object"&&(o=arguments[0],a=o.cellSize,f=o.margin,e=o.alt,u=o.title),a=a||2,f=typeof f>"u"?a*4:f,e=typeof e=="string"?{text:e}:e||{},e.text=e.text||null,e.id=e.text?e.id||"qrcode-description":null,u=typeof u=="string"?{text:u}:u||{},u.text=u.text||null,u.id=u.text?u.id||"qrcode-title":null;var d=v.getModuleCount()*a+f*2,c,p,b,C,A="",R;for(R="l"+a+",0 0,"+a+" -"+a+",0 0,-"+a+"z ",A+='<svg version="1.1" xmlns="http://www.w3.org/2000/svg"',A+=o.scalable?"":' width="'+d+'px" height="'+d+'px"',A+=' viewBox="0 0 '+d+" "+d+'" ',A+=' preserveAspectRatio="xMinYMin meet"',A+=u.text||e.text?' role="img" aria-labelledby="'+F([u.id,e.id].join(" ").trim())+'"':"",A+=">",A+=u.text?'<title id="'+F(u.id)+'">'+F(u.text)+"</title>":"",A+=e.text?'<description id="'+F(e.id)+'">'+F(e.text)+"</description>":"",A+='<rect width="100%" height="100%" fill="white" cx="0" cy="0"/>',A+='<path d="',b=0;b<v.getModuleCount();b+=1)for(C=b*a+f,c=0;c<v.getModuleCount();c+=1)v.isDark(b,c)&&(p=c*a+f,A+="M"+p+","+C+R);return A+='" stroke="transparent" fill="black"/>',A+="</svg>",A},v.createDataURL=function(a,f){a=a||2,f=typeof f>"u"?a*4:f;var e=v.getModuleCount()*a+f*2,u=f,o=e-f;return er(e,e,function(d,c){if(u<=d&&d<o&&u<=c&&c<o){var p=Math.floor((d-u)/a),b=Math.floor((c-u)/a);return v.isDark(b,p)?0:1}else return 1})},v.createImgTag=function(a,f,e){a=a||2,f=typeof f>"u"?a*4:f;var u=v.getModuleCount()*a+f*2,o="";return o+="<img",o+=' src="',o+=v.createDataURL(a,f),o+='"',o+=' width="',o+=u,o+='"',o+=' height="',o+=u,o+='"',e&&(o+=' alt="',o+=F(e),o+='"'),o+="/>",o};var F=function(a){for(var f="",e=0;e<a.length;e+=1){var u=a.charAt(e);switch(u){case"<":f+="&lt;";break;case">":f+="&gt;";break;case"&":f+="&amp;";break;case'"':f+="&quot;";break;default:f+=u;break}}return f},ar=function(a){var f=1;a=typeof a>"u"?f*2:a;var e=v.getModuleCount()*f+a*2,u=a,o=e-a,d,c,p,b,C,A={"\u2588\u2588":"\u2588","\u2588 ":"\u2580"," \u2588":"\u2584","  ":" "},R={"\u2588\u2588":"\u2580","\u2588 ":"\u2580"," \u2588":" ","  ":" "},I="";for(d=0;d<e;d+=2){for(p=Math.floor((d-u)/f),b=Math.floor((d+1-u)/f),c=0;c<e;c+=1)C="\u2588",u<=c&&c<o&&u<=d&&d<o&&v.isDark(p,Math.floor((c-u)/f))&&(C=" "),u<=c&&c<o&&u<=d+1&&d+1<o&&v.isDark(b,Math.floor((c-u)/f))?C+=" ":C+="\u2588",I+=a<1&&d+1>=o?R[C]:A[C];I+=`
`}return e%2&&a>0?I.substring(0,I.length-e-1)+Array(e+1).join("\u2580"):I.substring(0,I.length-1)};return v.createASCII=function(a,f){if(a=a||1,a<2)return ar(f);a-=1,f=typeof f>"u"?a*2:f;var e=v.getModuleCount()*a+f*2,u=f,o=e-f,d,c,p,b,C=Array(a+1).join("\u2588\u2588"),A=Array(a+1).join("  "),R="",I="";for(d=0;d<e;d+=1){for(p=Math.floor((d-u)/a),I="",c=0;c<e;c+=1)b=1,u<=c&&c<o&&u<=d&&d<o&&v.isDark(p,Math.floor((c-u)/a))&&(b=0),I+=b?C:A;for(p=0;p<a;p+=1)R+=I+`
`}return R.substring(0,R.length-1)},v.renderTo2dContext=function(a,f){f=f||2;for(var e=v.getModuleCount(),u=0;u<e;u++)for(var o=0;o<e;o++)a.fillStyle=v.isDark(u,o)?"black":"white",a.fillRect(o*f,u*f,f,f)},v};P.stringToBytesFuncs={default:function(x){for(var w=[],g=0;g<x.length;g+=1){var l=x.charCodeAt(g);w.push(l&255)}return w}},P.stringToBytes=P.stringToBytesFuncs.default,P.createStringToBytes=function(x,w){var g=(function(){for(var n=rr(x),s=function(){var T=n.read();if(T==-1)throw"eof";return T},t=0,r={};;){var h=n.read();if(h==-1)break;var i=s(),v=s(),_=s(),B=String.fromCharCode(h<<8|i),y=v<<8|_;r[B]=y,t+=1}if(t!=w)throw t+" != "+w;return r})(),l=63;return function(n){for(var s=[],t=0;t<n.length;t+=1){var r=n.charCodeAt(t);if(r<128)s.push(r);else{var h=g[n.charAt(t)];typeof h=="number"?(h&255)==h?s.push(h):(s.push(h>>>8),s.push(h&255)):s.push(l)}}return s}};var D={MODE_NUMBER:1,MODE_ALPHA_NUM:2,MODE_8BIT_BYTE:4,MODE_KANJI:8},O={L:1,M:0,Q:3,H:2},L={PATTERN000:0,PATTERN001:1,PATTERN010:2,PATTERN011:3,PATTERN100:4,PATTERN101:5,PATTERN110:6,PATTERN111:7},k=(function(){var x=[[],[6,18],[6,22],[6,26],[6,30],[6,34],[6,22,38],[6,24,42],[6,26,46],[6,28,50],[6,30,54],[6,32,58],[6,34,62],[6,26,46,66],[6,26,48,70],[6,26,50,74],[6,30,54,78],[6,30,56,82],[6,30,58,86],[6,34,62,90],[6,28,50,72,94],[6,26,50,74,98],[6,30,54,78,102],[6,28,54,80,106],[6,32,58,84,110],[6,30,58,86,114],[6,34,62,90,118],[6,26,50,74,98,122],[6,30,54,78,102,126],[6,26,52,78,104,130],[6,30,56,82,108,134],[6,34,60,86,112,138],[6,30,58,86,114,142],[6,34,62,90,118,146],[6,30,54,78,102,126,150],[6,24,50,76,102,128,154],[6,28,54,80,106,132,158],[6,32,58,84,110,136,162],[6,26,54,82,110,138,166],[6,30,58,86,114,142,170]],w=1335,g=7973,l=21522,n={},s=function(t){for(var r=0;t!=0;)r+=1,t>>>=1;return r};return n.getBCHTypeInfo=function(t){for(var r=t<<10;s(r)-s(w)>=0;)r^=w<<s(r)-s(w);return(t<<10|r)^l},n.getBCHTypeNumber=function(t){for(var r=t<<12;s(r)-s(g)>=0;)r^=g<<s(r)-s(g);return t<<12|r},n.getPatternPosition=function(t){return x[t-1]},n.getMaskFunction=function(t){switch(t){case L.PATTERN000:return function(r,h){return(r+h)%2==0};case L.PATTERN001:return function(r,h){return r%2==0};case L.PATTERN010:return function(r,h){return h%3==0};case L.PATTERN011:return function(r,h){return(r+h)%3==0};case L.PATTERN100:return function(r,h){return(Math.floor(r/2)+Math.floor(h/3))%2==0};case L.PATTERN101:return function(r,h){return r*h%2+r*h%3==0};case L.PATTERN110:return function(r,h){return(r*h%2+r*h%3)%2==0};case L.PATTERN111:return function(r,h){return(r*h%3+(r+h)%2)%2==0};default:throw"bad maskPattern:"+t}},n.getErrorCorrectPolynomial=function(t){for(var r=K([1],0),h=0;h<t;h+=1)r=r.multiply(K([1,M.gexp(h)],0));return r},n.getLengthInBits=function(t,r){if(1<=r&&r<10)switch(t){case D.MODE_NUMBER:return 10;case D.MODE_ALPHA_NUM:return 9;case D.MODE_8BIT_BYTE:return 8;case D.MODE_KANJI:return 8;default:throw"mode:"+t}else if(r<27)switch(t){case D.MODE_NUMBER:return 12;case D.MODE_ALPHA_NUM:return 11;case D.MODE_8BIT_BYTE:return 16;case D.MODE_KANJI:return 10;default:throw"mode:"+t}else if(r<41)switch(t){case D.MODE_NUMBER:return 14;case D.MODE_ALPHA_NUM:return 13;case D.MODE_8BIT_BYTE:return 16;case D.MODE_KANJI:return 12;default:throw"mode:"+t}else throw"type:"+r},n.getLostPoint=function(t){for(var r=t.getModuleCount(),h=0,i=0;i<r;i+=1)for(var v=0;v<r;v+=1){for(var _=0,B=t.isDark(i,v),y=-1;y<=1;y+=1)if(!(i+y<0||r<=i+y))for(var T=-1;T<=1;T+=1)v+T<0||r<=v+T||y==0&&T==0||B==t.isDark(i+y,v+T)&&(_+=1);_>5&&(h+=3+_-5)}for(var i=0;i<r-1;i+=1)for(var v=0;v<r-1;v+=1){var E=0;t.isDark(i,v)&&(E+=1),t.isDark(i+1,v)&&(E+=1),t.isDark(i,v+1)&&(E+=1),t.isDark(i+1,v+1)&&(E+=1),(E==0||E==4)&&(h+=3)}for(var i=0;i<r;i+=1)for(var v=0;v<r-6;v+=1)t.isDark(i,v)&&!t.isDark(i,v+1)&&t.isDark(i,v+2)&&t.isDark(i,v+3)&&t.isDark(i,v+4)&&!t.isDark(i,v+5)&&t.isDark(i,v+6)&&(h+=40);for(var v=0;v<r;v+=1)for(var i=0;i<r-6;i+=1)t.isDark(i,v)&&!t.isDark(i+1,v)&&t.isDark(i+2,v)&&t.isDark(i+3,v)&&t.isDark(i+4,v)&&!t.isDark(i+5,v)&&t.isDark(i+6,v)&&(h+=40);for(var N=0,v=0;v<r;v+=1)for(var i=0;i<r;i+=1)t.isDark(i,v)&&(N+=1);var m=Math.abs(100*N/r/r-50)/5;return h+=m*10,h},n})(),M=(function(){for(var x=new Array(256),w=new Array(256),g=0;g<8;g+=1)x[g]=1<<g;for(var g=8;g<256;g+=1)x[g]=x[g-4]^x[g-5]^x[g-6]^x[g-8];for(var g=0;g<255;g+=1)w[x[g]]=g;var l={};return l.glog=function(n){if(n<1)throw"glog("+n+")";return w[n]},l.gexp=function(n){for(;n<0;)n+=255;for(;n>=256;)n-=255;return x[n]},l})();function K(x,w){if(typeof x.length>"u")throw x.length+"/"+w;var g=(function(){for(var n=0;n<x.length&&x[n]==0;)n+=1;for(var s=new Array(x.length-n+w),t=0;t<x.length-n;t+=1)s[t]=x[t+n];return s})(),l={};return l.getAt=function(n){return g[n]},l.getLength=function(){return g.length},l.multiply=function(n){for(var s=new Array(l.getLength()+n.getLength()-1),t=0;t<l.getLength();t+=1)for(var r=0;r<n.getLength();r+=1)s[t+r]^=M.gexp(M.glog(l.getAt(t))+M.glog(n.getAt(r)));return K(s,0)},l.mod=function(n){if(l.getLength()-n.getLength()<0)return l;for(var s=M.glog(l.getAt(0))-M.glog(n.getAt(0)),t=new Array(l.getLength()),r=0;r<l.getLength();r+=1)t[r]=l.getAt(r);for(var r=0;r<n.getLength();r+=1)t[r]^=M.gexp(M.glog(n.getAt(r))+s);return K(t,0).mod(n)},l}var Y=(function(){var x=[[1,26,19],[1,26,16],[1,26,13],[1,26,9],[1,44,34],[1,44,28],[1,44,22],[1,44,16],[1,70,55],[1,70,44],[2,35,17],[2,35,13],[1,100,80],[2,50,32],[2,50,24],[4,25,9],[1,134,108],[2,67,43],[2,33,15,2,34,16],[2,33,11,2,34,12],[2,86,68],[4,43,27],[4,43,19],[4,43,15],[2,98,78],[4,49,31],[2,32,14,4,33,15],[4,39,13,1,40,14],[2,121,97],[2,60,38,2,61,39],[4,40,18,2,41,19],[4,40,14,2,41,15],[2,146,116],[3,58,36,2,59,37],[4,36,16,4,37,17],[4,36,12,4,37,13],[2,86,68,2,87,69],[4,69,43,1,70,44],[6,43,19,2,44,20],[6,43,15,2,44,16],[4,101,81],[1,80,50,4,81,51],[4,50,22,4,51,23],[3,36,12,8,37,13],[2,116,92,2,117,93],[6,58,36,2,59,37],[4,46,20,6,47,21],[7,42,14,4,43,15],[4,133,107],[8,59,37,1,60,38],[8,44,20,4,45,21],[12,33,11,4,34,12],[3,145,115,1,146,116],[4,64,40,5,65,41],[11,36,16,5,37,17],[11,36,12,5,37,13],[5,109,87,1,110,88],[5,65,41,5,66,42],[5,54,24,7,55,25],[11,36,12,7,37,13],[5,122,98,1,123,99],[7,73,45,3,74,46],[15,43,19,2,44,20],[3,45,15,13,46,16],[1,135,107,5,136,108],[10,74,46,1,75,47],[1,50,22,15,51,23],[2,42,14,17,43,15],[5,150,120,1,151,121],[9,69,43,4,70,44],[17,50,22,1,51,23],[2,42,14,19,43,15],[3,141,113,4,142,114],[3,70,44,11,71,45],[17,47,21,4,48,22],[9,39,13,16,40,14],[3,135,107,5,136,108],[3,67,41,13,68,42],[15,54,24,5,55,25],[15,43,15,10,44,16],[4,144,116,4,145,117],[17,68,42],[17,50,22,6,51,23],[19,46,16,6,47,17],[2,139,111,7,140,112],[17,74,46],[7,54,24,16,55,25],[34,37,13],[4,151,121,5,152,122],[4,75,47,14,76,48],[11,54,24,14,55,25],[16,45,15,14,46,16],[6,147,117,4,148,118],[6,73,45,14,74,46],[11,54,24,16,55,25],[30,46,16,2,47,17],[8,132,106,4,133,107],[8,75,47,13,76,48],[7,54,24,22,55,25],[22,45,15,13,46,16],[10,142,114,2,143,115],[19,74,46,4,75,47],[28,50,22,6,51,23],[33,46,16,4,47,17],[8,152,122,4,153,123],[22,73,45,3,74,46],[8,53,23,26,54,24],[12,45,15,28,46,16],[3,147,117,10,148,118],[3,73,45,23,74,46],[4,54,24,31,55,25],[11,45,15,31,46,16],[7,146,116,7,147,117],[21,73,45,7,74,46],[1,53,23,37,54,24],[19,45,15,26,46,16],[5,145,115,10,146,116],[19,75,47,10,76,48],[15,54,24,25,55,25],[23,45,15,25,46,16],[13,145,115,3,146,116],[2,74,46,29,75,47],[42,54,24,1,55,25],[23,45,15,28,46,16],[17,145,115],[10,74,46,23,75,47],[10,54,24,35,55,25],[19,45,15,35,46,16],[17,145,115,1,146,116],[14,74,46,21,75,47],[29,54,24,19,55,25],[11,45,15,46,46,16],[13,145,115,6,146,116],[14,74,46,23,75,47],[44,54,24,7,55,25],[59,46,16,1,47,17],[12,151,121,7,152,122],[12,75,47,26,76,48],[39,54,24,14,55,25],[22,45,15,41,46,16],[6,151,121,14,152,122],[6,75,47,34,76,48],[46,54,24,10,55,25],[2,45,15,64,46,16],[17,152,122,4,153,123],[29,74,46,14,75,47],[49,54,24,10,55,25],[24,45,15,46,46,16],[4,152,122,18,153,123],[13,74,46,32,75,47],[48,54,24,14,55,25],[42,45,15,32,46,16],[20,147,117,4,148,118],[40,75,47,7,76,48],[43,54,24,22,55,25],[10,45,15,67,46,16],[19,148,118,6,149,119],[18,75,47,31,76,48],[34,54,24,34,55,25],[20,45,15,61,46,16]],w=function(n,s){var t={};return t.totalCount=n,t.dataCount=s,t},g={},l=function(n,s){switch(s){case O.L:return x[(n-1)*4+0];case O.M:return x[(n-1)*4+1];case O.Q:return x[(n-1)*4+2];case O.H:return x[(n-1)*4+3];default:return}};return g.getRSBlocks=function(n,s){var t=l(n,s);if(typeof t>"u")throw"bad rs block @ typeNumber:"+n+"/errorCorrectionLevel:"+s;for(var r=t.length/3,h=[],i=0;i<r;i+=1)for(var v=t[i*3+0],_=t[i*3+1],B=t[i*3+2],y=0;y<v;y+=1)h.push(w(_,B));return h},g})(),G=function(){var x=[],w=0,g={};return g.getBuffer=function(){return x},g.getAt=function(l){var n=Math.floor(l/8);return(x[n]>>>7-l%8&1)==1},g.put=function(l,n){for(var s=0;s<n;s+=1)g.putBit((l>>>n-s-1&1)==1)},g.getLengthInBits=function(){return w},g.putBit=function(l){var n=Math.floor(w/8);x.length<=n&&x.push(0),l&&(x[n]|=128>>>w%8),w+=1},g},$=function(x){var w=D.MODE_NUMBER,g=x,l={};l.getMode=function(){return w},l.getLength=function(t){return g.length},l.write=function(t){for(var r=g,h=0;h+2<r.length;)t.put(n(r.substring(h,h+3)),10),h+=3;h<r.length&&(r.length-h==1?t.put(n(r.substring(h,h+1)),4):r.length-h==2&&t.put(n(r.substring(h,h+2)),7))};var n=function(t){for(var r=0,h=0;h<t.length;h+=1)r=r*10+s(t.charAt(h));return r},s=function(t){if("0"<=t&&t<="9")return t.charCodeAt(0)-48;throw"illegal char :"+t};return l},W=function(x){var w=D.MODE_ALPHA_NUM,g=x,l={};l.getMode=function(){return w},l.getLength=function(s){return g.length},l.write=function(s){for(var t=g,r=0;r+1<t.length;)s.put(n(t.charAt(r))*45+n(t.charAt(r+1)),11),r+=2;r<t.length&&s.put(n(t.charAt(r)),6)};var n=function(s){if("0"<=s&&s<="9")return s.charCodeAt(0)-48;if("A"<=s&&s<="Z")return s.charCodeAt(0)-65+10;switch(s){case" ":return 36;case"$":return 37;case"%":return 38;case"*":return 39;case"+":return 40;case"-":return 41;case".":return 42;case"/":return 43;case":":return 44;default:throw"illegal char :"+s}};return l},V=function(x){var w=D.MODE_8BIT_BYTE,g=x,l=P.stringToBytes(x),n={};return n.getMode=function(){return w},n.getLength=function(s){return l.length},n.write=function(s){for(var t=0;t<l.length;t+=1)s.put(l[t],8)},n},q=function(x){var w=D.MODE_KANJI,g=x,l=P.stringToBytesFuncs.SJIS;if(!l)throw"sjis not supported.";(function(t,r){var h=l(t);if(h.length!=2||(h[0]<<8|h[1])!=r)throw"sjis not supported."})("\u53CB",38726);var n=l(x),s={};return s.getMode=function(){return w},s.getLength=function(t){return~~(n.length/2)},s.write=function(t){for(var r=n,h=0;h+1<r.length;){var i=(255&r[h])<<8|255&r[h+1];if(33088<=i&&i<=40956)i-=33088;else if(57408<=i&&i<=60351)i-=49472;else throw"illegal char at "+(h+1)+"/"+i;i=(i>>>8&255)*192+(i&255),t.put(i,13),h+=2}if(h<r.length)throw"illegal char at "+(h+1)},s},j=function(){var x=[],w={};return w.writeByte=function(g){x.push(g&255)},w.writeShort=function(g){w.writeByte(g),w.writeByte(g>>>8)},w.writeBytes=function(g,l,n){l=l||0,n=n||g.length;for(var s=0;s<n;s+=1)w.writeByte(g[s+l])},w.writeString=function(g){for(var l=0;l<g.length;l+=1)w.writeByte(g.charCodeAt(l))},w.toByteArray=function(){return x},w.toString=function(){var g="";g+="[";for(var l=0;l<x.length;l+=1)l>0&&(g+=","),g+=x[l];return g+="]",g},w},z=function(){var x=0,w=0,g=0,l="",n={},s=function(r){l+=String.fromCharCode(t(r&63))},t=function(r){if(!(r<0)){if(r<26)return 65+r;if(r<52)return 97+(r-26);if(r<62)return 48+(r-52);if(r==62)return 43;if(r==63)return 47}throw"n:"+r};return n.writeByte=function(r){for(x=x<<8|r&255,w+=8,g+=1;w>=6;)s(x>>>w-6),w-=6},n.flush=function(){if(w>0&&(s(x<<6-w),x=0,w=0),g%3!=0)for(var r=3-g%3,h=0;h<r;h+=1)l+="="},n.toString=function(){return l},n},rr=function(x){var w=x,g=0,l=0,n=0,s={};s.read=function(){for(;n<8;){if(g>=w.length){if(n==0)return-1;throw"unexpected end of file./"+n}var r=w.charAt(g);if(g+=1,r=="=")return n=0,-1;if(r.match(/^\s$/))continue;l=l<<6|t(r.charCodeAt(0)),n+=6}var h=l>>>n-8&255;return n-=8,h};var t=function(r){if(65<=r&&r<=90)return r-65;if(97<=r&&r<=122)return r-97+26;if(48<=r&&r<=57)return r-48+52;if(r==43)return 62;if(r==47)return 63;throw"c:"+r};return s},tr=function(x,w){var g=x,l=w,n=new Array(x*w),s={};s.setPixel=function(i,v,_){n[v*g+i]=_},s.write=function(i){i.writeString("GIF87a"),i.writeShort(g),i.writeShort(l),i.writeByte(128),i.writeByte(0),i.writeByte(0),i.writeByte(0),i.writeByte(0),i.writeByte(0),i.writeByte(255),i.writeByte(255),i.writeByte(255),i.writeString(","),i.writeShort(0),i.writeShort(0),i.writeShort(g),i.writeShort(l),i.writeByte(0);var v=2,_=r(v);i.writeByte(v);for(var B=0;_.length-B>255;)i.writeByte(255),i.writeBytes(_,B,255),B+=255;i.writeByte(_.length-B),i.writeBytes(_,B,_.length-B),i.writeByte(0),i.writeString(";")};var t=function(i){var v=i,_=0,B=0,y={};return y.write=function(T,E){if(T>>>E)throw"length over";for(;_+E>=8;)v.writeByte(255&(T<<_|B)),E-=8-_,T>>>=8-_,B=0,_=0;B=T<<_|B,_=_+E},y.flush=function(){_>0&&v.writeByte(B)},y},r=function(i){for(var v=1<<i,_=(1<<i)+1,B=i+1,y=h(),T=0;T<v;T+=1)y.add(String.fromCharCode(T));y.add(String.fromCharCode(v)),y.add(String.fromCharCode(_));var E=j(),N=t(E);N.write(v,B);var m=0,U=String.fromCharCode(n[m]);for(m+=1;m<n.length;){var H=String.fromCharCode(n[m]);m+=1,y.contains(U+H)?U=U+H:(N.write(y.indexOf(U),B),y.size()<4095&&(y.size()==1<<B&&(B+=1),y.add(U+H)),U=H)}return N.write(y.indexOf(U),B),N.write(_,B),N.flush(),E.toByteArray()},h=function(){var i={},v=0,_={};return _.add=function(B){if(_.contains(B))throw"dup key:"+B;i[B]=v,v+=1},_.size=function(){return v},_.indexOf=function(B){return i[B]},_.contains=function(B){return typeof i[B]<"u"},_};return s},er=function(x,w,g){for(var l=tr(x,w),n=0;n<w;n+=1)for(var s=0;s<x;s+=1)l.setPixel(s,n,g(s,n));var t=j();l.write(t);for(var r=z(),h=t.toByteArray(),i=0;i<h.length;i+=1)r.writeByte(h[i]);return r.flush(),"data:image/gif;base64,"+r};return P})();(function(){qrcode.stringToBytesFuncs["UTF-8"]=function(P){function D(O){for(var L=[],k=0;k<O.length;k++){var M=O.charCodeAt(k);M<128?L.push(M):M<2048?L.push(192|M>>6,128|M&63):M<55296||M>=57344?L.push(224|M>>12,128|M>>6&63,128|M&63):(k++,M=65536+((M&1023)<<10|O.charCodeAt(k)&1023),L.push(240|M>>18,128|M>>12&63,128|M>>6&63,128|M&63))}return L}return D(P)}})(),(function(P){typeof define=="function"&&define.amd?define([],P):typeof exports=="object"&&(module.exports=P())})(function(){return qrcode});
(function(y,g){typeof exports=="object"&&typeof module=="object"?module.exports=g():typeof define=="function"&&define.amd?define([],g):typeof exports=="object"?exports.jsQR=g():y.jsQR=g()})(typeof self<"u"?self:this,function(){return(function(G){var y={};function g(p){if(y[p])return y[p].exports;var m=y[p]={i:p,l:!1,exports:{}};return G[p].call(m.exports,m,m.exports,g),m.l=!0,m.exports}return g.m=G,g.c=y,g.d=function(p,m,l){g.o(p,m)||Object.defineProperty(p,m,{configurable:!1,enumerable:!0,get:l})},g.n=function(p){var m=p&&p.__esModule?function(){return p.default}:function(){return p};return g.d(m,"a",m),m},g.o=function(p,m){return Object.prototype.hasOwnProperty.call(p,m)},g.p="",g(g.s=3)})([(function(G,y,g){"use strict";Object.defineProperty(y,"__esModule",{value:!0});var p=(function(){function m(l,s){this.width=s,this.height=l.length/s,this.data=l}return m.createEmpty=function(l,s){return new m(new Uint8ClampedArray(l*s),l)},m.prototype.get=function(l,s){return l<0||l>=this.width||s<0||s>=this.height?!1:!!this.data[s*this.width+l]},m.prototype.set=function(l,s,c){this.data[s*this.width+l]=c?1:0},m.prototype.setRegion=function(l,s,c,o,E){for(var r=s;r<s+o;r++)for(var a=l;a<l+c;a++)this.set(a,r,!!E)},m})();y.BitMatrix=p}),(function(G,y,g){"use strict";Object.defineProperty(y,"__esModule",{value:!0});var p=g(2);function m(s,c){return s^c}y.addOrSubtractGF=m;var l=(function(){function s(c,o,E){this.primitive=c,this.size=o,this.generatorBase=E,this.expTable=new Array(this.size),this.logTable=new Array(this.size);for(var r=1,a=0;a<this.size;a++)this.expTable[a]=r,r=r*2,r>=this.size&&(r=(r^this.primitive)&this.size-1);for(var a=0;a<this.size-1;a++)this.logTable[this.expTable[a]]=a;this.zero=new p.default(this,Uint8ClampedArray.from([0])),this.one=new p.default(this,Uint8ClampedArray.from([1]))}return s.prototype.multiply=function(c,o){return c===0||o===0?0:this.expTable[(this.logTable[c]+this.logTable[o])%(this.size-1)]},s.prototype.inverse=function(c){if(c===0)throw new Error("Can't invert 0");return this.expTable[this.size-this.logTable[c]-1]},s.prototype.buildMonomial=function(c,o){if(c<0)throw new Error("Invalid monomial degree less than 0");if(o===0)return this.zero;var E=new Uint8ClampedArray(c+1);return E[0]=o,new p.default(this,E)},s.prototype.log=function(c){if(c===0)throw new Error("Can't take log(0)");return this.logTable[c]},s.prototype.exp=function(c){return this.expTable[c]},s})();y.default=l}),(function(G,y,g){"use strict";Object.defineProperty(y,"__esModule",{value:!0});var p=g(1),m=(function(){function l(s,c){if(c.length===0)throw new Error("No coefficients.");this.field=s;var o=c.length;if(o>1&&c[0]===0){for(var E=1;E<o&&c[E]===0;)E++;if(E===o)this.coefficients=s.zero.coefficients;else{this.coefficients=new Uint8ClampedArray(o-E);for(var r=0;r<this.coefficients.length;r++)this.coefficients[r]=c[E+r]}}else this.coefficients=c}return l.prototype.degree=function(){return this.coefficients.length-1},l.prototype.isZero=function(){return this.coefficients[0]===0},l.prototype.getCoefficient=function(s){return this.coefficients[this.coefficients.length-1-s]},l.prototype.addOrSubtract=function(s){var c;if(this.isZero())return s;if(s.isZero())return this;var o=this.coefficients,E=s.coefficients;o.length>E.length&&(c=[E,o],o=c[0],E=c[1]);for(var r=new Uint8ClampedArray(E.length),a=E.length-o.length,F=0;F<a;F++)r[F]=E[F];for(var F=a;F<E.length;F++)r[F]=p.addOrSubtractGF(o[F-a],E[F]);return new l(this.field,r)},l.prototype.multiply=function(s){if(s===0)return this.field.zero;if(s===1)return this;for(var c=this.coefficients.length,o=new Uint8ClampedArray(c),E=0;E<c;E++)o[E]=this.field.multiply(this.coefficients[E],s);return new l(this.field,o)},l.prototype.multiplyPoly=function(s){if(this.isZero()||s.isZero())return this.field.zero;for(var c=this.coefficients,o=c.length,E=s.coefficients,r=E.length,a=new Uint8ClampedArray(o+r-1),F=0;F<o;F++)for(var d=c[F],D=0;D<r;D++)a[F+D]=p.addOrSubtractGF(a[F+D],this.field.multiply(d,E[D]));return new l(this.field,a)},l.prototype.multiplyByMonomial=function(s,c){if(s<0)throw new Error("Invalid degree less than 0");if(c===0)return this.field.zero;for(var o=this.coefficients.length,E=new Uint8ClampedArray(o+s),r=0;r<o;r++)E[r]=this.field.multiply(this.coefficients[r],c);return new l(this.field,E)},l.prototype.evaluateAt=function(s){var c=0;if(s===0)return this.getCoefficient(0);var o=this.coefficients.length;if(s===1)return this.coefficients.forEach(function(r){c=p.addOrSubtractGF(c,r)}),c;c=this.coefficients[0];for(var E=1;E<o;E++)c=p.addOrSubtractGF(this.field.multiply(s,c),this.coefficients[E]);return c},l})();y.default=m}),(function(G,y,g){"use strict";Object.defineProperty(y,"__esModule",{value:!0});var p=g(4),m=g(5),l=g(11),s=g(12);function c(r){var a=s.locate(r);if(!a)return null;for(var F=0,d=a;F<d.length;F++){var D=d[F],i=l.extract(r,D),v=m.decode(i.matrix);if(v)return{binaryData:v.bytes,data:v.text,chunks:v.chunks,version:v.version,location:{topRightCorner:i.mappingFunction(D.dimension,0),topLeftCorner:i.mappingFunction(0,0),bottomRightCorner:i.mappingFunction(D.dimension,D.dimension),bottomLeftCorner:i.mappingFunction(0,D.dimension),topRightFinderPattern:D.topRight,topLeftFinderPattern:D.topLeft,bottomLeftFinderPattern:D.bottomLeft,bottomRightAlignmentPattern:D.alignmentPattern}}}return null}var o={inversionAttempts:"attemptBoth"};function E(r,a,F,d){d===void 0&&(d={});var D=o;Object.keys(D||{}).forEach(function(C){D[C]=d[C]||D[C]});var i=D.inversionAttempts==="attemptBoth"||D.inversionAttempts==="invertFirst",v=D.inversionAttempts==="onlyInvert"||D.inversionAttempts==="invertFirst",A=p.binarize(r,a,F,i),x=A.binarized,B=A.inverted,e=c(v?B:x);return!e&&(D.inversionAttempts==="attemptBoth"||D.inversionAttempts==="invertFirst")&&(e=c(v?x:B)),e}E.default=E,y.default=E}),(function(G,y,g){"use strict";Object.defineProperty(y,"__esModule",{value:!0});var p=g(0),m=8,l=24;function s(E,r,a){return E<r?r:E>a?a:E}var c=(function(){function E(r,a){this.width=r,this.data=new Uint8ClampedArray(r*a)}return E.prototype.get=function(r,a){return this.data[a*this.width+r]},E.prototype.set=function(r,a,F){this.data[a*this.width+r]=F},E})();function o(E,r,a,F){if(E.length!==r*a*4)throw new Error("Malformed data passed to binarizer.");for(var d=new c(r,a),D=0;D<r;D++)for(var i=0;i<a;i++){var v=E[(i*r+D)*4+0],A=E[(i*r+D)*4+1],x=E[(i*r+D)*4+2];d.set(D,i,.2126*v+.7152*A+.0722*x)}for(var B=Math.ceil(r/m),e=Math.ceil(a/m),C=new c(B,e),t=0;t<e;t++)for(var n=0;n<B;n++){for(var k=0,u=1/0,f=0,i=0;i<m;i++)for(var D=0;D<m;D++){var M=d.get(n*m+D,t*m+i);k+=M,u=Math.min(u,M),f=Math.max(f,M)}var b=k/Math.pow(m,2);if(f-u<=l&&(b=u/2,t>0&&n>0)){var w=(C.get(n,t-1)+2*C.get(n-1,t)+C.get(n-1,t-1))/4;u<w&&(b=w)}C.set(n,t,b)}var I=p.BitMatrix.createEmpty(r,a),h=null;F&&(h=p.BitMatrix.createEmpty(r,a));for(var t=0;t<e;t++)for(var n=0;n<B;n++){for(var N=s(n,2,B-3),S=s(t,2,e-3),k=0,O=-2;O<=2;O++)for(var P=-2;P<=2;P++)k+=C.get(N+O,S+P);for(var T=k/25,O=0;O<m;O++)for(var P=0;P<m;P++){var D=n*m+O,i=t*m+P,z=d.get(D,i);I.set(D,i,z<=T),F&&h.set(D,i,!(z<=T))}}return F?{binarized:I,inverted:h}:{binarized:I}}y.binarize=o}),(function(G,y,g){"use strict";Object.defineProperty(y,"__esModule",{value:!0});var p=g(0),m=g(6),l=g(9),s=g(10);function c(x,B){for(var e=x^B,C=0;e;)C++,e&=e-1;return C}function o(x,B){return B<<1|x}var E=[{bits:21522,formatInfo:{errorCorrectionLevel:1,dataMask:0}},{bits:20773,formatInfo:{errorCorrectionLevel:1,dataMask:1}},{bits:24188,formatInfo:{errorCorrectionLevel:1,dataMask:2}},{bits:23371,formatInfo:{errorCorrectionLevel:1,dataMask:3}},{bits:17913,formatInfo:{errorCorrectionLevel:1,dataMask:4}},{bits:16590,formatInfo:{errorCorrectionLevel:1,dataMask:5}},{bits:20375,formatInfo:{errorCorrectionLevel:1,dataMask:6}},{bits:19104,formatInfo:{errorCorrectionLevel:1,dataMask:7}},{bits:30660,formatInfo:{errorCorrectionLevel:0,dataMask:0}},{bits:29427,formatInfo:{errorCorrectionLevel:0,dataMask:1}},{bits:32170,formatInfo:{errorCorrectionLevel:0,dataMask:2}},{bits:30877,formatInfo:{errorCorrectionLevel:0,dataMask:3}},{bits:26159,formatInfo:{errorCorrectionLevel:0,dataMask:4}},{bits:25368,formatInfo:{errorCorrectionLevel:0,dataMask:5}},{bits:27713,formatInfo:{errorCorrectionLevel:0,dataMask:6}},{bits:26998,formatInfo:{errorCorrectionLevel:0,dataMask:7}},{bits:5769,formatInfo:{errorCorrectionLevel:3,dataMask:0}},{bits:5054,formatInfo:{errorCorrectionLevel:3,dataMask:1}},{bits:7399,formatInfo:{errorCorrectionLevel:3,dataMask:2}},{bits:6608,formatInfo:{errorCorrectionLevel:3,dataMask:3}},{bits:1890,formatInfo:{errorCorrectionLevel:3,dataMask:4}},{bits:597,formatInfo:{errorCorrectionLevel:3,dataMask:5}},{bits:3340,formatInfo:{errorCorrectionLevel:3,dataMask:6}},{bits:2107,formatInfo:{errorCorrectionLevel:3,dataMask:7}},{bits:13663,formatInfo:{errorCorrectionLevel:2,dataMask:0}},{bits:12392,formatInfo:{errorCorrectionLevel:2,dataMask:1}},{bits:16177,formatInfo:{errorCorrectionLevel:2,dataMask:2}},{bits:14854,formatInfo:{errorCorrectionLevel:2,dataMask:3}},{bits:9396,formatInfo:{errorCorrectionLevel:2,dataMask:4}},{bits:8579,formatInfo:{errorCorrectionLevel:2,dataMask:5}},{bits:11994,formatInfo:{errorCorrectionLevel:2,dataMask:6}},{bits:11245,formatInfo:{errorCorrectionLevel:2,dataMask:7}}],r=[function(x){return(x.y+x.x)%2===0},function(x){return x.y%2===0},function(x){return x.x%3===0},function(x){return(x.y+x.x)%3===0},function(x){return(Math.floor(x.y/2)+Math.floor(x.x/3))%2===0},function(x){return x.x*x.y%2+x.x*x.y%3===0},function(x){return(x.y*x.x%2+x.y*x.x%3)%2===0},function(x){return((x.y+x.x)%2+x.y*x.x%3)%2===0}];function a(x){var B=17+4*x.versionNumber,e=p.BitMatrix.createEmpty(B,B);e.setRegion(0,0,9,9,!0),e.setRegion(B-8,0,8,9,!0),e.setRegion(0,B-8,9,8,!0);for(var C=0,t=x.alignmentPatternCenters;C<t.length;C++)for(var n=t[C],k=0,u=x.alignmentPatternCenters;k<u.length;k++){var f=u[k];n===6&&f===6||n===6&&f===B-7||n===B-7&&f===6||e.setRegion(n-2,f-2,5,5,!0)}return e.setRegion(6,9,1,B-17,!0),e.setRegion(9,6,B-17,1,!0),x.versionNumber>6&&(e.setRegion(B-11,0,3,6,!0),e.setRegion(0,B-11,6,3,!0)),e}function F(x,B,e){for(var C=r[e.dataMask],t=x.height,n=a(B),k=[],u=0,f=0,M=!0,b=t-1;b>0;b-=2){b===6&&b--;for(var w=0;w<t;w++)for(var I=M?t-1-w:w,h=0;h<2;h++){var N=b-h;if(!n.get(N,I)){f++;var S=x.get(N,I);C({y:I,x:N})&&(S=!S),u=o(S,u),f===8&&(k.push(u),f=0,u=0)}}M=!M}return k}function d(x){var B=x.height,e=Math.floor((B-17)/4);if(e<=6)return s.VERSIONS[e-1];for(var C=0,t=5;t>=0;t--)for(var n=B-9;n>=B-11;n--)C=o(x.get(n,t),C);for(var k=0,n=5;n>=0;n--)for(var t=B-9;t>=B-11;t--)k=o(x.get(n,t),k);for(var u=1/0,f,M=0,b=s.VERSIONS;M<b.length;M++){var w=b[M];if(w.infoBits===C||w.infoBits===k)return w;var I=c(C,w.infoBits);I<u&&(f=w,u=I),I=c(k,w.infoBits),I<u&&(f=w,u=I)}if(u<=3)return f}function D(x){for(var B=0,e=0;e<=8;e++)e!==6&&(B=o(x.get(e,8),B));for(var C=7;C>=0;C--)C!==6&&(B=o(x.get(8,C),B));for(var t=x.height,n=0,C=t-1;C>=t-7;C--)n=o(x.get(8,C),n);for(var e=t-8;e<t;e++)n=o(x.get(e,8),n);for(var k=1/0,u=null,f=0,M=E;f<M.length;f++){var b=M[f],w=b.bits,I=b.formatInfo;if(w===B||w===n)return I;var h=c(B,w);h<k&&(u=I,k=h),B!==n&&(h=c(n,w),h<k&&(u=I,k=h))}return k<=3?u:null}function i(x,B,e){var C=B.errorCorrectionLevels[e],t=[],n=0;if(C.ecBlocks.forEach(function(S){for(var O=0;O<S.numBlocks;O++)t.push({numDataCodewords:S.dataCodewordsPerBlock,codewords:[]}),n+=S.dataCodewordsPerBlock+C.ecCodewordsPerBlock}),x.length<n)return null;x=x.slice(0,n);for(var k=C.ecBlocks[0].dataCodewordsPerBlock,u=0;u<k;u++)for(var f=0,M=t;f<M.length;f++){var b=M[f];b.codewords.push(x.shift())}if(C.ecBlocks.length>1)for(var w=C.ecBlocks[0].numBlocks,I=C.ecBlocks[1].numBlocks,u=0;u<I;u++)t[w+u].codewords.push(x.shift());for(;x.length>0;)for(var h=0,N=t;h<N.length;h++){var b=N[h];b.codewords.push(x.shift())}return t}function v(x){var B=d(x);if(!B)return null;var e=D(x);if(!e)return null;var C=F(x,B,e),t=i(C,B,e.errorCorrectionLevel);if(!t)return null;for(var n=t.reduce(function(h,N){return h+N.numDataCodewords},0),k=new Uint8ClampedArray(n),u=0,f=0,M=t;f<M.length;f++){var b=M[f],w=l.decode(b.codewords,b.codewords.length-b.numDataCodewords);if(!w)return null;for(var I=0;I<b.numDataCodewords;I++)k[u++]=w[I]}try{return m.decode(k,B.versionNumber)}catch{return null}}function A(x){if(x==null)return null;var B=v(x);if(B)return B;for(var e=0;e<x.width;e++)for(var C=e+1;C<x.height;C++)x.get(e,C)!==x.get(C,e)&&(x.set(e,C,!x.get(e,C)),x.set(C,e,!x.get(C,e)));return v(x)}y.decode=A}),(function(G,y,g){"use strict";Object.defineProperty(y,"__esModule",{value:!0});var p=g(7),m=g(8),l;(function(d){d.Numeric="numeric",d.Alphanumeric="alphanumeric",d.Byte="byte",d.Kanji="kanji",d.ECI="eci"})(l=y.Mode||(y.Mode={}));var s;(function(d){d[d.Terminator=0]="Terminator",d[d.Numeric=1]="Numeric",d[d.Alphanumeric=2]="Alphanumeric",d[d.Byte=4]="Byte",d[d.Kanji=8]="Kanji",d[d.ECI=7]="ECI"})(s||(s={}));function c(d,D){for(var i=[],v="",A=[10,12,14][D],x=d.readBits(A);x>=3;){var B=d.readBits(10);if(B>=1e3)throw new Error("Invalid numeric value above 999");var e=Math.floor(B/100),C=Math.floor(B/10)%10,t=B%10;i.push(48+e,48+C,48+t),v+=e.toString()+C.toString()+t.toString(),x-=3}if(x===2){var B=d.readBits(7);if(B>=100)throw new Error("Invalid numeric value above 99");var e=Math.floor(B/10),C=B%10;i.push(48+e,48+C),v+=e.toString()+C.toString()}else if(x===1){var B=d.readBits(4);if(B>=10)throw new Error("Invalid numeric value above 9");i.push(48+B),v+=B.toString()}return{bytes:i,text:v}}var o=["0","1","2","3","4","5","6","7","8","9","A","B","C","D","E","F","G","H","I","J","K","L","M","N","O","P","Q","R","S","T","U","V","W","X","Y","Z"," ","$","%","*","+","-",".","/",":"];function E(d,D){for(var i=[],v="",A=[9,11,13][D],x=d.readBits(A);x>=2;){var B=d.readBits(11),e=Math.floor(B/45),C=B%45;i.push(o[e].charCodeAt(0),o[C].charCodeAt(0)),v+=o[e]+o[C],x-=2}if(x===1){var e=d.readBits(6);i.push(o[e].charCodeAt(0)),v+=o[e]}return{bytes:i,text:v}}function r(d,D){for(var i=[],v="",A=[8,16,16][D],x=d.readBits(A),B=0;B<x;B++){var e=d.readBits(8);i.push(e)}try{v+=decodeURIComponent(i.map(function(C){return"%"+("0"+C.toString(16)).substr(-2)}).join(""))}catch{}return{bytes:i,text:v}}function a(d,D){for(var i=[],v="",A=[8,10,12][D],x=d.readBits(A),B=0;B<x;B++){var e=d.readBits(13),C=Math.floor(e/192)<<8|e%192;C<7936?C+=33088:C+=49472,i.push(C>>8,C&255),v+=String.fromCharCode(m.shiftJISTable[C])}return{bytes:i,text:v}}function F(d,D){for(var i,v,A,x,B=new p.BitStream(d),e=D<=9?0:D<=26?1:2,C={text:"",bytes:[],chunks:[],version:D};B.available()>=4;){var t=B.readBits(4);if(t===s.Terminator)return C;if(t===s.ECI)B.readBits(1)===0?C.chunks.push({type:l.ECI,assignmentNumber:B.readBits(7)}):B.readBits(1)===0?C.chunks.push({type:l.ECI,assignmentNumber:B.readBits(14)}):B.readBits(1)===0?C.chunks.push({type:l.ECI,assignmentNumber:B.readBits(21)}):C.chunks.push({type:l.ECI,assignmentNumber:-1});else if(t===s.Numeric){var n=c(B,e);C.text+=n.text,(i=C.bytes).push.apply(i,n.bytes),C.chunks.push({type:l.Numeric,text:n.text})}else if(t===s.Alphanumeric){var k=E(B,e);C.text+=k.text,(v=C.bytes).push.apply(v,k.bytes),C.chunks.push({type:l.Alphanumeric,text:k.text})}else if(t===s.Byte){var u=r(B,e);C.text+=u.text,(A=C.bytes).push.apply(A,u.bytes),C.chunks.push({type:l.Byte,bytes:u.bytes,text:u.text})}else if(t===s.Kanji){var f=a(B,e);C.text+=f.text,(x=C.bytes).push.apply(x,f.bytes),C.chunks.push({type:l.Kanji,bytes:f.bytes,text:f.text})}}if(B.available()===0||B.readBits(B.available())===0)return C}y.decode=F}),(function(G,y,g){"use strict";Object.defineProperty(y,"__esModule",{value:!0});var p=(function(){function m(l){this.byteOffset=0,this.bitOffset=0,this.bytes=l}return m.prototype.readBits=function(l){if(l<1||l>32||l>this.available())throw new Error("Cannot read "+l.toString()+" bits");var s=0;if(this.bitOffset>0){var c=8-this.bitOffset,o=l<c?l:c,E=c-o,r=255>>8-o<<E;s=(this.bytes[this.byteOffset]&r)>>E,l-=o,this.bitOffset+=o,this.bitOffset===8&&(this.bitOffset=0,this.byteOffset++)}if(l>0){for(;l>=8;)s=s<<8|this.bytes[this.byteOffset]&255,this.byteOffset++,l-=8;if(l>0){var E=8-l,r=255>>E<<E;s=s<<l|(this.bytes[this.byteOffset]&r)>>E,this.bitOffset+=l}}return s},m.prototype.available=function(){return 8*(this.bytes.length-this.byteOffset)-this.bitOffset},m})();y.BitStream=p}),(function(G,y,g){"use strict";Object.defineProperty(y,"__esModule",{value:!0}),y.shiftJISTable={32:32,33:33,34:34,35:35,36:36,37:37,38:38,39:39,40:40,41:41,42:42,43:43,44:44,45:45,46:46,47:47,48:48,49:49,50:50,51:51,52:52,53:53,54:54,55:55,56:56,57:57,58:58,59:59,60:60,61:61,62:62,63:63,64:64,65:65,66:66,67:67,68:68,69:69,70:70,71:71,72:72,73:73,74:74,75:75,76:76,77:77,78:78,79:79,80:80,81:81,82:82,83:83,84:84,85:85,86:86,87:87,88:88,89:89,90:90,91:91,92:165,93:93,94:94,95:95,96:96,97:97,98:98,99:99,100:100,101:101,102:102,103:103,104:104,105:105,106:106,107:107,108:108,109:109,110:110,111:111,112:112,113:113,114:114,115:115,116:116,117:117,118:118,119:119,120:120,121:121,122:122,123:123,124:124,125:125,126:8254,33088:12288,33089:12289,33090:12290,33091:65292,33092:65294,33093:12539,33094:65306,33095:65307,33096:65311,33097:65281,33098:12443,33099:12444,33100:180,33101:65344,33102:168,33103:65342,33104:65507,33105:65343,33106:12541,33107:12542,33108:12445,33109:12446,33110:12291,33111:20189,33112:12293,33113:12294,33114:12295,33115:12540,33116:8213,33117:8208,33118:65295,33119:92,33120:12316,33121:8214,33122:65372,33123:8230,33124:8229,33125:8216,33126:8217,33127:8220,33128:8221,33129:65288,33130:65289,33131:12308,33132:12309,33133:65339,33134:65341,33135:65371,33136:65373,33137:12296,33138:12297,33139:12298,33140:12299,33141:12300,33142:12301,33143:12302,33144:12303,33145:12304,33146:12305,33147:65291,33148:8722,33149:177,33150:215,33152:247,33153:65309,33154:8800,33155:65308,33156:65310,33157:8806,33158:8807,33159:8734,33160:8756,33161:9794,33162:9792,33163:176,33164:8242,33165:8243,33166:8451,33167:65509,33168:65284,33169:162,33170:163,33171:65285,33172:65283,33173:65286,33174:65290,33175:65312,33176:167,33177:9734,33178:9733,33179:9675,33180:9679,33181:9678,33182:9671,33183:9670,33184:9633,33185:9632,33186:9651,33187:9650,33188:9661,33189:9660,33190:8251,33191:12306,33192:8594,33193:8592,33194:8593,33195:8595,33196:12307,33208:8712,33209:8715,33210:8838,33211:8839,33212:8834,33213:8835,33214:8746,33215:8745,33224:8743,33225:8744,33226:172,33227:8658,33228:8660,33229:8704,33230:8707,33242:8736,33243:8869,33244:8978,33245:8706,33246:8711,33247:8801,33248:8786,33249:8810,33250:8811,33251:8730,33252:8765,33253:8733,33254:8757,33255:8747,33256:8748,33264:8491,33265:8240,33266:9839,33267:9837,33268:9834,33269:8224,33270:8225,33271:182,33276:9711,33359:65296,33360:65297,33361:65298,33362:65299,33363:65300,33364:65301,33365:65302,33366:65303,33367:65304,33368:65305,33376:65313,33377:65314,33378:65315,33379:65316,33380:65317,33381:65318,33382:65319,33383:65320,33384:65321,33385:65322,33386:65323,33387:65324,33388:65325,33389:65326,33390:65327,33391:65328,33392:65329,33393:65330,33394:65331,33395:65332,33396:65333,33397:65334,33398:65335,33399:65336,33400:65337,33401:65338,33409:65345,33410:65346,33411:65347,33412:65348,33413:65349,33414:65350,33415:65351,33416:65352,33417:65353,33418:65354,33419:65355,33420:65356,33421:65357,33422:65358,33423:65359,33424:65360,33425:65361,33426:65362,33427:65363,33428:65364,33429:65365,33430:65366,33431:65367,33432:65368,33433:65369,33434:65370,33439:12353,33440:12354,33441:12355,33442:12356,33443:12357,33444:12358,33445:12359,33446:12360,33447:12361,33448:12362,33449:12363,33450:12364,33451:12365,33452:12366,33453:12367,33454:12368,33455:12369,33456:12370,33457:12371,33458:12372,33459:12373,33460:12374,33461:12375,33462:12376,33463:12377,33464:12378,33465:12379,33466:12380,33467:12381,33468:12382,33469:12383,33470:12384,33471:12385,33472:12386,33473:12387,33474:12388,33475:12389,33476:12390,33477:12391,33478:12392,33479:12393,33480:12394,33481:12395,33482:12396,33483:12397,33484:12398,33485:12399,33486:12400,33487:12401,33488:12402,33489:12403,33490:12404,33491:12405,33492:12406,33493:12407,33494:12408,33495:12409,33496:12410,33497:12411,33498:12412,33499:12413,33500:12414,33501:12415,33502:12416,33503:12417,33504:12418,33505:12419,33506:12420,33507:12421,33508:12422,33509:12423,33510:12424,33511:12425,33512:12426,33513:12427,33514:12428,33515:12429,33516:12430,33517:12431,33518:12432,33519:12433,33520:12434,33521:12435,33600:12449,33601:12450,33602:12451,33603:12452,33604:12453,33605:12454,33606:12455,33607:12456,33608:12457,33609:12458,33610:12459,33611:12460,33612:12461,33613:12462,33614:12463,33615:12464,33616:12465,33617:12466,33618:12467,33619:12468,33620:12469,33621:12470,33622:12471,33623:12472,33624:12473,33625:12474,33626:12475,33627:12476,33628:12477,33629:12478,33630:12479,33631:12480,33632:12481,33633:12482,33634:12483,33635:12484,33636:12485,33637:12486,33638:12487,33639:12488,33640:12489,33641:12490,33642:12491,33643:12492,33644:12493,33645:12494,33646:12495,33647:12496,33648:12497,33649:12498,33650:12499,33651:12500,33652:12501,33653:12502,33654:12503,33655:12504,33656:12505,33657:12506,33658:12507,33659:12508,33660:12509,33661:12510,33662:12511,33664:12512,33665:12513,33666:12514,33667:12515,33668:12516,33669:12517,33670:12518,33671:12519,33672:12520,33673:12521,33674:12522,33675:12523,33676:12524,33677:12525,33678:12526,33679:12527,33680:12528,33681:12529,33682:12530,33683:12531,33684:12532,33685:12533,33686:12534,33695:913,33696:914,33697:915,33698:916,33699:917,33700:918,33701:919,33702:920,33703:921,33704:922,33705:923,33706:924,33707:925,33708:926,33709:927,33710:928,33711:929,33712:931,33713:932,33714:933,33715:934,33716:935,33717:936,33718:937,33727:945,33728:946,33729:947,33730:948,33731:949,33732:950,33733:951,33734:952,33735:953,33736:954,33737:955,33738:956,33739:957,33740:958,33741:959,33742:960,33743:961,33744:963,33745:964,33746:965,33747:966,33748:967,33749:968,33750:969,33856:1040,33857:1041,33858:1042,33859:1043,33860:1044,33861:1045,33862:1025,33863:1046,33864:1047,33865:1048,33866:1049,33867:1050,33868:1051,33869:1052,33870:1053,33871:1054,33872:1055,33873:1056,33874:1057,33875:1058,33876:1059,33877:1060,33878:1061,33879:1062,33880:1063,33881:1064,33882:1065,33883:1066,33884:1067,33885:1068,33886:1069,33887:1070,33888:1071,33904:1072,33905:1073,33906:1074,33907:1075,33908:1076,33909:1077,33910:1105,33911:1078,33912:1079,33913:1080,33914:1081,33915:1082,33916:1083,33917:1084,33918:1085,33920:1086,33921:1087,33922:1088,33923:1089,33924:1090,33925:1091,33926:1092,33927:1093,33928:1094,33929:1095,33930:1096,33931:1097,33932:1098,33933:1099,33934:1100,33935:1101,33936:1102,33937:1103,33951:9472,33952:9474,33953:9484,33954:9488,33955:9496,33956:9492,33957:9500,33958:9516,33959:9508,33960:9524,33961:9532,33962:9473,33963:9475,33964:9487,33965:9491,33966:9499,33967:9495,33968:9507,33969:9523,33970:9515,33971:9531,33972:9547,33973:9504,33974:9519,33975:9512,33976:9527,33977:9535,33978:9501,33979:9520,33980:9509,33981:9528,33982:9538,34975:20124,34976:21782,34977:23043,34978:38463,34979:21696,34980:24859,34981:25384,34982:23030,34983:36898,34984:33909,34985:33564,34986:31312,34987:24746,34988:25569,34989:28197,34990:26093,34991:33894,34992:33446,34993:39925,34994:26771,34995:22311,34996:26017,34997:25201,34998:23451,34999:22992,35e3:34427,35001:39156,35002:32098,35003:32190,35004:39822,35005:25110,35006:31903,35007:34999,35008:23433,35009:24245,35010:25353,35011:26263,35012:26696,35013:38343,35014:38797,35015:26447,35016:20197,35017:20234,35018:20301,35019:20381,35020:20553,35021:22258,35022:22839,35023:22996,35024:23041,35025:23561,35026:24799,35027:24847,35028:24944,35029:26131,35030:26885,35031:28858,35032:30031,35033:30064,35034:31227,35035:32173,35036:32239,35037:32963,35038:33806,35039:34915,35040:35586,35041:36949,35042:36986,35043:21307,35044:20117,35045:20133,35046:22495,35047:32946,35048:37057,35049:30959,35050:19968,35051:22769,35052:28322,35053:36920,35054:31282,35055:33576,35056:33419,35057:39983,35058:20801,35059:21360,35060:21693,35061:21729,35062:22240,35063:23035,35064:24341,35065:39154,35066:28139,35067:32996,35068:34093,35136:38498,35137:38512,35138:38560,35139:38907,35140:21515,35141:21491,35142:23431,35143:28879,35144:32701,35145:36802,35146:38632,35147:21359,35148:40284,35149:31418,35150:19985,35151:30867,35152:33276,35153:28198,35154:22040,35155:21764,35156:27421,35157:34074,35158:39995,35159:23013,35160:21417,35161:28006,35162:29916,35163:38287,35164:22082,35165:20113,35166:36939,35167:38642,35168:33615,35169:39180,35170:21473,35171:21942,35172:23344,35173:24433,35174:26144,35175:26355,35176:26628,35177:27704,35178:27891,35179:27945,35180:29787,35181:30408,35182:31310,35183:38964,35184:33521,35185:34907,35186:35424,35187:37613,35188:28082,35189:30123,35190:30410,35191:39365,35192:24742,35193:35585,35194:36234,35195:38322,35196:27022,35197:21421,35198:20870,35200:22290,35201:22576,35202:22852,35203:23476,35204:24310,35205:24616,35206:25513,35207:25588,35208:27839,35209:28436,35210:28814,35211:28948,35212:29017,35213:29141,35214:29503,35215:32257,35216:33398,35217:33489,35218:34199,35219:36960,35220:37467,35221:40219,35222:22633,35223:26044,35224:27738,35225:29989,35226:20985,35227:22830,35228:22885,35229:24448,35230:24540,35231:25276,35232:26106,35233:27178,35234:27431,35235:27572,35236:29579,35237:32705,35238:35158,35239:40236,35240:40206,35241:40644,35242:23713,35243:27798,35244:33659,35245:20740,35246:23627,35247:25014,35248:33222,35249:26742,35250:29281,35251:20057,35252:20474,35253:21368,35254:24681,35255:28201,35256:31311,35257:38899,35258:19979,35259:21270,35260:20206,35261:20309,35262:20285,35263:20385,35264:20339,35265:21152,35266:21487,35267:22025,35268:22799,35269:23233,35270:23478,35271:23521,35272:31185,35273:26247,35274:26524,35275:26550,35276:27468,35277:27827,35278:28779,35279:29634,35280:31117,35281:31166,35282:31292,35283:31623,35284:33457,35285:33499,35286:33540,35287:33655,35288:33775,35289:33747,35290:34662,35291:35506,35292:22057,35293:36008,35294:36838,35295:36942,35296:38686,35297:34442,35298:20420,35299:23784,35300:25105,35301:29273,35302:30011,35303:33253,35304:33469,35305:34558,35306:36032,35307:38597,35308:39187,35309:39381,35310:20171,35311:20250,35312:35299,35313:22238,35314:22602,35315:22730,35316:24315,35317:24555,35318:24618,35319:24724,35320:24674,35321:25040,35322:25106,35323:25296,35324:25913,35392:39745,35393:26214,35394:26800,35395:28023,35396:28784,35397:30028,35398:30342,35399:32117,35400:33445,35401:34809,35402:38283,35403:38542,35404:35997,35405:20977,35406:21182,35407:22806,35408:21683,35409:23475,35410:23830,35411:24936,35412:27010,35413:28079,35414:30861,35415:33995,35416:34903,35417:35442,35418:37799,35419:39608,35420:28012,35421:39336,35422:34521,35423:22435,35424:26623,35425:34510,35426:37390,35427:21123,35428:22151,35429:21508,35430:24275,35431:25313,35432:25785,35433:26684,35434:26680,35435:27579,35436:29554,35437:30906,35438:31339,35439:35226,35440:35282,35441:36203,35442:36611,35443:37101,35444:38307,35445:38548,35446:38761,35447:23398,35448:23731,35449:27005,35450:38989,35451:38990,35452:25499,35453:31520,35454:27179,35456:27263,35457:26806,35458:39949,35459:28511,35460:21106,35461:21917,35462:24688,35463:25324,35464:27963,35465:28167,35466:28369,35467:33883,35468:35088,35469:36676,35470:19988,35471:39993,35472:21494,35473:26907,35474:27194,35475:38788,35476:26666,35477:20828,35478:31427,35479:33970,35480:37340,35481:37772,35482:22107,35483:40232,35484:26658,35485:33541,35486:33841,35487:31909,35488:21e3,35489:33477,35490:29926,35491:20094,35492:20355,35493:20896,35494:23506,35495:21002,35496:21208,35497:21223,35498:24059,35499:21914,35500:22570,35501:23014,35502:23436,35503:23448,35504:23515,35505:24178,35506:24185,35507:24739,35508:24863,35509:24931,35510:25022,35511:25563,35512:25954,35513:26577,35514:26707,35515:26874,35516:27454,35517:27475,35518:27735,35519:28450,35520:28567,35521:28485,35522:29872,35523:29976,35524:30435,35525:30475,35526:31487,35527:31649,35528:31777,35529:32233,35530:32566,35531:32752,35532:32925,35533:33382,35534:33694,35535:35251,35536:35532,35537:36011,35538:36996,35539:37969,35540:38291,35541:38289,35542:38306,35543:38501,35544:38867,35545:39208,35546:33304,35547:20024,35548:21547,35549:23736,35550:24012,35551:29609,35552:30284,35553:30524,35554:23721,35555:32747,35556:36107,35557:38593,35558:38929,35559:38996,35560:39e3,35561:20225,35562:20238,35563:21361,35564:21916,35565:22120,35566:22522,35567:22855,35568:23305,35569:23492,35570:23696,35571:24076,35572:24190,35573:24524,35574:25582,35575:26426,35576:26071,35577:26082,35578:26399,35579:26827,35580:26820,35648:27231,35649:24112,35650:27589,35651:27671,35652:27773,35653:30079,35654:31048,35655:23395,35656:31232,35657:32e3,35658:24509,35659:35215,35660:35352,35661:36020,35662:36215,35663:36556,35664:36637,35665:39138,35666:39438,35667:39740,35668:20096,35669:20605,35670:20736,35671:22931,35672:23452,35673:25135,35674:25216,35675:25836,35676:27450,35677:29344,35678:30097,35679:31047,35680:32681,35681:34811,35682:35516,35683:35696,35684:25516,35685:33738,35686:38816,35687:21513,35688:21507,35689:21931,35690:26708,35691:27224,35692:35440,35693:30759,35694:26485,35695:40653,35696:21364,35697:23458,35698:33050,35699:34384,35700:36870,35701:19992,35702:20037,35703:20167,35704:20241,35705:21450,35706:21560,35707:23470,35708:24339,35709:24613,35710:25937,35712:26429,35713:27714,35714:27762,35715:27875,35716:28792,35717:29699,35718:31350,35719:31406,35720:31496,35721:32026,35722:31998,35723:32102,35724:26087,35725:29275,35726:21435,35727:23621,35728:24040,35729:25298,35730:25312,35731:25369,35732:28192,35733:34394,35734:35377,35735:36317,35736:37624,35737:28417,35738:31142,35739:39770,35740:20136,35741:20139,35742:20140,35743:20379,35744:20384,35745:20689,35746:20807,35747:31478,35748:20849,35749:20982,35750:21332,35751:21281,35752:21375,35753:21483,35754:21932,35755:22659,35756:23777,35757:24375,35758:24394,35759:24623,35760:24656,35761:24685,35762:25375,35763:25945,35764:27211,35765:27841,35766:29378,35767:29421,35768:30703,35769:33016,35770:33029,35771:33288,35772:34126,35773:37111,35774:37857,35775:38911,35776:39255,35777:39514,35778:20208,35779:20957,35780:23597,35781:26241,35782:26989,35783:23616,35784:26354,35785:26997,35786:29577,35787:26704,35788:31873,35789:20677,35790:21220,35791:22343,35792:24062,35793:37670,35794:26020,35795:27427,35796:27453,35797:29748,35798:31105,35799:31165,35800:31563,35801:32202,35802:33465,35803:33740,35804:34943,35805:35167,35806:35641,35807:36817,35808:37329,35809:21535,35810:37504,35811:20061,35812:20534,35813:21477,35814:21306,35815:29399,35816:29590,35817:30697,35818:33510,35819:36527,35820:39366,35821:39368,35822:39378,35823:20855,35824:24858,35825:34398,35826:21936,35827:31354,35828:20598,35829:23507,35830:36935,35831:38533,35832:20018,35833:27355,35834:37351,35835:23633,35836:23624,35904:25496,35905:31391,35906:27795,35907:38772,35908:36705,35909:31402,35910:29066,35911:38536,35912:31874,35913:26647,35914:32368,35915:26705,35916:37740,35917:21234,35918:21531,35919:34219,35920:35347,35921:32676,35922:36557,35923:37089,35924:21350,35925:34952,35926:31041,35927:20418,35928:20670,35929:21009,35930:20804,35931:21843,35932:22317,35933:29674,35934:22411,35935:22865,35936:24418,35937:24452,35938:24693,35939:24950,35940:24935,35941:25001,35942:25522,35943:25658,35944:25964,35945:26223,35946:26690,35947:28179,35948:30054,35949:31293,35950:31995,35951:32076,35952:32153,35953:32331,35954:32619,35955:33550,35956:33610,35957:34509,35958:35336,35959:35427,35960:35686,35961:36605,35962:38938,35963:40335,35964:33464,35965:36814,35966:39912,35968:21127,35969:25119,35970:25731,35971:28608,35972:38553,35973:26689,35974:20625,35975:27424,35976:27770,35977:28500,35978:31348,35979:32080,35980:34880,35981:35363,35982:26376,35983:20214,35984:20537,35985:20518,35986:20581,35987:20860,35988:21048,35989:21091,35990:21927,35991:22287,35992:22533,35993:23244,35994:24314,35995:25010,35996:25080,35997:25331,35998:25458,35999:26908,36e3:27177,36001:29309,36002:29356,36003:29486,36004:30740,36005:30831,36006:32121,36007:30476,36008:32937,36009:35211,36010:35609,36011:36066,36012:36562,36013:36963,36014:37749,36015:38522,36016:38997,36017:39443,36018:40568,36019:20803,36020:21407,36021:21427,36022:24187,36023:24358,36024:28187,36025:28304,36026:29572,36027:29694,36028:32067,36029:33335,36030:35328,36031:35578,36032:38480,36033:20046,36034:20491,36035:21476,36036:21628,36037:22266,36038:22993,36039:23396,36040:24049,36041:24235,36042:24359,36043:25144,36044:25925,36045:26543,36046:28246,36047:29392,36048:31946,36049:34996,36050:32929,36051:32993,36052:33776,36053:34382,36054:35463,36055:36328,36056:37431,36057:38599,36058:39015,36059:40723,36060:20116,36061:20114,36062:20237,36063:21320,36064:21577,36065:21566,36066:23087,36067:24460,36068:24481,36069:24735,36070:26791,36071:27278,36072:29786,36073:30849,36074:35486,36075:35492,36076:35703,36077:37264,36078:20062,36079:39881,36080:20132,36081:20348,36082:20399,36083:20505,36084:20502,36085:20809,36086:20844,36087:21151,36088:21177,36089:21246,36090:21402,36091:21475,36092:21521,36160:21518,36161:21897,36162:22353,36163:22434,36164:22909,36165:23380,36166:23389,36167:23439,36168:24037,36169:24039,36170:24055,36171:24184,36172:24195,36173:24218,36174:24247,36175:24344,36176:24658,36177:24908,36178:25239,36179:25304,36180:25511,36181:25915,36182:26114,36183:26179,36184:26356,36185:26477,36186:26657,36187:26775,36188:27083,36189:27743,36190:27946,36191:28009,36192:28207,36193:28317,36194:30002,36195:30343,36196:30828,36197:31295,36198:31968,36199:32005,36200:32024,36201:32094,36202:32177,36203:32789,36204:32771,36205:32943,36206:32945,36207:33108,36208:33167,36209:33322,36210:33618,36211:34892,36212:34913,36213:35611,36214:36002,36215:36092,36216:37066,36217:37237,36218:37489,36219:30783,36220:37628,36221:38308,36222:38477,36224:38917,36225:39321,36226:39640,36227:40251,36228:21083,36229:21163,36230:21495,36231:21512,36232:22741,36233:25335,36234:28640,36235:35946,36236:36703,36237:40633,36238:20811,36239:21051,36240:21578,36241:22269,36242:31296,36243:37239,36244:40288,36245:40658,36246:29508,36247:28425,36248:33136,36249:29969,36250:24573,36251:24794,36252:39592,36253:29403,36254:36796,36255:27492,36256:38915,36257:20170,36258:22256,36259:22372,36260:22718,36261:23130,36262:24680,36263:25031,36264:26127,36265:26118,36266:26681,36267:26801,36268:28151,36269:30165,36270:32058,36271:33390,36272:39746,36273:20123,36274:20304,36275:21449,36276:21766,36277:23919,36278:24038,36279:24046,36280:26619,36281:27801,36282:29811,36283:30722,36284:35408,36285:37782,36286:35039,36287:22352,36288:24231,36289:25387,36290:20661,36291:20652,36292:20877,36293:26368,36294:21705,36295:22622,36296:22971,36297:23472,36298:24425,36299:25165,36300:25505,36301:26685,36302:27507,36303:28168,36304:28797,36305:37319,36306:29312,36307:30741,36308:30758,36309:31085,36310:25998,36311:32048,36312:33756,36313:35009,36314:36617,36315:38555,36316:21092,36317:22312,36318:26448,36319:32618,36320:36001,36321:20916,36322:22338,36323:38442,36324:22586,36325:27018,36326:32948,36327:21682,36328:23822,36329:22524,36330:30869,36331:40442,36332:20316,36333:21066,36334:21643,36335:25662,36336:26152,36337:26388,36338:26613,36339:31364,36340:31574,36341:32034,36342:37679,36343:26716,36344:39853,36345:31545,36346:21273,36347:20874,36348:21047,36416:23519,36417:25334,36418:25774,36419:25830,36420:26413,36421:27578,36422:34217,36423:38609,36424:30352,36425:39894,36426:25420,36427:37638,36428:39851,36429:30399,36430:26194,36431:19977,36432:20632,36433:21442,36434:23665,36435:24808,36436:25746,36437:25955,36438:26719,36439:29158,36440:29642,36441:29987,36442:31639,36443:32386,36444:34453,36445:35715,36446:36059,36447:37240,36448:39184,36449:26028,36450:26283,36451:27531,36452:20181,36453:20180,36454:20282,36455:20351,36456:21050,36457:21496,36458:21490,36459:21987,36460:22235,36461:22763,36462:22987,36463:22985,36464:23039,36465:23376,36466:23629,36467:24066,36468:24107,36469:24535,36470:24605,36471:25351,36472:25903,36473:23388,36474:26031,36475:26045,36476:26088,36477:26525,36478:27490,36480:27515,36481:27663,36482:29509,36483:31049,36484:31169,36485:31992,36486:32025,36487:32043,36488:32930,36489:33026,36490:33267,36491:35222,36492:35422,36493:35433,36494:35430,36495:35468,36496:35566,36497:36039,36498:36060,36499:38604,36500:39164,36501:27503,36502:20107,36503:20284,36504:20365,36505:20816,36506:23383,36507:23546,36508:24904,36509:25345,36510:26178,36511:27425,36512:28363,36513:27835,36514:29246,36515:29885,36516:30164,36517:30913,36518:31034,36519:32780,36520:32819,36521:33258,36522:33940,36523:36766,36524:27728,36525:40575,36526:24335,36527:35672,36528:40235,36529:31482,36530:36600,36531:23437,36532:38635,36533:19971,36534:21489,36535:22519,36536:22833,36537:23241,36538:23460,36539:24713,36540:28287,36541:28422,36542:30142,36543:36074,36544:23455,36545:34048,36546:31712,36547:20594,36548:26612,36549:33437,36550:23649,36551:34122,36552:32286,36553:33294,36554:20889,36555:23556,36556:25448,36557:36198,36558:26012,36559:29038,36560:31038,36561:32023,36562:32773,36563:35613,36564:36554,36565:36974,36566:34503,36567:37034,36568:20511,36569:21242,36570:23610,36571:26451,36572:28796,36573:29237,36574:37196,36575:37320,36576:37675,36577:33509,36578:23490,36579:24369,36580:24825,36581:20027,36582:21462,36583:23432,36584:25163,36585:26417,36586:27530,36587:29417,36588:29664,36589:31278,36590:33131,36591:36259,36592:37202,36593:39318,36594:20754,36595:21463,36596:21610,36597:23551,36598:25480,36599:27193,36600:32172,36601:38656,36602:22234,36603:21454,36604:21608,36672:23447,36673:23601,36674:24030,36675:20462,36676:24833,36677:25342,36678:27954,36679:31168,36680:31179,36681:32066,36682:32333,36683:32722,36684:33261,36685:33311,36686:33936,36687:34886,36688:35186,36689:35728,36690:36468,36691:36655,36692:36913,36693:37195,36694:37228,36695:38598,36696:37276,36697:20160,36698:20303,36699:20805,36700:21313,36701:24467,36702:25102,36703:26580,36704:27713,36705:28171,36706:29539,36707:32294,36708:37325,36709:37507,36710:21460,36711:22809,36712:23487,36713:28113,36714:31069,36715:32302,36716:31899,36717:22654,36718:29087,36719:20986,36720:34899,36721:36848,36722:20426,36723:23803,36724:26149,36725:30636,36726:31459,36727:33308,36728:39423,36729:20934,36730:24490,36731:26092,36732:26991,36733:27529,36734:28147,36736:28310,36737:28516,36738:30462,36739:32020,36740:24033,36741:36981,36742:37255,36743:38918,36744:20966,36745:21021,36746:25152,36747:26257,36748:26329,36749:28186,36750:24246,36751:32210,36752:32626,36753:26360,36754:34223,36755:34295,36756:35576,36757:21161,36758:21465,36759:22899,36760:24207,36761:24464,36762:24661,36763:37604,36764:38500,36765:20663,36766:20767,36767:21213,36768:21280,36769:21319,36770:21484,36771:21736,36772:21830,36773:21809,36774:22039,36775:22888,36776:22974,36777:23100,36778:23477,36779:23558,36780:23567,36781:23569,36782:23578,36783:24196,36784:24202,36785:24288,36786:24432,36787:25215,36788:25220,36789:25307,36790:25484,36791:25463,36792:26119,36793:26124,36794:26157,36795:26230,36796:26494,36797:26786,36798:27167,36799:27189,36800:27836,36801:28040,36802:28169,36803:28248,36804:28988,36805:28966,36806:29031,36807:30151,36808:30465,36809:30813,36810:30977,36811:31077,36812:31216,36813:31456,36814:31505,36815:31911,36816:32057,36817:32918,36818:33750,36819:33931,36820:34121,36821:34909,36822:35059,36823:35359,36824:35388,36825:35412,36826:35443,36827:35937,36828:36062,36829:37284,36830:37478,36831:37758,36832:37912,36833:38556,36834:38808,36835:19978,36836:19976,36837:19998,36838:20055,36839:20887,36840:21104,36841:22478,36842:22580,36843:22732,36844:23330,36845:24120,36846:24773,36847:25854,36848:26465,36849:26454,36850:27972,36851:29366,36852:30067,36853:31331,36854:33976,36855:35698,36856:37304,36857:37664,36858:22065,36859:22516,36860:39166,36928:25325,36929:26893,36930:27542,36931:29165,36932:32340,36933:32887,36934:33394,36935:35302,36936:39135,36937:34645,36938:36785,36939:23611,36940:20280,36941:20449,36942:20405,36943:21767,36944:23072,36945:23517,36946:23529,36947:24515,36948:24910,36949:25391,36950:26032,36951:26187,36952:26862,36953:27035,36954:28024,36955:28145,36956:30003,36957:30137,36958:30495,36959:31070,36960:31206,36961:32051,36962:33251,36963:33455,36964:34218,36965:35242,36966:35386,36967:36523,36968:36763,36969:36914,36970:37341,36971:38663,36972:20154,36973:20161,36974:20995,36975:22645,36976:22764,36977:23563,36978:29978,36979:23613,36980:33102,36981:35338,36982:36805,36983:38499,36984:38765,36985:31525,36986:35535,36987:38920,36988:37218,36989:22259,36990:21416,36992:36887,36993:21561,36994:22402,36995:24101,36996:25512,36997:27700,36998:28810,36999:30561,37e3:31883,37001:32736,37002:34928,37003:36930,37004:37204,37005:37648,37006:37656,37007:38543,37008:29790,37009:39620,37010:23815,37011:23913,37012:25968,37013:26530,37014:36264,37015:38619,37016:25454,37017:26441,37018:26905,37019:33733,37020:38935,37021:38592,37022:35070,37023:28548,37024:25722,37025:23544,37026:19990,37027:28716,37028:30045,37029:26159,37030:20932,37031:21046,37032:21218,37033:22995,37034:24449,37035:24615,37036:25104,37037:25919,37038:25972,37039:26143,37040:26228,37041:26866,37042:26646,37043:27491,37044:28165,37045:29298,37046:29983,37047:30427,37048:31934,37049:32854,37050:22768,37051:35069,37052:35199,37053:35488,37054:35475,37055:35531,37056:36893,37057:37266,37058:38738,37059:38745,37060:25993,37061:31246,37062:33030,37063:38587,37064:24109,37065:24796,37066:25114,37067:26021,37068:26132,37069:26512,37070:30707,37071:31309,37072:31821,37073:32318,37074:33034,37075:36012,37076:36196,37077:36321,37078:36447,37079:30889,37080:20999,37081:25305,37082:25509,37083:25666,37084:25240,37085:35373,37086:31363,37087:31680,37088:35500,37089:38634,37090:32118,37091:33292,37092:34633,37093:20185,37094:20808,37095:21315,37096:21344,37097:23459,37098:23554,37099:23574,37100:24029,37101:25126,37102:25159,37103:25776,37104:26643,37105:26676,37106:27849,37107:27973,37108:27927,37109:26579,37110:28508,37111:29006,37112:29053,37113:26059,37114:31359,37115:31661,37116:32218,37184:32330,37185:32680,37186:33146,37187:33307,37188:33337,37189:34214,37190:35438,37191:36046,37192:36341,37193:36984,37194:36983,37195:37549,37196:37521,37197:38275,37198:39854,37199:21069,37200:21892,37201:28472,37202:28982,37203:20840,37204:31109,37205:32341,37206:33203,37207:31950,37208:22092,37209:22609,37210:23720,37211:25514,37212:26366,37213:26365,37214:26970,37215:29401,37216:30095,37217:30094,37218:30990,37219:31062,37220:31199,37221:31895,37222:32032,37223:32068,37224:34311,37225:35380,37226:38459,37227:36961,37228:40736,37229:20711,37230:21109,37231:21452,37232:21474,37233:20489,37234:21930,37235:22766,37236:22863,37237:29245,37238:23435,37239:23652,37240:21277,37241:24803,37242:24819,37243:25436,37244:25475,37245:25407,37246:25531,37248:25805,37249:26089,37250:26361,37251:24035,37252:27085,37253:27133,37254:28437,37255:29157,37256:20105,37257:30185,37258:30456,37259:31379,37260:31967,37261:32207,37262:32156,37263:32865,37264:33609,37265:33624,37266:33900,37267:33980,37268:34299,37269:35013,37270:36208,37271:36865,37272:36973,37273:37783,37274:38684,37275:39442,37276:20687,37277:22679,37278:24974,37279:33235,37280:34101,37281:36104,37282:36896,37283:20419,37284:20596,37285:21063,37286:21363,37287:24687,37288:25417,37289:26463,37290:28204,37291:36275,37292:36895,37293:20439,37294:23646,37295:36042,37296:26063,37297:32154,37298:21330,37299:34966,37300:20854,37301:25539,37302:23384,37303:23403,37304:23562,37305:25613,37306:26449,37307:36956,37308:20182,37309:22810,37310:22826,37311:27760,37312:35409,37313:21822,37314:22549,37315:22949,37316:24816,37317:25171,37318:26561,37319:33333,37320:26965,37321:38464,37322:39364,37323:39464,37324:20307,37325:22534,37326:23550,37327:32784,37328:23729,37329:24111,37330:24453,37331:24608,37332:24907,37333:25140,37334:26367,37335:27888,37336:28382,37337:32974,37338:33151,37339:33492,37340:34955,37341:36024,37342:36864,37343:36910,37344:38538,37345:40667,37346:39899,37347:20195,37348:21488,37349:22823,37350:31532,37351:37261,37352:38988,37353:40441,37354:28381,37355:28711,37356:21331,37357:21828,37358:23429,37359:25176,37360:25246,37361:25299,37362:27810,37363:28655,37364:29730,37365:35351,37366:37944,37367:28609,37368:35582,37369:33592,37370:20967,37371:34552,37372:21482,37440:21481,37441:20294,37442:36948,37443:36784,37444:22890,37445:33073,37446:24061,37447:31466,37448:36799,37449:26842,37450:35895,37451:29432,37452:40008,37453:27197,37454:35504,37455:20025,37456:21336,37457:22022,37458:22374,37459:25285,37460:25506,37461:26086,37462:27470,37463:28129,37464:28251,37465:28845,37466:30701,37467:31471,37468:31658,37469:32187,37470:32829,37471:32966,37472:34507,37473:35477,37474:37723,37475:22243,37476:22727,37477:24382,37478:26029,37479:26262,37480:27264,37481:27573,37482:30007,37483:35527,37484:20516,37485:30693,37486:22320,37487:24347,37488:24677,37489:26234,37490:27744,37491:30196,37492:31258,37493:32622,37494:33268,37495:34584,37496:36933,37497:39347,37498:31689,37499:30044,37500:31481,37501:31569,37502:33988,37504:36880,37505:31209,37506:31378,37507:33590,37508:23265,37509:30528,37510:20013,37511:20210,37512:23449,37513:24544,37514:25277,37515:26172,37516:26609,37517:27880,37518:34411,37519:34935,37520:35387,37521:37198,37522:37619,37523:39376,37524:27159,37525:28710,37526:29482,37527:33511,37528:33879,37529:36015,37530:19969,37531:20806,37532:20939,37533:21899,37534:23541,37535:24086,37536:24115,37537:24193,37538:24340,37539:24373,37540:24427,37541:24500,37542:25074,37543:25361,37544:26274,37545:26397,37546:28526,37547:29266,37548:30010,37549:30522,37550:32884,37551:33081,37552:33144,37553:34678,37554:35519,37555:35548,37556:36229,37557:36339,37558:37530,37559:38263,37560:38914,37561:40165,37562:21189,37563:25431,37564:30452,37565:26389,37566:27784,37567:29645,37568:36035,37569:37806,37570:38515,37571:27941,37572:22684,37573:26894,37574:27084,37575:36861,37576:37786,37577:30171,37578:36890,37579:22618,37580:26626,37581:25524,37582:27131,37583:20291,37584:28460,37585:26584,37586:36795,37587:34086,37588:32180,37589:37716,37590:26943,37591:28528,37592:22378,37593:22775,37594:23340,37595:32044,37596:29226,37597:21514,37598:37347,37599:40372,37600:20141,37601:20302,37602:20572,37603:20597,37604:21059,37605:35998,37606:21576,37607:22564,37608:23450,37609:24093,37610:24213,37611:24237,37612:24311,37613:24351,37614:24716,37615:25269,37616:25402,37617:25552,37618:26799,37619:27712,37620:30855,37621:31118,37622:31243,37623:32224,37624:33351,37625:35330,37626:35558,37627:36420,37628:36883,37696:37048,37697:37165,37698:37336,37699:40718,37700:27877,37701:25688,37702:25826,37703:25973,37704:28404,37705:30340,37706:31515,37707:36969,37708:37841,37709:28346,37710:21746,37711:24505,37712:25764,37713:36685,37714:36845,37715:37444,37716:20856,37717:22635,37718:22825,37719:23637,37720:24215,37721:28155,37722:32399,37723:29980,37724:36028,37725:36578,37726:39003,37727:28857,37728:20253,37729:27583,37730:28593,37731:3e4,37732:38651,37733:20814,37734:21520,37735:22581,37736:22615,37737:22956,37738:23648,37739:24466,37740:26007,37741:26460,37742:28193,37743:30331,37744:33759,37745:36077,37746:36884,37747:37117,37748:37709,37749:30757,37750:30778,37751:21162,37752:24230,37753:22303,37754:22900,37755:24594,37756:20498,37757:20826,37758:20908,37760:20941,37761:20992,37762:21776,37763:22612,37764:22616,37765:22871,37766:23445,37767:23798,37768:23947,37769:24764,37770:25237,37771:25645,37772:26481,37773:26691,37774:26812,37775:26847,37776:30423,37777:28120,37778:28271,37779:28059,37780:28783,37781:29128,37782:24403,37783:30168,37784:31095,37785:31561,37786:31572,37787:31570,37788:31958,37789:32113,37790:21040,37791:33891,37792:34153,37793:34276,37794:35342,37795:35588,37796:35910,37797:36367,37798:36867,37799:36879,37800:37913,37801:38518,37802:38957,37803:39472,37804:38360,37805:20685,37806:21205,37807:21516,37808:22530,37809:23566,37810:24999,37811:25758,37812:27934,37813:30643,37814:31461,37815:33012,37816:33796,37817:36947,37818:37509,37819:23776,37820:40199,37821:21311,37822:24471,37823:24499,37824:28060,37825:29305,37826:30563,37827:31167,37828:31716,37829:27602,37830:29420,37831:35501,37832:26627,37833:27233,37834:20984,37835:31361,37836:26932,37837:23626,37838:40182,37839:33515,37840:23493,37841:37193,37842:28702,37843:22136,37844:23663,37845:24775,37846:25958,37847:27788,37848:35930,37849:36929,37850:38931,37851:21585,37852:26311,37853:37389,37854:22856,37855:37027,37856:20869,37857:20045,37858:20970,37859:34201,37860:35598,37861:28760,37862:25466,37863:37707,37864:26978,37865:39348,37866:32260,37867:30071,37868:21335,37869:26976,37870:36575,37871:38627,37872:27741,37873:20108,37874:23612,37875:24336,37876:36841,37877:21250,37878:36049,37879:32905,37880:34425,37881:24319,37882:26085,37883:20083,37884:20837,37952:22914,37953:23615,37954:38894,37955:20219,37956:22922,37957:24525,37958:35469,37959:28641,37960:31152,37961:31074,37962:23527,37963:33905,37964:29483,37965:29105,37966:24180,37967:24565,37968:25467,37969:25754,37970:29123,37971:31896,37972:20035,37973:24316,37974:20043,37975:22492,37976:22178,37977:24745,37978:28611,37979:32013,37980:33021,37981:33075,37982:33215,37983:36786,37984:35223,37985:34468,37986:24052,37987:25226,37988:25773,37989:35207,37990:26487,37991:27874,37992:27966,37993:29750,37994:30772,37995:23110,37996:32629,37997:33453,37998:39340,37999:20467,38e3:24259,38001:25309,38002:25490,38003:25943,38004:26479,38005:30403,38006:29260,38007:32972,38008:32954,38009:36649,38010:37197,38011:20493,38012:22521,38013:23186,38014:26757,38016:26995,38017:29028,38018:29437,38019:36023,38020:22770,38021:36064,38022:38506,38023:36889,38024:34687,38025:31204,38026:30695,38027:33833,38028:20271,38029:21093,38030:21338,38031:25293,38032:26575,38033:27850,38034:30333,38035:31636,38036:31893,38037:33334,38038:34180,38039:36843,38040:26333,38041:28448,38042:29190,38043:32283,38044:33707,38045:39361,38046:40614,38047:20989,38048:31665,38049:30834,38050:31672,38051:32903,38052:31560,38053:27368,38054:24161,38055:32908,38056:30033,38057:30048,38058:20843,38059:37474,38060:28300,38061:30330,38062:37271,38063:39658,38064:20240,38065:32624,38066:25244,38067:31567,38068:38309,38069:40169,38070:22138,38071:22617,38072:34532,38073:38588,38074:20276,38075:21028,38076:21322,38077:21453,38078:21467,38079:24070,38080:25644,38081:26001,38082:26495,38083:27710,38084:27726,38085:29256,38086:29359,38087:29677,38088:30036,38089:32321,38090:33324,38091:34281,38092:36009,38093:31684,38094:37318,38095:29033,38096:38930,38097:39151,38098:25405,38099:26217,38100:30058,38101:30436,38102:30928,38103:34115,38104:34542,38105:21290,38106:21329,38107:21542,38108:22915,38109:24199,38110:24444,38111:24754,38112:25161,38113:25209,38114:25259,38115:26e3,38116:27604,38117:27852,38118:30130,38119:30382,38120:30865,38121:31192,38122:32203,38123:32631,38124:32933,38125:34987,38126:35513,38127:36027,38128:36991,38129:38750,38130:39131,38131:27147,38132:31800,38133:20633,38134:23614,38135:24494,38136:26503,38137:27608,38138:29749,38139:30473,38140:32654,38208:40763,38209:26570,38210:31255,38211:21305,38212:30091,38213:39661,38214:24422,38215:33181,38216:33777,38217:32920,38218:24380,38219:24517,38220:30050,38221:31558,38222:36924,38223:26727,38224:23019,38225:23195,38226:32016,38227:30334,38228:35628,38229:20469,38230:24426,38231:27161,38232:27703,38233:28418,38234:29922,38235:31080,38236:34920,38237:35413,38238:35961,38239:24287,38240:25551,38241:30149,38242:31186,38243:33495,38244:37672,38245:37618,38246:33948,38247:34541,38248:39981,38249:21697,38250:24428,38251:25996,38252:27996,38253:28693,38254:36007,38255:36051,38256:38971,38257:25935,38258:29942,38259:19981,38260:20184,38261:22496,38262:22827,38263:23142,38264:23500,38265:20904,38266:24067,38267:24220,38268:24598,38269:25206,38270:25975,38272:26023,38273:26222,38274:28014,38275:29238,38276:31526,38277:33104,38278:33178,38279:33433,38280:35676,38281:36e3,38282:36070,38283:36212,38284:38428,38285:38468,38286:20398,38287:25771,38288:27494,38289:33310,38290:33889,38291:34154,38292:37096,38293:23553,38294:26963,38295:39080,38296:33914,38297:34135,38298:20239,38299:21103,38300:24489,38301:24133,38302:26381,38303:31119,38304:33145,38305:35079,38306:35206,38307:28149,38308:24343,38309:25173,38310:27832,38311:20175,38312:29289,38313:39826,38314:20998,38315:21563,38316:22132,38317:22707,38318:24996,38319:25198,38320:28954,38321:22894,38322:31881,38323:31966,38324:32027,38325:38640,38326:25991,38327:32862,38328:19993,38329:20341,38330:20853,38331:22592,38332:24163,38333:24179,38334:24330,38335:26564,38336:20006,38337:34109,38338:38281,38339:38491,38340:31859,38341:38913,38342:20731,38343:22721,38344:30294,38345:30887,38346:21029,38347:30629,38348:34065,38349:31622,38350:20559,38351:22793,38352:29255,38353:31687,38354:32232,38355:36794,38356:36820,38357:36941,38358:20415,38359:21193,38360:23081,38361:24321,38362:38829,38363:20445,38364:33303,38365:37610,38366:22275,38367:25429,38368:27497,38369:29995,38370:35036,38371:36628,38372:31298,38373:21215,38374:22675,38375:24917,38376:25098,38377:26286,38378:27597,38379:31807,38380:33769,38381:20515,38382:20472,38383:21253,38384:21574,38385:22577,38386:22857,38387:23453,38388:23792,38389:23791,38390:23849,38391:24214,38392:25265,38393:25447,38394:25918,38395:26041,38396:26379,38464:27861,38465:27873,38466:28921,38467:30770,38468:32299,38469:32990,38470:33459,38471:33804,38472:34028,38473:34562,38474:35090,38475:35370,38476:35914,38477:37030,38478:37586,38479:39165,38480:40179,38481:40300,38482:20047,38483:20129,38484:20621,38485:21078,38486:22346,38487:22952,38488:24125,38489:24536,38490:24537,38491:25151,38492:26292,38493:26395,38494:26576,38495:26834,38496:20882,38497:32033,38498:32938,38499:33192,38500:35584,38501:35980,38502:36031,38503:37502,38504:38450,38505:21536,38506:38956,38507:21271,38508:20693,38509:21340,38510:22696,38511:25778,38512:26420,38513:29287,38514:30566,38515:31302,38516:37350,38517:21187,38518:27809,38519:27526,38520:22528,38521:24140,38522:22868,38523:26412,38524:32763,38525:20961,38526:30406,38528:25705,38529:30952,38530:39764,38531:40635,38532:22475,38533:22969,38534:26151,38535:26522,38536:27598,38537:21737,38538:27097,38539:24149,38540:33180,38541:26517,38542:39850,38543:26622,38544:40018,38545:26717,38546:20134,38547:20451,38548:21448,38549:25273,38550:26411,38551:27819,38552:36804,38553:20397,38554:32365,38555:40639,38556:19975,38557:24930,38558:28288,38559:28459,38560:34067,38561:21619,38562:26410,38563:39749,38564:24051,38565:31637,38566:23724,38567:23494,38568:34588,38569:28234,38570:34001,38571:31252,38572:33032,38573:22937,38574:31885,38575:27665,38576:30496,38577:21209,38578:22818,38579:28961,38580:29279,38581:30683,38582:38695,38583:40289,38584:26891,38585:23167,38586:23064,38587:20901,38588:21517,38589:21629,38590:26126,38591:30431,38592:36855,38593:37528,38594:40180,38595:23018,38596:29277,38597:28357,38598:20813,38599:26825,38600:32191,38601:32236,38602:38754,38603:40634,38604:25720,38605:27169,38606:33538,38607:22916,38608:23391,38609:27611,38610:29467,38611:30450,38612:32178,38613:32791,38614:33945,38615:20786,38616:26408,38617:40665,38618:30446,38619:26466,38620:21247,38621:39173,38622:23588,38623:25147,38624:31870,38625:36016,38626:21839,38627:24758,38628:32011,38629:38272,38630:21249,38631:20063,38632:20918,38633:22812,38634:29242,38635:32822,38636:37326,38637:24357,38638:30690,38639:21380,38640:24441,38641:32004,38642:34220,38643:35379,38644:36493,38645:38742,38646:26611,38647:34222,38648:37971,38649:24841,38650:24840,38651:27833,38652:30290,38720:35565,38721:36664,38722:21807,38723:20305,38724:20778,38725:21191,38726:21451,38727:23461,38728:24189,38729:24736,38730:24962,38731:25558,38732:26377,38733:26586,38734:28263,38735:28044,38736:29494,38737:29495,38738:30001,38739:31056,38740:35029,38741:35480,38742:36938,38743:37009,38744:37109,38745:38596,38746:34701,38747:22805,38748:20104,38749:20313,38750:19982,38751:35465,38752:36671,38753:38928,38754:20653,38755:24188,38756:22934,38757:23481,38758:24248,38759:25562,38760:25594,38761:25793,38762:26332,38763:26954,38764:27096,38765:27915,38766:28342,38767:29076,38768:29992,38769:31407,38770:32650,38771:32768,38772:33865,38773:33993,38774:35201,38775:35617,38776:36362,38777:36965,38778:38525,38779:39178,38780:24958,38781:25233,38782:27442,38784:27779,38785:28020,38786:32716,38787:32764,38788:28096,38789:32645,38790:34746,38791:35064,38792:26469,38793:33713,38794:38972,38795:38647,38796:27931,38797:32097,38798:33853,38799:37226,38800:20081,38801:21365,38802:23888,38803:27396,38804:28651,38805:34253,38806:34349,38807:35239,38808:21033,38809:21519,38810:23653,38811:26446,38812:26792,38813:29702,38814:29827,38815:30178,38816:35023,38817:35041,38818:37324,38819:38626,38820:38520,38821:24459,38822:29575,38823:31435,38824:33870,38825:25504,38826:30053,38827:21129,38828:27969,38829:28316,38830:29705,38831:30041,38832:30827,38833:31890,38834:38534,38835:31452,38836:40845,38837:20406,38838:24942,38839:26053,38840:34396,38841:20102,38842:20142,38843:20698,38844:20001,38845:20940,38846:23534,38847:26009,38848:26753,38849:28092,38850:29471,38851:30274,38852:30637,38853:31260,38854:31975,38855:33391,38856:35538,38857:36988,38858:37327,38859:38517,38860:38936,38861:21147,38862:32209,38863:20523,38864:21400,38865:26519,38866:28107,38867:29136,38868:29747,38869:33256,38870:36650,38871:38563,38872:40023,38873:40607,38874:29792,38875:22593,38876:28057,38877:32047,38878:39006,38879:20196,38880:20278,38881:20363,38882:20919,38883:21169,38884:23994,38885:24604,38886:29618,38887:31036,38888:33491,38889:37428,38890:38583,38891:38646,38892:38666,38893:40599,38894:40802,38895:26278,38896:27508,38897:21015,38898:21155,38899:28872,38900:35010,38901:24265,38902:24651,38903:24976,38904:28451,38905:29001,38906:31806,38907:32244,38908:32879,38976:34030,38977:36899,38978:37676,38979:21570,38980:39791,38981:27347,38982:28809,38983:36034,38984:36335,38985:38706,38986:21172,38987:23105,38988:24266,38989:24324,38990:26391,38991:27004,38992:27028,38993:28010,38994:28431,38995:29282,38996:29436,38997:31725,38998:32769,38999:32894,39e3:34635,39001:37070,39002:20845,39003:40595,39004:31108,39005:32907,39006:37682,39007:35542,39008:20525,39009:21644,39010:35441,39011:27498,39012:36036,39013:33031,39014:24785,39015:26528,39016:40434,39017:20121,39018:20120,39019:39952,39020:35435,39021:34241,39022:34152,39023:26880,39024:28286,39025:30871,39026:33109,39071:24332,39072:19984,39073:19989,39074:20010,39075:20017,39076:20022,39077:20028,39078:20031,39079:20034,39080:20054,39081:20056,39082:20098,39083:20101,39084:35947,39085:20106,39086:33298,39087:24333,39088:20110,39089:20126,39090:20127,39091:20128,39092:20130,39093:20144,39094:20147,39095:20150,39096:20174,39097:20173,39098:20164,39099:20166,39100:20162,39101:20183,39102:20190,39103:20205,39104:20191,39105:20215,39106:20233,39107:20314,39108:20272,39109:20315,39110:20317,39111:20311,39112:20295,39113:20342,39114:20360,39115:20367,39116:20376,39117:20347,39118:20329,39119:20336,39120:20369,39121:20335,39122:20358,39123:20374,39124:20760,39125:20436,39126:20447,39127:20430,39128:20440,39129:20443,39130:20433,39131:20442,39132:20432,39133:20452,39134:20453,39135:20506,39136:20520,39137:20500,39138:20522,39139:20517,39140:20485,39141:20252,39142:20470,39143:20513,39144:20521,39145:20524,39146:20478,39147:20463,39148:20497,39149:20486,39150:20547,39151:20551,39152:26371,39153:20565,39154:20560,39155:20552,39156:20570,39157:20566,39158:20588,39159:20600,39160:20608,39161:20634,39162:20613,39163:20660,39164:20658,39232:20681,39233:20682,39234:20659,39235:20674,39236:20694,39237:20702,39238:20709,39239:20717,39240:20707,39241:20718,39242:20729,39243:20725,39244:20745,39245:20737,39246:20738,39247:20758,39248:20757,39249:20756,39250:20762,39251:20769,39252:20794,39253:20791,39254:20796,39255:20795,39256:20799,39257:20800,39258:20818,39259:20812,39260:20820,39261:20834,39262:31480,39263:20841,39264:20842,39265:20846,39266:20864,39267:20866,39268:22232,39269:20876,39270:20873,39271:20879,39272:20881,39273:20883,39274:20885,39275:20886,39276:20900,39277:20902,39278:20898,39279:20905,39280:20906,39281:20907,39282:20915,39283:20913,39284:20914,39285:20912,39286:20917,39287:20925,39288:20933,39289:20937,39290:20955,39291:20960,39292:34389,39293:20969,39294:20973,39296:20976,39297:20981,39298:20990,39299:20996,39300:21003,39301:21012,39302:21006,39303:21031,39304:21034,39305:21038,39306:21043,39307:21049,39308:21071,39309:21060,39310:21067,39311:21068,39312:21086,39313:21076,39314:21098,39315:21108,39316:21097,39317:21107,39318:21119,39319:21117,39320:21133,39321:21140,39322:21138,39323:21105,39324:21128,39325:21137,39326:36776,39327:36775,39328:21164,39329:21165,39330:21180,39331:21173,39332:21185,39333:21197,39334:21207,39335:21214,39336:21219,39337:21222,39338:39149,39339:21216,39340:21235,39341:21237,39342:21240,39343:21241,39344:21254,39345:21256,39346:30008,39347:21261,39348:21264,39349:21263,39350:21269,39351:21274,39352:21283,39353:21295,39354:21297,39355:21299,39356:21304,39357:21312,39358:21318,39359:21317,39360:19991,39361:21321,39362:21325,39363:20950,39364:21342,39365:21353,39366:21358,39367:22808,39368:21371,39369:21367,39370:21378,39371:21398,39372:21408,39373:21414,39374:21413,39375:21422,39376:21424,39377:21430,39378:21443,39379:31762,39380:38617,39381:21471,39382:26364,39383:29166,39384:21486,39385:21480,39386:21485,39387:21498,39388:21505,39389:21565,39390:21568,39391:21548,39392:21549,39393:21564,39394:21550,39395:21558,39396:21545,39397:21533,39398:21582,39399:21647,39400:21621,39401:21646,39402:21599,39403:21617,39404:21623,39405:21616,39406:21650,39407:21627,39408:21632,39409:21622,39410:21636,39411:21648,39412:21638,39413:21703,39414:21666,39415:21688,39416:21669,39417:21676,39418:21700,39419:21704,39420:21672,39488:21675,39489:21698,39490:21668,39491:21694,39492:21692,39493:21720,39494:21733,39495:21734,39496:21775,39497:21780,39498:21757,39499:21742,39500:21741,39501:21754,39502:21730,39503:21817,39504:21824,39505:21859,39506:21836,39507:21806,39508:21852,39509:21829,39510:21846,39511:21847,39512:21816,39513:21811,39514:21853,39515:21913,39516:21888,39517:21679,39518:21898,39519:21919,39520:21883,39521:21886,39522:21912,39523:21918,39524:21934,39525:21884,39526:21891,39527:21929,39528:21895,39529:21928,39530:21978,39531:21957,39532:21983,39533:21956,39534:21980,39535:21988,39536:21972,39537:22036,39538:22007,39539:22038,39540:22014,39541:22013,39542:22043,39543:22009,39544:22094,39545:22096,39546:29151,39547:22068,39548:22070,39549:22066,39550:22072,39552:22123,39553:22116,39554:22063,39555:22124,39556:22122,39557:22150,39558:22144,39559:22154,39560:22176,39561:22164,39562:22159,39563:22181,39564:22190,39565:22198,39566:22196,39567:22210,39568:22204,39569:22209,39570:22211,39571:22208,39572:22216,39573:22222,39574:22225,39575:22227,39576:22231,39577:22254,39578:22265,39579:22272,39580:22271,39581:22276,39582:22281,39583:22280,39584:22283,39585:22285,39586:22291,39587:22296,39588:22294,39589:21959,39590:22300,39591:22310,39592:22327,39593:22328,39594:22350,39595:22331,39596:22336,39597:22351,39598:22377,39599:22464,39600:22408,39601:22369,39602:22399,39603:22409,39604:22419,39605:22432,39606:22451,39607:22436,39608:22442,39609:22448,39610:22467,39611:22470,39612:22484,39613:22482,39614:22483,39615:22538,39616:22486,39617:22499,39618:22539,39619:22553,39620:22557,39621:22642,39622:22561,39623:22626,39624:22603,39625:22640,39626:27584,39627:22610,39628:22589,39629:22649,39630:22661,39631:22713,39632:22687,39633:22699,39634:22714,39635:22750,39636:22715,39637:22712,39638:22702,39639:22725,39640:22739,39641:22737,39642:22743,39643:22745,39644:22744,39645:22757,39646:22748,39647:22756,39648:22751,39649:22767,39650:22778,39651:22777,39652:22779,39653:22780,39654:22781,39655:22786,39656:22794,39657:22800,39658:22811,39659:26790,39660:22821,39661:22828,39662:22829,39663:22834,39664:22840,39665:22846,39666:31442,39667:22869,39668:22864,39669:22862,39670:22874,39671:22872,39672:22882,39673:22880,39674:22887,39675:22892,39676:22889,39744:22904,39745:22913,39746:22941,39747:20318,39748:20395,39749:22947,39750:22962,39751:22982,39752:23016,39753:23004,39754:22925,39755:23001,39756:23002,39757:23077,39758:23071,39759:23057,39760:23068,39761:23049,39762:23066,39763:23104,39764:23148,39765:23113,39766:23093,39767:23094,39768:23138,39769:23146,39770:23194,39771:23228,39772:23230,39773:23243,39774:23234,39775:23229,39776:23267,39777:23255,39778:23270,39779:23273,39780:23254,39781:23290,39782:23291,39783:23308,39784:23307,39785:23318,39786:23346,39787:23248,39788:23338,39789:23350,39790:23358,39791:23363,39792:23365,39793:23360,39794:23377,39795:23381,39796:23386,39797:23387,39798:23397,39799:23401,39800:23408,39801:23411,39802:23413,39803:23416,39804:25992,39805:23418,39806:23424,39808:23427,39809:23462,39810:23480,39811:23491,39812:23495,39813:23497,39814:23508,39815:23504,39816:23524,39817:23526,39818:23522,39819:23518,39820:23525,39821:23531,39822:23536,39823:23542,39824:23539,39825:23557,39826:23559,39827:23560,39828:23565,39829:23571,39830:23584,39831:23586,39832:23592,39833:23608,39834:23609,39835:23617,39836:23622,39837:23630,39838:23635,39839:23632,39840:23631,39841:23409,39842:23660,39843:23662,39844:20066,39845:23670,39846:23673,39847:23692,39848:23697,39849:23700,39850:22939,39851:23723,39852:23739,39853:23734,39854:23740,39855:23735,39856:23749,39857:23742,39858:23751,39859:23769,39860:23785,39861:23805,39862:23802,39863:23789,39864:23948,39865:23786,39866:23819,39867:23829,39868:23831,39869:23900,39870:23839,39871:23835,39872:23825,39873:23828,39874:23842,39875:23834,39876:23833,39877:23832,39878:23884,39879:23890,39880:23886,39881:23883,39882:23916,39883:23923,39884:23926,39885:23943,39886:23940,39887:23938,39888:23970,39889:23965,39890:23980,39891:23982,39892:23997,39893:23952,39894:23991,39895:23996,39896:24009,39897:24013,39898:24019,39899:24018,39900:24022,39901:24027,39902:24043,39903:24050,39904:24053,39905:24075,39906:24090,39907:24089,39908:24081,39909:24091,39910:24118,39911:24119,39912:24132,39913:24131,39914:24128,39915:24142,39916:24151,39917:24148,39918:24159,39919:24162,39920:24164,39921:24135,39922:24181,39923:24182,39924:24186,39925:40636,39926:24191,39927:24224,39928:24257,39929:24258,39930:24264,39931:24272,39932:24271,4e4:24278,40001:24291,40002:24285,40003:24282,40004:24283,40005:24290,40006:24289,40007:24296,40008:24297,40009:24300,40010:24305,40011:24307,40012:24304,40013:24308,40014:24312,40015:24318,40016:24323,40017:24329,40018:24413,40019:24412,40020:24331,40021:24337,40022:24342,40023:24361,40024:24365,40025:24376,40026:24385,40027:24392,40028:24396,40029:24398,40030:24367,40031:24401,40032:24406,40033:24407,40034:24409,40035:24417,40036:24429,40037:24435,40038:24439,40039:24451,40040:24450,40041:24447,40042:24458,40043:24456,40044:24465,40045:24455,40046:24478,40047:24473,40048:24472,40049:24480,40050:24488,40051:24493,40052:24508,40053:24534,40054:24571,40055:24548,40056:24568,40057:24561,40058:24541,40059:24755,40060:24575,40061:24609,40062:24672,40064:24601,40065:24592,40066:24617,40067:24590,40068:24625,40069:24603,40070:24597,40071:24619,40072:24614,40073:24591,40074:24634,40075:24666,40076:24641,40077:24682,40078:24695,40079:24671,40080:24650,40081:24646,40082:24653,40083:24675,40084:24643,40085:24676,40086:24642,40087:24684,40088:24683,40089:24665,40090:24705,40091:24717,40092:24807,40093:24707,40094:24730,40095:24708,40096:24731,40097:24726,40098:24727,40099:24722,40100:24743,40101:24715,40102:24801,40103:24760,40104:24800,40105:24787,40106:24756,40107:24560,40108:24765,40109:24774,40110:24757,40111:24792,40112:24909,40113:24853,40114:24838,40115:24822,40116:24823,40117:24832,40118:24820,40119:24826,40120:24835,40121:24865,40122:24827,40123:24817,40124:24845,40125:24846,40126:24903,40127:24894,40128:24872,40129:24871,40130:24906,40131:24895,40132:24892,40133:24876,40134:24884,40135:24893,40136:24898,40137:24900,40138:24947,40139:24951,40140:24920,40141:24921,40142:24922,40143:24939,40144:24948,40145:24943,40146:24933,40147:24945,40148:24927,40149:24925,40150:24915,40151:24949,40152:24985,40153:24982,40154:24967,40155:25004,40156:24980,40157:24986,40158:24970,40159:24977,40160:25003,40161:25006,40162:25036,40163:25034,40164:25033,40165:25079,40166:25032,40167:25027,40168:25030,40169:25018,40170:25035,40171:32633,40172:25037,40173:25062,40174:25059,40175:25078,40176:25082,40177:25076,40178:25087,40179:25085,40180:25084,40181:25086,40182:25088,40183:25096,40184:25097,40185:25101,40186:25100,40187:25108,40188:25115,40256:25118,40257:25121,40258:25130,40259:25134,40260:25136,40261:25138,40262:25139,40263:25153,40264:25166,40265:25182,40266:25187,40267:25179,40268:25184,40269:25192,40270:25212,40271:25218,40272:25225,40273:25214,40274:25234,40275:25235,40276:25238,40277:25300,40278:25219,40279:25236,40280:25303,40281:25297,40282:25275,40283:25295,40284:25343,40285:25286,40286:25812,40287:25288,40288:25308,40289:25292,40290:25290,40291:25282,40292:25287,40293:25243,40294:25289,40295:25356,40296:25326,40297:25329,40298:25383,40299:25346,40300:25352,40301:25327,40302:25333,40303:25424,40304:25406,40305:25421,40306:25628,40307:25423,40308:25494,40309:25486,40310:25472,40311:25515,40312:25462,40313:25507,40314:25487,40315:25481,40316:25503,40317:25525,40318:25451,40320:25449,40321:25534,40322:25577,40323:25536,40324:25542,40325:25571,40326:25545,40327:25554,40328:25590,40329:25540,40330:25622,40331:25652,40332:25606,40333:25619,40334:25638,40335:25654,40336:25885,40337:25623,40338:25640,40339:25615,40340:25703,40341:25711,40342:25718,40343:25678,40344:25898,40345:25749,40346:25747,40347:25765,40348:25769,40349:25736,40350:25788,40351:25818,40352:25810,40353:25797,40354:25799,40355:25787,40356:25816,40357:25794,40358:25841,40359:25831,40360:33289,40361:25824,40362:25825,40363:25260,40364:25827,40365:25839,40366:25900,40367:25846,40368:25844,40369:25842,40370:25850,40371:25856,40372:25853,40373:25880,40374:25884,40375:25861,40376:25892,40377:25891,40378:25899,40379:25908,40380:25909,40381:25911,40382:25910,40383:25912,40384:30027,40385:25928,40386:25942,40387:25941,40388:25933,40389:25944,40390:25950,40391:25949,40392:25970,40393:25976,40394:25986,40395:25987,40396:35722,40397:26011,40398:26015,40399:26027,40400:26039,40401:26051,40402:26054,40403:26049,40404:26052,40405:26060,40406:26066,40407:26075,40408:26073,40409:26080,40410:26081,40411:26097,40412:26482,40413:26122,40414:26115,40415:26107,40416:26483,40417:26165,40418:26166,40419:26164,40420:26140,40421:26191,40422:26180,40423:26185,40424:26177,40425:26206,40426:26205,40427:26212,40428:26215,40429:26216,40430:26207,40431:26210,40432:26224,40433:26243,40434:26248,40435:26254,40436:26249,40437:26244,40438:26264,40439:26269,40440:26305,40441:26297,40442:26313,40443:26302,40444:26300,40512:26308,40513:26296,40514:26326,40515:26330,40516:26336,40517:26175,40518:26342,40519:26345,40520:26352,40521:26357,40522:26359,40523:26383,40524:26390,40525:26398,40526:26406,40527:26407,40528:38712,40529:26414,40530:26431,40531:26422,40532:26433,40533:26424,40534:26423,40535:26438,40536:26462,40537:26464,40538:26457,40539:26467,40540:26468,40541:26505,40542:26480,40543:26537,40544:26492,40545:26474,40546:26508,40547:26507,40548:26534,40549:26529,40550:26501,40551:26551,40552:26607,40553:26548,40554:26604,40555:26547,40556:26601,40557:26552,40558:26596,40559:26590,40560:26589,40561:26594,40562:26606,40563:26553,40564:26574,40565:26566,40566:26599,40567:27292,40568:26654,40569:26694,40570:26665,40571:26688,40572:26701,40573:26674,40574:26702,40576:26803,40577:26667,40578:26713,40579:26723,40580:26743,40581:26751,40582:26783,40583:26767,40584:26797,40585:26772,40586:26781,40587:26779,40588:26755,40589:27310,40590:26809,40591:26740,40592:26805,40593:26784,40594:26810,40595:26895,40596:26765,40597:26750,40598:26881,40599:26826,40600:26888,40601:26840,40602:26914,40603:26918,40604:26849,40605:26892,40606:26829,40607:26836,40608:26855,40609:26837,40610:26934,40611:26898,40612:26884,40613:26839,40614:26851,40615:26917,40616:26873,40617:26848,40618:26863,40619:26920,40620:26922,40621:26906,40622:26915,40623:26913,40624:26822,40625:27001,40626:26999,40627:26972,40628:27e3,40629:26987,40630:26964,40631:27006,40632:26990,40633:26937,40634:26996,40635:26941,40636:26969,40637:26928,40638:26977,40639:26974,40640:26973,40641:27009,40642:26986,40643:27058,40644:27054,40645:27088,40646:27071,40647:27073,40648:27091,40649:27070,40650:27086,40651:23528,40652:27082,40653:27101,40654:27067,40655:27075,40656:27047,40657:27182,40658:27025,40659:27040,40660:27036,40661:27029,40662:27060,40663:27102,40664:27112,40665:27138,40666:27163,40667:27135,40668:27402,40669:27129,40670:27122,40671:27111,40672:27141,40673:27057,40674:27166,40675:27117,40676:27156,40677:27115,40678:27146,40679:27154,40680:27329,40681:27171,40682:27155,40683:27204,40684:27148,40685:27250,40686:27190,40687:27256,40688:27207,40689:27234,40690:27225,40691:27238,40692:27208,40693:27192,40694:27170,40695:27280,40696:27277,40697:27296,40698:27268,40699:27298,40700:27299,40768:27287,40769:34327,40770:27323,40771:27331,40772:27330,40773:27320,40774:27315,40775:27308,40776:27358,40777:27345,40778:27359,40779:27306,40780:27354,40781:27370,40782:27387,40783:27397,40784:34326,40785:27386,40786:27410,40787:27414,40788:39729,40789:27423,40790:27448,40791:27447,40792:30428,40793:27449,40794:39150,40795:27463,40796:27459,40797:27465,40798:27472,40799:27481,40800:27476,40801:27483,40802:27487,40803:27489,40804:27512,40805:27513,40806:27519,40807:27520,40808:27524,40809:27523,40810:27533,40811:27544,40812:27541,40813:27550,40814:27556,40815:27562,40816:27563,40817:27567,40818:27570,40819:27569,40820:27571,40821:27575,40822:27580,40823:27590,40824:27595,40825:27603,40826:27615,40827:27628,40828:27627,40829:27635,40830:27631,40832:40638,40833:27656,40834:27667,40835:27668,40836:27675,40837:27684,40838:27683,40839:27742,40840:27733,40841:27746,40842:27754,40843:27778,40844:27789,40845:27802,40846:27777,40847:27803,40848:27774,40849:27752,40850:27763,40851:27794,40852:27792,40853:27844,40854:27889,40855:27859,40856:27837,40857:27863,40858:27845,40859:27869,40860:27822,40861:27825,40862:27838,40863:27834,40864:27867,40865:27887,40866:27865,40867:27882,40868:27935,40869:34893,40870:27958,40871:27947,40872:27965,40873:27960,40874:27929,40875:27957,40876:27955,40877:27922,40878:27916,40879:28003,40880:28051,40881:28004,40882:27994,40883:28025,40884:27993,40885:28046,40886:28053,40887:28644,40888:28037,40889:28153,40890:28181,40891:28170,40892:28085,40893:28103,40894:28134,40895:28088,40896:28102,40897:28140,40898:28126,40899:28108,40900:28136,40901:28114,40902:28101,40903:28154,40904:28121,40905:28132,40906:28117,40907:28138,40908:28142,40909:28205,40910:28270,40911:28206,40912:28185,40913:28274,40914:28255,40915:28222,40916:28195,40917:28267,40918:28203,40919:28278,40920:28237,40921:28191,40922:28227,40923:28218,40924:28238,40925:28196,40926:28415,40927:28189,40928:28216,40929:28290,40930:28330,40931:28312,40932:28361,40933:28343,40934:28371,40935:28349,40936:28335,40937:28356,40938:28338,40939:28372,40940:28373,40941:28303,40942:28325,40943:28354,40944:28319,40945:28481,40946:28433,40947:28748,40948:28396,40949:28408,40950:28414,40951:28479,40952:28402,40953:28465,40954:28399,40955:28466,40956:28364,161:65377,162:65378,163:65379,164:65380,165:65381,166:65382,167:65383,168:65384,169:65385,170:65386,171:65387,172:65388,173:65389,174:65390,175:65391,176:65392,177:65393,178:65394,179:65395,180:65396,181:65397,182:65398,183:65399,184:65400,185:65401,186:65402,187:65403,188:65404,189:65405,190:65406,191:65407,192:65408,193:65409,194:65410,195:65411,196:65412,197:65413,198:65414,199:65415,200:65416,201:65417,202:65418,203:65419,204:65420,205:65421,206:65422,207:65423,208:65424,209:65425,210:65426,211:65427,212:65428,213:65429,214:65430,215:65431,216:65432,217:65433,218:65434,219:65435,220:65436,221:65437,222:65438,223:65439,57408:28478,57409:28435,57410:28407,57411:28550,57412:28538,57413:28536,57414:28545,57415:28544,57416:28527,57417:28507,57418:28659,57419:28525,57420:28546,57421:28540,57422:28504,57423:28558,57424:28561,57425:28610,57426:28518,57427:28595,57428:28579,57429:28577,57430:28580,57431:28601,57432:28614,57433:28586,57434:28639,57435:28629,57436:28652,57437:28628,57438:28632,57439:28657,57440:28654,57441:28635,57442:28681,57443:28683,57444:28666,57445:28689,57446:28673,57447:28687,57448:28670,57449:28699,57450:28698,57451:28532,57452:28701,57453:28696,57454:28703,57455:28720,57456:28734,57457:28722,57458:28753,57459:28771,57460:28825,57461:28818,57462:28847,57463:28913,57464:28844,57465:28856,57466:28851,57467:28846,57468:28895,57469:28875,57470:28893,57472:28889,57473:28937,57474:28925,57475:28956,57476:28953,57477:29029,57478:29013,57479:29064,57480:29030,57481:29026,57482:29004,57483:29014,57484:29036,57485:29071,57486:29179,57487:29060,57488:29077,57489:29096,57490:29100,57491:29143,57492:29113,57493:29118,57494:29138,57495:29129,57496:29140,57497:29134,57498:29152,57499:29164,57500:29159,57501:29173,57502:29180,57503:29177,57504:29183,57505:29197,57506:29200,57507:29211,57508:29224,57509:29229,57510:29228,57511:29232,57512:29234,57513:29243,57514:29244,57515:29247,57516:29248,57517:29254,57518:29259,57519:29272,57520:29300,57521:29310,57522:29314,57523:29313,57524:29319,57525:29330,57526:29334,57527:29346,57528:29351,57529:29369,57530:29362,57531:29379,57532:29382,57533:29380,57534:29390,57535:29394,57536:29410,57537:29408,57538:29409,57539:29433,57540:29431,57541:20495,57542:29463,57543:29450,57544:29468,57545:29462,57546:29469,57547:29492,57548:29487,57549:29481,57550:29477,57551:29502,57552:29518,57553:29519,57554:40664,57555:29527,57556:29546,57557:29544,57558:29552,57559:29560,57560:29557,57561:29563,57562:29562,57563:29640,57564:29619,57565:29646,57566:29627,57567:29632,57568:29669,57569:29678,57570:29662,57571:29858,57572:29701,57573:29807,57574:29733,57575:29688,57576:29746,57577:29754,57578:29781,57579:29759,57580:29791,57581:29785,57582:29761,57583:29788,57584:29801,57585:29808,57586:29795,57587:29802,57588:29814,57589:29822,57590:29835,57591:29854,57592:29863,57593:29898,57594:29903,57595:29908,57596:29681,57664:29920,57665:29923,57666:29927,57667:29929,57668:29934,57669:29938,57670:29936,57671:29937,57672:29944,57673:29943,57674:29956,57675:29955,57676:29957,57677:29964,57678:29966,57679:29965,57680:29973,57681:29971,57682:29982,57683:29990,57684:29996,57685:30012,57686:30020,57687:30029,57688:30026,57689:30025,57690:30043,57691:30022,57692:30042,57693:30057,57694:30052,57695:30055,57696:30059,57697:30061,57698:30072,57699:30070,57700:30086,57701:30087,57702:30068,57703:30090,57704:30089,57705:30082,57706:30100,57707:30106,57708:30109,57709:30117,57710:30115,57711:30146,57712:30131,57713:30147,57714:30133,57715:30141,57716:30136,57717:30140,57718:30129,57719:30157,57720:30154,57721:30162,57722:30169,57723:30179,57724:30174,57725:30206,57726:30207,57728:30204,57729:30209,57730:30192,57731:30202,57732:30194,57733:30195,57734:30219,57735:30221,57736:30217,57737:30239,57738:30247,57739:30240,57740:30241,57741:30242,57742:30244,57743:30260,57744:30256,57745:30267,57746:30279,57747:30280,57748:30278,57749:30300,57750:30296,57751:30305,57752:30306,57753:30312,57754:30313,57755:30314,57756:30311,57757:30316,57758:30320,57759:30322,57760:30326,57761:30328,57762:30332,57763:30336,57764:30339,57765:30344,57766:30347,57767:30350,57768:30358,57769:30355,57770:30361,57771:30362,57772:30384,57773:30388,57774:30392,57775:30393,57776:30394,57777:30402,57778:30413,57779:30422,57780:30418,57781:30430,57782:30433,57783:30437,57784:30439,57785:30442,57786:34351,57787:30459,57788:30472,57789:30471,57790:30468,57791:30505,57792:30500,57793:30494,57794:30501,57795:30502,57796:30491,57797:30519,57798:30520,57799:30535,57800:30554,57801:30568,57802:30571,57803:30555,57804:30565,57805:30591,57806:30590,57807:30585,57808:30606,57809:30603,57810:30609,57811:30624,57812:30622,57813:30640,57814:30646,57815:30649,57816:30655,57817:30652,57818:30653,57819:30651,57820:30663,57821:30669,57822:30679,57823:30682,57824:30684,57825:30691,57826:30702,57827:30716,57828:30732,57829:30738,57830:31014,57831:30752,57832:31018,57833:30789,57834:30862,57835:30836,57836:30854,57837:30844,57838:30874,57839:30860,57840:30883,57841:30901,57842:30890,57843:30895,57844:30929,57845:30918,57846:30923,57847:30932,57848:30910,57849:30908,57850:30917,57851:30922,57852:30956,57920:30951,57921:30938,57922:30973,57923:30964,57924:30983,57925:30994,57926:30993,57927:31001,57928:31020,57929:31019,57930:31040,57931:31072,57932:31063,57933:31071,57934:31066,57935:31061,57936:31059,57937:31098,57938:31103,57939:31114,57940:31133,57941:31143,57942:40779,57943:31146,57944:31150,57945:31155,57946:31161,57947:31162,57948:31177,57949:31189,57950:31207,57951:31212,57952:31201,57953:31203,57954:31240,57955:31245,57956:31256,57957:31257,57958:31264,57959:31263,57960:31104,57961:31281,57962:31291,57963:31294,57964:31287,57965:31299,57966:31319,57967:31305,57968:31329,57969:31330,57970:31337,57971:40861,57972:31344,57973:31353,57974:31357,57975:31368,57976:31383,57977:31381,57978:31384,57979:31382,57980:31401,57981:31432,57982:31408,57984:31414,57985:31429,57986:31428,57987:31423,57988:36995,57989:31431,57990:31434,57991:31437,57992:31439,57993:31445,57994:31443,57995:31449,57996:31450,57997:31453,57998:31457,57999:31458,58e3:31462,58001:31469,58002:31472,58003:31490,58004:31503,58005:31498,58006:31494,58007:31539,58008:31512,58009:31513,58010:31518,58011:31541,58012:31528,58013:31542,58014:31568,58015:31610,58016:31492,58017:31565,58018:31499,58019:31564,58020:31557,58021:31605,58022:31589,58023:31604,58024:31591,58025:31600,58026:31601,58027:31596,58028:31598,58029:31645,58030:31640,58031:31647,58032:31629,58033:31644,58034:31642,58035:31627,58036:31634,58037:31631,58038:31581,58039:31641,58040:31691,58041:31681,58042:31692,58043:31695,58044:31668,58045:31686,58046:31709,58047:31721,58048:31761,58049:31764,58050:31718,58051:31717,58052:31840,58053:31744,58054:31751,58055:31763,58056:31731,58057:31735,58058:31767,58059:31757,58060:31734,58061:31779,58062:31783,58063:31786,58064:31775,58065:31799,58066:31787,58067:31805,58068:31820,58069:31811,58070:31828,58071:31823,58072:31808,58073:31824,58074:31832,58075:31839,58076:31844,58077:31830,58078:31845,58079:31852,58080:31861,58081:31875,58082:31888,58083:31908,58084:31917,58085:31906,58086:31915,58087:31905,58088:31912,58089:31923,58090:31922,58091:31921,58092:31918,58093:31929,58094:31933,58095:31936,58096:31941,58097:31938,58098:31960,58099:31954,58100:31964,58101:31970,58102:39739,58103:31983,58104:31986,58105:31988,58106:31990,58107:31994,58108:32006,58176:32002,58177:32028,58178:32021,58179:32010,58180:32069,58181:32075,58182:32046,58183:32050,58184:32063,58185:32053,58186:32070,58187:32115,58188:32086,58189:32078,58190:32114,58191:32104,58192:32110,58193:32079,58194:32099,58195:32147,58196:32137,58197:32091,58198:32143,58199:32125,58200:32155,58201:32186,58202:32174,58203:32163,58204:32181,58205:32199,58206:32189,58207:32171,58208:32317,58209:32162,58210:32175,58211:32220,58212:32184,58213:32159,58214:32176,58215:32216,58216:32221,58217:32228,58218:32222,58219:32251,58220:32242,58221:32225,58222:32261,58223:32266,58224:32291,58225:32289,58226:32274,58227:32305,58228:32287,58229:32265,58230:32267,58231:32290,58232:32326,58233:32358,58234:32315,58235:32309,58236:32313,58237:32323,58238:32311,58240:32306,58241:32314,58242:32359,58243:32349,58244:32342,58245:32350,58246:32345,58247:32346,58248:32377,58249:32362,58250:32361,58251:32380,58252:32379,58253:32387,58254:32213,58255:32381,58256:36782,58257:32383,58258:32392,58259:32393,58260:32396,58261:32402,58262:32400,58263:32403,58264:32404,58265:32406,58266:32398,58267:32411,58268:32412,58269:32568,58270:32570,58271:32581,58272:32588,58273:32589,58274:32590,58275:32592,58276:32593,58277:32597,58278:32596,58279:32600,58280:32607,58281:32608,58282:32616,58283:32617,58284:32615,58285:32632,58286:32642,58287:32646,58288:32643,58289:32648,58290:32647,58291:32652,58292:32660,58293:32670,58294:32669,58295:32666,58296:32675,58297:32687,58298:32690,58299:32697,58300:32686,58301:32694,58302:32696,58303:35697,58304:32709,58305:32710,58306:32714,58307:32725,58308:32724,58309:32737,58310:32742,58311:32745,58312:32755,58313:32761,58314:39132,58315:32774,58316:32772,58317:32779,58318:32786,58319:32792,58320:32793,58321:32796,58322:32801,58323:32808,58324:32831,58325:32827,58326:32842,58327:32838,58328:32850,58329:32856,58330:32858,58331:32863,58332:32866,58333:32872,58334:32883,58335:32882,58336:32880,58337:32886,58338:32889,58339:32893,58340:32895,58341:32900,58342:32902,58343:32901,58344:32923,58345:32915,58346:32922,58347:32941,58348:20880,58349:32940,58350:32987,58351:32997,58352:32985,58353:32989,58354:32964,58355:32986,58356:32982,58357:33033,58358:33007,58359:33009,58360:33051,58361:33065,58362:33059,58363:33071,58364:33099,58432:38539,58433:33094,58434:33086,58435:33107,58436:33105,58437:33020,58438:33137,58439:33134,58440:33125,58441:33126,58442:33140,58443:33155,58444:33160,58445:33162,58446:33152,58447:33154,58448:33184,58449:33173,58450:33188,58451:33187,58452:33119,58453:33171,58454:33193,58455:33200,58456:33205,58457:33214,58458:33208,58459:33213,58460:33216,58461:33218,58462:33210,58463:33225,58464:33229,58465:33233,58466:33241,58467:33240,58468:33224,58469:33242,58470:33247,58471:33248,58472:33255,58473:33274,58474:33275,58475:33278,58476:33281,58477:33282,58478:33285,58479:33287,58480:33290,58481:33293,58482:33296,58483:33302,58484:33321,58485:33323,58486:33336,58487:33331,58488:33344,58489:33369,58490:33368,58491:33373,58492:33370,58493:33375,58494:33380,58496:33378,58497:33384,58498:33386,58499:33387,58500:33326,58501:33393,58502:33399,58503:33400,58504:33406,58505:33421,58506:33426,58507:33451,58508:33439,58509:33467,58510:33452,58511:33505,58512:33507,58513:33503,58514:33490,58515:33524,58516:33523,58517:33530,58518:33683,58519:33539,58520:33531,58521:33529,58522:33502,58523:33542,58524:33500,58525:33545,58526:33497,58527:33589,58528:33588,58529:33558,58530:33586,58531:33585,58532:33600,58533:33593,58534:33616,58535:33605,58536:33583,58537:33579,58538:33559,58539:33560,58540:33669,58541:33690,58542:33706,58543:33695,58544:33698,58545:33686,58546:33571,58547:33678,58548:33671,58549:33674,58550:33660,58551:33717,58552:33651,58553:33653,58554:33696,58555:33673,58556:33704,58557:33780,58558:33811,58559:33771,58560:33742,58561:33789,58562:33795,58563:33752,58564:33803,58565:33729,58566:33783,58567:33799,58568:33760,58569:33778,58570:33805,58571:33826,58572:33824,58573:33725,58574:33848,58575:34054,58576:33787,58577:33901,58578:33834,58579:33852,58580:34138,58581:33924,58582:33911,58583:33899,58584:33965,58585:33902,58586:33922,58587:33897,58588:33862,58589:33836,58590:33903,58591:33913,58592:33845,58593:33994,58594:33890,58595:33977,58596:33983,58597:33951,58598:34009,58599:33997,58600:33979,58601:34010,58602:34e3,58603:33985,58604:33990,58605:34006,58606:33953,58607:34081,58608:34047,58609:34036,58610:34071,58611:34072,58612:34092,58613:34079,58614:34069,58615:34068,58616:34044,58617:34112,58618:34147,58619:34136,58620:34120,58688:34113,58689:34306,58690:34123,58691:34133,58692:34176,58693:34212,58694:34184,58695:34193,58696:34186,58697:34216,58698:34157,58699:34196,58700:34203,58701:34282,58702:34183,58703:34204,58704:34167,58705:34174,58706:34192,58707:34249,58708:34234,58709:34255,58710:34233,58711:34256,58712:34261,58713:34269,58714:34277,58715:34268,58716:34297,58717:34314,58718:34323,58719:34315,58720:34302,58721:34298,58722:34310,58723:34338,58724:34330,58725:34352,58726:34367,58727:34381,58728:20053,58729:34388,58730:34399,58731:34407,58732:34417,58733:34451,58734:34467,58735:34473,58736:34474,58737:34443,58738:34444,58739:34486,58740:34479,58741:34500,58742:34502,58743:34480,58744:34505,58745:34851,58746:34475,58747:34516,58748:34526,58749:34537,58750:34540,58752:34527,58753:34523,58754:34543,58755:34578,58756:34566,58757:34568,58758:34560,58759:34563,58760:34555,58761:34577,58762:34569,58763:34573,58764:34553,58765:34570,58766:34612,58767:34623,58768:34615,58769:34619,58770:34597,58771:34601,58772:34586,58773:34656,58774:34655,58775:34680,58776:34636,58777:34638,58778:34676,58779:34647,58780:34664,58781:34670,58782:34649,58783:34643,58784:34659,58785:34666,58786:34821,58787:34722,58788:34719,58789:34690,58790:34735,58791:34763,58792:34749,58793:34752,58794:34768,58795:38614,58796:34731,58797:34756,58798:34739,58799:34759,58800:34758,58801:34747,58802:34799,58803:34802,58804:34784,58805:34831,58806:34829,58807:34814,58808:34806,58809:34807,58810:34830,58811:34770,58812:34833,58813:34838,58814:34837,58815:34850,58816:34849,58817:34865,58818:34870,58819:34873,58820:34855,58821:34875,58822:34884,58823:34882,58824:34898,58825:34905,58826:34910,58827:34914,58828:34923,58829:34945,58830:34942,58831:34974,58832:34933,58833:34941,58834:34997,58835:34930,58836:34946,58837:34967,58838:34962,58839:34990,58840:34969,58841:34978,58842:34957,58843:34980,58844:34992,58845:35007,58846:34993,58847:35011,58848:35012,58849:35028,58850:35032,58851:35033,58852:35037,58853:35065,58854:35074,58855:35068,58856:35060,58857:35048,58858:35058,58859:35076,58860:35084,58861:35082,58862:35091,58863:35139,58864:35102,58865:35109,58866:35114,58867:35115,58868:35137,58869:35140,58870:35131,58871:35126,58872:35128,58873:35148,58874:35101,58875:35168,58876:35166,58944:35174,58945:35172,58946:35181,58947:35178,58948:35183,58949:35188,58950:35191,58951:35198,58952:35203,58953:35208,58954:35210,58955:35219,58956:35224,58957:35233,58958:35241,58959:35238,58960:35244,58961:35247,58962:35250,58963:35258,58964:35261,58965:35263,58966:35264,58967:35290,58968:35292,58969:35293,58970:35303,58971:35316,58972:35320,58973:35331,58974:35350,58975:35344,58976:35340,58977:35355,58978:35357,58979:35365,58980:35382,58981:35393,58982:35419,58983:35410,58984:35398,58985:35400,58986:35452,58987:35437,58988:35436,58989:35426,58990:35461,58991:35458,58992:35460,58993:35496,58994:35489,58995:35473,58996:35493,58997:35494,58998:35482,58999:35491,59e3:35524,59001:35533,59002:35522,59003:35546,59004:35563,59005:35571,59006:35559,59008:35556,59009:35569,59010:35604,59011:35552,59012:35554,59013:35575,59014:35550,59015:35547,59016:35596,59017:35591,59018:35610,59019:35553,59020:35606,59021:35600,59022:35607,59023:35616,59024:35635,59025:38827,59026:35622,59027:35627,59028:35646,59029:35624,59030:35649,59031:35660,59032:35663,59033:35662,59034:35657,59035:35670,59036:35675,59037:35674,59038:35691,59039:35679,59040:35692,59041:35695,59042:35700,59043:35709,59044:35712,59045:35724,59046:35726,59047:35730,59048:35731,59049:35734,59050:35737,59051:35738,59052:35898,59053:35905,59054:35903,59055:35912,59056:35916,59057:35918,59058:35920,59059:35925,59060:35938,59061:35948,59062:35960,59063:35962,59064:35970,59065:35977,59066:35973,59067:35978,59068:35981,59069:35982,59070:35988,59071:35964,59072:35992,59073:25117,59074:36013,59075:36010,59076:36029,59077:36018,59078:36019,59079:36014,59080:36022,59081:36040,59082:36033,59083:36068,59084:36067,59085:36058,59086:36093,59087:36090,59088:36091,59089:36100,59090:36101,59091:36106,59092:36103,59093:36111,59094:36109,59095:36112,59096:40782,59097:36115,59098:36045,59099:36116,59100:36118,59101:36199,59102:36205,59103:36209,59104:36211,59105:36225,59106:36249,59107:36290,59108:36286,59109:36282,59110:36303,59111:36314,59112:36310,59113:36300,59114:36315,59115:36299,59116:36330,59117:36331,59118:36319,59119:36323,59120:36348,59121:36360,59122:36361,59123:36351,59124:36381,59125:36382,59126:36368,59127:36383,59128:36418,59129:36405,59130:36400,59131:36404,59132:36426,59200:36423,59201:36425,59202:36428,59203:36432,59204:36424,59205:36441,59206:36452,59207:36448,59208:36394,59209:36451,59210:36437,59211:36470,59212:36466,59213:36476,59214:36481,59215:36487,59216:36485,59217:36484,59218:36491,59219:36490,59220:36499,59221:36497,59222:36500,59223:36505,59224:36522,59225:36513,59226:36524,59227:36528,59228:36550,59229:36529,59230:36542,59231:36549,59232:36552,59233:36555,59234:36571,59235:36579,59236:36604,59237:36603,59238:36587,59239:36606,59240:36618,59241:36613,59242:36629,59243:36626,59244:36633,59245:36627,59246:36636,59247:36639,59248:36635,59249:36620,59250:36646,59251:36659,59252:36667,59253:36665,59254:36677,59255:36674,59256:36670,59257:36684,59258:36681,59259:36678,59260:36686,59261:36695,59262:36700,59264:36706,59265:36707,59266:36708,59267:36764,59268:36767,59269:36771,59270:36781,59271:36783,59272:36791,59273:36826,59274:36837,59275:36834,59276:36842,59277:36847,59278:36999,59279:36852,59280:36869,59281:36857,59282:36858,59283:36881,59284:36885,59285:36897,59286:36877,59287:36894,59288:36886,59289:36875,59290:36903,59291:36918,59292:36917,59293:36921,59294:36856,59295:36943,59296:36944,59297:36945,59298:36946,59299:36878,59300:36937,59301:36926,59302:36950,59303:36952,59304:36958,59305:36968,59306:36975,59307:36982,59308:38568,59309:36978,59310:36994,59311:36989,59312:36993,59313:36992,59314:37002,59315:37001,59316:37007,59317:37032,59318:37039,59319:37041,59320:37045,59321:37090,59322:37092,59323:25160,59324:37083,59325:37122,59326:37138,59327:37145,59328:37170,59329:37168,59330:37194,59331:37206,59332:37208,59333:37219,59334:37221,59335:37225,59336:37235,59337:37234,59338:37259,59339:37257,59340:37250,59341:37282,59342:37291,59343:37295,59344:37290,59345:37301,59346:37300,59347:37306,59348:37312,59349:37313,59350:37321,59351:37323,59352:37328,59353:37334,59354:37343,59355:37345,59356:37339,59357:37372,59358:37365,59359:37366,59360:37406,59361:37375,59362:37396,59363:37420,59364:37397,59365:37393,59366:37470,59367:37463,59368:37445,59369:37449,59370:37476,59371:37448,59372:37525,59373:37439,59374:37451,59375:37456,59376:37532,59377:37526,59378:37523,59379:37531,59380:37466,59381:37583,59382:37561,59383:37559,59384:37609,59385:37647,59386:37626,59387:37700,59388:37678,59456:37657,59457:37666,59458:37658,59459:37667,59460:37690,59461:37685,59462:37691,59463:37724,59464:37728,59465:37756,59466:37742,59467:37718,59468:37808,59469:37804,59470:37805,59471:37780,59472:37817,59473:37846,59474:37847,59475:37864,59476:37861,59477:37848,59478:37827,59479:37853,59480:37840,59481:37832,59482:37860,59483:37914,59484:37908,59485:37907,59486:37891,59487:37895,59488:37904,59489:37942,59490:37931,59491:37941,59492:37921,59493:37946,59494:37953,59495:37970,59496:37956,59497:37979,59498:37984,59499:37986,59500:37982,59501:37994,59502:37417,59503:38e3,59504:38005,59505:38007,59506:38013,59507:37978,59508:38012,59509:38014,59510:38017,59511:38015,59512:38274,59513:38279,59514:38282,59515:38292,59516:38294,59517:38296,59518:38297,59520:38304,59521:38312,59522:38311,59523:38317,59524:38332,59525:38331,59526:38329,59527:38334,59528:38346,59529:28662,59530:38339,59531:38349,59532:38348,59533:38357,59534:38356,59535:38358,59536:38364,59537:38369,59538:38373,59539:38370,59540:38433,59541:38440,59542:38446,59543:38447,59544:38466,59545:38476,59546:38479,59547:38475,59548:38519,59549:38492,59550:38494,59551:38493,59552:38495,59553:38502,59554:38514,59555:38508,59556:38541,59557:38552,59558:38549,59559:38551,59560:38570,59561:38567,59562:38577,59563:38578,59564:38576,59565:38580,59566:38582,59567:38584,59568:38585,59569:38606,59570:38603,59571:38601,59572:38605,59573:35149,59574:38620,59575:38669,59576:38613,59577:38649,59578:38660,59579:38662,59580:38664,59581:38675,59582:38670,59583:38673,59584:38671,59585:38678,59586:38681,59587:38692,59588:38698,59589:38704,59590:38713,59591:38717,59592:38718,59593:38724,59594:38726,59595:38728,59596:38722,59597:38729,59598:38748,59599:38752,59600:38756,59601:38758,59602:38760,59603:21202,59604:38763,59605:38769,59606:38777,59607:38789,59608:38780,59609:38785,59610:38778,59611:38790,59612:38795,59613:38799,59614:38800,59615:38812,59616:38824,59617:38822,59618:38819,59619:38835,59620:38836,59621:38851,59622:38854,59623:38856,59624:38859,59625:38876,59626:38893,59627:40783,59628:38898,59629:31455,59630:38902,59631:38901,59632:38927,59633:38924,59634:38968,59635:38948,59636:38945,59637:38967,59638:38973,59639:38982,59640:38991,59641:38987,59642:39019,59643:39023,59644:39024,59712:39025,59713:39028,59714:39027,59715:39082,59716:39087,59717:39089,59718:39094,59719:39108,59720:39107,59721:39110,59722:39145,59723:39147,59724:39171,59725:39177,59726:39186,59727:39188,59728:39192,59729:39201,59730:39197,59731:39198,59732:39204,59733:39200,59734:39212,59735:39214,59736:39229,59737:39230,59738:39234,59739:39241,59740:39237,59741:39248,59742:39243,59743:39249,59744:39250,59745:39244,59746:39253,59747:39319,59748:39320,59749:39333,59750:39341,59751:39342,59752:39356,59753:39391,59754:39387,59755:39389,59756:39384,59757:39377,59758:39405,59759:39406,59760:39409,59761:39410,59762:39419,59763:39416,59764:39425,59765:39439,59766:39429,59767:39394,59768:39449,59769:39467,59770:39479,59771:39493,59772:39490,59773:39488,59774:39491,59776:39486,59777:39509,59778:39501,59779:39515,59780:39511,59781:39519,59782:39522,59783:39525,59784:39524,59785:39529,59786:39531,59787:39530,59788:39597,59789:39600,59790:39612,59791:39616,59792:39631,59793:39633,59794:39635,59795:39636,59796:39646,59797:39647,59798:39650,59799:39651,59800:39654,59801:39663,59802:39659,59803:39662,59804:39668,59805:39665,59806:39671,59807:39675,59808:39686,59809:39704,59810:39706,59811:39711,59812:39714,59813:39715,59814:39717,59815:39719,59816:39720,59817:39721,59818:39722,59819:39726,59820:39727,59821:39730,59822:39748,59823:39747,59824:39759,59825:39757,59826:39758,59827:39761,59828:39768,59829:39796,59830:39827,59831:39811,59832:39825,59833:39830,59834:39831,59835:39839,59836:39840,59837:39848,59838:39860,59839:39872,59840:39882,59841:39865,59842:39878,59843:39887,59844:39889,59845:39890,59846:39907,59847:39906,59848:39908,59849:39892,59850:39905,59851:39994,59852:39922,59853:39921,59854:39920,59855:39957,59856:39956,59857:39945,59858:39955,59859:39948,59860:39942,59861:39944,59862:39954,59863:39946,59864:39940,59865:39982,59866:39963,59867:39973,59868:39972,59869:39969,59870:39984,59871:40007,59872:39986,59873:40006,59874:39998,59875:40026,59876:40032,59877:40039,59878:40054,59879:40056,59880:40167,59881:40172,59882:40176,59883:40201,59884:40200,59885:40171,59886:40195,59887:40198,59888:40234,59889:40230,59890:40367,59891:40227,59892:40223,59893:40260,59894:40213,59895:40210,59896:40257,59897:40255,59898:40254,59899:40262,59900:40264,59968:40285,59969:40286,59970:40292,59971:40273,59972:40272,59973:40281,59974:40306,59975:40329,59976:40327,59977:40363,59978:40303,59979:40314,59980:40346,59981:40356,59982:40361,59983:40370,59984:40388,59985:40385,59986:40379,59987:40376,59988:40378,59989:40390,59990:40399,59991:40386,59992:40409,59993:40403,59994:40440,59995:40422,59996:40429,59997:40431,59998:40445,59999:40474,6e4:40475,60001:40478,60002:40565,60003:40569,60004:40573,60005:40577,60006:40584,60007:40587,60008:40588,60009:40594,60010:40597,60011:40593,60012:40605,60013:40613,60014:40617,60015:40632,60016:40618,60017:40621,60018:38753,60019:40652,60020:40654,60021:40655,60022:40656,60023:40660,60024:40668,60025:40670,60026:40669,60027:40672,60028:40677,60029:40680,60030:40687,60032:40692,60033:40694,60034:40695,60035:40697,60036:40699,60037:40700,60038:40701,60039:40711,60040:40712,60041:30391,60042:40725,60043:40737,60044:40748,60045:40766,60046:40778,60047:40786,60048:40788,60049:40803,60050:40799,60051:40800,60052:40801,60053:40806,60054:40807,60055:40812,60056:40810,60057:40823,60058:40818,60059:40822,60060:40853,60061:40860,60062:40864,60063:22575,60064:27079,60065:36953,60066:29796,60067:20956,60068:29081}}),(function(G,y,g){"use strict";Object.defineProperty(y,"__esModule",{value:!0});var p=g(1),m=g(2);function l(E,r,a,F){var d;r.degree()<a.degree()&&(d=[a,r],r=d[0],a=d[1]);for(var D=r,i=a,v=E.zero,A=E.one;i.degree()>=F/2;){var x=D,B=v;if(D=i,v=A,D.isZero())return null;i=x;for(var e=E.zero,C=D.getCoefficient(D.degree()),t=E.inverse(C);i.degree()>=D.degree()&&!i.isZero();){var n=i.degree()-D.degree(),k=E.multiply(i.getCoefficient(i.degree()),t);e=e.addOrSubtract(E.buildMonomial(n,k)),i=i.addOrSubtract(D.multiplyByMonomial(n,k))}if(A=e.multiplyPoly(v).addOrSubtract(B),i.degree()>=D.degree())return null}var u=A.getCoefficient(0);if(u===0)return null;var f=E.inverse(u);return[A.multiply(f),i.multiply(f)]}function s(E,r){var a=r.degree();if(a===1)return[r.getCoefficient(1)];for(var F=new Array(a),d=0,D=1;D<E.size&&d<a;D++)r.evaluateAt(D)===0&&(F[d]=E.inverse(D),d++);return d!==a?null:F}function c(E,r,a){for(var F=a.length,d=new Array(F),D=0;D<F;D++){for(var i=E.inverse(a[D]),v=1,A=0;A<F;A++)D!==A&&(v=E.multiply(v,p.addOrSubtractGF(1,E.multiply(a[A],i))));d[D]=E.multiply(r.evaluateAt(i),E.inverse(v)),E.generatorBase!==0&&(d[D]=E.multiply(d[D],i))}return d}function o(E,r){var a=new Uint8ClampedArray(E.length);a.set(E);for(var F=new p.default(285,256,0),d=new m.default(F,a),D=new Uint8ClampedArray(r),i=!1,v=0;v<r;v++){var A=d.evaluateAt(F.exp(v+F.generatorBase));D[D.length-1-v]=A,A!==0&&(i=!0)}if(!i)return a;var x=new m.default(F,D),B=l(F,F.buildMonomial(r,1),x,r);if(B===null)return null;var e=s(F,B[0]);if(e==null)return null;for(var C=c(F,B[1],e),t=0;t<e.length;t++){var n=a.length-1-F.log(e[t]);if(n<0)return null;a[n]=p.addOrSubtractGF(a[n],C[t])}return a}y.decode=o}),(function(G,y,g){"use strict";Object.defineProperty(y,"__esModule",{value:!0}),y.VERSIONS=[{infoBits:null,versionNumber:1,alignmentPatternCenters:[],errorCorrectionLevels:[{ecCodewordsPerBlock:7,ecBlocks:[{numBlocks:1,dataCodewordsPerBlock:19}]},{ecCodewordsPerBlock:10,ecBlocks:[{numBlocks:1,dataCodewordsPerBlock:16}]},{ecCodewordsPerBlock:13,ecBlocks:[{numBlocks:1,dataCodewordsPerBlock:13}]},{ecCodewordsPerBlock:17,ecBlocks:[{numBlocks:1,dataCodewordsPerBlock:9}]}]},{infoBits:null,versionNumber:2,alignmentPatternCenters:[6,18],errorCorrectionLevels:[{ecCodewordsPerBlock:10,ecBlocks:[{numBlocks:1,dataCodewordsPerBlock:34}]},{ecCodewordsPerBlock:16,ecBlocks:[{numBlocks:1,dataCodewordsPerBlock:28}]},{ecCodewordsPerBlock:22,ecBlocks:[{numBlocks:1,dataCodewordsPerBlock:22}]},{ecCodewordsPerBlock:28,ecBlocks:[{numBlocks:1,dataCodewordsPerBlock:16}]}]},{infoBits:null,versionNumber:3,alignmentPatternCenters:[6,22],errorCorrectionLevels:[{ecCodewordsPerBlock:15,ecBlocks:[{numBlocks:1,dataCodewordsPerBlock:55}]},{ecCodewordsPerBlock:26,ecBlocks:[{numBlocks:1,dataCodewordsPerBlock:44}]},{ecCodewordsPerBlock:18,ecBlocks:[{numBlocks:2,dataCodewordsPerBlock:17}]},{ecCodewordsPerBlock:22,ecBlocks:[{numBlocks:2,dataCodewordsPerBlock:13}]}]},{infoBits:null,versionNumber:4,alignmentPatternCenters:[6,26],errorCorrectionLevels:[{ecCodewordsPerBlock:20,ecBlocks:[{numBlocks:1,dataCodewordsPerBlock:80}]},{ecCodewordsPerBlock:18,ecBlocks:[{numBlocks:2,dataCodewordsPerBlock:32}]},{ecCodewordsPerBlock:26,ecBlocks:[{numBlocks:2,dataCodewordsPerBlock:24}]},{ecCodewordsPerBlock:16,ecBlocks:[{numBlocks:4,dataCodewordsPerBlock:9}]}]},{infoBits:null,versionNumber:5,alignmentPatternCenters:[6,30],errorCorrectionLevels:[{ecCodewordsPerBlock:26,ecBlocks:[{numBlocks:1,dataCodewordsPerBlock:108}]},{ecCodewordsPerBlock:24,ecBlocks:[{numBlocks:2,dataCodewordsPerBlock:43}]},{ecCodewordsPerBlock:18,ecBlocks:[{numBlocks:2,dataCodewordsPerBlock:15},{numBlocks:2,dataCodewordsPerBlock:16}]},{ecCodewordsPerBlock:22,ecBlocks:[{numBlocks:2,dataCodewordsPerBlock:11},{numBlocks:2,dataCodewordsPerBlock:12}]}]},{infoBits:null,versionNumber:6,alignmentPatternCenters:[6,34],errorCorrectionLevels:[{ecCodewordsPerBlock:18,ecBlocks:[{numBlocks:2,dataCodewordsPerBlock:68}]},{ecCodewordsPerBlock:16,ecBlocks:[{numBlocks:4,dataCodewordsPerBlock:27}]},{ecCodewordsPerBlock:24,ecBlocks:[{numBlocks:4,dataCodewordsPerBlock:19}]},{ecCodewordsPerBlock:28,ecBlocks:[{numBlocks:4,dataCodewordsPerBlock:15}]}]},{infoBits:31892,versionNumber:7,alignmentPatternCenters:[6,22,38],errorCorrectionLevels:[{ecCodewordsPerBlock:20,ecBlocks:[{numBlocks:2,dataCodewordsPerBlock:78}]},{ecCodewordsPerBlock:18,ecBlocks:[{numBlocks:4,dataCodewordsPerBlock:31}]},{ecCodewordsPerBlock:18,ecBlocks:[{numBlocks:2,dataCodewordsPerBlock:14},{numBlocks:4,dataCodewordsPerBlock:15}]},{ecCodewordsPerBlock:26,ecBlocks:[{numBlocks:4,dataCodewordsPerBlock:13},{numBlocks:1,dataCodewordsPerBlock:14}]}]},{infoBits:34236,versionNumber:8,alignmentPatternCenters:[6,24,42],errorCorrectionLevels:[{ecCodewordsPerBlock:24,ecBlocks:[{numBlocks:2,dataCodewordsPerBlock:97}]},{ecCodewordsPerBlock:22,ecBlocks:[{numBlocks:2,dataCodewordsPerBlock:38},{numBlocks:2,dataCodewordsPerBlock:39}]},{ecCodewordsPerBlock:22,ecBlocks:[{numBlocks:4,dataCodewordsPerBlock:18},{numBlocks:2,dataCodewordsPerBlock:19}]},{ecCodewordsPerBlock:26,ecBlocks:[{numBlocks:4,dataCodewordsPerBlock:14},{numBlocks:2,dataCodewordsPerBlock:15}]}]},{infoBits:39577,versionNumber:9,alignmentPatternCenters:[6,26,46],errorCorrectionLevels:[{ecCodewordsPerBlock:30,ecBlocks:[{numBlocks:2,dataCodewordsPerBlock:116}]},{ecCodewordsPerBlock:22,ecBlocks:[{numBlocks:3,dataCodewordsPerBlock:36},{numBlocks:2,dataCodewordsPerBlock:37}]},{ecCodewordsPerBlock:20,ecBlocks:[{numBlocks:4,dataCodewordsPerBlock:16},{numBlocks:4,dataCodewordsPerBlock:17}]},{ecCodewordsPerBlock:24,ecBlocks:[{numBlocks:4,dataCodewordsPerBlock:12},{numBlocks:4,dataCodewordsPerBlock:13}]}]},{infoBits:42195,versionNumber:10,alignmentPatternCenters:[6,28,50],errorCorrectionLevels:[{ecCodewordsPerBlock:18,ecBlocks:[{numBlocks:2,dataCodewordsPerBlock:68},{numBlocks:2,dataCodewordsPerBlock:69}]},{ecCodewordsPerBlock:26,ecBlocks:[{numBlocks:4,dataCodewordsPerBlock:43},{numBlocks:1,dataCodewordsPerBlock:44}]},{ecCodewordsPerBlock:24,ecBlocks:[{numBlocks:6,dataCodewordsPerBlock:19},{numBlocks:2,dataCodewordsPerBlock:20}]},{ecCodewordsPerBlock:28,ecBlocks:[{numBlocks:6,dataCodewordsPerBlock:15},{numBlocks:2,dataCodewordsPerBlock:16}]}]},{infoBits:48118,versionNumber:11,alignmentPatternCenters:[6,30,54],errorCorrectionLevels:[{ecCodewordsPerBlock:20,ecBlocks:[{numBlocks:4,dataCodewordsPerBlock:81}]},{ecCodewordsPerBlock:30,ecBlocks:[{numBlocks:1,dataCodewordsPerBlock:50},{numBlocks:4,dataCodewordsPerBlock:51}]},{ecCodewordsPerBlock:28,ecBlocks:[{numBlocks:4,dataCodewordsPerBlock:22},{numBlocks:4,dataCodewordsPerBlock:23}]},{ecCodewordsPerBlock:24,ecBlocks:[{numBlocks:3,dataCodewordsPerBlock:12},{numBlocks:8,dataCodewordsPerBlock:13}]}]},{infoBits:51042,versionNumber:12,alignmentPatternCenters:[6,32,58],errorCorrectionLevels:[{ecCodewordsPerBlock:24,ecBlocks:[{numBlocks:2,dataCodewordsPerBlock:92},{numBlocks:2,dataCodewordsPerBlock:93}]},{ecCodewordsPerBlock:22,ecBlocks:[{numBlocks:6,dataCodewordsPerBlock:36},{numBlocks:2,dataCodewordsPerBlock:37}]},{ecCodewordsPerBlock:26,ecBlocks:[{numBlocks:4,dataCodewordsPerBlock:20},{numBlocks:6,dataCodewordsPerBlock:21}]},{ecCodewordsPerBlock:28,ecBlocks:[{numBlocks:7,dataCodewordsPerBlock:14},{numBlocks:4,dataCodewordsPerBlock:15}]}]},{infoBits:55367,versionNumber:13,alignmentPatternCenters:[6,34,62],errorCorrectionLevels:[{ecCodewordsPerBlock:26,ecBlocks:[{numBlocks:4,dataCodewordsPerBlock:107}]},{ecCodewordsPerBlock:22,ecBlocks:[{numBlocks:8,dataCodewordsPerBlock:37},{numBlocks:1,dataCodewordsPerBlock:38}]},{ecCodewordsPerBlock:24,ecBlocks:[{numBlocks:8,dataCodewordsPerBlock:20},{numBlocks:4,dataCodewordsPerBlock:21}]},{ecCodewordsPerBlock:22,ecBlocks:[{numBlocks:12,dataCodewordsPerBlock:11},{numBlocks:4,dataCodewordsPerBlock:12}]}]},{infoBits:58893,versionNumber:14,alignmentPatternCenters:[6,26,46,66],errorCorrectionLevels:[{ecCodewordsPerBlock:30,ecBlocks:[{numBlocks:3,dataCodewordsPerBlock:115},{numBlocks:1,dataCodewordsPerBlock:116}]},{ecCodewordsPerBlock:24,ecBlocks:[{numBlocks:4,dataCodewordsPerBlock:40},{numBlocks:5,dataCodewordsPerBlock:41}]},{ecCodewordsPerBlock:20,ecBlocks:[{numBlocks:11,dataCodewordsPerBlock:16},{numBlocks:5,dataCodewordsPerBlock:17}]},{ecCodewordsPerBlock:24,ecBlocks:[{numBlocks:11,dataCodewordsPerBlock:12},{numBlocks:5,dataCodewordsPerBlock:13}]}]},{infoBits:63784,versionNumber:15,alignmentPatternCenters:[6,26,48,70],errorCorrectionLevels:[{ecCodewordsPerBlock:22,ecBlocks:[{numBlocks:5,dataCodewordsPerBlock:87},{numBlocks:1,dataCodewordsPerBlock:88}]},{ecCodewordsPerBlock:24,ecBlocks:[{numBlocks:5,dataCodewordsPerBlock:41},{numBlocks:5,dataCodewordsPerBlock:42}]},{ecCodewordsPerBlock:30,ecBlocks:[{numBlocks:5,dataCodewordsPerBlock:24},{numBlocks:7,dataCodewordsPerBlock:25}]},{ecCodewordsPerBlock:24,ecBlocks:[{numBlocks:11,dataCodewordsPerBlock:12},{numBlocks:7,dataCodewordsPerBlock:13}]}]},{infoBits:68472,versionNumber:16,alignmentPatternCenters:[6,26,50,74],errorCorrectionLevels:[{ecCodewordsPerBlock:24,ecBlocks:[{numBlocks:5,dataCodewordsPerBlock:98},{numBlocks:1,dataCodewordsPerBlock:99}]},{ecCodewordsPerBlock:28,ecBlocks:[{numBlocks:7,dataCodewordsPerBlock:45},{numBlocks:3,dataCodewordsPerBlock:46}]},{ecCodewordsPerBlock:24,ecBlocks:[{numBlocks:15,dataCodewordsPerBlock:19},{numBlocks:2,dataCodewordsPerBlock:20}]},{ecCodewordsPerBlock:30,ecBlocks:[{numBlocks:3,dataCodewordsPerBlock:15},{numBlocks:13,dataCodewordsPerBlock:16}]}]},{infoBits:70749,versionNumber:17,alignmentPatternCenters:[6,30,54,78],errorCorrectionLevels:[{ecCodewordsPerBlock:28,ecBlocks:[{numBlocks:1,dataCodewordsPerBlock:107},{numBlocks:5,dataCodewordsPerBlock:108}]},{ecCodewordsPerBlock:28,ecBlocks:[{numBlocks:10,dataCodewordsPerBlock:46},{numBlocks:1,dataCodewordsPerBlock:47}]},{ecCodewordsPerBlock:28,ecBlocks:[{numBlocks:1,dataCodewordsPerBlock:22},{numBlocks:15,dataCodewordsPerBlock:23}]},{ecCodewordsPerBlock:28,ecBlocks:[{numBlocks:2,dataCodewordsPerBlock:14},{numBlocks:17,dataCodewordsPerBlock:15}]}]},{infoBits:76311,versionNumber:18,alignmentPatternCenters:[6,30,56,82],errorCorrectionLevels:[{ecCodewordsPerBlock:30,ecBlocks:[{numBlocks:5,dataCodewordsPerBlock:120},{numBlocks:1,dataCodewordsPerBlock:121}]},{ecCodewordsPerBlock:26,ecBlocks:[{numBlocks:9,dataCodewordsPerBlock:43},{numBlocks:4,dataCodewordsPerBlock:44}]},{ecCodewordsPerBlock:28,ecBlocks:[{numBlocks:17,dataCodewordsPerBlock:22},{numBlocks:1,dataCodewordsPerBlock:23}]},{ecCodewordsPerBlock:28,ecBlocks:[{numBlocks:2,dataCodewordsPerBlock:14},{numBlocks:19,dataCodewordsPerBlock:15}]}]},{infoBits:79154,versionNumber:19,alignmentPatternCenters:[6,30,58,86],errorCorrectionLevels:[{ecCodewordsPerBlock:28,ecBlocks:[{numBlocks:3,dataCodewordsPerBlock:113},{numBlocks:4,dataCodewordsPerBlock:114}]},{ecCodewordsPerBlock:26,ecBlocks:[{numBlocks:3,dataCodewordsPerBlock:44},{numBlocks:11,dataCodewordsPerBlock:45}]},{ecCodewordsPerBlock:26,ecBlocks:[{numBlocks:17,dataCodewordsPerBlock:21},{numBlocks:4,dataCodewordsPerBlock:22}]},{ecCodewordsPerBlock:26,ecBlocks:[{numBlocks:9,dataCodewordsPerBlock:13},{numBlocks:16,dataCodewordsPerBlock:14}]}]},{infoBits:84390,versionNumber:20,alignmentPatternCenters:[6,34,62,90],errorCorrectionLevels:[{ecCodewordsPerBlock:28,ecBlocks:[{numBlocks:3,dataCodewordsPerBlock:107},{numBlocks:5,dataCodewordsPerBlock:108}]},{ecCodewordsPerBlock:26,ecBlocks:[{numBlocks:3,dataCodewordsPerBlock:41},{numBlocks:13,dataCodewordsPerBlock:42}]},{ecCodewordsPerBlock:30,ecBlocks:[{numBlocks:15,dataCodewordsPerBlock:24},{numBlocks:5,dataCodewordsPerBlock:25}]},{ecCodewordsPerBlock:28,ecBlocks:[{numBlocks:15,dataCodewordsPerBlock:15},{numBlocks:10,dataCodewordsPerBlock:16}]}]},{infoBits:87683,versionNumber:21,alignmentPatternCenters:[6,28,50,72,94],errorCorrectionLevels:[{ecCodewordsPerBlock:28,ecBlocks:[{numBlocks:4,dataCodewordsPerBlock:116},{numBlocks:4,dataCodewordsPerBlock:117}]},{ecCodewordsPerBlock:26,ecBlocks:[{numBlocks:17,dataCodewordsPerBlock:42}]},{ecCodewordsPerBlock:28,ecBlocks:[{numBlocks:17,dataCodewordsPerBlock:22},{numBlocks:6,dataCodewordsPerBlock:23}]},{ecCodewordsPerBlock:30,ecBlocks:[{numBlocks:19,dataCodewordsPerBlock:16},{numBlocks:6,dataCodewordsPerBlock:17}]}]},{infoBits:92361,versionNumber:22,alignmentPatternCenters:[6,26,50,74,98],errorCorrectionLevels:[{ecCodewordsPerBlock:28,ecBlocks:[{numBlocks:2,dataCodewordsPerBlock:111},{numBlocks:7,dataCodewordsPerBlock:112}]},{ecCodewordsPerBlock:28,ecBlocks:[{numBlocks:17,dataCodewordsPerBlock:46}]},{ecCodewordsPerBlock:30,ecBlocks:[{numBlocks:7,dataCodewordsPerBlock:24},{numBlocks:16,dataCodewordsPerBlock:25}]},{ecCodewordsPerBlock:24,ecBlocks:[{numBlocks:34,dataCodewordsPerBlock:13}]}]},{infoBits:96236,versionNumber:23,alignmentPatternCenters:[6,30,54,74,102],errorCorrectionLevels:[{ecCodewordsPerBlock:30,ecBlocks:[{numBlocks:4,dataCodewordsPerBlock:121},{numBlocks:5,dataCodewordsPerBlock:122}]},{ecCodewordsPerBlock:28,ecBlocks:[{numBlocks:4,dataCodewordsPerBlock:47},{numBlocks:14,dataCodewordsPerBlock:48}]},{ecCodewordsPerBlock:30,ecBlocks:[{numBlocks:11,dataCodewordsPerBlock:24},{numBlocks:14,dataCodewordsPerBlock:25}]},{ecCodewordsPerBlock:30,ecBlocks:[{numBlocks:16,dataCodewordsPerBlock:15},{numBlocks:14,dataCodewordsPerBlock:16}]}]},{infoBits:102084,versionNumber:24,alignmentPatternCenters:[6,28,54,80,106],errorCorrectionLevels:[{ecCodewordsPerBlock:30,ecBlocks:[{numBlocks:6,dataCodewordsPerBlock:117},{numBlocks:4,dataCodewordsPerBlock:118}]},{ecCodewordsPerBlock:28,ecBlocks:[{numBlocks:6,dataCodewordsPerBlock:45},{numBlocks:14,dataCodewordsPerBlock:46}]},{ecCodewordsPerBlock:30,ecBlocks:[{numBlocks:11,dataCodewordsPerBlock:24},{numBlocks:16,dataCodewordsPerBlock:25}]},{ecCodewordsPerBlock:30,ecBlocks:[{numBlocks:30,dataCodewordsPerBlock:16},{numBlocks:2,dataCodewordsPerBlock:17}]}]},{infoBits:102881,versionNumber:25,alignmentPatternCenters:[6,32,58,84,110],errorCorrectionLevels:[{ecCodewordsPerBlock:26,ecBlocks:[{numBlocks:8,dataCodewordsPerBlock:106},{numBlocks:4,dataCodewordsPerBlock:107}]},{ecCodewordsPerBlock:28,ecBlocks:[{numBlocks:8,dataCodewordsPerBlock:47},{numBlocks:13,dataCodewordsPerBlock:48}]},{ecCodewordsPerBlock:30,ecBlocks:[{numBlocks:7,dataCodewordsPerBlock:24},{numBlocks:22,dataCodewordsPerBlock:25}]},{ecCodewordsPerBlock:30,ecBlocks:[{numBlocks:22,dataCodewordsPerBlock:15},{numBlocks:13,dataCodewordsPerBlock:16}]}]},{infoBits:110507,versionNumber:26,alignmentPatternCenters:[6,30,58,86,114],errorCorrectionLevels:[{ecCodewordsPerBlock:28,ecBlocks:[{numBlocks:10,dataCodewordsPerBlock:114},{numBlocks:2,dataCodewordsPerBlock:115}]},{ecCodewordsPerBlock:28,ecBlocks:[{numBlocks:19,dataCodewordsPerBlock:46},{numBlocks:4,dataCodewordsPerBlock:47}]},{ecCodewordsPerBlock:28,ecBlocks:[{numBlocks:28,dataCodewordsPerBlock:22},{numBlocks:6,dataCodewordsPerBlock:23}]},{ecCodewordsPerBlock:30,ecBlocks:[{numBlocks:33,dataCodewordsPerBlock:16},{numBlocks:4,dataCodewordsPerBlock:17}]}]},{infoBits:110734,versionNumber:27,alignmentPatternCenters:[6,34,62,90,118],errorCorrectionLevels:[{ecCodewordsPerBlock:30,ecBlocks:[{numBlocks:8,dataCodewordsPerBlock:122},{numBlocks:4,dataCodewordsPerBlock:123}]},{ecCodewordsPerBlock:28,ecBlocks:[{numBlocks:22,dataCodewordsPerBlock:45},{numBlocks:3,dataCodewordsPerBlock:46}]},{ecCodewordsPerBlock:30,ecBlocks:[{numBlocks:8,dataCodewordsPerBlock:23},{numBlocks:26,dataCodewordsPerBlock:24}]},{ecCodewordsPerBlock:30,ecBlocks:[{numBlocks:12,dataCodewordsPerBlock:15},{numBlocks:28,dataCodewordsPerBlock:16}]}]},{infoBits:117786,versionNumber:28,alignmentPatternCenters:[6,26,50,74,98,122],errorCorrectionLevels:[{ecCodewordsPerBlock:30,ecBlocks:[{numBlocks:3,dataCodewordsPerBlock:117},{numBlocks:10,dataCodewordsPerBlock:118}]},{ecCodewordsPerBlock:28,ecBlocks:[{numBlocks:3,dataCodewordsPerBlock:45},{numBlocks:23,dataCodewordsPerBlock:46}]},{ecCodewordsPerBlock:30,ecBlocks:[{numBlocks:4,dataCodewordsPerBlock:24},{numBlocks:31,dataCodewordsPerBlock:25}]},{ecCodewordsPerBlock:30,ecBlocks:[{numBlocks:11,dataCodewordsPerBlock:15},{numBlocks:31,dataCodewordsPerBlock:16}]}]},{infoBits:119615,versionNumber:29,alignmentPatternCenters:[6,30,54,78,102,126],errorCorrectionLevels:[{ecCodewordsPerBlock:30,ecBlocks:[{numBlocks:7,dataCodewordsPerBlock:116},{numBlocks:7,dataCodewordsPerBlock:117}]},{ecCodewordsPerBlock:28,ecBlocks:[{numBlocks:21,dataCodewordsPerBlock:45},{numBlocks:7,dataCodewordsPerBlock:46}]},{ecCodewordsPerBlock:30,ecBlocks:[{numBlocks:1,dataCodewordsPerBlock:23},{numBlocks:37,dataCodewordsPerBlock:24}]},{ecCodewordsPerBlock:30,ecBlocks:[{numBlocks:19,dataCodewordsPerBlock:15},{numBlocks:26,dataCodewordsPerBlock:16}]}]},{infoBits:126325,versionNumber:30,alignmentPatternCenters:[6,26,52,78,104,130],errorCorrectionLevels:[{ecCodewordsPerBlock:30,ecBlocks:[{numBlocks:5,dataCodewordsPerBlock:115},{numBlocks:10,dataCodewordsPerBlock:116}]},{ecCodewordsPerBlock:28,ecBlocks:[{numBlocks:19,dataCodewordsPerBlock:47},{numBlocks:10,dataCodewordsPerBlock:48}]},{ecCodewordsPerBlock:30,ecBlocks:[{numBlocks:15,dataCodewordsPerBlock:24},{numBlocks:25,dataCodewordsPerBlock:25}]},{ecCodewordsPerBlock:30,ecBlocks:[{numBlocks:23,dataCodewordsPerBlock:15},{numBlocks:25,dataCodewordsPerBlock:16}]}]},{infoBits:127568,versionNumber:31,alignmentPatternCenters:[6,30,56,82,108,134],errorCorrectionLevels:[{ecCodewordsPerBlock:30,ecBlocks:[{numBlocks:13,dataCodewordsPerBlock:115},{numBlocks:3,dataCodewordsPerBlock:116}]},{ecCodewordsPerBlock:28,ecBlocks:[{numBlocks:2,dataCodewordsPerBlock:46},{numBlocks:29,dataCodewordsPerBlock:47}]},{ecCodewordsPerBlock:30,ecBlocks:[{numBlocks:42,dataCodewordsPerBlock:24},{numBlocks:1,dataCodewordsPerBlock:25}]},{ecCodewordsPerBlock:30,ecBlocks:[{numBlocks:23,dataCodewordsPerBlock:15},{numBlocks:28,dataCodewordsPerBlock:16}]}]},{infoBits:133589,versionNumber:32,alignmentPatternCenters:[6,34,60,86,112,138],errorCorrectionLevels:[{ecCodewordsPerBlock:30,ecBlocks:[{numBlocks:17,dataCodewordsPerBlock:115}]},{ecCodewordsPerBlock:28,ecBlocks:[{numBlocks:10,dataCodewordsPerBlock:46},{numBlocks:23,dataCodewordsPerBlock:47}]},{ecCodewordsPerBlock:30,ecBlocks:[{numBlocks:10,dataCodewordsPerBlock:24},{numBlocks:35,dataCodewordsPerBlock:25}]},{ecCodewordsPerBlock:30,ecBlocks:[{numBlocks:19,dataCodewordsPerBlock:15},{numBlocks:35,dataCodewordsPerBlock:16}]}]},{infoBits:136944,versionNumber:33,alignmentPatternCenters:[6,30,58,86,114,142],errorCorrectionLevels:[{ecCodewordsPerBlock:30,ecBlocks:[{numBlocks:17,dataCodewordsPerBlock:115},{numBlocks:1,dataCodewordsPerBlock:116}]},{ecCodewordsPerBlock:28,ecBlocks:[{numBlocks:14,dataCodewordsPerBlock:46},{numBlocks:21,dataCodewordsPerBlock:47}]},{ecCodewordsPerBlock:30,ecBlocks:[{numBlocks:29,dataCodewordsPerBlock:24},{numBlocks:19,dataCodewordsPerBlock:25}]},{ecCodewordsPerBlock:30,ecBlocks:[{numBlocks:11,dataCodewordsPerBlock:15},{numBlocks:46,dataCodewordsPerBlock:16}]}]},{infoBits:141498,versionNumber:34,alignmentPatternCenters:[6,34,62,90,118,146],errorCorrectionLevels:[{ecCodewordsPerBlock:30,ecBlocks:[{numBlocks:13,dataCodewordsPerBlock:115},{numBlocks:6,dataCodewordsPerBlock:116}]},{ecCodewordsPerBlock:28,ecBlocks:[{numBlocks:14,dataCodewordsPerBlock:46},{numBlocks:23,dataCodewordsPerBlock:47}]},{ecCodewordsPerBlock:30,ecBlocks:[{numBlocks:44,dataCodewordsPerBlock:24},{numBlocks:7,dataCodewordsPerBlock:25}]},{ecCodewordsPerBlock:30,ecBlocks:[{numBlocks:59,dataCodewordsPerBlock:16},{numBlocks:1,dataCodewordsPerBlock:17}]}]},{infoBits:145311,versionNumber:35,alignmentPatternCenters:[6,30,54,78,102,126,150],errorCorrectionLevels:[{ecCodewordsPerBlock:30,ecBlocks:[{numBlocks:12,dataCodewordsPerBlock:121},{numBlocks:7,dataCodewordsPerBlock:122}]},{ecCodewordsPerBlock:28,ecBlocks:[{numBlocks:12,dataCodewordsPerBlock:47},{numBlocks:26,dataCodewordsPerBlock:48}]},{ecCodewordsPerBlock:30,ecBlocks:[{numBlocks:39,dataCodewordsPerBlock:24},{numBlocks:14,dataCodewordsPerBlock:25}]},{ecCodewordsPerBlock:30,ecBlocks:[{numBlocks:22,dataCodewordsPerBlock:15},{numBlocks:41,dataCodewordsPerBlock:16}]}]},{infoBits:150283,versionNumber:36,alignmentPatternCenters:[6,24,50,76,102,128,154],errorCorrectionLevels:[{ecCodewordsPerBlock:30,ecBlocks:[{numBlocks:6,dataCodewordsPerBlock:121},{numBlocks:14,dataCodewordsPerBlock:122}]},{ecCodewordsPerBlock:28,ecBlocks:[{numBlocks:6,dataCodewordsPerBlock:47},{numBlocks:34,dataCodewordsPerBlock:48}]},{ecCodewordsPerBlock:30,ecBlocks:[{numBlocks:46,dataCodewordsPerBlock:24},{numBlocks:10,dataCodewordsPerBlock:25}]},{ecCodewordsPerBlock:30,ecBlocks:[{numBlocks:2,dataCodewordsPerBlock:15},{numBlocks:64,dataCodewordsPerBlock:16}]}]},{infoBits:152622,versionNumber:37,alignmentPatternCenters:[6,28,54,80,106,132,158],errorCorrectionLevels:[{ecCodewordsPerBlock:30,ecBlocks:[{numBlocks:17,dataCodewordsPerBlock:122},{numBlocks:4,dataCodewordsPerBlock:123}]},{ecCodewordsPerBlock:28,ecBlocks:[{numBlocks:29,dataCodewordsPerBlock:46},{numBlocks:14,dataCodewordsPerBlock:47}]},{ecCodewordsPerBlock:30,ecBlocks:[{numBlocks:49,dataCodewordsPerBlock:24},{numBlocks:10,dataCodewordsPerBlock:25}]},{ecCodewordsPerBlock:30,ecBlocks:[{numBlocks:24,dataCodewordsPerBlock:15},{numBlocks:46,dataCodewordsPerBlock:16}]}]},{infoBits:158308,versionNumber:38,alignmentPatternCenters:[6,32,58,84,110,136,162],errorCorrectionLevels:[{ecCodewordsPerBlock:30,ecBlocks:[{numBlocks:4,dataCodewordsPerBlock:122},{numBlocks:18,dataCodewordsPerBlock:123}]},{ecCodewordsPerBlock:28,ecBlocks:[{numBlocks:13,dataCodewordsPerBlock:46},{numBlocks:32,dataCodewordsPerBlock:47}]},{ecCodewordsPerBlock:30,ecBlocks:[{numBlocks:48,dataCodewordsPerBlock:24},{numBlocks:14,dataCodewordsPerBlock:25}]},{ecCodewordsPerBlock:30,ecBlocks:[{numBlocks:42,dataCodewordsPerBlock:15},{numBlocks:32,dataCodewordsPerBlock:16}]}]},{infoBits:161089,versionNumber:39,alignmentPatternCenters:[6,26,54,82,110,138,166],errorCorrectionLevels:[{ecCodewordsPerBlock:30,ecBlocks:[{numBlocks:20,dataCodewordsPerBlock:117},{numBlocks:4,dataCodewordsPerBlock:118}]},{ecCodewordsPerBlock:28,ecBlocks:[{numBlocks:40,dataCodewordsPerBlock:47},{numBlocks:7,dataCodewordsPerBlock:48}]},{ecCodewordsPerBlock:30,ecBlocks:[{numBlocks:43,dataCodewordsPerBlock:24},{numBlocks:22,dataCodewordsPerBlock:25}]},{ecCodewordsPerBlock:30,ecBlocks:[{numBlocks:10,dataCodewordsPerBlock:15},{numBlocks:67,dataCodewordsPerBlock:16}]}]},{infoBits:167017,versionNumber:40,alignmentPatternCenters:[6,30,58,86,114,142,170],errorCorrectionLevels:[{ecCodewordsPerBlock:30,ecBlocks:[{numBlocks:19,dataCodewordsPerBlock:118},{numBlocks:6,dataCodewordsPerBlock:119}]},{ecCodewordsPerBlock:28,ecBlocks:[{numBlocks:18,dataCodewordsPerBlock:47},{numBlocks:31,dataCodewordsPerBlock:48}]},{ecCodewordsPerBlock:30,ecBlocks:[{numBlocks:34,dataCodewordsPerBlock:24},{numBlocks:34,dataCodewordsPerBlock:25}]},{ecCodewordsPerBlock:30,ecBlocks:[{numBlocks:20,dataCodewordsPerBlock:15},{numBlocks:61,dataCodewordsPerBlock:16}]}]}]}),(function(G,y,g){"use strict";Object.defineProperty(y,"__esModule",{value:!0});var p=g(0);function m(o,E,r,a){var F=o.x-E.x+r.x-a.x,d=o.y-E.y+r.y-a.y;if(F===0&&d===0)return{a11:E.x-o.x,a12:E.y-o.y,a13:0,a21:r.x-E.x,a22:r.y-E.y,a23:0,a31:o.x,a32:o.y,a33:1};var D=E.x-r.x,i=a.x-r.x,v=E.y-r.y,A=a.y-r.y,x=D*A-i*v,B=(F*A-i*d)/x,e=(D*d-F*v)/x;return{a11:E.x-o.x+B*E.x,a12:E.y-o.y+B*E.y,a13:B,a21:a.x-o.x+e*a.x,a22:a.y-o.y+e*a.y,a23:e,a31:o.x,a32:o.y,a33:1}}function l(o,E,r,a){var F=m(o,E,r,a);return{a11:F.a22*F.a33-F.a23*F.a32,a12:F.a13*F.a32-F.a12*F.a33,a13:F.a12*F.a23-F.a13*F.a22,a21:F.a23*F.a31-F.a21*F.a33,a22:F.a11*F.a33-F.a13*F.a31,a23:F.a13*F.a21-F.a11*F.a23,a31:F.a21*F.a32-F.a22*F.a31,a32:F.a12*F.a31-F.a11*F.a32,a33:F.a11*F.a22-F.a12*F.a21}}function s(o,E){return{a11:o.a11*E.a11+o.a21*E.a12+o.a31*E.a13,a12:o.a12*E.a11+o.a22*E.a12+o.a32*E.a13,a13:o.a13*E.a11+o.a23*E.a12+o.a33*E.a13,a21:o.a11*E.a21+o.a21*E.a22+o.a31*E.a23,a22:o.a12*E.a21+o.a22*E.a22+o.a32*E.a23,a23:o.a13*E.a21+o.a23*E.a22+o.a33*E.a23,a31:o.a11*E.a31+o.a21*E.a32+o.a31*E.a33,a32:o.a12*E.a31+o.a22*E.a32+o.a32*E.a33,a33:o.a13*E.a31+o.a23*E.a32+o.a33*E.a33}}function c(o,E){for(var r=l({x:3.5,y:3.5},{x:E.dimension-3.5,y:3.5},{x:E.dimension-6.5,y:E.dimension-6.5},{x:3.5,y:E.dimension-3.5}),a=m(E.topLeft,E.topRight,E.alignmentPattern,E.bottomLeft),F=s(a,r),d=p.BitMatrix.createEmpty(E.dimension,E.dimension),D=function(e,C){var t=F.a13*e+F.a23*C+F.a33;return{x:(F.a11*e+F.a21*C+F.a31)/t,y:(F.a12*e+F.a22*C+F.a32)/t}},i=0;i<E.dimension;i++)for(var v=0;v<E.dimension;v++){var A=v+.5,x=i+.5,B=D(A,x);d.set(v,i,o.get(Math.floor(B.x),Math.floor(B.y)))}return{matrix:d,mappingFunction:D}}y.extract=c}),(function(G,y,g){"use strict";Object.defineProperty(y,"__esModule",{value:!0});var p=4,m=.5,l=1.5,s=function(A,x){return Math.sqrt(Math.pow(x.x-A.x,2)+Math.pow(x.y-A.y,2))};function c(A){return A.reduce(function(x,B){return x+B})}function o(A,x,B){var e,C,t,n,k=s(A,x),u=s(x,B),f=s(A,B),M,b,w;return u>=k&&u>=f?(e=[x,A,B],M=e[0],b=e[1],w=e[2]):f>=u&&f>=k?(C=[A,x,B],M=C[0],b=C[1],w=C[2]):(t=[A,B,x],M=t[0],b=t[1],w=t[2]),(w.x-b.x)*(M.y-b.y)-(w.y-b.y)*(M.x-b.x)<0&&(n=[w,M],M=n[0],w=n[1]),{bottomLeft:M,topLeft:b,topRight:w}}function E(A,x,B,e){var C=(c(a(A,B,e,5))/7+c(a(A,x,e,5))/7+c(a(B,A,e,5))/7+c(a(x,A,e,5))/7)/4;if(C<1)throw new Error("Invalid module size");var t=Math.round(s(A,x)/C),n=Math.round(s(A,B)/C),k=Math.floor((t+n)/2)+7;switch(k%4){case 0:k++;break;case 2:k--;break}return{dimension:k,moduleSize:C}}function r(A,x,B,e){var C=[{x:Math.floor(A.x),y:Math.floor(A.y)}],t=Math.abs(x.y-A.y)>Math.abs(x.x-A.x),n,k,u,f;t?(n=Math.floor(A.y),k=Math.floor(A.x),u=Math.floor(x.y),f=Math.floor(x.x)):(n=Math.floor(A.x),k=Math.floor(A.y),u=Math.floor(x.x),f=Math.floor(x.y));for(var M=Math.abs(u-n),b=Math.abs(f-k),w=Math.floor(-M/2),I=n<u?1:-1,h=k<f?1:-1,N=!0,S=n,O=k;S!==u+I;S+=I){var P=t?O:S,T=t?S:O;if(B.get(P,T)!==N&&(N=!N,C.push({x:P,y:T}),C.length===e+1))break;if(w+=b,w>0){if(O===f)break;O+=h,w-=M}}for(var z=[],L=0;L<e;L++)C[L]&&C[L+1]?z.push(s(C[L],C[L+1])):z.push(0);return z}function a(A,x,B,e){var C,t=x.y-A.y,n=x.x-A.x,k=r(A,x,B,Math.ceil(e/2)),u=r(A,{x:A.x-n,y:A.y-t},B,Math.ceil(e/2)),f=k.shift()+u.shift()-1;return(C=u.concat(f)).concat.apply(C,k)}function F(A,x){var B=c(A)/c(x),e=0;return x.forEach(function(C,t){e+=Math.pow(A[t]-C*B,2)}),{averageSize:B,error:e}}function d(A,x,B){try{var e=a(A,{x:-1,y:A.y},B,x.length),C=a(A,{x:A.x,y:-1},B,x.length),t={x:Math.max(0,A.x-A.y)-1,y:Math.max(0,A.y-A.x)-1},n=a(A,t,B,x.length),k={x:Math.min(B.width,A.x+A.y)+1,y:Math.min(B.height,A.y+A.x)+1},u=a(A,k,B,x.length),f=F(e,x),M=F(C,x),b=F(n,x),w=F(u,x),I=Math.sqrt(f.error*f.error+M.error*M.error+b.error*b.error+w.error*w.error),h=(f.averageSize+M.averageSize+b.averageSize+w.averageSize)/4,N=(Math.pow(f.averageSize-h,2)+Math.pow(M.averageSize-h,2)+Math.pow(b.averageSize-h,2)+Math.pow(w.averageSize-h,2))/h;return I+N}catch{return 1/0}}function D(A,x){for(var B=Math.round(x.x);A.get(B,Math.round(x.y));)B--;for(var e=Math.round(x.x);A.get(e,Math.round(x.y));)e++;for(var C=(B+e)/2,t=Math.round(x.y);A.get(Math.round(C),t);)t--;for(var n=Math.round(x.y);A.get(Math.round(C),n);)n++;var k=(t+n)/2;return{x:C,y:k}}function i(A){for(var x=[],B=[],e=[],C=[],t=function(P){for(var T=0,z=!1,L=[0,0,0,0,0],K=function(X){var W=A.get(X,P);if(W===z)T++;else{L=[L[1],L[2],L[3],L[4],T],T=1,z=W;var _=c(L)/7,q=Math.abs(L[0]-_)<_&&Math.abs(L[1]-_)<_&&Math.abs(L[2]-3*_)<3*_&&Math.abs(L[3]-_)<_&&Math.abs(L[4]-_)<_&&!W,V=c(L.slice(-3))/3,x0=Math.abs(L[2]-V)<V&&Math.abs(L[3]-V)<V&&Math.abs(L[4]-V)<V&&W;if(q){var H=X-L[3]-L[4],Y=H-L[2],Q={startX:Y,endX:H,y:P},Z=B.filter(function(U){return Y>=U.bottom.startX&&Y<=U.bottom.endX||H>=U.bottom.startX&&Y<=U.bottom.endX||Y<=U.bottom.startX&&H>=U.bottom.endX&&L[2]/(U.bottom.endX-U.bottom.startX)<l&&L[2]/(U.bottom.endX-U.bottom.startX)>m});Z.length>0?Z[0].bottom=Q:B.push({top:Q,bottom:Q})}if(x0){var $=X-L[4],J=$-L[3],Q={startX:J,y:P,endX:$},Z=C.filter(function(R){return J>=R.bottom.startX&&J<=R.bottom.endX||$>=R.bottom.startX&&J<=R.bottom.endX||J<=R.bottom.startX&&$>=R.bottom.endX&&L[2]/(R.bottom.endX-R.bottom.startX)<l&&L[2]/(R.bottom.endX-R.bottom.startX)>m});Z.length>0?Z[0].bottom=Q:C.push({top:Q,bottom:Q})}}},j=-1;j<=A.width;j++)K(j);x.push.apply(x,B.filter(function(X){return X.bottom.y!==P&&X.bottom.y-X.top.y>=2})),B=B.filter(function(X){return X.bottom.y===P}),e.push.apply(e,C.filter(function(X){return X.bottom.y!==P})),C=C.filter(function(X){return X.bottom.y===P})},n=0;n<=A.height;n++)t(n);x.push.apply(x,B.filter(function(P){return P.bottom.y-P.top.y>=2})),e.push.apply(e,C);var k=x.filter(function(P){return P.bottom.y-P.top.y>=2}).map(function(P){var T=(P.top.startX+P.top.endX+P.bottom.startX+P.bottom.endX)/4,z=(P.top.y+P.bottom.y+1)/2;if(A.get(Math.round(T),Math.round(z))){var L=[P.top.endX-P.top.startX,P.bottom.endX-P.bottom.startX,P.bottom.y-P.top.y+1],K=c(L)/L.length,j=d({x:Math.round(T),y:Math.round(z)},[1,1,3,1,1],A);return{score:j,x:T,y:z,size:K}}}).filter(function(P){return!!P}).sort(function(P,T){return P.score-T.score}).map(function(P,T,z){if(T>p)return null;var L=z.filter(function(j,X){return T!==X}).map(function(j){return{x:j.x,y:j.y,score:j.score+Math.pow(j.size-P.size,2)/P.size,size:j.size}}).sort(function(j,X){return j.score-X.score});if(L.length<2)return null;var K=P.score+L[0].score+L[1].score;return{points:[P].concat(L.slice(0,2)),score:K}}).filter(function(P){return!!P}).sort(function(P,T){return P.score-T.score});if(k.length===0)return null;var u=o(k[0].points[0],k[0].points[1],k[0].points[2]),f=u.topRight,M=u.topLeft,b=u.bottomLeft,w=v(A,e,f,M,b),I=[];w&&I.push({alignmentPattern:{x:w.alignmentPattern.x,y:w.alignmentPattern.y},bottomLeft:{x:b.x,y:b.y},dimension:w.dimension,topLeft:{x:M.x,y:M.y},topRight:{x:f.x,y:f.y}});var h=D(A,f),N=D(A,M),S=D(A,b),O=v(A,e,h,N,S);return O&&I.push({alignmentPattern:{x:O.alignmentPattern.x,y:O.alignmentPattern.y},bottomLeft:{x:S.x,y:S.y},topLeft:{x:N.x,y:N.y},topRight:{x:h.x,y:h.y},dimension:O.dimension}),I.length===0?null:I}y.locate=i;function v(A,x,B,e,C){var t,n,k;try{t=E(e,B,C,A),n=t.dimension,k=t.moduleSize}catch{return null}var u={x:B.x-e.x+C.x,y:B.y-e.y+C.y},f=(s(e,C)+s(e,B))/2/k,M=1-3/f,b={x:e.x+M*(u.x-e.x),y:e.y+M*(u.y-e.y)},w=x.map(function(h){var N=(h.top.startX+h.top.endX+h.bottom.startX+h.bottom.endX)/4,S=(h.top.y+h.bottom.y+1)/2;if(A.get(Math.floor(N),Math.floor(S))){var O=[h.top.endX-h.top.startX,h.bottom.endX-h.bottom.startX,h.bottom.y-h.top.y+1],P=c(O)/O.length,T=d({x:Math.floor(N),y:Math.floor(S)},[1,1,1],A),z=T+s({x:N,y:S},b);return{x:N,y:S,score:z}}}).filter(function(h){return!!h}).sort(function(h,N){return h.score-N.score}),I=f>=15&&w.length?w[0]:b;return{alignmentPattern:I,dimension:n}}})]).default});
/* ===== pack.js ===== */
// つなぐ情報を、QRコードに入る長さに縮める。ブラウザが作る説明文（SDP、約500文字）のうち、毎回変わる所だけを並べる
//   1バイト目 種類（0x5 と、返事かどうか、番地の許可を頼むか）／2バイト 組の番号／32バイト 相手を確かめる指紋／ICE の名前と合言葉／機種と版（案内を合わせるため）／あて先（IPv4、IPv6、mDNS の名前）
const B64 = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/';
const toB = u => { let s = ''; for (let i = 0; i < u.length; i += 3) { const n = u[i] << 16 | (u[i + 1] || 0) << 8 | (u[i + 2] || 0); s += B64[n >> 18] + B64[n >> 12 & 63] + (i + 1 < u.length ? B64[n >> 6 & 63] : '') + (i + 2 < u.length ? B64[n & 63] : ''); } return s; };
const fromB = s => { const o = []; let n = 0, k = 0; for (const c of s) { const v = B64.indexOf(c); if (v < 0) throw Error('文字が違います'); n = n << 6 | v; k += 6; if (k >= 8) { k -= 8; o.push(n >> k & 255); n &= (1 << k) - 1; } } return Uint8Array.from(o); };
const toUrl = u => toB(u).replace(/\+/g, '-').replace(/\//g, '_'), fromUrl = s => fromB(s.replace(/-/g, '+').replace(/_/g, '/'));
const V4 = /^\d{1,3}(\.\d{1,3}){3}$/, UUID = /^([0-9a-f]{8})-([0-9a-f]{4})-([0-9a-f]{4})-([0-9a-f]{4})-([0-9a-f]{12})\.local$/i;
function v6bytes(a) { const [h, t] = a.split('%')[0].split('::'), q = s => s ? s.split(':').map(x => parseInt(x, 16)) : [], H = q(h), T = q(t), L = t === undefined ? H : [...H, ...Array(8 - H.length - T.length).fill(0), ...T]; if (L.length !== 8 || L.some(x => !(x >= 0 && x < 65536))) throw Error('v6'); return L.flatMap(x => [x >> 8, x & 255]); }
const v6text = b => Array.from({ length: 8 }, (_, i) => (b[i * 2] << 8 | b[i * 2 + 1]).toString(16)).join(':');
function hosts(sdp) { // 使うあて先だけを選ぶ：UDP の host。IPv4 を先に6つまで。IPv4 も名前もないときだけ IPv6
  const L = [...sdp.matchAll(/^a=candidate:\S+ 1 udp (\d+) (\S+) (\d+) typ host/gim)].map(m => ({ pri: +m[1], ip: m[2], port: +m[3] })).filter(c => c.port && !/^(127\.|169\.254\.|::1$|fe80:)/i.test(c.ip)), seen = new Set(), U = L.filter(c => !seen.has(c.ip + c.port) && seen.add(c.ip + c.port)).sort((a, b) => b.pri - a.pri), four = U.filter(c => V4.test(c.ip)).slice(0, 6), names = U.filter(c => /\.local$/i.test(c.ip)).slice(0, 2), six = U.filter(c => c.ip.includes(':')).slice(0, 2);
  return four.length || names.length ? [...four, ...names] : six;
}
function pack(sdp, sid, answer, { ask = false, os = 0, ver = 0 } = {}) {
  const g = r => { const m = r.exec(sdp); if (!m) throw Error('つなぐ情報が足りません'); return m[1].trim(); }, uf = g(/^a=ice-ufrag:(.+)$/m), pw = g(/^a=ice-pwd:(.+)$/m), fp = g(/^a=fingerprint:sha-256 (.+)$/im).split(':').map(x => parseInt(x, 16)), H = hosts(sdp), o = [0x50 | (answer ? 1 : 0) | (ask ? 2 : 0), sid >> 8 & 255, sid & 255, ...fp];
  if (fp.length !== 32) throw Error('指紋の長さが違います'); if (!H.length) throw Error('NOHOST');
  const s = uf + pw, tight = /^[A-Za-z0-9+/]+$/.test(s) && s.length % 4 === 0; o.push((tight ? 128 : 0) | uf.length, pw.length); o.push(...(tight ? fromB(s) : [...s].map(c => c.charCodeAt(0))), os & 255, Math.min(255, ver | 0));
  for (const c of H) { const m = UUID.exec(c.ip); if (V4.test(c.ip)) o.push(4, ...c.ip.split('.').map(Number)); else if (m) o.push(1, ...m.slice(1).join('').match(/../g).map(x => parseInt(x, 16))); else if (c.ip.includes(':')) o.push(6, ...v6bytes(c.ip)); else { const n = c.ip.slice(0, 200); o.push(2, n.length, ...[...n].map(x => x.charCodeAt(0))); } o.push(c.port >> 8, c.port & 255); }
  return toUrl(Uint8Array.from(o));
}
function unpack(text) {
  const b = fromUrl(text); let i = 0; const u8 = () => { if (i >= b.length) throw Error('短すぎます'); return b[i++]; }, take = n => { if (i + n > b.length) throw Error('短すぎます'); return b.subarray(i, i += n); }, kind = u8(); if ((kind & 0xf0) !== 0x50) throw Error((kind & 0xf0) === 0x40 ? '前の版のQRコードです' : 'このアプリのQRコードではありません');
  const sid = u8() << 8 | u8(), fp = [...take(32)], a = u8(), tight = !!(a & 128), ul = a & 127, pl = u8(), n = ul + pl; if (tight && n % 4) throw Error('長さが違います'); const s = tight ? toB(take(n * 3 / 4)) : String.fromCharCode(...take(n)), host = []; if (!/^[\x21-\x7e]+$/.test(s)) throw Error('文字が違います'); const os = u8(), ver = u8();
  while (i < b.length) { const t = u8(); let ip; if (t === 4) ip = [...take(4)].join('.'); else if (t === 6) ip = v6text(take(16)); else if (t === 1) { const h = [...take(16)].map(x => x.toString(16).padStart(2, '0')).join(''); ip = `${h.slice(0, 8)}-${h.slice(8, 12)}-${h.slice(12, 16)}-${h.slice(16, 20)}-${h.slice(20)}.local`; } else if (t === 2) { ip = String.fromCharCode(...take(u8())); if (!/^[\w.-]+$/.test(ip)) throw Error('あて先が違います'); } else throw Error('あて先が違います'); host.push({ ip, port: u8() << 8 | u8() }); }
  if (!host.length) throw Error('あて先がありません'); return { answer: !!(kind & 1), ask: !!(kind & 2), sid, os, ver, uf: s.slice(0, ul), pw: s.slice(ul), fp: fp.map(x => x.toString(16).padStart(2, '0').toUpperCase()).join(':'), host };
}
const candLine = (c, k, n = 0) => `candidate:${k + 1 + n * 10} 1 udp ${2122260223 - k * 256 - n * 2048} ${c.ip} ${c.port} typ host generation 0`; // n：呼びかけ直しの回数。まったく同じ文では、ブラウザが「もう知っている」と読みとばす
const cands = (q, n = 0) => q.host.map((c, k) => ({ candidate: candLine(c, k, n), sdpMid: '0', sdpMLineIndex: 0, usernameFragment: q.uf }));
const sdpOf = q => ['v=0', 'o=- 4611731400430051336 2 IN IP4 127.0.0.1', 's=-', 't=0 0', 'a=group:BUNDLE 0', 'm=application 9 UDP/DTLS/SCTP webrtc-datachannel', 'c=IN IP4 0.0.0.0', 'a=ice-ufrag:' + q.uf, 'a=ice-pwd:' + q.pw, 'a=fingerprint:sha-256 ' + q.fp, 'a=setup:' + (q.answer ? 'active' : 'actpass'), 'a=mid:0', 'a=sctp-port:5000', 'a=max-message-size:262144', ...q.host.map((c, k) => 'a=' + candLine(c, k)), ''].join('\r\n');
// あて先がそろうまで待つ（外のサーバーを使わないので、ふつうは一瞬）
const gathered = (pc, ms = 2500) => pc.iceGatheringState === 'complete' ? Promise.resolve() : new Promise(r => { const f = () => { if (pc.iceGatheringState === 'complete') { clearTimeout(t); pc.removeEventListener('icegatheringstatechange', f); r(); } }, t = setTimeout(r, ms); pc.addEventListener('icegatheringstatechange', f); });
// 2台とも同じ番号の口を開いておく。0：値（着くのを待たず、新しいものを優先）　1：合図（必ず届く）
const ports = pc => ({ fast: pc.createDataChannel('v', { negotiated: true, id: 0, ordered: false, maxRetransmits: 0 }), sure: pc.createDataChannel('c', { negotiated: true, id: 1 }) });

// 機種と版。案内の言葉を選ぶのと、つながらないときの記録に使う
const OS = ['そのほか', 'iPhone・iPad', 'Android', 'Mac', 'Windows'];
async function device(n = globalThis.navigator) { const ua = n?.userAgent || '', d = n?.userAgentData; let os = /iPhone|iPad|iPod/.test(ua) || /Mac/.test(n?.platform || '') && n?.maxTouchPoints > 1 ? 1 : /Android/.test(ua) ? 2 : /Mac/.test(ua) ? 3 : /Windows/.test(ua) ? 4 : 0, ver = 0; try { ver = parseInt((await d?.getHighEntropyValues(['platformVersion']))?.platformVersion) || 0; } catch (e) { } ver ||= +(/(?:OS|Android|Version\/)[ ]?(\d+)/.exec(ua)?.[1] || 0); const b = n?.brave ? 'Brave' : /SamsungBrowser/.test(ua) ? 'Samsung' : /Firefox|FxiOS/.test(ua) ? 'Firefox' : /Edg/.test(ua) ? 'Edge' : /Chrome|CriOS/.test(ua) ? 'Chrome' : /Safari/.test(ua) ? 'Safari' : '?', v = /(?:SamsungBrowser|Firefox|FxiOS|EdgA?|Chrome|CriOS|Version)\/(\d+)/.exec(ua)?.[1] || ''; return { os, ver, browser: b, bver: v, name: `${OS[os]}${ver || ''} ${b}${v}` }; }
const kinds = L => { const c = { v4: 0, v6: 0, 名: 0 }; for (const h of L || []) c[V4.test(h.ip) ? 'v4' : h.ip.includes(':') ? 'v6' : '名']++; return Object.entries(c).filter(x => x[1]).map(x => x.join('×')).join('+') || 'なし'; }; // 番地そのものは出さない
async function tally(pc) { const o = { sent: 0, got: 0, back: 0 }; try { for (const r of (await pc.getStats()).values()) if (r.type === 'candidate-pair') { o.sent += r.requestsSent || 0; o.got += r.requestsReceived || 0; o.back += r.responsesReceived || 0; } } catch (e) { } return o; } // 呼びかけを、送った数、届いた数、返事が来た数

/* ===== take.js ===== */
// パソコンの側：QRコードを出し、返事を読み、届いた値を機器と同じ「1行の文字」にして渡す。アプリに入れる部品（画面は join.js）
//   うまくいかないときは、前のつなぎを待たせたまま、新しいQRコードを出せる（tries）。先につながったものを使い、残りは片づける
const PHONE_PAGE = 'https://www.634nakajima.com/kankaku-henkan/phone/', PHONE_VER = '1.3';
class PhoneLink {
  constructor({ line, change, page }) { this.line = line; this.change = change; this.page = page || PHONE_PAGE; this.state = 'off'; this.tries = []; this.reset(); this.want = { move: true, turn: true, touch: true }; } // state：off / wait（QRを見せている）/ join（返事を読んだ）/ on / lost
  reset() { this.last = 0; this.off = null; this.outN = 0; this.got = this.miss = 0; this.lag = []; this.rtt = []; this.at = -1e9; this.info = null; this.T = this.pc = this.p = this.q = null; }
  set(s) { if (this.state !== s) { this.state = s; this.change?.(s); } }
  async offer(RTC = globalThis.RTCPeerConnection, ask = false) { // スマホに読ませるアドレスを返す。カメラの許可をもらったあとに呼ぶと、本当の番地（192.168.…）が入って、つながりやすい
    if (this.T) this.close(); if (!this.tries.length) this.reset(); while (this.tries.length > 2) this.drop(this.tries.shift()); const pc = new RTC({ iceServers: [] }), t = { pc, p: ports(pc), sid: 1 + Math.floor(Math.random() * 65534), at: performance.now(), q: null, n: 0 }; this.tries.push(t);
    const up = () => { if (t.p.fast.readyState === 'open' && t.p.sure.readyState === 'open' && !this.T && this.tries.includes(t)) { this.T = t; this.pc = pc; this.p = t.p; this.q = t.q; for (const x of this.tries) if (x !== t) this.drop(x); this.tries = [t]; this.tellWant(); this.ping(); this.set('on'); } };
    t.p.fast.onopen = t.p.sure.onopen = up; t.p.fast.onmessage = e => { if (this.T === t) this.hear(e.data); }; t.p.sure.onmessage = e => { if (this.T === t) this.word(e.data); }; t.p.sure.onclose = () => { if (this.T === t && this.state !== 'off') this.set('lost'); };
    await pc.setLocalDescription(await pc.createOffer()); await gathered(pc); if (!this.tries.includes(t)) return null; t.host = hosts(pc.localDescription.sdp); const code = pack(pc.localDescription.sdp, t.sid, false, { ask }); this.set('wait'); if (!this.timer) this.timer = setInterval(() => this.tick(), 500); return this.page + '#' + code;
  }
  drop(t) { setTimeout(() => t.pc.close(), 0); }
  async accept(text) { // 読んだ文字が返事なら受け取る。true：受け取った　文字：受け取れない理由　false：関係のない文字
    let q; const s = text.normalize('NFKC').replace(/[\s\u200b-\u200d\u2060\ufeff]+/g, ''), m = /(?:^|#)([A-Za-z0-9_-]{40,})$/.exec(s); if (!m) return false; try { q = unpack(m[1]); } catch (e) { return /前の版/.test(e.message) ? 'スマホのページが古い版です。スマホのページを閉じて、いま出ているQRコードを読み直してください。' : false; }
    if (!q.answer) return 'これは、スマホで読むほうのQRコードです。スマホの画面に出たQRコードを映してください。'; const t = this.tries.find(x => x.sid === q.sid); if (!t) return '前のQRコードへの返事です。スマホのカメラで、いま出ているQRコードを読み直してください。'; if (t.q) return t.q.fp === q.fp ? 'この返事は、もう読んであります。つながるのを待っています。' : 'スマホの側で作り直された返事です。スマホのカメラで、いま出ているQRコードを読み直してください。';
    t.q = q; t.joinAt = performance.now(); this.q = q; this.set('join'); await t.pc.setRemoteDescription({ type: 'answer', sdp: sdpOf(q) }); return true;
  }
  tick() { const now = performance.now(); if (this.T) this.ping(); if (this.state === 'on' && now - this.at > 2500 && now - (this.onAt || 0) > 4000) this.set('lost'); for (const t of this.tries) if (t.q && (this.T ? this.state === 'lost' : now - t.joinAt > 5000) && ++t.n % 6 === 0) for (const c of cands(t.q, t.n / 6)) t.pc.addIceCandidate(c).catch(() => 0); }
  ping() { this.put(this.p?.fast, '?' + Math.round(performance.now() * 10) / 10); }
  put(ch, s) { try { if (ch?.readyState === 'open') ch.send(s); } catch (e) { } }
  tellWant() { this.onAt = performance.now(); this.put(this.p?.sure, 'want ' + Object.keys(this.want).filter(k => this.want[k]).join(' ')); }
  choose(o) { Object.assign(this.want, o); this.tellWant(); }
  say(s) { this.put(this.p?.sure, s); }
  out(s) { this.put(this.p?.fast, '=' + (this.outN = (this.outN || 0) + 1) + ' ' + s); } // 振動と画面の色。届かないこともあるので、使う側が送り直す
  hear(s) {
    if (!this.pc) return; const now = performance.now(); this.at = now; if (this.state === 'lost') this.set('on'); if (s[0] === '!') { const [a, b] = s.slice(1).split(' ').map(Number), r = now - a; if (!(r >= 0 && r < 5000)) return; this.rtt.push([r, b - (a + r / 2)]); if (this.rtt.length > 40) this.rtt.shift(); this.off = this.rtt.reduce((p, q) => q[0] <= p[0] ? q : p)[1]; return; } // いちばん速く返った回から、2台の時計のずれを決める
    for (const l of s.split('\n')) { const m = /^(\d+),([\d.]+)\|(.*)$/.exec(l); if (!m) continue; const n = +m[1]; if (n <= this.last) continue; if (this.last) this.miss += n - this.last - 1; this.last = n; this.got++; const t = this.off === null ? now : Math.min(now, +m[2] - this.off); if (this.off !== null) { this.lag.push(now - (+m[2] - this.off)); if (this.lag.length > 600) this.lag.shift(); } this.line(m[3], t / 1000); }
  }
  word(s) { if (!this.pc) return; this.at = performance.now(); if (s === 'bye') { this.stop(); return this.set('off'); } if (s.startsWith('info ')) { try { this.info = JSON.parse(s.slice(5)); } catch (e) { } this.change?.(this.state); } }
  get stats() { const q = (a, p) => a.length ? a.slice().sort((x, y) => x - y)[Math.min(a.length - 1, Math.floor(a.length * p))] : null; return { got: this.got, miss: this.miss, lag: q(this.lag, .5), lag95: q(this.lag, .95), rtt: q(this.rtt.map(x => x[0]), .5) }; }
  async route() { // どこまで届いているか。スマホの呼びかけ（got）は、返事のQRコードを読む前でも届く
    const o = { sent: 0, got: 0, back: 0 }; for (const t of this.tries) { const r = await tally(t.pc); for (const k in o) o[k] += r[k]; } return { ...o, heard: o.got > 0 || o.back > 0 };
  }
  async diag() { // そのまま送ってもらうための短い記録。番地や名前は入れない
    const me = await device(), r = await this.route(), t = [...this.tries].reverse().find(x => x.q) || this.tries.at(-1), per = async n => { try { return (await navigator.permissions.query({ name: n })).state; } catch (e) { return '-'; } }; return [`スマホ入力${PHONE_VER}`, `PC ${me.name} ${kinds(t?.host)}`, t?.q ? `スマホ ${OS[t.q.os] || '?'}${t.q.ver || ''} ${kinds(t.q.host)}` : 'スマホ 返事はまだ', `合図 受${r.got} 送${r.sent} 返${r.back}`, `状態 ${t?.pc.iceConnectionState || '-'} ${this.tries.length}本目 ${t ? Math.round((performance.now() - t.at) / 1000) : 0}秒`, `許可 カメラ:${await per('camera')} LN:${await per('local-network-access')}`].join('／');
  }
  stop() { clearInterval(this.timer); this.timer = 0; const L = this.tries; this.tries = []; this.T = this.pc = this.p = null; setTimeout(() => L.forEach(t => t.pc.close()), 150); }
  close() { if (!this.tries.length) return; this.put(this.p?.sure, 'bye'); this.stop(); this.set('off'); }
}

/* ===== join.js ===== */
// つなぐ小窓の中身：左にQRコード、右にカメラ。スマホの返事を読んだら自動でつなぐ。アプリでは openDialog の中に入れる
const mk = (t, p = {}, ...k) => { const e = Object.assign(document.createElement(t), p); e.append(...k.filter(x => x !== null && x !== undefined)); return e; };
function drawQR(cv, text, level = 'M') { const q = qrcode(0, level); q.addData(text, 'Byte'); q.make(); const n = q.getModuleCount(), k = Math.max(4, Math.floor(720 / (n + 8))), w = (n + 8) * k; cv.width = cv.height = w; const g = cv.getContext('2d'); g.fillStyle = '#fff'; g.fillRect(0, 0, w, w); g.fillStyle = '#000'; for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) if (q.isDark(y, x)) g.fillRect((x + 4) * k, (y + 4) * k, k, k); return n; }
class Eye { // カメラに映ったQRコードを読む。ブラウザに読む機能があればそれも使い、なければ jsQR だけで読む
  constructor(video, found) { this.v = video; this.found = found; this.cv = document.createElement('canvas'); this.on = false; this.turn = 0; }
  async start(id) { this.stop(); this.on = true; const s = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 1280 }, height: { ideal: 720 }, ...(id ? { deviceId: { exact: id } } : {}) } }); if (!this.on) { s.getTracks().forEach(t => t.stop()); return; } this.s = s; this.v.srcObject = s; await this.v.play().catch(() => 0); try { this.nat = globalThis.BarcodeDetector && (await BarcodeDetector.getSupportedFormats()).includes('qr_code') ? new BarcodeDetector({ formats: ['qr_code'] }) : null; } catch (e) { this.nat = null; } this.loop(); }
  async loop() { const mine = this.s; while (this.on && this.s === mine) { await new Promise(r => setTimeout(r, 90)); try { const t = await this.look(); if (t && this.on && this.s === mine) await this.found(t); } catch (e) { console.warn('qr', e); } } }
  async look() { const v = this.v, w = v.videoWidth, h = v.videoHeight; if (!w) return null; if (this.nat && ++this.turn % 3) { const r = await this.nat.detect(v).catch(() => { this.nat = null; return []; }); return r[0]?.rawValue || null; } const how = this.way = ((this.way || 0) + 1) % 3, k = how === 1 ? 1 : Math.min(1, 960 / w), W = Math.min(960, Math.round(w * k)), H = Math.min(720, Math.round(h * k)), c = this.cv; if (c.width !== W) c.width = W; if (c.height !== H) c.height = H; const g = c.getContext('2d', { willReadFrequently: true }); g.filter = how === 2 ? 'blur(1px)' : 'none'; g.drawImage(v, (W - w * k) / 2, (H - h * k) / 2, w * k, h * k); // 全体、まん中を拡大、ざらつきをならした全体、を順に試す
    return jsQR(g.getImageData(0, 0, W, H).data, W, H, { inversionAttempts: 'dontInvert' })?.data || null; }
  stop() { this.on = false; this.s?.getTracks().forEach(t => t.stop()); this.s = null; this.v.srcObject = null; }
}
const jcopy = (get, label) => { const b = mk('button', { className: 'link', type: 'button', textContent: label }); b.onclick = async () => { try { await navigator.clipboard.writeText(await get()); b.textContent = 'コピーしました'; } catch (e) { b.textContent = 'コピーできませんでした'; } setTimeout(() => b.textContent = label, 1600); }; return b; };
// つながらないときの案内。スマホの機種と、どこまで届いたかで、先に試すことを変える
function phoneHelp(q, mac = /Mac/.test(navigator.platform)) {
  const android = !q || q.os === 2, L = [], A = ['スマホ（Android）の許可', `スマホの「設定」→「アプリ」→「Chrome」→「権限」→「付近のデバイス」を「許可する」にします。Android 17からは、これがないと、Chromeは同じWi-Fiの機器と通信できません。${q?.os === 2 && q.ver && q.ver < 17 ? `（このスマホはAndroid ${q.ver}なので、項目がなければとばします）` : ''}`], M = ['Macの許可', '「システム設定」→「プライバシーとセキュリティ」→「ローカルネットワーク」で、お使いのブラウザをオンにします。そのあとブラウザを終了して、開き直します。'];
  if (android) L.push(A); if (mac) L.push(M); if (q?.os === 1) L.push(['スマホ（iPhone）', 'いま出ているQRコードを読み直し、カメラの許可をたずねられたら「許可」を押します。映像は使わず、つなぐ番地を知るためだけに使います。']);
  L.push(['Wi-Fi', '2台を同じ名前のWi-Fiにつなぎ、VPNを切ります。ゲスト用のWi-Fiや、ルーターの「プライバシーセパレーター」（端末どうしの通信を止める設定）は、使わないようにします。'], ['スマホのテザリング', '上がうまくいかないときや、会場のWi-Fiで使います。スマホの「設定」→「ネットワークとインターネット」→「テザリング」でWi-Fiのテザリングをオンにします（iPhoneは「インターネット共有」）。パソコンのWi-Fiの一覧からスマホの名前を選び、新しく出るQRコードを読み直します。']); return L;
}
function joinBox(link, { done, cancel } = {}) {
  const cv = mk('canvas', { className: 'jqr' }), v = mk('video', { muted: true, playsInline: true }), msg = mk('p', { className: 'jmsg', textContent: 'カメラを用意しています…' }), knock = mk('p', { className: 'jknock' }), help = mk('div', { className: 'jhelp', hidden: true }), swap = mk('button', { className: 'link', type: 'button', textContent: 'カメラを替える', hidden: true }), typed = mk('input', { type: 'text', placeholder: 'スマホの「文字でコピー」を貼り付け', autocomplete: 'off', spellcheck: false }); msg.setAttribute('role', 'status'); cv.setAttribute('role', 'img'); cv.setAttribute('aria-label', 'スマホのカメラで読むQRコード'); typed.setAttribute('aria-label', 'スマホの返事の文字');
  let cams = [], at = 0, addr = '', dead = false, joined = 0, renew = 0, watching = false; const url = jcopy(async () => addr, 'アドレスをコピー'), one = mk('section', {}, mk('h3', {}, mk('i', { textContent: '1' }), 'スマホのカメラで、これを読む'), mk('div', { className: 'jpic' }, cv), mk('p', { textContent: '出てきたページを開いて「はじめる」を押すと、スマホにもQRコードが出ます。' }), knock, url), two = mk('section', {}, mk('h3', {}, mk('i', { textContent: '2' }), 'スマホの画面を、ここに映す'), mk('div', { className: 'jpic jcam' }, v), msg, swap), box = mk('div', { className: 'join' }, mk('div', { className: 'jtwo' }, one, two), help, mk('details', {}, mk('summary', { textContent: 'カメラで読めないとき' }), mk('p', { textContent: 'スマホのQRコードの下にある「文字でコピー」を押し、その文字をパソコンへ送って、ここに貼り付けます。' }), typed));
  const tellMsg = (t, bad) => { msg.textContent = t; msg.classList.toggle('bad', !!bad); }, ask = 'スマホを画面に近づけて、QRコード全体を映してください。';
  const read = async t => { const r = await link.accept(t); if (r === true) { joined = performance.now(); eye.stop(); two.classList.add('got'); tellMsg('読めました。つないでいます…'); } else if (r) tellMsg(r, true); return r; }, eye = new Eye(v, read);
  const look = async () => { eye.stop(); await eye.start(cams[at]?.deviceId); cams = (await navigator.mediaDevices.enumerateDevices()).filter(d => d.kind === 'videoinput'); const id = eye.s?.getVideoTracks()[0]?.getSettings().deviceId; at = Math.max(0, cams.findIndex(c => c.deviceId === id)); swap.hidden = cams.length < 2; };
  const fresh = async again => { two.classList.remove('got'); joined = 0; addr = await link.offer(undefined, again) || addr; if (dead) { if (!link.box && link.state === 'wait') link.close(); return; } box.dataset.addr = addr; drawQR(cv, addr); };
  const watch = async () => { // つながったか、スマホの合図が届いているかを、0.5秒おきに見る
    if (dead || watching) return; if (link.T) { box.close(); return done?.(); } watching = true; const r = await link.route().catch(() => null); watching = false; if (dead) return; if (r) { knock.textContent = r.got ? 'スマホからの合図が届きました' : ''; knock.classList.toggle('ok', !!r.got); }
    if (joined && performance.now() - joined > 10000 && !renew) { renew = 1; const q = link.q; await trouble(q, r); try { await fresh(true); await look(); } catch (e) { console.warn(e); } if (!dead && !link.T) tellMsg(`まだつながりません。下の「試すこと」を見てください。直れば、このまま自動でつながります。つながらないときのために、新しいQRコードも出しました。`, true); renew = 0; }
  }, timer = setInterval(watch, 500);
  const trouble = async (q, r) => { const code = mk('code', { textContent: await link.diag() }); help.replaceChildren(mk('h3', { textContent: r?.got ? 'スマホの合図は届いていますが、こちらの返事が届いていません' : 'スマホの合図が、パソコンに届いていません' }), mk('b', { textContent: '試すこと（上から順に）' }), mk('ol', {}, ...phoneHelp(q).map(([a, t]) => mk('li', {}, mk('b', { textContent: a + '　' }), t))), mk('p', { className: 'jdiag' }, mk('b', { textContent: 'いまの様子　' }), code), jcopy(() => link.diag(), 'いまの様子をコピー')); help.hidden = false; };
  const go = async () => { // カメラの許可を先にもらう。許可があると、QRコードに本当の番地が入り、スマホから見つけやすい
    let cam = true; try { await look(); } catch (e) { cam = false; box.querySelector('details').open = true; tellMsg(e.name === 'NotAllowedError' ? 'カメラが許可されていません。アドレス欄の左のボタンから、カメラを許可してください。' : 'カメラを使えません。ほかのアプリが使っていないか、確かめてください。', true); }
    if (dead) return eye.stop(); try { await fresh(false); if (cam) tellMsg(ask); } catch (e) { console.error(e); tellMsg(e.message === 'NOHOST' ? 'ネットワークにつながっていません。Wi-Fiを確かめて、開き直してください。' : 'このブラウザでは用意できませんでした。Google Chrome で開いてください。', true); }
  };
  swap.onclick = async () => { const next = cams[(at + 1) % cams.length]; at = (at + 1) % cams.length; try { eye.stop(); await eye.start(next.deviceId); tellMsg(ask); } catch (e) { tellMsg('このカメラは使えませんでした。もう一度押すと、次のカメラに替わります。', true); } };
  let typing = 0; typed.oninput = () => { clearTimeout(typing); const s = typed.value; if (!s.trim()) return; typing = setTimeout(async () => { const r = await read(s); if (r === false) tellMsg('返事の文字ではないようです。スマホで「文字でコピー」を押し直して、全部を貼り付けてください。', true); else typed.value = ''; }, 250); };
  let was = false; const gone = setInterval(() => { const d = box.closest('dialog'); if (box.isConnected && (!d || d.open)) was = true; else if (was || dead) box.close(); }, 400); // 小窓が閉じられたり、片づけられたりしたら、カメラも止める
  box.close = () => { if (dead) return; dead = true; clearInterval(gone); clearInterval(timer); eye.stop(); if (link.box !== box) return; link.box = null; if (link.state === 'wait' || link.state === 'join') { link.close(); cancel?.(); } }; link.box?.close(); link.box = box; go(); return box; // link.box：いま使っている小窓。前の小窓が、あとから新しいつなぎを切らないようにする
}

return { PhoneLink, joinBox };
})();
/* ---------- スマホをセンサとしてつなぐ（部品 PhoneLink と joinBox を、アプリの機器のしくみに渡す） ---------- */
const PHONE_CH = /^p(a[xyz]|g[xyz]|[tnxyv])$/, PHONE_SET = [['move', '傾きと振り'], ['turn', '回転'], ['touch', '画面のタッチ']];
Object.assign(Device.prototype, {
  addPhone() { this.phone = new PhoneLink({ line: (s, t) => s[0] === '#' ? this.told(s) : this.hear(readLine(s), t), change: s => this.phoned(s) }); },
  phoned(s) { const was = this.phoneWas; this.phoneWas = s; // スマホの様子は1秒ごとに届く。描き直すのは、つながり方が変わったときだけ
    // つながったら「機器」のモードにし、切れたら、さわったままの値が残らないように離したことにする
    if (s === 'on') this.use('usb'); else if (s === 'lost' || s === 'off') { const L = [...this.chans.keys()].filter(k => /^p[tnxyv]$/.test(k)); if (L.length) this.hear(L.map(k => [k, 0])); } if (s === 'off') { this.forget(k => PHONE_CH.test(k)); if (this.usb.state === 'off') this.use('try'); } this.changed(); if (s !== was && (s === 'on' || s === 'off')) renderSoon();
  },
  full(k) { // 値が16個を超えたら、あとからつないだボードの値が入るように、スマホの「回転」を外す
    if (!this.handy || PHONE_CH.test(k) || !this.phone.want.turn) return; this.phone.choose({ turn: false }); setTimeout(() => this.forget(c => /^pg[xyz]$/.test(c)), 400); say('値は16個までなので、スマホの「回転」を外しました');
  },
  forget(f) { for (const m of [this.chans, this.inKind]) for (const k of [...m.keys()]) if (f(k)) m.delete(k); this.grid.clear(); }, // 来なくなった値の名前を、一覧から外す
});
Object.defineProperties(Device.prototype, { wired: { get() { return this.usb.state !== 'off'; } }, handy: { get() { return this.phone.state === 'on' || this.phone.state === 'lost'; } } }); // wired：USBの機器　handy：スマホ
function openPhone() {
  const D = S.dev, n = [...D.chans.keys()].filter(k => D.real && !PHONE_CH.test(k)).length; if (!D.handy) D.phone.want.turn = n <= 5; // 値は合わせて16個まで。ボードの値が多いときは、回転を外しておく
  const box = joinBox(D.phone, { done: () => { $('#dlg').close(); say(S.trigs.some(t => t.kind === 'act' && !D.ready(t)) ? 'スマホとつながりました。次に、カードの「あと1つ」を押して、覚えさせてください。' : 'スマホとつながりました'); } }); openDialog('pick phone', el('h2', { textContent: 'スマホをつなぐ' }), box);
}
const cutPhone = () => S.dev.phone.close(), cutAll = async () => { if (S.dev.handy) cutPhone(); if (S.dev.wired) await unplug(); }, phoneKnobs = () => el('div', { className: 'row gap' }, ...PHONE_SET.map(([k, name]) => { const i = el('input', { type: 'checkbox', checked: S.dev.phone.want[k] }); i.onchange = () => { S.dev.phone.choose({ [k]: i.checked }); if (!i.checked) setTimeout(() => S.dev.forget(c => PHONE_CH.test(c)), 400); }; return el('label', { className: 'pick1' }, i, name); }));
/* スマホだけが震えているときの番人：モーターの番人（4秒ごとに1.1秒の休み）より、短い間隔で確かめる */
//   振りつづける間は「1.6秒ふるえる → 短く休んで、まだ振っているかを見る」をくり返す。手を止めれば、長くて2秒ほどで震えも止まる。まだ振っていると分かったら、休みはそこで終わる
//   soft：いま震えているのがスマホだけか　sure：最後に手の動きを確かめた時刻
const PHONE_PACE = { settle: .3, after: 1.6, gap: 1 }, MOTOR_PACE = { settle: SETTLE, after: GAP_AFTER, gap: GAP };
Guard.prototype.look = function (t, level, M, on, soft, sure = -1e9) {
  const dt = this.last === null ? 0 : clamp(t - this.last, 0, .2); this.last = t; if (level > .03) { this.at = t; this.soft = !!soft; } const P = this.soft ? PHONE_PACE : MOTOR_PACE; this.shaky = t - this.at < P.settle; this.blind = this.shaky && !M?.safe; this.deaf = t - this.at < P.settle && !M?.hitSafe;
  if (this.soft && t < this.gap && sure > this.at) this.gap = t; if (on) this.busy += dt; else if (t > this.gap) this.busy = 0; if (this.busy > P.after) { this.busy = 0; this.gap = t + P.gap; } return this.blind;
};
/* ---------- スマホを出力にも使う：振動と画面の色 ---------- */
//   色の決め方と、速い点滅のおさえ方は、NeoPixel と同じ部品（Pixels、Calm、Blinks）を使う。画面は目の近くにあるので、おさえるのを切る設定は出さない
//   振動は、エフェクトの強い所だけ震える並び（ブラウザからは強さを変えられず、続けると長引いて感じられる）。「センサに響くおそれのある出力」に数える。番人（Guard）が、震えている間の動きを手の動きと取り違えないようにする。さわった値（pt など）は、震えても変わらないので、そのまま読む
// 出力のバーが強い所だけ震わせる。先生のAndroidでは、止める命令（vibrate(0)）が効かず、短い震えで上書きすると止まる（2026-12-26に「震えの確かめ」で分かった）。だから、止める所はすべて上書きにする
const PLAN_DT = 5, PLAN_ON = 40, PLAN_FIRST = 80, PLAN_REST = 45, PLAN_CAP = 1000, PLAN_MAX = 97; // 計算の刻み、1回の最短、できれば確保したい長さ、休みの最短、1回に頼む上限（ミリ秒）、並びの長さ（Chromeは99個まで）
const HARD = .5, WEAK = .4, FAINT = .12, grainGap = v => mix(240, 30, clamp((v - FAINT) / .8) ** .8); // 強い所の始まりと終わり、粒を打つ下限。粒の間：弱い所はまばら、強い所は詰まる
const slowRise = (y, dt = PLAN_DT) => { const a = y.findIndex(v => v > HARD); if (a * dt <= 150) return false; const b = y.findIndex((v, i) => i > a && v < WEAK); return ((b < 0 ? y.length : b) - a) * dt > 300; }; // ゆっくり強くなって続くもの（すーっ、とろり、ふわふわ）か
function phonePlan(y, how = 'beat', dt = PLAN_DT) { // y：これから先の強さ（いちばん強い所が1）。返り値：[[始まり, 長さ], …]（ミリ秒）　how：beat 強い所だけ震える、grain 粒で表す、none 震わせない
  let out = []; if (how === 'none') return out;
  if (how === 'grain') { for (let t = 0; t < y.length * dt;) { const v = y[Math.floor(t / dt)]; if (v < FAINT) { t += dt; continue; } out.push([t, PLAN_ON]); t += PLAN_ON + grainGap(v); } }
  else { const R = []; let on = -1; for (let i = 0; i <= y.length; i++) { const v = y[i] ?? 0; if (on < 0 ? v > HARD : v < WEAK) { if (on < 0) on = i; else { R.push([on * dt, (i - on) * dt]); on = -1; } } }
    R.forEach(([t, n], i) => { const p = out.at(-1), next = R[i + 1]?.[0] ?? 1e9, len = Math.max(n, PLAN_ON, Math.min(PLAN_FIRST, next - t - PLAN_REST)); if (p && t < p[0] + p[1] + PLAN_REST - 15) p[1] = Math.max(p[1], t + n - p[0]); else out.push([t, len]); }); } // 短い山は、次の山までに余裕があれば、感じとれる長さまでのばす
  return out.map(([t, n]) => [Math.round(t), Math.round(n)]).slice(0, (PLAN_MAX + 1) / 2);
}
class PulseGate { // 出力のバーを毎コマ見て、いま頼む震えを決める。返り値：0 何もしない、正の数 その長さだけ震わせる、-1 すぐ止める
  constructor() { this.at = this.till = -1e9; this.gate = 0; this.cap = false; }
  step(v, how, now, fresh, ahead) { // v：いまの強さ（いちばん強い所が1）　fresh：新しい反応が来た　ahead()：これから先の強さ
    const live = now < this.till; if (how === 'none') v = 0; const ask = (ms, gap) => { this.at = now; this.till = now + ms; this.gate = this.till + gap; return ms; }, halt = rest => { this.till = now; this.gate = now + rest; this.cap = false; return -1; };
    if (how !== 'beat') { if (live && this.till - now > PLAN_ON) return halt(PLAN_REST); this.cap = false; if (v < FAINT || now < this.gate - 4) return 0; return ask(PLAN_ON, grainGap(v)); }
    if (live) { if (v < WEAK && this.till - now > 60 && !ahead().slice(0, 50 / PLAN_DT).some(x => x > HARD)) return halt(PLAN_REST); if (fresh && now - this.at > 120 && this.till - now > 60) return halt(PLAN_REST); if (!(this.cap && this.till - now < 40 && v > WEAK)) return 0; } // 続けて反応したときは、いったん切って、1回ずつ分かるようにする
    else if (v <= HARD || now < this.gate - 4) return 0;
    const n = phonePlan(ahead())[0], ms = Math.min(PLAN_CAP, n && n[0] < 40 ? n[0] + n[1] : PLAN_FIRST); this.cap = ms >= PLAN_CAP; return ask(ms, this.cap ? 0 : PLAN_REST - 15);
  }
}
const planText = P => { let s = [], e = P[0]?.[0] || 0; for (const [t, n] of P) { if (s.length) s.push(Math.max(1, t - e)); s.push(n); e = t + n; } return (P[0]?.[0] || 0) + ' ' + s.join('-'); }; // 始まりまでの待ち　震える-休む-震える-…
function phoneAhead(p, t, now, end) { // カード1枚の、これから先の強さ。t、now、end は音の時計（秒）。end：反応が終わるとみなす時刻。そのあとは0.35秒で消える
  const c = p.c; if (!p.kicks.length || c.on === false) return 0; const last = p.kicks.at(-1).t, s = p.env.sound(p.sndId), vk = end > now ? clamp(1 - (t - end) / .35) : Math.max(0, p.vk - (t - now) / .35); if (!vk) return 0;
  return vk * (p.hits.length > 1 && (c.move === 'none' || ownOnce(c)) ? Math.max(...p.hits.map(k => shapeOf(c, t - k.t, k.h, p.env.sound(k.snd), [{ age: t - k.t, h: k.h }]))) : shapeOf(c, t - last, p.level, s, p.kicks.map(k => ({ age: t - k.t, h: k.h }))));
}
const phoneTop = new WeakMap(); // カードごとの、エフェクトのいちばん強い所。エフェクトによっては0.3ほどしかないので、そのまま明るさにすると、指定した色より暗くなる
function phoneLook(c, now) { // 1秒ごとに測り直す（エフェクトやつまみを変えたとき）。v：いちばん強い所　slow：ゆっくり強くなって続くものか
  let q = phoneTop.get(c); if (q && now - q.at < 1000) return q; const p = S.players.get(c.id), h = c.follow || p?.again ? 1 : .75, buf = p?.env.sound(p.sndId), y = []; for (let t = 0; t < 6; t += .02) y.push(shapeOf(c, t, h, buf, [{ age: t, h }]) || 0); const v = Math.max(.05, ...y); q = { at: now, v, slow: slowRise(y.map(x => x / v), 20) }; phoneTop.set(c, q); return q;
}
const phonePeak = (c, now) => phoneLook(c, now).v;
const phoneOuts = () => S.act.outs.filter(o => /^phone/.test(o.kind));
Object.assign(Device.prototype, {
  phoneStep(d, v, c, now) { // 出力1つぶん。tick から、1コマに1回
    if (v && c && !this.force && !S.sketch) v = clamp(v / (phonePeak(c, now) * .9)); // いちばん強い所を1にそろえる。そこでは、指定した色がそのまま出る
    const F = this.pout ||= { b: 0, s: null }; if (d.kind === 'phonebuzz') return this.phoneHit(d, v, c, now);
    S.pix.step(d.free ? { ...d, free: false } : d, v, c, now, S.hue.blinks, () => 0); const s = S.pix.get(d.n).show; if (!F.s || s.bri * s.part > F.s.bri * F.s.part) F.s = s;
  },
  phoneHit(d, v, c, now) { // 出力のバーに、その場で合わせる。スマホで「先に決めて渡す」を選んだときは、反応の始まりに先の形を計算して、並びを1回で渡す
    const X = this.shiver ||= { k: null, plan: [], t0: 0, end: 0, on: false, hand: false, gate: new PulseGate() }, way = this.phone.info?.way || 1, T = S.ctx.currentTime;
    if (this.force || S.sketch) { if (v > 0 && !X.hand) this.phoneRun(X, [[0, S.teaching ? 1800 : 200]], now); else if (!v && X.hand && this.phonePulse(now)) this.phoneRun(X, [], now); X.hand = v > 0; X.k = null; return; } X.hand = false;
    const off = document.hidden || S.teaching?.quiet || S.open.playing || this.guard.pause && performance.now() / 1000 - this.now < .5, L = off ? [] : S.cards.filter(c => c.on !== false && outsOn(c).some(([k, m]) => k === d.n && m > 0)).map(c => S.players.get(c.id)), kick = Math.max(0, ...L.map(p => p.kicks.at(-1)?.t || 0)), act = L.some(p => p.on);
    if (!L.length) { if (X.plan.some(([a, n]) => now < X.t0 + a + n)) this.phoneRun(X, [], now); X.gate = new PulseGate(); X.on = false; X.k ??= 0; return; } if (X.k === null) X.k = kick; const fresh = kick > X.k, soft = way % 2 ? 'grain' : 'none', how = p => phoneLook(p.c, now).slow ? soft : 'beat';
    const ahead = () => { const ends = L.map(p => { const least = (p.kicks.at(-1)?.t ?? -1e9) + (p.least || 0); return p.on ? Math.max(least, T + (way > 2 && fresh ? .3 : 1.2)) : least; }), end = Math.max(...ends), n = Math.min(900, Math.ceil((Math.max(end, T) - T + .35) * 1000 / PLAN_DT)), top = L.map(p => phonePeak(p.c, now) * .9); return { end, y: Array.from({ length: n }, (_, i) => Math.max(...L.map((p, j) => phoneAhead(p, T + i * PLAN_DT / 1000, T, ends[j]) / top[j]))) }; };
    const main = L.find(p => p.c === c) || L.reduce((a, b) => (b.kicks.at(-1)?.t || 0) > (a.kicks.at(-1)?.t || 0) ? b : a);
    if (way < 3) { X.k = Math.max(kick, X.k); const ms = X.gate.step(v, how(main), now, fresh, () => ahead().y); if (ms) this.phoneRun(X, ms > 0 ? [[0, ms]] : [], now); return; }
    const left = X.t0 + X.end - now, busy = X.plan.some(([a, n]) => now >= X.t0 + a - 15 && now < X.t0 + a + n + 15), more = act && left < 80, cut = !act && X.on && left > 80; if (!fresh && (!more && !cut || busy)) { if (act || !cut) X.on = act; return; } X.k = Math.max(kick, X.k); X.on = act; // 足すのは、休みの間に
    const { end, y } = ahead(); this.phoneRun(X, phonePlan(y, how(main)), now, Math.max(0, end - T) * 1000);
  },
  phoneRun(X, plan, now, end) { X.plan = plan; X.t0 = now; X.end = end ?? plan.reduce((s, p) => Math.max(s, p[0] + p[1]), 0); if (this.phone.state !== 'on') return; this.shiverN = (this.shiverN || 0) + 1; const s = `~${this.shiverN} ${planText(plan)}`; this.phone.say(s); this.phone.put(this.phone.p?.fast, s); }, // 速い道と、必ず届く道の両方で送る。番号が同じなら、スマホは1回だけ使う
  phoneBusy(now) { const X = this.shiver, e = X?.plan.at(-1); return !!e && now < X.t0 + e[0] + e[1] + 60; }, // 頼んだ震えが、まだ残っているか。残っている間は便りを続ける（途切れたら、スマホが自分で止める）
  phonePulse(now, by = 0) { const X = this.shiver; return !!X?.plan.some(([a, n]) => now >= X.t0 + a && now < X.t0 + a + n + by); },
  phoneSend(now) { // まとめて送る。変わったときはすぐ、続いている間は0.1秒おき、止まるときは念のため3回
    const F = this.pout, K = phoneOuts(), P = this.phone; this.pout = null; const kinds = [...new Set(K.map(o => o.kind.slice(5)))].join(' '); this.face = { b: this.phonePulse(now, 20) ? 1 : 0, s: F?.s || null }; paintPhone(this.face);
    if (P.state !== 'on') { this.outKinds = null; return; } if (this.outKinds !== kinds) { this.outKinds = kinds; this.outKey = ''; P.say('outs ' + kinds); this.noBuzz = false; } if (!K.length) return;
    if (P.info && P.info.buzz === false && !this.noBuzz && K.some(o => o.kind === 'phonebuzz')) { this.noBuzz = true; say('このスマホは振動できません。画面の色だけが出ます'); this.relist?.(); }
    const s = F?.s, on = s && s.part > 0 && s.bri > 0, key = (this.phoneBusy(now) ? 'b1' : 'b0') + (on ? ` c${hexRgb(s.col).map(v => Math.round(v * clamp(s.bri)).toString(16).padStart(2, '0')).join('')}.${Math.max(1, Math.round(100 * s.part))}` : ' c000000.0'), live = on || key[1] === '1', was = this.outAt ?? -1e9;
    if (now - was < 25) return; if (key !== this.outKey) this.outLeft = 3; else if (live ? now - was < 100 : this.outLeft <= 0) return; if (!live) this.outLeft--; this.outKey = key; this.outAt = now; P.out(key);
  },
  phoneStop() { if (this.phone?.state === 'on') for (let i = 0; i < 3; i++) this.phone.out('b0 c000000.0'); this.outKey = ''; if (this.phone?.state === 'on' && this.shiver?.plan.length) this.phoneRun(this.shiver, [], performance.now()); this.shiver = null; },
});
Object.defineProperty(Device.prototype, 'phoneShakes', { get() { return this.phonePulse(performance.now(), 60) && this.canBuzz; } }); // いま、スマホが震えているか
Object.defineProperty(Device.prototype, 'softShake', { get() { if (!this.phoneShakes) return false; for (const [k, o] of this.outs) if (!isLamp(k) && outDef(k)?.kind !== 'phonebuzz' && o.v > .03) return false; return true; } }); // 震えているのが、スマホだけか
Object.defineProperty(Device.prototype, 'canBuzz', { get() { return this.phone.state === 'on' && this.phone.info?.buzz !== false; } });
function addPhoneOuts() { for (const [n, kind] of [['buzz', 'phonebuzz'], ['screen', 'phonescreen']]) { if (S.act.outs.length >= 6 || S.act.outs.some(o => o.kind === kind)) continue; let m = n, i = 2; while (S.act.outs.some(o => o.n === m)) m = n + i++; const { rest, lo, hi } = OUT_KIND[kind]; S.act.outs.push({ n: m, kind, rest, lo, hi }); } }
const phoneNote = o => { const D = S.dev, t = !D.handy ? 'スマホをつなぐと動きます。' : o.kind === 'phonebuzz' ? D.phone.info?.buzz === false ? 'このスマホは振動できません（iPhoneなど）。画面の色だけが出ます。' : '出力のバーが強い所だけ震えます。震えの強さは変えられないので、強弱は画面の色や明るさで見せます。サイレントにしていると、震えないことがあります。' : 'いちばん強い所で、選んだ色がそのまま出ます。速い点滅は、おさえて出します。暗く感じるときは、スマホの画面の明るさを上げてください（ここからは変えられません）。'; const p = el('p', { className: 'fine', textContent: t }); p.style.gridColumn = '1/-1'; return p; };
const phoneFace = () => el('span', { className: 'pface', title: 'スマホの画面の色と振動' }, el('i'));
function paintPhone(f) { for (const e of document.querySelectorAll('.pface')) { const s = f.s, k = (s ? s.col + s.bri.toFixed(2) + s.part.toFixed(2) : '') + (f.b > 0); if (e.k === k) continue; e.k = k; const i = e.firstChild; i.style.background = s?.col || '#000'; i.style.opacity = s ? s.bri.toFixed(2) : 0; i.style.height = Math.round(100 * (s?.part || 0)) + '%'; e.classList.toggle('buzz', f.b > 0); } }

/* ===== light.js ===== */
// 光る出力（Hueの電球、NeoPixel）に共通：反応の強さを、明るさ・色・両方のどれに効かせるか
//   カードの出力の行ごとに q.lit = { mode, a, b, way, bri } を持つ。何も選んでいなければ、いままでどおり明るさだけ
//   色は、弱いときの色 a から強いときの色 b まで、色相の輪に沿って動かす。way：near 近回り／far 遠回り／round 虹を1周
const LIT = { mode: 'bri', a: '#2f6bff', b: '#ff4b2b', way: 'near', bri: .7 }, LIT_MODE = [['bri', '明るさ'], ['hue', '色'], ['both', '明るさと色']], LIT_WAY = [['near', '近回り'], ['far', '遠回り'], ['round', '虹を1周']];
const litOf = q => { const L = q?.lit || {}, c = (v, d) => /^#[0-9a-f]{6}$/i.test(v) ? v : d; return { mode: /^(hue|both|bar)$/.test(L.mode) ? L.mode : 'bri', a: c(L.a, LIT.a), b: c(L.b, LIT.b), way: L.way === 'far' || L.way === 'round' ? L.way : 'near', bri: Number.isFinite(L.bri) ? clamp(L.bri, .05, 1) : LIT.bri }; };
const litFor = (o, q) => { const L = litOf(q); if (o.kind === 'phonescreen' && !Number.isFinite(q?.lit?.bri)) L.bri = 1; return L; }; // スマホの画面は、はじめから選んだ色どおりの明るさ
function hsOf(hex) { const [r, g, b] = [1, 3, 5].map(i => parseInt(hex.slice(i, i + 2), 16)), M = Math.max(r, g, b), c = M - Math.min(r, g, b); return [c ? 60 * ((M === r ? (g - b) / c + 6 : M === g ? (b - r) / c + 2 : (r - g) / c + 4) % 6) : 0, M ? c / M : 0]; } // 色あい（度）と、あざやかさ
function hsHex(h, s) { const f = n => { const k = (n + h / 60) % 6; return Math.round(255 * (1 - s * Math.max(0, Math.min(k, 4 - k, 1)))).toString(16).padStart(2, '0'); }; h = (h % 360 + 360) % 360; return '#' + f(5) + f(3) + f(1); }
function huePath(L) { // 始めの色あい、動く角度、始めと終わりのあざやかさ
  let [h, s] = hsOf(L.a), [k, z] = hsOf(L.b); if (L.way === 'round') return [h, 360, Math.max(s, .05), Math.max(s, .05)]; if (s < .08) h = k; if (z < .08) k = h; // 白は色あいを持たないので、相手に合わせる
  let d = ((k - h) % 360 + 540) % 360 - 180; if (L.way === 'far' && d) d = d > 0 ? d - 360 : d + 360; return [h, d, s, z];
}
const alongHue = (L, v) => { const [h, d, s, z] = huePath(L); v = clamp(v); return hsHex(h + d * v, mix(s, z, v)); }; // 強さ v（0〜1）のときの色
const hueSlew = L => L.mode !== 'hue' && L.mode !== 'both' ? Infinity : 450 / Math.max(1, Math.abs(huePath(L)[1])); // 強さが1秒に動いてよい幅。色相の輪は1秒に1.25周までにして、赤が何度も現れる速いちらつきを防ぐ
const litBar = L => `linear-gradient(90deg,${Array.from({ length: 13 }, (_, i) => alongHue(L, i / 12)).join()})`;
function litRow(c, o, upd, test) { // カードの、光る出力の行の下に出す
  const L = litFor(o, outsOf(c)[o.n]), put = x => { Object.assign(L, x); setOut(c, o.n, { lit: { ...L } }); }, sel = (xs, cur, name, fn) => { const s = el('select', {}, ...xs.map(([k, n]) => el('option', { value: k, textContent: n, selected: k === cur }))); s.setAttribute('aria-label', name); s.onchange = () => fn(s.value); return s; };
  const mode = sel(o.kind === 'neopixel' ? [...LIT_MODE, ['bar', '光る粒の数']] : o.kind === 'phonescreen' ? [...LIT_MODE, ['bar', '光る高さ']] : LIT_MODE, L.mode, '反応の強さで変えるもの', v => { put({ mode: v }); upd(); setTimeout(test); }), head = el('div', { className: 'tint' }, el('span', { textContent: '変える' }), mode); const r = el('input', { type: 'range', min: .05, max: 1, step: .05, value: L.bri }), v = el('b', { textContent: Math.round(L.bri * 100) + '%' }), bri = el('div', { className: 'tint' }, el('span', {}, '明るさ ', v), r); r.setAttribute('aria-label', '電球の明るさ'); r.oninput = () => { put({ bri: +r.value }); v.textContent = Math.round(r.value * 100) + '%'; }; r.onchange = test;
  if (L.mode === 'bri' || L.mode === 'bar') return el('div', { className: 'lit' }, head, tintRow(c, upd, test), L.mode === 'bar' ? bri : null);
  const bar = el('i', { className: 'litbar' }), draw = () => bar.style.background = litBar(L), pick = (k, name) => { const i = el('input', { type: 'color', value: L[k] }); i.setAttribute('aria-label', name); i.title = name; i.oninput = () => { put({ [k]: i.value }); draw(); }; i.onchange = test; return i; }; draw();
  const b = pick('b', '強いときの色'); b.disabled = L.way === 'round';
  return el('div', { className: 'lit' }, el('div', { className: 'tint' }, el('span', { textContent: '変える' }), mode, sel(LIT_WAY, L.way, '色の回り方', x => { put({ way: x }); upd(); setTimeout(test); })), el('div', { className: 'tint litcol' }, el('span', { textContent: '弱い' }), pick('a', '弱いときの色'), bar, b, el('span', { textContent: '強い' })), L.mode === 'hue' ? bri : null, litNote(o, L));
}

/* ===== hue.js ===== */
// 出力の1つ：Philips Hue の電球。家のネットワークの中の「ブリッジ」に、明るさと色を送る（ブリッジの API v1）
//   ブリッジが受け取れるのは、電球あわせて毎秒10回ほど。震えはならして、大きな変わりめだけを送る
//   つながっていないときも、画面の電球で同じように試せる（同じ間引き、同じなめらかさ）
//   接続の鍵、ブリッジの番号、どの電球を使うかは、このブラウザだけに覚える。作品にも、書き出すファイルにも入れない
const HUE_KEEP = 'kankaku-henkan-phone-out/hue', HUE_GAP = .12, HUE_STEP = .06, HUE_BLINK = 2, HUE_WARM = '#ffd9a8'; // 送る間隔（秒）、送り直す明るさの差、1秒に明るくなり直してよい回数
const hexRgb = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16)), rgbHex = a => '#' + a.map(v => Math.round(clamp(v, 0, 255)).toString(16).padStart(2, '0')).join('');
function hueXY(hex) { // 画面の色 → 電球の色（CIE xy）。明るさは別に送る
  const [r, g, b] = hexRgb(hex).map(v => (v /= 255) <= .04045 ? v / 12.92 : ((v + .055) / 1.055) ** 2.4), X = .4124 * r + .3576 * g + .1805 * b, Y = .2126 * r + .7152 * g + .0722 * b, Z = .0193 * r + .1192 * g + .9505 * b, s = X + Y + Z; return s < 1e-6 ? [.3127, .329] : [+(X / s).toFixed(4), +(Y / s).toFixed(4)];
}
const farHue = (a, b) => { const p = hexRgb(a), q = hexRgb(b); return Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]) > 40; };
class Blinks { // 速い点滅を止める：明るくなり直すのは、全部の電球を合わせて、どの1秒をとっても2回まで（送るのが少し遅れるぶん、1.3秒で数える）。ほかの出力と0.15秒以内にそろって光るのは1回と数える
  constructor() { this.at = []; }
  ok(t, who) { this.at = this.at.filter(x => t - x.t < 1.3); const z = this.at.at(-1); if (z && t - z.t < .15 && (t === z.t || !z.who.has(who))) { z.who.add(who); return true; } if (this.at.length >= HUE_BLINK) return false; this.at.push({ t, who: new Set([who]) }); return true; }
}
class Glow { // 出力1つぶん。細かい震えをならし、変わりめだけを取り出す
  constructor() { this.y = 0; this.lv = 0; this.dir = 0; this.col = HUE_WARM; this.lit = litOf(); }
  step(v, col, dt, t, blinks) {
    const y0 = this.y, z = dt ? hueSlew(this.lit) * dt : 0; // 同じ時刻に2度呼ばれたら、動かさない
    if (!this.lv && v > this.y) this.y = v; this.y += (v - this.y) * (1 - Math.exp(-dt / (v > this.y ? .03 : .3))); if (y0) this.y = clamp(this.y, y0 - z, y0 + z); if (v <= 0 && this.y < .04) this.y = 0;
    if (!this.y) { this.lv = 0; this.dir = 0; return; } if (v <= 0) col = this.col; const near = col === this.col || !farHue(col, this.col);
    if (!this.lv) { if (blinks.ok(t, this)) { this.lv = this.y; this.col = col; this.dir = 1; } return; }
    if (!near && blinks.ok(t, this)) this.col = col;
    if (this.y > this.lv + HUE_STEP) { if (this.dir === 1 || blinks.ok(t, this)) { this.lv = this.y; this.dir = 1; } } else if (this.y < this.lv - HUE_STEP) { this.lv = this.y; this.dir = -1; }
  }
}
class HueLink { // ブリッジとの線。state：off／on／lost
  constructor(change) { this.change = change; this.state = 'off'; this.lights = new Map(); this.bad = 0; let o = null; try { o = JSON.parse(localStorage.getItem(HUE_KEEP)); } catch (e) { } this.o = o && typeof o === 'object' ? o : {}; this.o.map ||= {}; }
  save() { try { localStorage.setItem(HUE_KEEP, JSON.stringify(this.o)); } catch (e) { } }
  set(s) { if (s === this.state) return; this.state = s; this.change(); }
  async call(method, path, body, { ms = 4000, base = this.o.base, keepalive = false } = {}) {
    const r = await fetch(base + '/api' + path, { method, ...(body ? { body: JSON.stringify(body) } : {}), signal: AbortSignal.timeout(ms), cache: 'no-store', credentials: 'omit', referrerPolicy: 'no-referrer', keepalive }), j = await r.json(), e = Array.isArray(j) ? j.find(x => x?.error)?.error : null; if (e) throw Object.assign(Error(e.description), { hue: e.type }); return j;
  }
  async allowed() { // Chrome の「ローカルネットワーク」の許可：granted／prompt／denied。古い Chrome にはないので、聞けなければ prompt とみなす
    try { return (await navigator.permissions.query({ name: 'local-network' })).state; } catch (e) { return 'prompt'; }
  }
  static host(s) { // 家の中の番号だけを受け付ける。外のサイトへは送らない
    s = s.trim().replace(/^https?:\/\//, '').replace(/[/:].*$/, '').toLowerCase(); const m = /^(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})$/.exec(s); if (m) { const [a, b, c, d] = m.slice(1).map(Number); return [a, b, c, d].every(v => v < 256) && (a === 10 || a === 192 && b === 168 || a === 172 && b > 15 && b < 32 || a === 169 && b === 254) ? s : null; } return /^[a-z0-9-]+\.local$/.test(s) ? s : null;
  }
  async find(host) { // ブリッジがいるか確かめる。ふつうのブリッジは http、新しい Bridge Pro は https だけ
    const wait = await this.allowed() === 'granted' ? 5000 : 60000; let seen = false; for (const base of ['http://' + host, 'https://' + host]) for (const path of ['/config', '/0/config']) try { const j = await this.call('GET', path, null, { base, ms: wait }); seen = true; if (j?.bridgeid) return { base, id: j.bridgeid, name: j.name || 'Hue ブリッジ' }; } catch (e) { if (e instanceof SyntaxError) seen = true; else if (!e.hue) break; } if (seen) throw Error('other'); throw Error(await this.allowed() === 'denied' ? 'denied' : 'none');
  }
  async pair(b, go, ms = 45000) { // ブリッジの丸いボタンが押されるのを待って、鍵をもらう
    const z = performance.now() + ms; while (go() && performance.now() < z) { try { const j = await this.call('POST', '', { devicetype: 'kankaku_henkan#browser' }, { base: b.base }), key = j[0]?.success?.username; if (key) { if (this.o.id !== b.id) this.o.map = {}; delete this.o.orig; Object.assign(this.o, b, { key }); this.save(); await this.start(); return true; } } catch (e) { if (e.hue !== 101) throw e; } await sleep(1200); } return false;
  }
  async start() { // 電球の一覧と、いまの明るさと色を読む
    const L = await this.call('GET', `/${this.o.key}/lights`); this.lights = new Map(Object.entries(L).map(([id, l]) => [id, { id, name: l.name, state: l.state || {}, far: l.state?.reachable === false }])); this.bad = 0; this.set('on');
  }
  put(id, body, opt) { return this.call('PUT', `/${this.o.key}/lights/${id}/state`, body, opt); }
  fail(e) { if (e.hue === 1) { delete this.o.key; this.save(); return this.set('off'); } if (e.hue) return; if (++this.bad >= 3) this.lose(); } // 鍵が使えないときは、つなぎ直しが要る。電球ごとの小さな失敗は気にしない
  lose() { if (this.state !== 'on') return; this.set('lost'); const again = async () => { if (this.state !== 'lost') return; try { await this.start(); } catch (e) { if (e.hue === 1) return this.fail(e); this.tm = setTimeout(again, 5000); } }; clearTimeout(this.tm); this.tm = setTimeout(again, 3000); }
  forget() { clearTimeout(this.tm); this.o = { map: {} }; try { localStorage.removeItem(HUE_KEEP); } catch (e) { } this.lights.clear(); this.set('off'); }
}
class Hue { // 電球の世話役：出力の強さを受け取り、間引いて送り、終わったら元の明るさと色に戻す
  constructor() { this.blinks = new Blinks(); this.glows = new Map(); this.bulbs = new Map(); this.at = -9; this.busy = false; this.link = new HueLink(() => { this.bulbs.clear(); this.view?.(); }); this.outs = []; this.log = null; }
  get on() { return this.link.state === 'on'; }
  ids(n) { return this.on ? (this.link.o.map[n] || []).filter(id => this.link.lights.has(id)) : []; } // その出力で光らせる電球
  bulb(key, id) { // 電球1つ。orig：使い始める前の明るさと色
    let b = this.bulbs.get(key); if (b) return b; const s = id ? this.link.o.orig?.[id] || this.link.lights.get(id).state : { on: true, bri: 170, xy: hueXY(HUE_WARM), colormode: 'xy' }; this.bulbs.set(key, b = { key, id, orig: { ...s }, sent: id && this.link.o.orig?.[id] ? null : 'orig', at: -9, on: s.on, bri: s.bri, col: null, xy: !!s.xy, used: !!(id && this.link.o.orig?.[id]), show: { on: s.on, bri: s.bri ?? 254, col: HUE_WARM, ms: 0 } }); return b;
  }
  step(t, want, tint) { // want：出力の名前 → 強さ0〜1　tint：出力の名前 → { col, lit }（色と、明るさ・色のどちらを変えるか）
    const dt = clamp(t - (this.t ?? t), 0, .25); this.t = t; const outs = this.outs = S.act.outs.filter(o => o.kind === 'hue'); for (const n of [...this.glows.keys()]) if (!outs.some(o => o.n === n)) this.glows.delete(n); let next = null; const live = new Set();
    for (const o of outs) { let g = this.glows.get(o.n); if (!g) this.glows.set(o.n, g = new Glow()); const T = tint.get(o.n); if (T) g.lit = T.lit; const byHue = g.lit.mode === 'hue' || g.lit.mode === 'both'; g.step(clamp(want.get(o.n) || 0), T && !byHue ? T.col : g.col, dt, t, this.blinks); const ids = this.ids(o.n);
      for (const [key, id] of ids.length ? ids.map(i => [i, i]) : [['画面' + o.n, null]]) { if (live.has(key)) continue; live.add(key); const b = this.bulb(key, id), flat = g.lit.mode === 'hue' && b.xy, k = g.lv ? { bri: Math.round(1 + 253 * (flat ? g.lit.bri : mix(o.lo, o.hi, g.lv ** .6))), col: byHue ? alongHue(g.lit, g.lv) : g.col } : o.back === 'dark' ? 'dark' : 'orig'; b.want = k; b.dir = g.dir; // 明るさは、弱い動きでも見えるよう、少し持ち上げる。色の出ない電球では、色のかわりに明るさを変える。色も g.lv から決めるので、往復の回数は点滅と同じ上限に収まる
        if (!this.same(b, k) && (!next || b.at < next.at)) next = b; } }
    for (const b of this.bulbs.values()) if (!live.has(b.key)) { b.want = 'orig'; if (!this.same(b, 'orig')) next ||= b; else if (!b.id) this.bulbs.delete(b.key); }
    if (next && !this.busy && t - this.at >= HUE_GAP) { this.at = t; next.at = t; this.send(next, this.body(next, next.want)); }
  }
  same(b, k) { return k === b.sent || typeof k === 'object' && typeof b.sent === 'object' && b.on && Math.abs(k.bri - b.bri) < 3 && k.col === b.col; }
  body(b, k) { // いまと違う所だけを送る。明るくなるときはすばやく、暗くなるときはゆっくり（単位は0.1秒）
    b.sent = k; if (k === 'dark') { b.show = { ...b.show, on: false, ms: 500 }; b.on = false; return { on: false, transitiontime: 5 }; }
    if (k === 'orig') { const s = b.orig, m = s.colormode, c = { ...(s.bri ? { bri: s.bri } : {}), ...(!s.on ? {} : m === 'xy' && s.xy ? { xy: s.xy } : m === 'ct' && s.ct ? { ct: s.ct } : m === 'hs' ? { hue: s.hue, sat: s.sat } : {}) }; b.on = !!s.on; b.bri = s.bri; b.col = null; b.show = { on: !!s.on, bri: s.bri ?? 254, col: HUE_WARM, ms: 600 }; return s.on ? { on: true, ...c, transitiontime: 6 } : { on: false, transitiontime: 6 }; }
    const o = { transitiontime: b.dir === 1 ? 1 : 3 }; if (!b.on) o.on = true; if (b.orig.bri !== undefined || !b.id) o.bri = b.bri = k.bri; if (b.xy && k.col !== b.col) o.xy = hueXY(k.col); b.col = k.col; b.on = true; b.show = { on: true, bri: k.bri, col: k.col, ms: o.transitiontime * 100 }; return o;
  }
  async send(b, body) {
    this.log?.(b.key, body); if (!b.id || !this.on) return; if (!b.used) { b.used = true; const o = this.link.o; o.orig = { ...o.orig, [b.id]: b.orig }; o.left = 0; this.link.save(); } this.busy = true; try { await this.link.put(b.id, body); this.link.bad = 0; } catch (e) { b.sent = null; if (e.hue === 201) b.on = false; else console.warn('hue', e.message); this.link.fail(e); } this.busy = false;
  }
  rest() { // 止める：どの電球も、元の明るさと色へ。順番に送る
    for (const g of this.glows.values()) { g.y = g.lv = g.dir = 0; } const go = this.goes = {}; (async () => { for (const b of [...this.bulbs.values()]) { while (this.busy) await sleep(20); if (this.goes !== go) return; if (this.same(b, 'orig')) continue; await this.send(b, this.body(b, 'orig')); await sleep(HUE_GAP * 1000); } })();
  }
  async restore() { // つながりを終えるとき：消えていた電球も、明るさと色を戻してから消す
    this.rest(); if (!this.on) return; const L = this.link; while (this.busy) await sleep(20); for (const [id, s] of Object.entries(L.o.orig || {})) try { if (!s.on && s.bri) { await L.put(id, { on: true, bri: s.bri, ...(s.xy ? { xy: s.xy } : {}), transitiontime: 0 }); await sleep(HUE_GAP * 1000); } await L.put(id, this.body({ orig: s }, 'orig')); await sleep(HUE_GAP * 1000); } catch (e) { console.warn(e); } delete L.o.orig; L.save(); this.bulbs.clear();
  }
  bye() { // ページを閉じるとき：待たずに送る。届かなくても、次に開いたときに戻せるよう覚えておく
    const L = this.link; if (!this.on || !L.o.orig) return; L.o.left = Date.now(); L.save(); for (const [id, s] of Object.entries(L.o.orig)) L.put(id, this.body({ orig: s }, 'orig'), { keepalive: true }).catch(() => 0);
  }
  async wake() { // 前につないだブリッジへ、開き直したときにつなぐ。Chrome の許可を聞く画面が、急に出ないようにする
    const L = this.link; if (!L.o.key || L.state !== 'off' || this.woke) return; this.woke = true; if (await L.allowed() !== 'granted') return this.view?.(); if (L.o.orig && !(Date.now() - (L.o.left || Date.now()) < 6e5)) delete L.o.orig; try { await L.start(); if (L.o.orig) await this.restore(); } catch (e) { e.hue === 1 ? L.fail(e) : (L.state = 'on', L.lose()); } this.view?.();
  }
}
/* ---------- 色 ---------- */
const picCols = new WeakMap();
function picCol(m) { // 素材の絵から、いちばん目立つ色を取り出す。白や灰色ばかりの絵なら、電球の色
  if (!m?.thumb) return HUE_WARM; const was = picCols.get(m); if (was) return was; picCols.set(m, HUE_WARM); const im = new Image(); im.onload = () => { const c = newCanvas(40, 30), g = c.getContext('2d', { willReadFrequently: true }); g.drawImage(im, 0, 0, 40, 30); picCols.set(m, vividOf(g.getImageData(0, 0, 40, 30).data)); }; im.src = m.thumb; return HUE_WARM;
}
function vividOf(d) { // 色みのある点を、色あいごとに集めて、いちばん多い色あいの平均をとる
  const B = Array.from({ length: 12 }, () => [0, 0, 0, 0]); let all = 0; for (let i = 0; i < d.length; i += 4) { if (d[i + 3] < 128) continue; const r = d[i], g = d[i + 1], b = d[i + 2], M = Math.max(r, g, b), m = Math.min(r, g, b), c = M - m, w = c / 255 * (M ? c / M : 0); all++; if (c < 24) continue; const h = (M === r ? (g - b) / c + 6 : M === g ? (b - r) / c + 2 : (r - g) / c + 4) % 6, q = B[Math.floor(h * 2) % 12]; q[0] += r * w; q[1] += g * w; q[2] += b * w; q[3] += w; }
  const z = B.reduce((a, b) => b[3] > a[3] ? b : a); if (z[3] < all * .01) return HUE_WARM; const c = [0, 1, 2].map(i => z[i] / z[3]), M = Math.max(...c); return rgbHex(c.map(v => v / M * 255));
}
const hueColOf = c => /^#[0-9a-f]{6}$/i.test(c?.outCol || '') ? c.outCol : picCol(mat(S.players.get(c?.id)?.picId || c?.pic || c?.set?.[0]?.pic));

const litNote = (o, L) => o.kind === 'hue' && S.hue?.ids(o.n).some(id => !S.hue.link.lights.get(id).state.xy) ? el('p', { className: 'fine', textContent: '選んだ電球の中に、色の変わらないものがあります。その電球は、かわりに明るさが変わります。' }) : null;

/* ---------- 画面 ---------- */
const hueOuts = () => S.act.outs.filter(o => o.kind === 'hue');
function hueLamps() { // 左下に、電球のいまの色を出す
  const box = $('#lamps'); if (!box) return; const L = hueOuts(), P = pixOuts(), F = phoneOuts(); box.hidden = !L.length && !P.length && !F.length; if (box.hidden) return; const st = S.hue.link.state, txt = st === 'on' ? L.some(o => !S.hue.ids(o.n).length) ? '光らせる電球を選ぶ' : 'Hueとつながっています' : st === 'lost' ? 'Hueが切れました' : S.hue.link.o.key ? 'Hueとつなぎ直す' : 'Hueとつなぐ', key = [...L, '/', ...P, '/', ...F].map(o => o.n || o).join() + txt; if (box.key === key) return; box.key = key; const b = el('button', { className: 'link', textContent: txt }); b.onclick = () => hueDialog(); box.replaceChildren(...L.map(o => { const i = el('i', { className: 'lamp', title: `${o.n}：いまの電球の色` }); i.dataset.n = o.n; return i; }), ...P.map(pixStrip), ...(F.length ? [phoneFace()] : []), ...(L.length ? [b] : []));
}
function paintLamps() { for (const i of document.querySelectorAll('.lamp')) { const n = i.dataset.n, b = S.hue.bulbs.get(S.hue.ids(n)[0] ?? '画面' + n), s = b?.show || { on: true, bri: 170, col: HUE_WARM, ms: 0 }, k = `${s.on}${s.bri}${s.col}`; if (i.k === k) continue; i.k = k; i.style.transitionDuration = s.ms + 'ms'; i.style.setProperty('--c', s.col); i.style.setProperty('--b', s.on ? (.12 + .88 * s.bri / 254).toFixed(2) : 0); } }
const HUE_WHY = {
  none: ['ブリッジが見つかりませんでした。', ['パソコンとブリッジが、同じWi-Fi（ルーター）につながっていますか。学内のWi-Fiでは、機器どうしがつながらないことがあります。', '番号は合っていますか。ブリッジの番号は、ときどき変わります。', 'Chromeの確認で「ブロック」を押していませんか。', '新しい「Bridge Pro」のときは、下のボタンで開いたページの警告を一度だけ進めてから、もう一度つないでください。']],
  denied: ['Chromeが、家の中の機器につなぐのを止めています。', ['アドレスの左の印を押し、「サイトの設定」で「ローカル ネットワーク」を許可してから、もう一度つないでください。']],
  other: ['その番号の機器は、Hueのブリッジではないようです。', ['番号を確かめてください。ルーターやプリンタの番号かもしれません。']],
  slow: ['ボタンが押されるのを待っていましたが、時間切れになりました。', ['もう一度「つなぐ」を押してから、ブリッジのまん中の丸いボタンを押してください。']],
  odd: ['ブリッジが、うまく返事をしませんでした。', ['ブリッジの電源を入れ直すと、直ることがあります。']] };
function hueDialog(why, host) {
  const H = S.hue, L = H.link, go = (txt, fn, cls = 'btn') => { const b = el('button', { className: cls, textContent: txt }); b.onclick = () => fn(b); return b; }, d = openDialog('pick hue', el('h2', { textContent: 'Philips Hueの電球' })), here = el('div'); d.append(here); const open = () => d.open && here.isConnected;
  if (L.state === 'on') {
    here.append(el('p', { textContent: `「${L.o.name}」とつながっています。光らせる電球を選んでください。1つの出力に6個まで選べます。多いほど、変わり方がゆっくりになります。` }), ...hueOuts().map(o => { const ids = () => L.o.map[o.n] ||= [], chips = el('div', { className: 'chans' }, ...[...L.lights.values()].map(l => { const b = el('button', { className: 'chan', textContent: l.name + (l.far ? '（電源が切れています）' : l.state.xy ? '' : '（色は変わりません）') }), show = () => { const on = ids().includes(l.id); b.classList.toggle('off2', !on); b.setAttribute('aria-pressed', on); }; b.onclick = () => { const was = ids().includes(l.id); if (!was && ids().length >= 6) return say('1つの出力に選べるのは、6個までです'); L.o.map[o.n] = was ? ids().filter(x => x !== l.id) : [...ids(), l.id]; L.save(); show(); hueLamps(); if (!was) S.dev.flash(o.n); }; show(); return b; })); return el('div', { className: 'outrow' }, el('h3', { textContent: `出力 ${o.n}` }), chips, el('div', { className: 'row gap' }, go('光らせてみる', () => { if (!H.ids(o.n).length) return say('先に、電球を選んでください'); S.dev.flash(o.n); }))); }),
      el('p', { className: 'fine', textContent: '使い終わると、電球は元の明るさと色に戻ります。' }), el('div', { className: 'row gap' }, go('これでよし', () => d.close(), 'btn main'), go('ブリッジと切る', async b => { b.disabled = true; await H.restore(); L.forget(); if (open()) hueDialog(); }))); return;
  }
  const ip = el('input', { type: 'text', value: host || (L.o.base || '').replace(/^https?:\/\//, ''), placeholder: '例：192.168.1.20', className: 'chn', inputMode: 'decimal', autocomplete: 'off', spellcheck: false }); ip.setAttribute('aria-label', 'ブリッジの番号（IPアドレス）'); const now = el('p', { className: 'huenow' }); now.setAttribute('role', 'status');
  const link = async (host, b) => {
    if (!host) { ip.focus(); return say('ブリッジの番号は、192.168.1.20 のような形です'); } b.disabled = true; now.textContent = await L.allowed() === 'prompt' ? 'Chromeが「ローカル ネットワーク」の許可を聞いたら、「許可」を押してください…' : 'ブリッジを探しています…';
    try { const f = await L.find(host); if (!open()) return; if (L.o.key && L.o.id === f.id) { Object.assign(L.o, f); L.save(); try { await L.start(); if (L.o.orig) await H.restore(); hueLamps(); if (open()) hueDialog(); return; } catch (e) { if (e.hue !== 1) throw e; } } now.textContent = `「${f.name}」が見つかりました。ブリッジのまん中の丸いボタンを押してください…`; now.classList.add('press'); const ok = await L.pair(f, open); if (!open()) return; hueLamps(); hueDialog(ok ? null : 'slow'); }
    catch (e) { console.warn(e); if (open()) hueDialog(HUE_WHY[e.message] ? e.message : 'odd', host); }
  };
  const [t, W] = HUE_WHY[why] || []; if (t) here.append(el('div', { className: 'huewhy' }, el('b', { textContent: t }), el('ul', {}, ...W.map(x => el('li', { textContent: x }))), why === 'none' && HueLink.host(host || '') ? el('a', { className: 'btn', target: '_blank', rel: 'noopener noreferrer', href: `https://${host}/api/0/config`, textContent: 'ブリッジのページを開く' }) : null));
  here.append(el('p', { textContent: 'つながなくても、左下の電球で色と明るさを試せます。つなぐには、Hueのブリッジが要ります。' }), el('ol', { className: 'steps' }, el('li', {}, 'パソコンを、ブリッジと同じWi-Fi（ルーター）につなぎます。'), el('li', {}, 'ブリッジの番号を入れます。', el('div', { className: 'row gap' }, ip, go('自動で探す', b => link('philips-hue.local', b))), el('p', { className: 'fine' }, '番号は、Hueのアプリの設定の「ブリッジ」か、', el('a', { href: 'https://discovery.meethue.com/', target: '_blank', rel: 'noopener noreferrer', textContent: '番号を調べるページ' }), 'の internalipaddress で分かります。')), el('li', {}, '「つなぐ」を押し、Chromeの確認で「許可」を押してから、ブリッジの丸いボタンを押します。')), el('div', { className: 'row gap' }, go('つなぐ', b => link(HueLink.host(ip.value), b), 'btn main')), now, el('p', { className: 'fine', textContent: 'つなぐための鍵は、このブラウザだけに覚えます。作品にも、書き出すファイルにも入りません。' }));
}

/* ===== pixel.js ===== */
// 出力の1つ：NeoPixel（WS2812 など、1粒ずつ色を変えられるテープ）。ボードへ「c3:ff8800,o3:100」と送る
//   c3：色。明るさも込めた24ビット（人の目に合わせて直してある）　o3：光らせる粒の割合。0 で消える
const PIX_BAND = .05, PIX_GAP = 25, pixName = n => /^o\d+$/.test(n) ? 'c' + n.slice(1) : 'c_' + n; // これより小さい揺れは、点滅とみなさない（光の量で約1割）。送る間隔（ミリ秒）
const pixHex = (hex, bri) => [1, 3, 5].map(i => { const v = parseInt(hex.slice(i, i + 2), 16) / 255; return Math.round(255 * (v <= .04045 ? v / 12.92 : ((v + .055) / 1.055) ** 2.4) * clamp(bri) ** 2.2).toString(16).padStart(2, '0'); }).join(''); // 画面の色と明るさ → 粒に送る値
class Calm { // 速い点滅をおさえる。暗くなり始めるのは、全部の明かりを合わせて1.3秒に2回まで。色が動くときは、黄色と青のように色だけで明るさが変わるので、もっと細かくおさえる。それより速い震えは、明るいまま、細かなさざ波にする
  constructor() { this.e = 0; this.down = this.held = false; this.y = 0; }
  step(v, dt, t, blinks, slew = Infinity, band = PIX_BAND) {
    const h = band / 2; if (slew < Infinity && this.y) v = clamp(v, this.y - slew * dt, this.y + slew * dt);
    if (!this.y && !this.e) { if (v <= 0) return 0; this.e = Math.max(h, v - h); this.down = this.held = false; return this.y = v; }
    if (v > this.e + h) { this.e = v - h; this.down = this.held = false; }
    else if (v < this.e - h) { if (this.down || blinks.ok(t, this)) { this.down = true; this.e = this.held ? Math.max(v + h, this.e - 4 * dt) : v + h; } else this.held = true; }
    this.y = clamp(v, this.e - h, this.e + h); if (v <= 0 && this.e <= h * 1.01) this.y = this.e = 0; return this.y;
  }
}
class Pixels {
  constructor() { this.m = new Map(); }
  get(n) { if (!this.m.has(n)) this.m.set(n, { calm: new Calm(), y: 0, fade: 1, out: false, col: HUE_WARM, lit: litOf(), t: 0, key: '', at: -1e9, left: 0, show: { col: HUE_WARM, bri: 0, part: 0 } }); return this.m.get(n); }
  level(p, o, v, dt, t, blinks, hue) { // 点滅をおさえた強さ。色が動くときは、終わりに色を戻さず、その色のまま消えていく
    if (!hue || v > 0 || !p.y) { p.fade = 1; p.out = false; return p.y = o.free ? v : p.calm.step(v, dt, t, blinks, hueSlew(p.lit) * .5, hue ? .015 : PIX_BAND); }
    if (o.free || (p.out ||= blinks.ok(t, p))) p.fade -= dt * 4; if (p.fade <= 0) { p.calm = new Calm(); p.y = 0; } return p.y;
  }
  step(o, v, c, now, blinks, put) { // v：強さ0〜1　c：動かしているカード
    const p = this.get(o.n), t = now / 1000, dt = clamp(t - p.t, 0, .1); p.t = t; if (c) { p.lit = litFor(o, outsOf(c)[o.n]); p.tint = hueColOf(c); } const L = p.lit, hue = L.mode === 'hue' || L.mode === 'both', y = this.level(p, o, v, dt, t, blinks, hue);
    if (y > 0) { p.col = hue ? alongHue(L, y) : p.tint || HUE_WARM; p.show = { col: p.col, bri: (L.mode === 'hue' || L.mode === 'bar' ? L.bri : mix(o.lo, o.hi, y)) * Math.max(0, p.fade), part: L.mode === 'bar' ? y : 1 }; } else p.show = { col: p.col, bri: o.rest, part: o.rest > 0 ? 1 : 0 };
    if (now - p.at < PIX_GAP) return; const s = p.show, n = s.part ? Math.max(1, Math.round(100 * s.part)) : 0, x = n ? pixHex(s.col, s.bri) : '000000', key = n + x; if (key !== p.key) p.left = 3; else if (n ? now - p.at < 150 : p.left <= 0) return; if (!n) p.left--; p.key = key; p.at = now; put(o.n, n, x);
  }
}
S.pix = new Pixels();
const pixOuts = () => S.act.outs.filter(o => o.kind === 'neopixel');
const pixStrip = o => { const s = el('span', { className: 'strip', title: `${o.n}：いまの NeoPixel の色` }, ...Array.from({ length: 8 }, () => el('i'))); s.dataset.n = o.n; return s; };
function paintStrips() { for (const s of document.querySelectorAll('.strip')) { const q = S.pix.get(s.dataset.n).show, k = q.col + q.bri.toFixed(2) + q.part.toFixed(2); if (s.k === k) continue; s.k = k; [...s.children].forEach((i, j) => { i.style.background = q.col; i.style.opacity = (q.bri * clamp(8 * q.part - j)).toFixed(2); }); } }

/* ===== stretch.js ===== */
// 高さを変えずに、音を時間の方向へ伸び縮みさせる（フェーズボコーダ。外の部品は使わず、公開されている考え方から書いたもの）
//   音を短い窓で周波数に分け、窓の間隔を変えて並べ直す。山（倍音）ごとに、前の窓から波がつながるように位相を回す（Puckette 1995、Laroche・Dolson 1999 の考え方）
//   音の立ち上がりは、もとの速さのまま通し、新しく鳴りだした高さの位相だけを合わせ直すので、打つ音がぼやけない（Röbel 2003 の考え方）
//   at(秒)：出来上がりの時刻 → もとの音の時刻。伸び方は、時間とともに変わってよい。伸び縮みがない所は、もとの波形とほぼ同じになる
const VOC = 2048, vocFFT = (() => { // 複素数の高速フーリエ変換。実数の音を2本いっしょに計算できる
  const n = VOC, h = n >> 1, C = new Float32Array(h), S = new Float32Array(h), rv = new Uint32Array(n); for (let i = 0; i < h; i++) { C[i] = Math.cos(2 * Math.PI * i / n); S[i] = -Math.sin(2 * Math.PI * i / n); } for (let i = 1, j = 0; i < n; i++) { let b = h; for (; j & b; b >>= 1) j ^= b; j ^= b; rv[i] = j; }
  return (re, im) => {
    for (let i = 0; i < n; i++) { const j = rv[i]; if (j > i) { let t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; } }
    for (let z = 2, st = h; z <= n; z <<= 1, st >>= 1) { const q = z >> 1; for (let k = 0, w = 0; k < q; k++, w += st) { const c = C[w], s = S[w]; for (let a = k; a < n; a += z) { const b = a + q, x = re[b] * c - im[b] * s, y = re[b] * s + im[b] * c; re[b] = re[a] - x; im[b] = im[a] - y; re[a] += x; im[a] += y; } } }
  };
})();
function attacks(x, sr) { // 音の立ち上がり（打つ瞬間）の時刻
  const st = Math.round(sr * .003), n = Math.floor(x.length / st), e = new Float32Array(n), d = new Float32Array(n); let mx = 1e-9, h = 0; for (let i = 0; i < n; i++) { let a = 0, b = 0; for (let j = i * st; j < (i + 1) * st; j++) { const v = x[j], u = v - h; h = v; a += v * v; b += u * u; } e[i] = a / st; d[i] = b / st; mx = Math.max(mx, e[i]); }
  const o = [], lv = (s, i, k) => { let v = 0; for (let j = 0; j < k; j++) v += s[i + j] || 0; return v / k; }; let last = -1e9;
  const edge = c => { // 0.3ミリ秒の細かさで探し直す
    const q = Math.max(8, Math.round(sr * .0003)), a = Math.max(0, c - 2 * st), v = []; let g = 0, best = c; for (let i = a; i < c + 3 * st; i += q) { let s = 0; for (let j = i; j < i + q; j++) { const u = (x[j] || 0) - (x[j - 1] || 0) * .9; s += u * u; } v.push(s); } const top = Math.max(...v) + 1e-12; for (let i = 0; i < v.length; i++) { const pre = Math.max(...v.slice(Math.max(0, i - 6), i), top * 1e-3), post = Math.max(...v.slice(i, i + 4)); if (post / pre > g * 1.3) { g = post / pre; best = a + i * q; } } while (v[(best - a) / q] < top * 2e-3 && (best - a) / q < v.length - 1) best += q; return best; };
  for (let i = 0; i < n; i++) { if (e[i] < mx * 1e-3 && lv(e, i, 4) < mx * 4e-3) continue; let r = 0; for (const s of [e, d]) { const pre = i < 1 ? 0 : lv(s, Math.max(0, i - 6), Math.min(6, i)), post = lv(s, i, 4), floor = (s === e ? mx : mx * .02) * 1e-4; r = Math.max(r, (post + floor) / (pre + floor)); } if (r > 5 && i - last > 12) { let b = i, bv = 0; for (let j = i; j < i + 5 && j < n; j++) { const v = e[j] / ((e[j - 1] || 0) + mx * 1e-4); if (v > bv) { bv = v; b = j; } } o.push(edge(b * st) / sr); last = b; } }
  return o;
}
function pinned(at, len, ons, a, b) { // 立ち上がりの前 a 秒・後 b 秒は、もとの速さで通す。その間で帳尻を合わせるので、立ち上がりの時刻は at のとおり
  const inv = p => { let lo = 0, hi = len; if (at(0) >= p) return 0; if (at(len) <= p) return null; for (let i = 0; i < 40; i++) { const m = (lo + hi) / 2; at(m) < p ? lo = m : hi = m; } return (lo + hi) / 2; }, Z = []; let pt = -1e9, pp = -1e9;
  for (const o of ons) { const t = inv(o); if (t === null) continue; const z = { t0: t - a, t1: t + b, p0: o - a, p1: o + b }; if (z.t0 < pt + .004 || z.p0 < pp + .004) { const g = Math.min(a, t - pt - .004, o - pp - .004); if (g < .004) continue; z.t0 = t - g; z.p0 = o - g; } Z.push(z); pt = z.t1; pp = z.p1; } if (!Z.length) return at;
  let k = 0; return t => { if (t < Z[k].t0) k = 0; while (k < Z.length - 1 && t >= Z[k + 1].t0) k++; const z = Z[k]; if (t < z.t0) return at(t) + (z.p0 - at(z.t0)) * Math.max(0, t) / z.t0; if (t <= z.t1) return z.p0 + t - z.t0; const nx = Z[k + 1], e0 = z.p1 - at(z.t1), t2 = nx ? nx.t0 : z.t1 + Math.max(.15, Math.abs(e0) * 3), e1 = nx ? nx.p0 - at(nx.t0) : 0; return at(t) + mix(e0, e1, Math.min(1, (t - z.t1) / (t2 - z.t1))); };
}
function vocode(ch, sr, len, at) { // ch：左右の音（1本か2本）　len：出来上がりの秒数
  const N = VOC, M = N >> 1, H = N >> 2, two = ch.length > 1, n = ch[0].length, L = Math.ceil(len * sr), out = ch.map(() => new Float32Array(L)), F = Math.ceil((L + M) / H) + 1, A = k => new Float32Array(k), W = A(N).map((_, i) => .5 - .5 * Math.cos(2 * Math.PI * i / N)), mid = two ? ch[0].map((v, i) => (v + ch[1][i]) / 2) : ch[0], ons = attacks(mid, sr), pos = pinned(at, len, ons, (M + H) / sr, .015), nrm = 1 / (N * 1.5);
  const re = A(N), im = A(N), a2 = A(N), b2 = A(N), Xr = A(M + 1), Xi = A(M + 1), Pr = A(M + 1), Pi = A(M + 1), Yr = A(M + 1), Yi = A(M + 1), Zr = A(M + 1).fill(1), Zi = A(M + 1), G = A(M + 1), pk = new Int32Array(M + 1), load = (s, p, to) => { for (let i = 0; i < N; i++) { const j = p + i; to[i] = j >= 0 && j < n ? s[j] * W[i] : 0; } }; let oi = 0;
  for (let k = 0; k < F; k++) {
    const p = Math.round(pos(k * H / sr) * sr) - M; load(mid, p, re); load(mid, p - H, im); vocFFT(re, im); // いまの窓と、もとの音で H だけ前の窓
    for (let i = 0; i <= M; i++) { const j = N - i & N - 1; Xr[i] = (re[i] + re[j]) / 2; Xi[i] = (im[i] - im[j]) / 2; Pr[i] = (im[i] + im[j]) / 2; Pi[i] = (re[j] - re[i]) / 2; G[i] = Xr[i] * Xr[i] + Xi[i] * Xi[i]; }
    let on = -1; while (oi < ons.length && p + N > ons[oi] * sr) on = Math.round(ons[oi++] * sr); if (on >= 0) { load(mid, on - (M >> 1), a2); load(mid, on - N, b2); vocFFT(a2, b2); } // 立ち上がりが窓に入るとき、その前と後をくらべ、強くなった高さだけを合わせ直す
    const fresh = i => { const j = N - i & N - 1; return (a2[i] + a2[j]) ** 2 + (b2[i] - b2[j]) ** 2 > 4 * ((b2[i] + b2[j]) ** 2 + (a2[j] - a2[i]) ** 2); };
    if (k) {
      let c = 0, lo = 0; for (let i = 2; i < M - 1; i++) if (G[i] > G[i - 1] && G[i] >= G[i + 1] && G[i] > G[i - 2] && G[i] >= G[i + 2]) pk[c++] = i; if (!c) pk[c++] = 1;
      for (let q = 0; q < c; q++) { const i = pk[q]; let hi = M; if (q < c - 1) { let g = G[i]; hi = i; for (let j = i + 1; j < pk[q + 1]; j++) if (G[j] < g) { g = G[j]; hi = j; } } let zr = Yr[i] * Pr[i] + Yi[i] * Pi[i], zi = Yi[i] * Pr[i] - Yr[i] * Pi[i]; const m = Math.sqrt(zr * zr + zi * zi); if (m < 1e-12 || on >= 0 && fresh(i)) { zr = 1; zi = 0; } else { zr /= m; zi /= m; } for (let j = lo; j <= hi; j++) { Zr[j] = zr; Zi[j] = zi; } lo = hi + 1; }
    }
    for (let i = 0; i <= M; i++) { Yr[i] = Xr[i] * Zr[i] - Xi[i] * Zi[i]; Yi[i] = Xr[i] * Zi[i] + Xi[i] * Zr[i]; }
    if (two) { load(ch[0], p, a2); load(ch[1], p, b2); vocFFT(a2, b2); for (let i = 0; i <= M; i++) { const j = N - i & N - 1, lr = (a2[i] + a2[j]) / 2, li = (b2[i] - b2[j]) / 2, rr = (b2[i] + b2[j]) / 2, ri = (a2[j] - a2[i]) / 2, z = Zr[i], y = Zi[i], p1 = lr * z - li * y, q1 = lr * y + li * z, p2 = rr * z - ri * y, q2 = rr * y + ri * z; re[i] = p1 - q2; im[i] = -(q1 + p2); if (i && i < M) { re[j] = p1 + q2; im[j] = q1 - p2; } } } // 左右に同じ回し方をかけるので、広がりが変わらない
    else for (let i = 0; i <= M; i++) { re[i] = Yr[i]; im[i] = -Yi[i]; if (i && i < M) { re[N - i] = Yr[i]; im[N - i] = Yi[i]; } }
    vocFFT(re, im); const o = k * H - M; for (let i = Math.max(0, -o); i < N && o + i < L; i++) { const w = W[i] * nrm; out[0][o + i] += re[i] * w; if (two) out[1][o + i] -= im[i] * w; }
  }
  return out;
}

/* ===== own.js ===== */
// 拡張機能「自分のオノマトペ」：1本の線を描いて、自分だけの動き方を作る。
//   線の横は時間、縦は動き（-1〜1）。まん中が「もとのまま」。
//   上：絵が伸びる・音が高く明るくなる　下：絵がつぶれる・音が低くこもる　まん中から離れるほど：振動が強くなる
//   2本目の「よこ」の線（描いたときだけ持つ）。上：絵が横に広がり、時間がゆっくり進んで音が長くなる　下：絵が細くなり、速く進んで音が短くなる。音の高さは変わらない
//   よこの線は、たての線も絵も音も震えもひとまとめにした「時間の進み方」を変える。だから、伸び縮みしても4つがずれない
// 作った動き方は {id, name, wave:[96個の整数 -100〜100], loop, wide?:[96個の整数]} 。作品の一覧 S.owns に置き、使っているカード（c.move === 'own'）の c.own にも同じものを持たせる。
// もとの版で作品を開くと、使っているカードは「ぽよん」になるが、c.own は残るので、こちらで開き直せば線は失われない
const OWN_N = 96, OWN_MAX = 12, OWN_NAME = 8; S.owns = [];
const hasOwn = () => !!S.ext?.own; // この作品に足してあるか

/* ---------- 線の読み方（絵・音・振動が、同じ1本を見る） ---------- */
const ownSec = speed => 2.4 * (.4 / 2.4) ** speed; // 線の端から端までの秒数。つまみのまん中で約1秒
const ownSemi = drive => mix(2, 11, drive); // 音程の幅（半音）。ぽよんと同じ
const ownLines = new WeakMap(); function lineOf(w, loop) { // 描いた値 → なめらかに読める形。くり返すときは、終わりを始まりへつなぐ
  let m = ownLines.get(w); if (!m) ownLines.set(w, m = {}); const k = loop ? 'loop' : 'once'; if (m[k]) return m[k];
  const y = Float32Array.from(w, v => clamp(v / 100, -1, 1)); if (loop) { const J = Math.round(OWN_N * .1), d = y[0]; for (let i = 0; i < J; i++) { const q = OWN_N - J + i; y[q] = mix(y[q], d, smooth((i + 1) / J)); } } return m[k] = y;
}
const ownLine = o => lineOf(o.wave, o.loop), ownRead = (y, x, loop) => { if (loop) x -= Math.floor(x); const i = clamp(x) * (OWN_N - 1), k = Math.min(OWN_N - 2, Math.floor(i)); return mix(y[k], y[k + 1], i - k); };
const ownAt = (o, x) => ownRead(ownLine(o), x, o.loop); // x：線の中の位置。1回だけなら終わりの高さで止まり、くり返すなら始めに戻る

/* ---------- よこの線（伸び縮み） ---------- */
const flatLine = w => !w || w.every(v => v === 0), wideAt = (o, x) => o.wide ? ownRead(lineOf(o.wide, o.loop), x, o.loop) : 0;
const slowOf = v => v > 0 ? 3 ** v : 2 ** v, broadOf = v => v > 0 ? 1 + 1.1 * v : 1 / (1 - 1.1 * v); // 線の高さ → 時間は何倍か（半分〜3倍）、絵の横幅は何倍か（約半分〜2.1倍）
const ownTimes = new WeakMap(), WT = (OWN_N - 1) * 4; function ownTime(o) { // 線の位置ごとの、始めからの時間（よこの線がないときの全体を1とする）
  let m = ownTimes.get(o.wide); if (!m) ownTimes.set(o.wide, m = {}); const k = o.loop ? 'loop' : 'once'; if (m[k]) return m[k]; const T = new Float64Array(WT + 1); for (let i = 0; i < WT; i++) T[i + 1] = T[i] + slowOf(wideAt(o, Math.min(.999999, (i + .5) / WT))) / WT; return m[k] = T;
}
const ownLong = o => o.wide ? ownTime(o)[WT] : 1, ownLen = (o, speed) => ownSec(speed) * ownLong(o); // 全体が何倍の長さになるか、何秒か
function ownX(o, u) { // 時間 u（ownSec を1とする）→ 線の位置。よこの線が高い所ほど、ゆっくり進む
  if (!o.wide) return u; const T = ownTime(o), A = T[WT]; let n = 0; if (o.loop) { n = Math.floor(u / A); u -= n * A; } else if (u >= A) return 1 + (u - A); if (u <= 0) return n; let lo = 0, hi = WT; while (hi - lo > 1) { const m = lo + hi >> 1; T[m] <= u ? lo = m : hi = m; } return n + (lo + (u - T[lo]) / (T[hi] - T[lo])) / WT;
}
const ownOnce = c => c.move === 'own' && !!c.own && !c.own.loop;
const ownShow = (c, s) => (c.own ? ownLen(c.own, s) : ownSec(s)) + (c.own?.loop ? 0 : .12); // 絵が最低でも出ている時間
const ownVibe = (c, t, hit) => t < 0 || !c.own || !c.own.loop && t > ownLen(c.own, c.speed) ? 0 : mix(.35, 1, c.power) * mix(.6, 1, hit) * Math.abs(ownAt(c.own, ownX(c.own, t / ownSec(c.speed)))); // 振動の強さ 0〜1（機器の拡張の shapeOf と同じ約束）

/* ---------- 音 ---------- */
// よこの線があるときは、伸び縮みさせた音を前もって作っておき、これまでと同じ道（高さ・明るさ・大きさ）に通す。
// あとで高さを変えて読むので、その分を見こんで「読む位置 → もとの音の位置」を決める
const ownBank = new WeakMap(), OWN_KEEP = 10, ownDrive = d => Math.round(d * 8) / 8; // 強さによる高さの幅は8段階にそろえ、作っておく数を抑える
function ownBase(ctx, buf, own, speed, drive) {
  const key = [speed, drive, own.loop, own.wide, own.wave].join(); let m = ownBank.get(buf); if (!m) ownBank.set(buf, m = new Map()); let v = m.get(key); if (v) { m.delete(key); m.set(key, v); return v; } if (m.size >= OWN_KEEP) m.delete(m.keys().next().value); m.set(key, v = ownStretch(ctx, buf, own, speed, drive)); return v;
}
const ownReady = (buf, own, speed, drive) => !!ownBank.get(buf)?.has([speed, drive, own.loop, own.wide, own.wave].join());
function ownStretch(ctx, buf, own, speed, drive) { // {b, loopStart, loopEnd}
  const D = ownSec(speed), L = ownLen(own, speed), semi = ownSemi(drive), short = buf.duration < .9, pitch = x => 2 ** (semi * ownAt(own, x) / 12), rate = x => 1 / slowOf(wideAt(own, x));
  const road = (sec, per) => { // 出来上がりを鳴らしている時刻ごとの、読む位置 z と、もとの音の位置 p。per：くり返しの1めぐりの刻みの数（鳴らすときと同じ刻みで足す）
    const n = per || Math.ceil(sec / .002), st = sec / n, z = new Float64Array(n + 1), p = new Float64Array(n + 1); for (let i = 0; i < n; i++) { const x = ownX(own, i * st / D), q = pitch(x); z[i + 1] = z[i] + q * st; p[i + 1] = p[i] + q * rate(x) * st; } let k = 0; return { z: z[n], p: p[n], at(v) { if (v < z[k]) k = 0; while (k < n - 1 && z[k + 1] <= v) k++; return p[k] + (v - z[k]) * (p[k + 1] - p[k]) / (z[k + 1] - z[k]); } };
  };
  const chans = b => Array.from({ length: Math.min(2, b.numberOfChannels) }, (_, i) => b.getChannelData(i)), pack = (ys, sr) => { const b = ctx.createBuffer(ys.length, ys[0].length, sr); ys.forEach((y, i) => b.copyToChannel(y, i)); return b; }, sr = buf.sampleRate;
  if (!own.loop) { const R = road(L + (short ? .16 : TAIL(speed)) * 1.6 + .1), src = short ? sustain(ctx, buf, R.p + .1) : buf; let len = R.z; if (R.p > src.duration + .06) { let lo = 0, hi = R.z; for (let i = 0; i < 30; i++) { const m = (lo + hi) / 2; R.at(m) < src.duration + .05 ? lo = m : hi = m; } len = hi; } return { b: pack(vocode(chans(src), sr, len, R.at), sr) }; }
  // くり返し：何めぐりかをまとめて作り、めぐりの切れ目で始めへ戻す。だから、いつまで続いても線とずれない
  const per = Math.max(2, Math.round(L * CR)), R = road(per / CR, per), b = longer(ctx, buf), S0 = b !== buf ? Math.min(1, b.duration * .3) : 0, E0 = b !== buf ? b.duration - .05 : b.duration, K0 = Math.max(1, Math.ceil(S0 / R.p - 1e-6)), K = Math.max(1, Math.min(Math.round((E0 - S0) / R.p), Math.floor(12 / R.z))), xf = Math.min(.06, R.z * .4), sec = (K0 + K) * R.z, need = Math.ceil(((K0 + K) * R.p + .2) * sr);
  const roll = chans(b).map(x => { const y = new Float32Array(need), s = Math.round(S0 * sr), e = Math.min(x.length, Math.round(E0 * sr)), X = Math.min(Math.round(.02 * sr), s); for (let i = 0; i < need; i++) { let j = i; if (j >= e) j = s + (i - s) % (e - s); const left = e - j; y[i] = X && left <= X ? x[j] * Math.cos(Math.PI / 2 * (1 - left / X)) + x[s - left] * Math.sin(Math.PI / 2 * (1 - left / X)) : x[j]; } return y; });
  const ys = vocode(roll, sr, sec + .01, v => { const n = Math.floor(v / R.z); return n * R.p + R.at(v - n * R.z); }), e = Math.round(sec * sr), s = Math.round(K0 * R.z * sr), X = Math.round(xf * sr);
  let c = 0, u = 1e-9, w = 1e-9; for (let i = 0; i < X; i++) { const a = ys[0][e - X + i], q = ys[0][s - X + i]; c += a * q; u += a * a; w += q * q; } c = Math.max(-.5, c / Math.sqrt(u * w)); for (const y of ys) for (let i = 0; i < X; i++) { const q = i / X, a = Math.cos(Math.PI / 2 * q), z = Math.sin(Math.PI / 2 * q), g = 1 / Math.sqrt(1 + 2 * c * a * z); y[e - X + i] = (y[e - X + i] * a + y[s - X + i] * z) * g; }
  return { b: pack(ys, sr), loopStart: s / sr, loopEnd: e / sr };
}
setInterval(() => { // 静かなうちに、これから鳴る強さの分を1つずつ作っておく。反応した瞬間に計算しなくて済む
  if (!S.ctx || S.sketch || S.teaching || document.hidden || S.cards.some(c => S.players.get(c.id)?.busy)) return;
  for (const c of S.cards) if (c.move === 'own' && c.own?.wide && c.on !== false) for (const id of c.many && c.set?.length ? c.set.map(q => q.snd) : [c.snd]) { const buf = mat(id)?.buf; if (!buf) continue; const hs = c.follow ? [.75, .5, 1, .3, .65, .85] : [.75]; for (const h of hs) { const d = ownDrive(clamp(clamp(c.power) * mix(.6, 1.15, h))); if (!ownReady(buf, c.own, c.speed, d)) return void ownBase(S.ctx, buf, c.own, c.speed, d); } }
}, 350);
function playOwn(ctx, out, buf, own, at, { power, speed, hit }) {
  const p = clamp(power), loud = mix(.35, 1, hit), drive = (own.wide ? ownDrive : v => v)(clamp(p * mix(.6, 1.15, hit))), D = ownLen(own, speed), D0 = ownSec(speed), semi = ownSemi(drive), short = buf.duration < .9, w = t => ownAt(own, ownX(own, t / D0)), subs = [], t0 = performance.now(), made = own.wide && ownBase(ctx, buf, own, speed, drive), late = (performance.now() - t0) / 1000; if (late > .008) at += late; // まだ作っていなかったときは、作るのにかかった分だけ、全部をうしろへずらす
  const src = ctx.createBufferSource(), eq = ctx.createBiquadFilter(), lp = ctx.createBiquadFilter(), g = ctx.createGain(), k = ctx.createGain(); lp.type = 'lowpass'; lp.Q.value = .8; eq.type = 'peaking'; eq.frequency.value = 900; eq.Q.value = 1.2; eq.gain.value = 4 * p; src.connect(eq).connect(lp).connect(g).connect(k).connect(out); // g：決まった形　k：あとからの操作だけ
  const pitch = t => 2 ** (semi * w(t) / 12), tone = t => 4200 * 2 ** (w(t) * 1.6 * drive), big = t => 1 + .35 * w(t) * drive; let end = Infinity, ended = false; const stop = t => { if (t < end) { end = t; for (const s of [src, ...subs]) try { s.stop(t); } catch (e) { } } };
  if (!own.loop) { // 1回だけ：線の終わりまで来たら、短い音はすぐ止まり、長い音は余韻を残して消える
    // 終わりの消え方は、決まった形とは別の所（f）に予約する。同じ所に重ねると、処理が少し遅れたときにエラーになる
    const T = short ? .16 : TAIL(speed), want = D + T * 1.6; let len; if (made) src.buffer = made.b; else { len = Math.ceil((want * 2 ** (semi / 12) + .2) * 2) / 2; src.buffer = short ? keep(buf, 'own' + len, () => sustain(ctx, buf, len)) : buf; }
    src.playbackRate.setValueCurveAtTime(curve(D, pitch, 400), at, D); lp.frequency.setValueCurveAtTime(curve(D, tone, 400), at, D);
    g.gain.setValueCurveAtTime(curve(D, t => loud * Math.min(1, t / .004) * big(t) * mix(1, short ? .6 : 1, t / D), 400), at, D); const f = ctx.createGain(); k.disconnect(); k.connect(f).connect(out); f.gain.setTargetAtTime(0, at + D, T / 3.5); src.start(at); stop(at + want);
    return { oneShot: true, off() { }, push() { }, kill(t) { k.gain.setTargetAtTime(0, t, .03); stop(t + .2); } };
  }
  const T = TAIL(speed), b = made ? made.b : longer(ctx, buf), n = Math.max(2, Math.round(D * CR)), sway = (f, param) => { const B = ctx.createBuffer(1, n, CR), s = ctx.createBufferSource(); B.copyToChannel(Float32Array.from({ length: n }, (_, i) => f(i / n * D)), 0); s.buffer = B; s.loop = true; s.connect(param); s.start(at); subs.push(s); }; // 短い波形をくり返し流すので、長く続いても絵とずれない
  src.buffer = b; src.loop = true; if (made) { src.loopStart = made.loopStart; src.loopEnd = made.loopEnd; } else if (b !== buf) { src.loopStart = Math.min(1, b.duration * .3); src.loopEnd = b.duration - .05; }
  const am = ctx.createGain(); lp.disconnect(); lp.connect(am).connect(g); src.playbackRate.value = 0; sway(pitch, src.playbackRate); lp.frequency.value = 0; sway(tone, lp.frequency); am.gain.value = 0; sway(big, am.gain);
  g.gain.setValueAtTime(0, at); g.gain.linearRampToValueAtTime(loud, at + .006); src.start(at);
  return {
    off(t) { if (ended) return; ended = true; t = Math.max(t, at + D); k.gain.setTargetAtTime(0, t, T / 3.5); stop(t + T * 1.6); }, // どんなに短いきっかけでも、1めぐりは鳴らす
    push(h) { if (!ended && ctx.currentTime > at + D) k.gain.setTargetAtTime(mix(.45, 1.1, h), ctx.currentTime, .12); },
    kill(t) { ended = true; k.gain.setTargetAtTime(0, t, .04); stop(t + .3); },
  };
}

/* ---------- 絵 ---------- */
function ownLayer(p, mat, t, max) { // 絵の変形は「ぽよん」と同じもの（伸びると細く、つぶれると太く、上の方が少し遅れる）を、描いた線で動かす
  const c = p.c, D = ownSec(c.speed), K = p.kicks, a = K.at(-1), z = K.at(-2), h = c.own.loop ? p.level : a.h, lag = Math.min(.08, .045 * D);
  const see = f => d => { const age = t - a.t - d, v = f(ownX(c.own, Math.max(0, age) / D)); return z && age < .07 ? mix(f(ownX(c.own, Math.max(0, t - z.t - d) / D)), v, smooth(Math.max(0, age) / .07)) : v; }, at = see(x => ownAt(c.own, x)), wide = see(x => wideAt(c.own, x)), amp = mix(.7, 1.2, h), age = t - p.born;
  return { mat, move: 'poyon', max, alpha: smooth(p.vis), power: mix(.25, 1, c.power), b1: clamp(at(0) * amp, -1, 1), b2: clamp(at(lag) * amp, -1, 1), pop: age < 0 ? .55 : mix(.55, 1, smooth(age / .06)), ...(c.own.wide ? ownBroad(wide(0), wide(lag)) : {}) };
}
const ownBroad = (v, late) => ({ broad: [broadOf(v), broadOf(late)], rate: 1 / slowOf(v) }); // broad：まん中と、少し遅れてついてくる両端の横幅　rate：動画を進める速さ
function ownVideo(m, layers) { // 動画の素材も、同じ速さで進める。細かく変えすぎると画面がつかえるので、はっきり変わったときだけ
  let r = 1; for (const l of layers) if (l.mat === m) r = l.rate ?? 1; const v = m.el, now = performance.now(); if (v.playbackRate === r || r !== 1 && (Math.abs(Math.log(r / v.playbackRate)) < .07 || now - (m.rateAt || 0) < 90)) return; m.rateAt = now; v.playbackRate = r;
}

/* ---------- 作品への出し入れ ---------- */
function ownClean(o) { // ファイルから来た値を確かめる。読めないものは null（カードは「ぽよん」になる）
  if (!o || typeof o !== 'object' || !Array.isArray(o.wave) || o.wave.length !== OWN_N || !o.wave.every(Number.isFinite)) return null; return { id: String(o.id || uid()).slice(0, 24), name: String(o.name || 'エフェクト').slice(0, OWN_NAME), wave: o.wave.map(v => Math.round(clamp(v, -100, 100))), loop: !!o.loop, ...(Array.isArray(o.wide) && o.wide.length === OWN_N && o.wide.every(Number.isFinite) && !flatLine(o.wide) ? { wide: o.wide.map(v => Math.round(clamp(v, -100, 100))) } : {}) };
}
function ownLink(o) { // カードが持つ写しを、一覧の1つにまとめる（同じものを使うカードは、描き直すといっしょに変わる）
  const q = ownClean(o); if (!q) return null; const was = S.owns.find(x => x.id === q.id); if (was) return was; S.owns.push(q); return q;
}
const ownDoc = () => S.owns.length ? { owns: S.owns } : {}; // 作っていない作品では、保存の中身は変わらない
function ownClear() { S.owns = []; }
function ownLoad(o) { S.owns = []; if (Array.isArray(o.owns)) o.owns.forEach(ownLink); if (S.owns.length || o.cards?.some(c => ownClean(c.own))) S.ext = { own: true, ...S.ext }; } // 前の版で保存し直した作品でも、線があれば機能を足した状態に戻す
function ownCard(c) { if (c.own === undefined) return; const o = ownLink(c.own); if (o) c.own = o; else { delete c.own; if (c.move === 'own') c.move = 'poyon'; } }

/* ---------- カード：9つの言葉のうしろに並べる ---------- */
function ownMark(o, w = 60, h = 16) { // 線の小さな絵
  const s = document.createElementNS('http://www.w3.org/2000/svg', 'svg'), p = document.createElementNS('http://www.w3.org/2000/svg', 'path'), y = ownLine(o); s.setAttribute('viewBox', `0 0 ${w} ${h}`); s.setAttribute('aria-hidden', 'true'); let d = ''; for (let i = 0; i < OWN_N; i += 1) d += (i ? 'L' : 'M') + (2 + i / (OWN_N - 1) * (w - 4)).toFixed(1) + ' ' + (h / 2 - y[i] * (h / 2 - 2)).toFixed(1); p.setAttribute('d', d); if (o.wide) { const q = p.cloneNode(), z = lineOf(o.wide, o.loop); let e = ''; for (let i = 0; i < OWN_N; i++) e += (i ? 'L' : 'M') + (2 + i / (OWN_N - 1) * (w - 4)).toFixed(1) + ' ' + (h / 2 - z[i] * (h / 2 - 2)).toFixed(1); q.setAttribute('d', e); q.setAttribute('class', 'wide'); s.append(q); } s.append(p); return s;
}
function ownWords(c, p, upd, test) {
  const on = hasOwn(), use = on ? S.owns : S.owns.filter(o => c.move === 'own' && c.own === o), out = use.map(o => { const sel = c.move === 'own' && c.own === o, b = el('button', { className: 'word w-own' + (sel ? ' sel' : '') }, el('span', { textContent: o.name }), ownMark(o)); b.setAttribute('aria-pressed', sel); b.onclick = () => { p.stop(); c.own = o; c.move = 'own'; upd(); setTimeout(test); }; return b; });
  if (on && S.owns.length < OWN_MAX) out.push(el('button', { className: 'word w-make', textContent: '＋ 作る', title: '線を描いて、自分だけのエフェクトを作る', onclick: () => ownDialog(c) })); if (on && c.move === 'own') out.push(el('button', { className: 'link w-edit', textContent: `「${c.own.name}」を描き直す`, onclick: () => ownDialog(c, c.own) })); return out;
}

/* ---------- 描く画面 ---------- */
const bumpy = (x, a, b, r = .06) => smooth((x - a + r) / (2 * r)) * smooth((b + r - x) / (2 * r)); // a〜b の間だけ1になる、角の丸い山
const OWN_HINTS = [ // 手本：[名前, くり返すか, たての線, よこの線]。はじめの4つは、いまの動き方の式から線だけを取り出したもの
  ['ぽよん', false, x => clamp(-Math.sin(2 * Math.PI * 3.2 * x) * Math.exp(-3.2 * x / 1.15) * 1.3 * smooth((1 - x) / .12), -1, 1)], ['とろり', false, x => -.95 * smooth(x / .9)], ['ふるふる', true, x => .55 * Math.sin(2 * Math.PI * 8 * x)], ['ふわふわ', true, x => .6 * Math.sin(2 * Math.PI * x)],
  ['びよーん', false, x => -.6 * bumpy(x, -.1, .08, .05) + .55 * smooth((x - .08) / .3) * smooth((.72 - x) / .12) + .5 * smooth((x - .66) / .06) * Math.sin(2 * Math.PI * 9 * (x - .66)) * Math.exp(-(x - .66) * 9) * smooth((1 - x) / .08), x => .97 * bumpy(x, .2, .66, .1)], ['きゅっ', false, x => mix(.05, .85, smooth(x / .7)) * smooth((1.04 - x) / .12), x => -.95 * smooth((x + .12) / .3)]];
const ownFrom = f => Array.from({ length: OWN_N }, (_, i) => Math.round(100 * f(i / (OWN_N - 1)))), OWN_FLAT = () => new Array(OWN_N).fill(0);
function ownSoften(w, a, z) { // 指のふるえと、もとの線とのつなぎ目をならす。a〜z：いま描いた所
  const src = w.slice(), out = w.slice(), blur = (s, i, r) => { let v = 0, n = 0; for (let k = -Math.ceil(r * 3); k <= Math.ceil(r * 3); k++) { const j = clamp(i + k, 0, OWN_N - 1), g = Math.exp(-k * k / (2 * r * r)); v += s[j] * g; n += g; } return v / n; };
  for (let i = Math.max(0, a - 5); i <= Math.min(OWN_N - 1, z + 5); i++) { const edge = Math.min(Math.abs(i - a), Math.abs(i - z)), seam = (a > 0 && Math.abs(i - a) < 6 || z < OWN_N - 1 && Math.abs(i - z) < 6); out[i] = blur(src, i, seam ? mix(2.2, 1, clamp(edge / 6)) : 1); } return out.map(Math.round);
}
class Scrub { // よこの線を描いている間の音。素材を小さな粒にして、波形の合う所を選びながら並べ、進む速さだけをその場で変える
  constructor(c, buf, out) { const ctx = this.ctx = S.ctx, b = longer(ctx, buf); this.b = b; this.x = monoOf(b); this.sr = b.sampleRate; this.s = b !== buf ? Math.min(1, b.duration * .3) * this.sr : 0; this.e = b.duration * this.sr - .1 * this.sr; this.p = 0; this.prev = null; this.g = ctx.createGain(); this.lp = ctx.createBiquadFilter(); this.lp.type = 'lowpass'; this.lp.frequency.value = 4200; this.lp.connect(this.g).connect(out); this.g.gain.value = .55 * volOf(c); this.t = ctx.currentTime + .03; this.W = Float32Array.from({ length: 65 }, (_, i) => .5 - .5 * Math.cos(2 * Math.PI * i / 64)); }
  set(semi, v, w, power) { this.lp.frequency.setTargetAtTime(4200 * 2 ** (v * 1.6 * power), this.ctx.currentTime, .015); const { ctx, x, sr } = this, H = .03; if (this.t < ctx.currentTime) this.t = ctx.currentTime + .01; while (this.t < ctx.currentTime + .11) {
    const q = 2 ** (semi * v / 12), n = Math.round(2 * H * q * sr); if (this.p > this.e - n) this.p = this.s + (this.p - this.s) % Math.max(1, this.e - n - this.s); let at = Math.round(this.p); if (this.prev !== null) { const R = Math.round(.011 * sr); let bv = -1e9, b = 0; for (let d = -R; d <= R; d += 3) { let s = 0, e = 1e-9; for (let i = 0; i < n / 2; i += 6) { const y = x[at + d + i] || 0; s += (x[this.prev + i] || 0) * y; e += y * y; } const r = s / Math.sqrt(e); if (r > bv) { bv = r; b = d; } } at = Math.max(0, at + b); }
    const s = ctx.createBufferSource(), g = ctx.createGain(); s.buffer = this.b; s.playbackRate.value = q; s.connect(g).connect(this.lp); g.gain.setValueCurveAtTime(this.W, this.t, 2 * H); s.start(this.t, at / sr, 2 * H * q + .01); s.stop(this.t + 2 * H); this.prev = at + Math.round(H * q * sr); this.p += H * q * sr / slowOf(w); this.t += H * 1.0001; } }
  end() { const t = this.ctx.currentTime; this.g.gain.setTargetAtTime(0, t, .02); setTimeout(() => this.g.disconnect(), 300); }
}
class Sketch { // 描く画面の見本。描いている間は指の高さに、そのあとは線に合わせて、絵と音を動かす
  constructor(c, own) { this.c = { ...c, id: 'sketch', trig: null, move: 'own', own, on: true, picMax: 1, follow: true }; this.p = new Player(this.c, env); this.pen = null; this.v = this.v2 = this.w = this.w2 = 0; this.hum = null; this.vib = 0; this.far = 1; } // pen：描いている所の [たて, よこ]
  get pic() { return env.picture(this.c.pic) || mat('mochi'); }
  sound() { // 描いている間の声
    const { ctx } = S, buf = env.sound(this.c.snd); if (!buf || !this.pen) return; const [v, w] = this.pen, t = ctx.currentTime, semi = ownSemi(clamp(this.c.power * .95)); if (this.wide) { if (!this.scrub) { this.p.stop(); this.scrub = new Scrub(this.c, buf, S.out); env.onPlay(); } return this.scrub.set(semi, v, w, this.c.power); }
    if (!this.hum) { this.p.stop(); const s = ctx.createBufferSource(), lp = ctx.createBiquadFilter(), g = ctx.createGain(), b = longer(ctx, buf); s.buffer = b; s.loop = true; if (b !== buf) { s.loopStart = Math.min(1, b.duration * .3); s.loopEnd = b.duration - .05; } lp.type = 'lowpass'; lp.frequency.value = 4200; s.connect(lp).connect(g).connect(S.out); g.gain.setValueAtTime(0, t); g.gain.linearRampToValueAtTime(.55 * volOf(this.c), t + .02); s.playbackRate.value = 2 ** (semi * v / 12); s.start(t); this.hum = { s, lp, g }; env.onPlay(); }
    this.hum.s.playbackRate.setTargetAtTime(2 ** (semi * v / 12), t, .015); this.hum.lp.frequency.setTargetAtTime(4200 * 2 ** (v * 1.6 * this.c.power), t, .015);
  }
  quiet() { this.scrub?.end(); this.scrub = null; if (!this.hum) return; const { s, g } = this.hum, t = S.ctx.currentTime; g.gain.cancelScheduledValues(t); g.gain.setTargetAtTime(0, t, .02); s.stop(t + .15); this.hum = null; }
  play() {
    const o = this.c.own, go = () => { this.p.fire(.75); this.tm = setTimeout(() => this.p.release(), o.loop ? Math.max(1400, ownLen(o, this.c.speed) * 2900) : 100); }; this.quiet(); clearTimeout(this.tm); S.ctx.resume(); this.p.stop();
    const buf = o.wide && env.sound(this.c.snd), d = ownDrive(clamp(clamp(this.c.power) * mix(.6, 1.15, .75))); if (!buf || ownReady(buf, o, this.c.speed, d)) return go(); this.tm = setTimeout(() => { ownBase(S.ctx, buf, o, this.c.speed, d); this.tm = setTimeout(go); }, 16); // 音を作り終えてから、絵と音を同時に始める
  }
  stop() { clearTimeout(this.tm); this.quiet(); this.p.stop(); }
  get head() { const k = this.p.kicks.at(-1); if (!k || this.pen) return null; const t = S.ctx.currentTime - this.p.lag - k.t; if (t < 0) return null; const x = ownX(this.c.own, t / ownSec(this.c.speed)); return this.c.own.loop ? this.p.on || S.ctx.currentTime - this.p.offAt < TAIL(this.c.speed) * .7 ? x % 1 : null : x <= 1 ? x : null; }
  layer(dt) { // 見本の絵は、動いていないときも出しておく
    if (this.pen && this.wide) this.sound(); const m = this.pic, x = this.head, o = this.c.own, D = ownSec(this.c.speed), [go, gw] = this.pen || (x === null ? [0, 0] : [ownAt(o, x), wideAt(o, x)]), k = Math.min(1, dt / (this.pen ? .02 : x === null ? .09 : .004)), k2 = Math.min(1, dt / (.05 * Math.min(1.6, D))); this.v += (go - this.v) * k; this.v2 += (this.v - this.v2) * k2; this.w += (gw - this.w) * k; this.w2 += (this.w - this.w2) * k2; this.far += ((this.wide || o.wide ? .8 : 1) - this.far) * Math.min(1, dt / .12); this.vib = this.pen || x !== null ? Math.abs(this.v) * mix(.35, 1, this.c.power) : 0;
    return m && { mat: m, move: 'poyon', max: 1, alpha: 1, power: mix(.25, 1, this.c.power), b1: this.v, b2: this.v2, pop: this.far, ...(Math.abs(this.w) + Math.abs(this.w2) > .001 ? ownBroad(this.w, this.w2) : {}) };
  }
}
const OWN_WAYS = { // 2本の線の見せ方
  wave: { name: 'たて', does: '絵の高さ・音の高さ', up: 'のびる・高い音', down: 'つぶれる・低い音', fill: '#ffd3db', pale: '#ef9aaa', note: '左から右へ、線を1本描きます。まん中から離れるほど、強く震えます。' },
  wide: { name: 'よこ', does: '絵の幅・音の長さ', up: '広がる・ゆっくり長く', down: '細くなる・速く短く', fill: '#c9e6fb', pale: '#7db9e4', note: '描いた所だけ、絵の幅と、進む速さが変わります。音の高さは変わりません。' } };
function ownDialog(c, o) {
  for (const x of S.cards) S.players.get(x.id)?.stop(); S.open?.stop(true); S.ctx.resume(); const isNew = !o, sig = q => JSON.stringify([q.name, q.wave, q.loop, q.wide]), was = o ? sig(o) : '', own = { id: o?.id || uid(), name: o?.name || '', wave: o ? o.wave.slice() : OWN_FLAT(), loop: o ? o.loop : false, wide: o?.wide?.slice() }, back = [], T = S.teaching = { quiet: true, hush: true }, K = S.sketch = new Sketch(c, own), stage = $('#stage'), home = stage.parentElement, before = stage.nextSibling; let side = 'wave'; // side：いま描いている線
  const pad = el('canvas', { className: 'own-pad' }), vb = el('b'), vib = el('div', { className: 'own-vib' }, el('span', { textContent: '振動' }), el('i', { className: 'bar' }, vb)), view = el('div', { className: 'own-view' }, stage, vib), btn = (txt, fn, cls = 'btn') => { const b = el('button', { className: cls }, txt); b.onclick = () => fn(b); return b; };
  pad.setAttribute('role', 'img'); pad.setAttribute('aria-label', '動きの線を描く所。横が時間、縦が動き。指かマウスで描きます。描けないときは、下の手本から選べます。'); const name = el('input', { type: 'text', maxLength: OWN_NAME, value: own.name, placeholder: '例：もにゅっ' }); name.setAttribute('aria-label', 'エフェクトの名前');
  const blank = () => own.wave.every(v => v === 0) && flatLine(own.wide), keep = () => { back.push({ wave: own.wave, wide: own.wide, loop: own.loop }); if (back.length > 40) back.shift(); }, go = () => { sync(); blank() ? K.stop() : K.play(); }, undo = btn('ひとつ戻す', () => { const q = back.pop(); if (!q) return; Object.assign(own, q); go(); }, 'link'), put = (wave, wide, loop) => { keep(); own.wave = wave; own.wide = flatLine(wide) ? undefined : wide; own.loop = loop; go(); };
  const way = [['1回だけ', false], ['くり返す', true]].map(([t, v]) => { const b = btn(t, () => { if (own.loop === v) return blank() || K.play(); keep(); own.loop = v; sync(); blank() || K.play(); }, 'own-way'); b.v = v; return b; }), tryB = btn('ためす', () => blank() ? say('先に、線を描いてください') : K.play(), 'try'); tryB.prepend(icon('play'));
  const tabs = Object.entries(OWN_WAYS).map(([k, w]) => { const b = btn('', () => { side = k; sync(); }, 'own-tab t-' + k); b.append(el('b', { textContent: w.name }), el('small', { textContent: w.does })); b.k = k; return b; }), up = el('span', { className: 'up' }), down = el('span', { className: 'down' }), note = el('p', { className: 'own-note' }), long = el('span', { className: 'own-long' });
  const hints = el('div', { className: 'own-hints' }, el('span', { textContent: '手本：' }), ...[...OWN_HINTS.map(([n, loop, f, g]) => ({ name: n, loop, wave: ownFrom(f), wide: g && ownFrom(g) })), ...S.owns.filter(x => x !== o).slice(0, 4)].map(h => { const b = btn(h.name, () => put(h.wave.slice(), h.wide?.slice(), h.loop), 'own-hint'); b.append(ownMark(h, 44, 14)); return b; }), btn('まっさら', () => { if (!blank()) put(OWN_FLAT(), undefined, own.loop); }, 'own-hint')), noWide = btn('よこの線を消す', () => put(own.wave, undefined, own.loop), 'link');
  const sync = () => { undo.disabled = !back.length; tryB.disabled = false; for (const b of way) { b.classList.toggle('sel', b.v === own.loop); b.setAttribute('aria-pressed', b.v === own.loop); } const w = OWN_WAYS[side]; for (const b of tabs) { b.classList.toggle('sel', b.k === side); b.setAttribute('aria-pressed', b.k === side); } up.textContent = w.up; down.textContent = w.down; note.textContent = w.note; noWide.style.visibility = side === 'wide' && own.wide ? '' : 'hidden'; const D = ownSec(c.speed).toFixed(1), L = ownLen(own, c.speed).toFixed(1); long.textContent = own.wide ? `長さ ${D}秒 → ${L}秒` : `長さ ${D}秒`; K.wide = side === 'wide'; }, users = () => S.cards.filter(x => x.own === o && x.move === 'own').length;
  const foot = el('div', { className: 'own-foot' }), showFoot = () => foot.replaceChildren(name, btn('これでよし', () => { if (blank()) return say('線がまん中のままです。線を描くと、エフェクトになります。'); d.close(); }, 'btn main'), ...(isNew ? [] : [btn('消す', askDel, 'link')])), askDel = () => { const n = users(); foot.replaceChildren(el('p', { textContent: `「${o.name}」を消しますか？` + (n ? `使っているカード${n}枚は「ぽよん」になります。` : '') }), btn('消す', () => { T.gone = true; d.close(); }, 'btn danger'), btn('やめる', showFoot)); };
  const d = openDialog('own', view, el('div', { className: 'own-side' }, el('h2', { textContent: isNew ? '自分のエフェクトを作る' : 'エフェクトを描き直す' }), el('div', { className: 'own-tabs' }, ...tabs, long), el('div', { className: 'own-box' }, pad, up, down), el('div', { className: 'own-row' }, note, noWide), el('div', { className: 'own-row' }, tryB, el('div', { className: 'own-ways' }, ...way), undo), hints, foot)); showFoot(); sync();
  d.onclose = () => { // どう閉じても、描いたものは残す
    if (d.open) return; d.onclose = null; K.stop(); S.sketch = null; S.teaching = null; home.insertBefore(stage, before); let fresh = false; if (!own.wide) delete own.wide;
    if (T.gone) { S.owns = S.owns.filter(x => x !== o); for (const x of S.cards) if (x.own === o) { delete x.own; if (x.move === 'own') x.move = 'poyon'; } }
    else if (!blank()) { own.name = ownName(name.value.trim() || o?.name || '', o); fresh = sig(own) !== was; const to = o || own; if (o) { delete o.wide; Object.assign(o, own); } else S.owns.push(own); if (isNew) { c.own = to; c.move = 'own'; } }
    render(); if (fresh) { say(`「${own.name}」を${isNew ? '作りました' : '描き直しました'}`); const p = S.players.get(c.id); if (c.on !== false && c.move === 'own') { p.fire(.75); setTimeout(() => p.release(), own.loop ? 1400 : 350); } }
  };
  /* 描く */
  let pen = null; const M = .1, spot = e => { const r = pad.getBoundingClientRect(); return [clamp((e.clientX - r.left) / r.width) * (OWN_N - 1), clamp((1 - (e.clientY - r.top) / r.height * 2) / (1 - M), -1, 1)]; };
  const feel = () => { const x = pen.x / (OWN_N - 1); K.pen = pen.side === 'wave' ? [pen.y, wideAt(own, x)] : [ownAt(own, x), pen.y]; K.sound(); };
  pad.onpointerdown = e => { if (e.button || pen) return; e.preventDefault(); pad.setPointerCapture?.(e.pointerId); const [x, y] = spot(e); K.stop(); pen = { id: e.pointerId, side, x, y, a: x, z: x, line: (own[side] || OWN_FLAT()).slice(), far: 0 }; feel(); };
  pad.onpointermove = e => { if (!pen || e.pointerId !== pen.id) return; for (const q of e.getCoalescedEvents?.().length ? e.getCoalescedEvents() : [e]) { const [x, y] = spot(q), lo = Math.min(pen.x, x), hi = Math.max(pen.x, x); for (let i = Math.ceil(lo); i <= Math.floor(hi); i++) pen.line[i] = 100 * (hi === lo ? y : mix(pen.y, y, (i - pen.x) / (x - pen.x))); pen.far += Math.abs(x - pen.x); pen.x = x; pen.y = y; pen.a = Math.min(pen.a, x); pen.z = Math.max(pen.z, x); } feel(); };
  const lift = e => { if (!pen || e.pointerId !== pen.id) return; const q = pen; pen = null; K.pen = null; K.quiet(); if (q.far < 2) return; const a = q.a < 3 ? 0 : Math.ceil(q.a), z = q.z > OWN_N - 4 ? OWN_N - 1 : Math.floor(q.z); for (let i = 0; i < Math.ceil(q.a) && a === 0; i++) q.line[i] = q.line[Math.ceil(q.a)]; for (let i = OWN_N - 1; i > Math.floor(q.z) && z === OWN_N - 1; i--) q.line[i] = q.line[Math.floor(q.z)]; const w = ownSoften(q.line, a, z); q.side === 'wave' ? put(w, own.wide, own.loop) : put(own.wave, w, own.loop); };
  pad.onpointerup = pad.onpointercancel = lift;
  T.tick = now => {
    const r = pad.getBoundingClientRect(), k = Math.min(devicePixelRatio || 1, 2), w = Math.round(r.width * k), h = Math.round(r.height * k); if (!w) return; if (pad.width !== w || pad.height !== h) { pad.width = w; pad.height = h; } const g = pad.getContext('2d'), Y = v => h / 2 * (1 - v * (1 - M)), X = i => i / (OWN_N - 1) * w, get = s => pen?.side === s ? pen.line.map(v => v / 100) : own[s] ? lineOf(own[s], own.loop) : null, trace = y => { for (let i = 0; i < OWN_N; i++) i ? g.lineTo(X(i), Y(y[i])) : g.moveTo(X(i), Y(y[i])); }, L = OWN_WAYS[side], other = side === 'wave' ? 'wide' : 'wave', y = get(side) || new Float32Array(OWN_N), z = get(other); g.clearRect(0, 0, w, h);
    g.beginPath(); g.moveTo(0, h / 2); for (let i = 0; i < OWN_N; i++) g.lineTo(X(i), Y(y[i])); g.lineTo(w, h / 2); g.fillStyle = L.fill; g.fill(); g.setLineDash([3 * k, 8 * k]); g.lineWidth = 2 * k; g.strokeStyle = '#8b8496'; g.beginPath(); g.moveTo(0, h / 2); g.lineTo(w, h / 2); g.stroke(); g.setLineDash([]); g.lineJoin = g.lineCap = 'round';
    if (z && !z.every(v => v === 0)) { g.lineWidth = 3 * k; g.strokeStyle = OWN_WAYS[other].pale; g.beginPath(); trace(z); g.stroke(); } // もう1本の線は、うすく見せておく
    g.lineWidth = 5 * k; g.strokeStyle = '#1d1a26'; g.beginPath(); trace(y); g.stroke();
    if (!pen && y.every(v => v === 0)) { g.fillStyle = '#1d1a26'; g.font = `700 ${17 * k}px "Maru",sans-serif`; g.textAlign = 'center'; g.fillText(side === 'wave' ? 'ここに、指かマウスで描きます' : 'ここに描くと、長さが変わります', w / 2, h / 2 - 22 * k); } const x = pen ? pen.x / (OWN_N - 1) : K.head; if (x !== null) { const v = pen ? pen.y : ownRead(y, x, own.loop); g.beginPath(); g.arc(x * w, Y(v), 11 * k, 0, 7); g.fillStyle = '#ffd94a'; g.fill(); g.lineWidth = 3 * k; g.strokeStyle = '#1d1a26'; g.stroke(); }
    vb.style.transform = `scaleX(${K.vib.toFixed(3)})`; vib.style.transform = K.vib > .02 ? `translate(${(Math.sin(now * .19) * K.vib * 5).toFixed(1)}px,${(Math.cos(now * .23) * K.vib * 3).toFixed(1)}px)` : '';
  };
}
function ownName(n, me) { // 同じ名前があれば数字を付ける
  const used = new Set([...Object.values(MOVES).map(m => m.name), ...S.owns.filter(x => x !== me).map(x => x.name)]); if (n && !used.has(n)) return n; const base = (n || 'エフェクト').slice(0, OWN_NAME - 2); for (let i = n ? 2 : 1; ; i++) if (!used.has(base + i)) return base + i;
}

/* ===== ext.js ===== */
// 拡張機能の枠。アプリは1つのまま、作品ごとに機能を足す。足していない作品では、画面も保存の中身も、もとのまま変わらない
//   入口は「作品」の一覧の下。ワークショップなどで入口ごと隠すときは、HTML の <meta name="kankaku-ext"> を content="off" にするか、アドレスの最後に ?basic を付ける（拡張機能を使った作品は、隠していても開ける）
const EXTS = [{ id: 'device', name: 'センサと機器（スマホ・micro:bit・Arduino）', note: '機器から届く値で、ふるまいを見分けてきっかけにします。反応に合わせて、モーターやサーボ、明かり、Philips Hueの電球も動かせます。絵と音の組を毎回ちがう順で出す機能も入っています。' }, { id: 'own', name: '自分のエフェクト', note: '線を描いて、はじめからある9つにはないエフェクトを作ります。たての線は、絵の動き、音の高さ、震えの強さに、よこの線は、絵の幅と音の長さになります。' }];
EXTS.push({ id: 'script', name: 'スクリプト', note: '短いプログラムを、絵や音の素材にします。絵は p5.js、音は Tone.js で書き、反応の強さやセンサの値で動きや音を変えられます。' });
const EXTRA = document.querySelector('meta[name="kankaku-ext"]')?.content !== 'off' && !/[?&]basic\b/.test(location.search), GUIDE = 'https://www.634nakajima.com/kankaku-henkan/guide.html';
const newAct = () => ({ rest: [], no: [], shake: [], skip: [], outs: [{ n: 'o1', kind: 'motor', rest: 0, lo: .3, hi: 1 }] }); // rest 何もない状態　no 反応してほしくない動き　shake 出力の響き　skip 見分けに使わない値　outs 出力
S.ext = {}; S.act = newAct(); const hasDev = () => !!S.ext.device, devUsed = () => hasDev() || S.trigs.some(t => t.kind === 'act') || S.cards.some(c => c.many || c.out);
const extDoc = () => devUsed() ? { app: EXT_TAG, ext: { ...S.ext }, act: S.act } : S.ext.own || S.ext.script ? { ext: { ...S.ext } } : {}; // 機器を使っている作品には印を付け、前の版で開いて壊れるのを防ぐ。オノマトペだけの作品は、前の版でも「ぽよん」になって開ける
function extClear() { S.ext = {}; S.act = newAct(); if (!S.dev) return; S.dev.fresh(); S.dev.zero(); S.dev.outs.clear(); S.dev.M = S.dev.J = null; showDev(); }
async function extLoad(o) { if (o.app !== EXT_TAG && !o.ext) return; if (o.app === EXT_TAG || o.ext.device) await extReady(); S.ext = { ...o.ext }; S.act = { ...newAct(), ...o.act }; for (const x of S.act.outs) if (x.kind !== 'motor' || x.rest || x.lo !== .3 || x.hi !== 1) x.hand ??= !x.told; } // 前の版で種類や強さを決めてあった出力は、手で選んだものとして残す
const actTrig = t => t.kind === 'act' ? { ...t } : { id: t.id, kind: 'act', name: t.name, how: 'show', takes: [], sense: t.sense ?? .5 }, oldCard = c => { if (c.outs) { const f = S.act.outs.find(o => c.outs[o.n]?.on); if (!!c.out !== !!f || f && (c.outCh !== f.n || c.outMax !== c.outs[f.n].max)) { c = { ...c }; delete c.outs; } } if (c.vib === undefined) return c; const { vib, vibMax, vibCh, ...o } = c; return { ...o, out: vib, outMax: vibMax ?? 1 }; }; // 拡張版の試作1の作品は、ふるまいだけ覚え直せば使える
function extOpened() { scriptOpened(); if (!S.dev) return; showDev(); S.dev.learn().then(renderSoon); if (hasDev()) { wakeSerial(); if (hueOuts().length) S.hue.wake(); } }
let readying = null; const extReady = () => readying ||= (async () => { await addAnimals(S.ctx); S.dev = new Device(); S.hue = new Hue(); S.dev.view = showDev; S.hue.view = () => { hueLamps(); if ($('#dlg.hue')) hueDialog(); }; buildDev(); })(); // 使うときに初めて用意する
function extTick(now, dt) { scriptTick(now, dt); if (!S.dev || !hasDev()) return; S.dev.tick(now, dt); if (!document.body.classList.contains('show') && !$('#dlg').open) paintDev(dt); }
const actKind = t => S.dev?.M?.acts.find(a => a.id === t.id)?.type === 'hit' ? 'hit' : 'act';

/* ---------- 見本の作品 ---------- */
const tryPack = kind => tryTakes(kind).map(t => packTake(t, 'try')), newTrig = (name, kind) => { const t = { id: uid(), kind: 'act', name, how: 'show', takes: tryPack(kind), sense: .5 }; S.trigs.push(t); return t.id; };
const DEMOS = [['なでると鳴く毛布', 'dog', () => { S.bg.pic = 'nadete'; addCard({ trig: newTrig('なでる', 'rub'), move: 'none', many: true, set: ANIMALS.map(([id]) => ({ id: uid(), pic: id, snd: id + 'v' })), out: true, outMax: 1 }); }],
  ['振る・たたく・押さえる', 'ice', () => { S.bg.pic = 'night'; addCard({ trig: newTrig('たたく', 'tap'), pic: 'mochi', snd: 'po', move: 'poyon', out: true, outMax: 1 }); addCard({ trig: newTrig('振る', 'shake'), pic: 'ice', snd: 'glass', move: 'kira', out: true, outMax: .8 }); addCard({ trig: newTrig('押さえる', 'press'), pic: 'marble', snd: 'breeze', move: 'torori', out: true, outMax: .6 }); }],
  ['スマホが震えて光る', 'marble', () => { // スマホ1台で、入力にも出力にも使う
    S.bg.pic = 'night'; S.act.outs = []; addPhoneOuts(); const both = lit => ({ out: true, outs: { buzz: { on: true, max: 1 }, screen: { on: true, max: 1, ...(lit ? { lit } : {}) } } }), line = (name, L) => { const t = { id: uid(), kind: 'act', name, how: 'line', takes: [], sense: .5, line: { below: false, src: 'usb', ...L } }; S.trigs.push(t); return t.id; };
    addCard({ trig: line('さわる', { ch: 'pt', at: .5, far: 1, btn: true }), pic: 'mochi', snd: 'po', move: 'poyon', outCol: '#ff8fb0', ...both() }); addCard({ trig: line('右に傾ける', { ch: 'pax', at: 350, far: 950 }), pic: 'marble', snd: null, move: 'torori', ...both({ mode: 'both', a: '#2f6bff', b: '#ff4b2b', way: 'near', bri: 1 }) });
  }]];
async function demoWork([name, , make]) { if (!await leaveWork()) return confirmLoss(); await extReady(); $('#dlg').open && $('#dlg').close(); await blankWork(name, () => { S.ext = { device: true }; make(); }); extOpened(); render(); }

/* ---------- 機器とつなぐ ---------- */
const REMEMBER = 'kankaku-henkan-phone-out/serial'; let woke = false;
async function wakeSerial() { // 前に許可した機器があれば、開き直したときに自動でつなぐ
  if (woke || !S.dev || SIM_ASK && SIM_HERE) return; woke = true; let o = null; try { o = JSON.parse(localStorage.getItem(REMEMBER)); } catch (e) { } if (!o) return; if (o.via) return navigator.onLine && openSim(o.via); if (!S.dev.usb.api) return; const L = S.dev.usb; L.id = o.id; L.keep = true; S.dev.use('usb'); await L.again(); if (L.state === 'off') L.set('lost');
}
async function plug(all) {
  const L = S.dev.usb; if (!L.api) return say('このブラウザは機器とつながりません。パソコンの Google Chrome か Edge で開いてください。', true);
  try { await L.ask(all); S.dev.use('usb'); try { localStorage.setItem(REMEMBER, JSON.stringify({ id: L.id })); } catch (e) { } plugged('機器'); render(); }
  catch (e) { if (e.name === 'NotFoundError') return; console.error(e); say('つなげませんでした。Arduino IDE のシリアルモニタや、MakeCode の画面が機器を使っていると、つながりません。閉じてから、もう一度押してください。', true); } finally { showDev(); }
}
const plugged = name => say(S.trigs.some(t => t.kind === 'act' && !S.dev.ready(t)) ? 'つながりました。次に、カードの「あと1つ」を押して、この機器で覚えさせてください。' : name + 'とつながりました');
async function unplug() { S.dev.zero(); await sleep(60); try { localStorage.removeItem(REMEMBER); } catch (e) { } await S.dev.usb.close(); if (S.dev.handy) S.dev.forget(k => !PHONE_CH.test(k)); else S.dev.use('try'); dropSim(); showDev(); render(); }

/* ---------- 左下の、機器のようす ---------- */
function handOn(cv, w, h, cx, cy) { // つもりの物を、マウスでつかむ。cx, cy：物の置き場所
  const at = e => { const r = cv.getBoundingClientRect(); return [(e.clientX - r.left) / r.width * w - cx, (e.clientY - r.top) / r.height * h - cy]; }, P = () => S.dev.pad; let o = null; cv.style.touchAction = 'none';
  cv.onpointerdown = e => { if (S.dev.real) return; try { cv.setPointerCapture(e.pointerId); } catch (x) { } const [x, y] = at(e); o = [x - P().x, y - P().y]; P().tx = P().x; P().ty = P().y; P().grab(1); S.ctx?.resume(); }; cv.onpointermove = e => { if (!o) return; const [x, y] = at(e); P().tx = clamp(x - o[0], -w * .42, w * .42); P().ty = clamp(y - o[1], -h * .42, h * .42); }; cv.onpointerup = cv.onpointercancel = () => { o = null; P().grab(0); };
}
function buildDev() {
  const cv = el('canvas', { id: 'pad', width: 640, height: 260 }), box = el('div', { id: 'dev', hidden: true }, el('div', { className: 'padbox' }, cv, el('span', { className: 'cap' })), el('div', { className: 'devside' }, el('div', { className: 'devhead' }, el('b', { id: 'devname' }), el('button', { className: 'btn', id: 'plug' })), el('p', { id: 'devnote' }), el('div', { className: 'meters' }, el('span', { id: 'actname', textContent: 'ふるまい' }), el('i', { className: 'bar' }, el('b', { id: 'feelbar' })), el('span', { textContent: '出力' }), el('i', { className: 'bar' }, el('b', { id: 'outbar' }))), el('div', { id: 'lamps', hidden: true }), el('div', { className: 'devlinks' }, el('button', { className: 'link', textContent: '機器の設定', onclick: () => devDialog() }), el('button', { className: 'link', textContent: '拡張機能', onclick: () => extDialog() }), el('a', { className: 'link', href: GUIDE, target: '_blank', rel: 'noopener', textContent: 'つなぎ方' }))));
  $('.left').append(box); $('#plug').onclick = () => S.dev.real ? cutAll() : plugDialog(); handOn(cv, 640, 260, 320, 118);
  const st = $('.stagebox'); let sl = null; st.addEventListener('pointerdown', e => { if (e.target.closest('button') || !document.body.classList.contains('show') || !hasDev() || S.dev.real) return; sl = [e.clientX, e.clientY]; S.dev.pad.tx = S.dev.pad.ty = 0; S.dev.pad.grab(1); }); st.addEventListener('pointermove', e => { if (!sl) return; S.dev.pad.tx = clamp((e.clientX - sl[0]) * .6, -260, 260); S.dev.pad.ty = clamp((e.clientY - sl[1]) * .6, -110, 110); }); const drop = () => { if (sl) S.dev.pad.grab(0); sl = null; }; window.addEventListener('pointerup', drop); window.addEventListener('pointercancel', drop);
  const typing = e => /^(INPUT|SELECT|TEXTAREA)$/.test(e.target?.tagName) && e.target.type !== 'range' && e.target.type !== 'checkbox'; document.addEventListener('keydown', e => { if (e.code === 'KeyN' && hasDev() && !typing(e) && !e.metaKey && !e.ctrlKey) { S.dev.key = true; S.ctx?.resume(); } }); document.addEventListener('keyup', e => { if (e.code === 'KeyN') S.dev.key = false; }); window.addEventListener('blur', () => { S.dev.key = false; S.dev.pad.down = 0; });
  window.addEventListener('pagehide', () => { S.hue.bye(); S.dev.zero(); }); document.addEventListener('visibilitychange', () => { if (document.hidden) S.hue.rest(); });
}
function showDev() {
  if (!$('#dev')) return; layoutSim(); const on = hasDev(), D = S.dev; $('#dev').hidden = !on; document.body.classList.toggle('hasdev', on); if (!on) return; const [a, b] = D.status; $('#devname').textContent = a; $('#devnote').textContent = b; $('#plug').textContent = D.real ? '切る' : '機器をつなぐ'; $('#dev').classList.toggle('bad', D.real && !D.alive); $('.padbox .cap').textContent = D.real ? '届いている値' : 'つかんで動かす'; $('#pad').classList.toggle('graph', D.real);
}
function paintDev(dt) {
  const g = $('#pad').getContext('2d'), D = S.dev; if (D.real) lanes(g, 0, 0, 640, 260); else { paintPad(g, 640, 260, 320, 118, 1); } const id = D.J?.on || [...D.gates].find(([, q]) => q.on)?.[0], L = id && S.live.get(id); if (D.J) { const n = id ? trig(id)?.name : ''; if ($('#actname').textContent !== (n || 'ふるまい')) $('#actname').textContent = n || 'ふるまい'; } $('#feelbar').style.transform = `scaleX(${L?.on ? L.s : 0})`; let m = 0; for (const o of D.outs.values()) m = Math.max(m, o.v); $('#outbar').style.transform = `scaleX(${m})`;
}
function paintPad(g, w, h, cx, cy, k) { // つもりの物：まるいクッション
  const P = S.dev.pad, q = clamp(P.p / 700), jig = S.dev.level * 5, x = cx + P.x * k + (Math.random() - .5) * jig, y = cy + P.y * k + (Math.random() - .5) * jig, r = 62 * k; g.fillStyle = '#fff'; g.fillRect(0, 0, w, h); g.fillStyle = 'rgba(29,26,38,.09)'; for (let i = 20; i < w; i += 40) for (let j = 20; j < h; j += 40) { g.beginPath(); g.arc(i, j, 3, 0, 7); g.fill(); }
  g.fillStyle = 'rgba(29,26,38,.14)'; g.beginPath(); g.ellipse(x, y + r * .92, r * (1.05 + .15 * q), r * .28, 0, 0, 7); g.fill(); g.save(); g.translate(x, y); g.rotate(clamp(P.vx / 9000, -.35, .35)); g.scale(1 + .13 * q, 1 - .16 * q); g.fillStyle = q > .3 ? '#ffc93c' : '#ffd94a'; g.strokeStyle = '#1d1a26'; g.lineWidth = 5; g.beginPath(); g.roundRect ? g.roundRect(-r * 1.15, -r * .85, r * 2.3, r * 1.7, r * .75) : g.ellipse(0, 0, r * 1.15, r * .85, 0, 0, 7); g.fill(); g.stroke(); g.lineWidth = 3; g.strokeStyle = 'rgba(29,26,38,.35)'; g.beginPath(); g.arc(0, -r * 1.6, r * 1.9, .9, Math.PI - .9); g.stroke(); g.restore();
}
const LINES = ['#1d1a26', '#d6336c', '#1c7ed6', '#2b8a3e', '#e8590c', '#7048e8'];
function lanes(g, x0, y0, w, h, only) { // 届いている値を、名前ごとに段を分けて描く
  g.fillStyle = '#fff'; g.fillRect(x0, y0, w, h); const C = [...S.dev.chans].filter(([n]) => !only || n === only), n = C.length, H = h / Math.max(1, n); if (!n) { g.fillStyle = '#1d1a26'; g.font = '700 24px "Maru",sans-serif'; g.fillText('まだ値が届いていません', x0 + 20, y0 + h / 2); return; }
  C.forEach(([name, c], i) => { const y = y0 + i * H; if (!c.hist.length) return; let lo = Infinity, hi = -Infinity; for (const v of c.hist) { lo = Math.min(lo, v); hi = Math.max(hi, v); } c.lo += (lo - c.lo) * .15; c.hi += (hi - c.hi) * .15; const pad = Math.max((c.hi - c.lo) * .1, Math.abs(c.v) * .01, c.other ? c.frac ? .02 : 1 : .35), a = c.lo - pad, b = c.hi + pad, py = v => y + H * .92 - (v - a) / (b - a) * H * .84; c.map = { a, b, y, H }; if (i) { g.strokeStyle = 'rgba(29,26,38,.12)'; g.lineWidth = 2; g.beginPath(); g.moveTo(x0, y); g.lineTo(x0 + w, y); g.stroke(); } g.globalAlpha = S.act.skip.includes(name) ? .25 : 1; g.strokeStyle = LINES[i % 6]; g.lineWidth = n > 6 ? 2 : 3; g.lineJoin = 'round'; g.beginPath(); c.hist.forEach((v, j) => { const X = x0 + w - (c.hist.length - j) * w / 250, Y = py(v); j ? g.lineTo(X, Y) : g.moveTo(X, Y); }); g.stroke(); const z = Math.min(24, H * .5); g.font = `700 ${z}px ui-monospace,Menlo,Consolas,monospace`; g.fillStyle = 'rgba(255,255,255,.85)'; g.fillRect(x0 + 4, y + 3, g.measureText(name).width + 10, z * 1.15); g.fillStyle = LINES[i % 6]; g.fillText(name, x0 + 9, y + z); g.globalAlpha = 1; });
}

/* ---------- 拡張機能を足す・機器の設定 ---------- */
function extDialog() {
  openDialog('pick', el('h2', { textContent: '拡張機能' }), el('p', { textContent: 'この作品に足す機能を選びます。足さなければ、画面は今までと同じです。' }), ...EXTS.map(x => { const on = !!S.ext[x.id], b = el('button', { className: 'btn' + (on ? '' : ' main'), textContent: on ? '外す' : '足す' }); b.onclick = async () => { b.disabled = true; if (x.id === 'script') { on ? delete S.ext.script : S.ext.script = true; if (on) return extDialog(); $('#dlg').close(); return say('カードの「素材」を押すと、「スクリプトを書く」が出ます'); } if (x.id === 'own') { on ? delete S.ext.own : S.ext.own = true; render(); if (on) return extDialog(); $('#dlg').close(); return say('カードの「エフェクト」のうしろに「＋ 作る」が出ました'); } await extReady(); S.ext[x.id] = !on; if (on) { S.dev.off(); S.dev.zero(); for (const c of S.cards) S.players.get(c.id).stop(); } else extOpened(); showDev(); render(); on ? extDialog() : $('#dlg').close(); }; return el('div', { className: 'extrow' }, el('div', {}, el('b', { textContent: x.name }), el('p', { textContent: x.note }), on && x.id === 'script' && scMats().length ? el('p', { className: 'fine', textContent: '外しても、書いたスクリプトは作品に残り、動きます。' }) : on && x.id === 'own' && S.owns.length ? el('p', { className: 'fine', textContent: '外しても、作ったエフェクトは作品に残ります。' }) : on && x.id === 'device' && (S.trigs.some(t => t.kind === 'act') || S.cards.some(c => c.many || c.out)) ? el('p', { className: 'fine', textContent: '外しても、ふるまいや組の設定は作品に残ります。' }) : null), b); }),
    el('h3', { textContent: '見本の作品' }), el('p', { className: 'fine', textContent: '機器がなくても、画面の中の物を動かして試せます。いまの作品は、そのまま一覧に残ります。' }), el('div', { className: 'row gap' }, ...DEMOS.map(d => { const b = el('button', { className: 'btn', textContent: d[0] }); b.onclick = () => { b.disabled = true; demoWork(d); }; return b; })));
}
function devDialog() {
  const D = S.dev, [a, b] = D.status, live = el('div', { className: 'chans' }), go = (txt, fn, cls = 'btn') => { const x = el('button', { className: cls, textContent: txt }); x.onclick = () => fn(x); return x; }, d = openDialog('pick dev', el('h2', { textContent: '機器の設定' }), el('p', { textContent: `${a}。${b}` }), el('div', { className: 'row gap' }, D.handy ? go('スマホを切る', () => { cutPhone(); devDialog(); }) : null, D.wired ? go(D.via ? D.via.name + 'を閉じる' : 'USBを切る', async () => { await unplug(); devDialog(); }) : null, D.handy && D.wired ? null : go(D.real ? 'もう1つつなぐ' : '機器をつなぐ', () => plugDialog(), D.real ? 'btn' : 'btn main')), D.handy ? el('h3', { textContent: 'スマホから送る値' }) : null, D.handy ? phoneKnobs() : null, el('h3', { textContent: '届いている値' }), live, el('p', { className: 'fine', textContent: '名前は、機器のプログラムで自由に決められます（16個まで）。ふるまいと関係のない値は、押して外すと、見分けに使いません。' }), el('h3', { textContent: '出力' }));
  const outs = el('div', { className: 'outs' }), tms = {}, buzz = (k, v, ms) => { clearTimeout(tms.t); D.force = { [k]: v }; tms.t = setTimeout(() => D.force = null, ms); }, list = () => outs.replaceChildren(...[...S.act.outs.map((o, i) => {
    const nm = el('input', { type: 'text', maxLength: 12, value: o.n, className: 'chn' }); nm.setAttribute('aria-label', '出力の名前'); nm.onchange = () => { const v = nm.value.trim(); if (!/^[A-Za-z_]\w*$/.test(v) || S.act.outs.some(x => x !== o && x.n === v)) { nm.value = o.n; return say('名前は、英字で始まる英数字で、ほかの出力とちがうものにしてください。'); } const L = S.cards.map(c => [c, outsOf(c)[o.n]]); D.outs.delete(o.n); const was = o.n; o.n = v; for (const [c, q] of L) if (q) { setOut(c, v, q); setOut(c, was, null); } render(); };
    const kd = el('select', {}, ...Object.entries(OUT_KIND).map(([k, x]) => el('option', { value: k, textContent: x.name, selected: k === o.kind }))); kd.setAttribute('aria-label', '出力の種類'); kd.onchange = () => { const { rest, lo, hi } = OUT_KIND[kd.value]; Object.assign(o, { kind: kd.value, rest, lo, hi, hand: true }); delete o.back; list(); render(); hueLamps(); };
    const kn = (k, label, tip) => { const i = el('input', { type: 'range', min: 0, max: 1, step: .02, value: o[k] }), v = el('b', { textContent: Math.round(o[k] * 100) }); i.setAttribute('aria-label', `${o.n} ${label}`); i.oninput = () => { o[k] = +i.value; o.hand = true; v.textContent = Math.round(i.value * 100); k === 'rest' ? D.force = null : buzz(o.n, k === 'lo' ? .021 : 1, 900); }; return el('label', { title: tip }, el('span', {}, label + ' ', v), i); };
    const sec = (o, k, label, tip, d, top) => { const T = x => (x < 1 ? x.toFixed(2).replace(/0$/, '') : +x.toFixed(1)) + '秒', i = el('input', { type: 'range', min: 0, max: 1, step: .01, value: Math.sqrt((o[k] ?? d) / top) }), v = el('b', { textContent: T(o[k] ?? d) }); i.setAttribute('aria-label', `${o.n} ${label}`); i.oninput = () => { const x = top * i.value ** 2; o[k] = Math.max(k === 'min' ? .05 : 1, x < 1 ? Math.round(x * 20) / 20 : x < 10 ? Math.round(x * 2) / 2 : Math.round(x)); o.hand = true; v.textContent = T(o[k]); }; return el('label', { title: tip }, el('span', {}, label + ' ', v), i); };
    const calmSel = o => { const k = el('input', { type: 'checkbox', checked: !o.free }); k.onchange = () => { if (k.checked) delete o.free; else o.free = true; o.hand = true; }; return el('label', { className: 'follow calm', title: '光に敏感な人のためです。暗くなり始める回数を1秒に2回ほどまでにし、それより速い震えは、小さなさざ波にします' }, k, el('span', { textContent: '速い点滅をおさえる' })); };
    const backSel = o => { const q = el('select', {}, ...[['orig', '元の明かりに戻す'], ['dark', '消しておく']].map(([v, t]) => el('option', { value: v, textContent: t, selected: (o.back || 'orig') === v }))); q.onchange = () => { o.back = q.value; }; return el('label', {}, el('span', { textContent: '何もないとき' }), q); };
    return el('div', { className: 'outrow' }, el('div', { className: 'row gap' }, nm, kd, go('動かす', () => buzz(o.n, 1, 800)), o.kind === 'hue' ? go('Hueとつなぐ', () => hueDialog()) : null, S.act.outs.length > 1 ? go('外す', () => { S.act.outs.splice(i, 1); D.outs.delete(o.n); for (const c of S.cards) if (outsOf(c)[o.n]) setOut(c, o.n, null); list(); render(); }, 'link') : null), el('div', { className: 'three' }, ...(o.kind === 'switch' ? [sec(o, 'min', '最短の入り時間', '入ったら、少なくともこの時間は切りません', ON_MIN, 3), sec(o, 'max', 'つけっぱなしの上限', '反応が続いていても、この時間で切ります', ON_MAX, 60)] : o.kind === 'phonebuzz' ? [] : [o.kind === 'hue' ? backSel(o) : o.kind === 'phonescreen' ? null : kn('rest', '何もないとき', '止まっているときに送る値'), kn('lo', o.kind === 'motor' ? '最小の強さ' : '弱いとき', 'いちばん弱い反応のときに送る値'), kn('hi', o.kind === 'motor' ? '最大の強さ' : '強いとき', 'いちばん強い反応のときに送る値')]), o.kind === 'neopixel' ? calmSel(o) : /^phone/.test(o.kind) ? phoneNote(o) : null));
  }), S.act.outs.length < 6 ? go('出力を増やす', () => { let i = 1; while (S.act.outs.some(o => o.n === 'o' + i)) i++; S.act.outs.push({ n: 'o' + i, kind: 'motor', ...(({ rest, lo, hi }) => ({ rest, lo, hi }))(OUT_KIND.motor) }); list(); render(); }) : null, S.act.outs.length < 6 && !phoneOuts().length ? go('スマホの振動と画面を足す', () => { addPhoneOuts(); list(); render(); hueLamps(); }) : null, S.act.outs.length < 6 && !hueOuts().length ? go('Hueの電球を足す', () => { const { rest, lo, hi } = OUT_KIND.hue; S.act.outs.push({ n: 'hue1', kind: 'hue', rest, lo, hi }); list(); render(); hueLamps(); }) : null].filter(Boolean)); list();
  d.append(outs, el('p', { className: 'fine', textContent: '機器には 0〜100 の数が届きます。Hueの電球には、機器を通さず、パソコンから直接送ります。モーターは、「最小の強さ」を少しずつ動かして、回り出した所に合わせると、弱い反応も途切れずに伝わります。ペルチェのように弱くても働く物は、0に近づけます。入/切の出力は、カードで決めた強さを超えると入ります。' }), el('h3', { textContent: '機器に入れるプログラム' }), el('div', { className: 'row gap' }, go('micro:bit 用をコピー', x => copyCode('microbit', x)), go('Arduino 用をコピー', x => copyCode('arduino', x)), el('a', { className: 'btn', href: GUIDE, target: '_blank', rel: 'noopener', textContent: 'つなぎ方と部品' })));
  D.relist = () => { if (d.open && outs.isConnected) list(); }; let ks = ''; const vals = new Map(), tm = setInterval(() => { if (!d.open || !live.isConnected) { clearInterval(tm); D.force = null; if (tms.skip) { D.learn(); } return; } const k = [...D.chans.keys()].join(); if (k !== ks || !k) { ks = k; vals.clear(); live.replaceChildren(...(D.chans.size ? [...D.chans.keys()].map(n => { const v = el('span'), x = el('button', { className: 'chan', title: '見分けに使う・使わない' }, el('b', { textContent: n }), v), show = () => { const off = S.act.skip.includes(n); x.classList.toggle('off', off); x.setAttribute('aria-pressed', !off); }; vals.set(n, v); x.onclick = () => { S.act.skip = S.act.skip.includes(n) ? S.act.skip.filter(q => q !== n) : [...S.act.skip, n]; tms.skip = true; show(); }; show(); return x; }) : [el('span', { textContent: 'まだ届いていません' })])); } for (const [n, v] of vals) v.textContent = +D.chans.get(n)?.v.toFixed(2); }, 120);
}
async function copyCode(k, b) { const t = $('#code-' + k).textContent.trim() + '\n', was = b.textContent; try { await navigator.clipboard.writeText(t); b.textContent = 'コピーしました'; setTimeout(() => b.textContent = was, 1600); } catch (e) { const a = el('textarea', { value: t, className: 'code' }); b.parentElement.after(a); a.select(); } }

/* ---------- カード：ふるまいのきっかけ、組、出力 ---------- */
function actView(c, t, c1) {
  const D = S.dev, on = hasDev(); if (c.on !== false) c1.dataset.live = t.id; c1.append(el('button', { className: 'who', onclick: () => trigDialog(c), title: 'きっかけを変える・例を足す' }, el('span', { className: 'face' }, icon('hand')), el('b', { textContent: t.name }), el('small', { textContent: !on ? '拡張機能がオフです' : t.how === 'line' ? btnOf(t.line) ? `${t.line.ch} を${t.line.below ? '離したら' : '押したら'}` : `${t.line?.ch || ''} が線を${t.line?.below ? '下回ったら' : '超えたら'}` : 'を感じたら' })), el('i', { className: 'meter' })); if (!on || D.ready(t)) return;
  const need = t.how === 'line' ? ['この機器の線を決める', 'line'] : !D.takesOf(t).length ? ['この機器で覚えさせる', 'show'] : ['「何もない状態」を覚えさせる', 'none']; c1.append(el('button', { className: 'link', onclick: () => teachAct(c, t, need[1]), textContent: 'あと1つ：' + need[0] }));
}
const cutOf = c => c.cut ?? trig(c.trig)?.how === 'line'; // 組の途中でも、次の反応で次の組へ進むか。線で決めるきっかけなら、はじめから進む
const lapOf = c => hasDev() && (c.lap ?? true); // 連打の音を重ねるか。機器を足した作品だけ、はじめから重ねる
const waitText = v => v ? v.toFixed(1) + '秒' : 'すぐ';
function waitKnob(t) { // 次に反応するまでの時間（反応の始まりから数える）。0〜10秒、短いほうを細かく
  const i = el('input', { type: 'range', min: 0, max: 1, step: .01, value: Math.sqrt((t.wait || 0) / 10) }), v = el('b', { textContent: waitText(t.wait || 0) }); i.setAttribute('aria-label', '次に反応するまでの時間'); i.oninput = () => { const x = Math.round(100 * i.value ** 2) / 10; if (x) t.wait = x; else delete t.wait; v.textContent = waitText(x); }; return el('label', { className: 'range wait', title: '反応したあと、次の反応を受け付けるまでの時間です' }, el('span', {}, '次に反応するまで ', v), i);
}
function tintRow(c, upd, test) { // 電球の色
  const col = el('input', { type: 'color', value: hueColOf(c) }), back = el('button', { className: 'link', textContent: c.outCol ? '絵の色に戻す' : '絵の色', disabled: !c.outCol }); col.setAttribute('aria-label', '電球の色'); col.oninput = () => { c.outCol = col.value; back.textContent = '絵の色に戻す'; back.disabled = false; }; col.onchange = test; back.onclick = () => { delete c.outCol; upd(); setTimeout(test); }; if (!c.outCol) setTimeout(() => { if (!c.outCol) col.value = hueColOf(c); }, 120); return el('div', { className: 'tint' }, el('span', { textContent: '色' }), col, back);
}
function extMats(c, c2, p, upd, test) {
  const sw = el('button', { className: 'link many', textContent: c.many ? '1つに戻す' : 'いくつかから毎回選ぶ' }); sw.onclick = () => { p.stop(); c.many = !c.many; if (c.many && !c.set?.length) c.set = c.pic || c.snd ? [{ id: uid(), pic: c.pic, snd: c.snd }] : []; upd(); };
  if (c.many) { c2.classList.add('has-set'); const box = el('div', { className: 'pairs' }, ...(c.set || []).map(x => { const m = mat(x.pic), s = mat(x.snd), b = el('button', { className: 'pair', title: [m?.name, s?.name].filter(Boolean).join('・') || '空の組' }, m ? el('img', { src: m.thumb, alt: '' }) : el('img', { src: s?.thumb || '', alt: '' }), m && s ? icon('ear') : null); b.setAttribute('aria-label', b.title + 'の組を変える'); b.onclick = () => pairDialog(c, x); return b; }), (c.set?.length || 0) < 12 ? el('button', { className: 'pair plus', textContent: '＋', title: '組を増やす', onclick: () => { const x = { id: uid(), pic: null, snd: null }; (c.set ||= []).push(x); pairDialog(c, x); } }) : null); c2.querySelectorAll('.tile').forEach(n => n.remove()); c2.prepend(el('p', { className: 'setnote', textContent: `${c.set?.length || 0}組から、反応のたびに1組` }), box, (() => { const k = el('input', { type: 'checkbox', checked: cutOf(c) }); k.onchange = () => { c.cut = k.checked; }; return el('label', { className: 'follow cut', title: '入れると、反応するたびに、途中でも次の組に進みます。外すと、いまの組が終わってから進みます' }, k, el('span', { textContent: '途中でも次の組へ' })); })()); c2.querySelectorAll('.max').forEach(n => { n.classList.remove('off'); n.querySelector('input').disabled = false; }); }
  const lap = el('input', { type: 'checkbox', checked: lapOf(c) }); lap.onchange = () => { c.lap = lap.checked; }; if (c.many ? c.set?.some(x => x.snd) : c.snd) c2.querySelector('.ga').before(el('label', { className: 'follow cut', title: '入れると、続けて反応したとき、前の音を止めずに重ねて鳴らします（同時に12まで）。外すと、前の音を止めて、頭から鳴らし直します' }, lap, el('span', { textContent: '連打の音を重ねる' })));
  const rows = S.act.outs.map(o => { // 出力1つに1行。オンの行にだけ、強さのつまみが出る
    const q = outsOf(c)[o.n] || { on: false, max: 1 }, f = el('input', { type: 'checkbox', checked: !!q.on }), KD = OUT_KIND[o.kind], name = KD?.short || KD?.name || '出力', sw = o.kind === 'switch', key = sw ? 'at' : 'max', val = sw ? cutIn(c, o.n) : q.max ?? 1, r = el('input', { type: 'range', min: sw ? .05 : 0, max: 1, step: .05, value: val }), v = el('b', { textContent: Math.round(val * 100) + '%' + (sw ? 'で入る' : '') }); f.setAttribute('aria-label', `${name} ${o.n} を動かす`); r.setAttribute('aria-label', sw ? `${name} ${o.n} が入る強さ` : `${name} ${o.n} の最大の強さ`);
    f.onchange = () => { setOut(c, o.n, { on: f.checked }); upd(); if (f.checked) setTimeout(test); }; r.oninput = () => { setOut(c, o.n, { [key]: +r.value }); v.textContent = Math.round(r.value * 100) + '%' + (sw ? 'で入る' : ''); }; r.onchange = test; return el('div', { className: 'outline' + (q.on ? '' : ' off') }, el('label', { className: 'follow', title: 'チェックを入れた出力を、エフェクトに合わせて、いっしょに動かします' }, f, el('span', {}, name + ' ', el('small', { textContent: o.n }))), ...(q.on && o.kind !== 'phonebuzz' ? [v, r, o.kind === 'hue' || o.kind === 'neopixel' || o.kind === 'phonescreen' ? litRow(c, o, upd, test) : null] : []));
  });
  c2.querySelector('.ga').before(sw, el('div', { className: 'outbox' }, ...rows));
}
function pairDialog(c, x) {
  if (!c.set.includes(x)) c.set.push(x);
  const p = S.players.get(c.id), back = () => pairDialog(c, x), tile = (k, m, empty) => el('button', { className: 'tile', onclick: () => matDialog(x, k, back) }, m ? el('img', { src: m.thumb, alt: '' }) : el('span', { className: 'none', textContent: 'なし' }), el('small', { textContent: m ? m.name : empty })), go = (txt, fn, cls = 'btn') => { const b = el('button', { className: cls, textContent: txt }); b.onclick = fn; return b; };
  const d = openDialog('pick pairdlg', el('h2', { textContent: '組：いっしょに出す絵と音' }), el('div', { className: 'two' }, tile('pic', mat(x.pic), '絵・動画'), tile('snd', mat(x.snd), '音')), el('div', { className: 'row' }, go('これでよし', () => d.close(), 'btn main'), mat(x.snd) ? go('音を聞く', () => { S.ctx.resume(); playRaw(mat(x.snd).buf); }) : null, go('この組を外す', () => { p.stop(); c.set = c.set.filter(y => y !== x); d.close(); }))); d.onclose = () => { if (d.open) return; d.onclose = null; c.set = c.set.filter(y => y.pic || y.snd); render(); };
}
async function dropPairs(c, files) { // まとめて落としたファイルを、名前が同じもの同士（いぬ.png と いぬ.wav）で組にする
  const by = new Map(); for (const f of files) { const m = await importFile(f), k = f.name.replace(/\.[^.]+$/, '').normalize('NFC').toLowerCase(); if (!m) continue; let x = by.get(k); if (!x || x[m.kind]) { x = { id: uid(), pic: null, snd: null }; if (c.set.length >= 12) { say('組は12までです', true); break; } by.set(k, x); (c.set ||= []).push(x); } x[m.kind] = m.id; }
}

/* ---------- ふるまいを覚えさせる：やってみせる → 何もない状態 → 試す ---------- */
const TAKES = 3, TAKE_SEC = 3, takeThumbs = new WeakMap();
function takeThumb(p) { // 例1つぶんの、値の動きの小さな絵
  let u = takeThumbs.get(p); if (u) return u; const t = unpackTake(p), c = newCanvas(160, 120), g = c.getContext('2d'); g.fillStyle = '#fff'; g.fillRect(0, 0, 160, 120); g.lineWidth = 2.5; const C = t.names.length; t.names.forEach((_, i) => { let a = Infinity, b = -Infinity; for (const r of t.rows) { a = Math.min(a, r[i]); b = Math.max(b, r[i]); } const H = 108 / C; g.strokeStyle = LINES[i % 6]; g.beginPath(); t.rows.forEach((r, j) => { const x = 6 + j / t.rows.length * 148, y = 6 + (i + 1) * H - (r[i] - a) / (b - a || 1) * H * .86; j ? g.lineTo(x, y) : g.moveTo(x, y); }); g.stroke(); }); u = c.toDataURL('image/png'); takeThumbs.set(p, u); return u;
}
const tidy = (v, w) => { const p = w >= 10 ? 1 : 10 ** Math.floor(Math.log10(Math.max(w, 1e-4) / 10)); return +(Math.round(v / p) * p).toFixed(6); }; // 幅に合わせて丸める。幅が10以上なら整数
function teachAct(c, t, step) {
  const D = S.dev; if (!hasDev()) { $('#dlg').open && $('#dlg').close(); return say('先に、右上の「作品」の下にある「拡張機能」で、センサと機器を足してください。', true); } if (!D.alive) { $('#dlg').open && $('#dlg').close(); return say(D.status[0] + '。' + D.status[1], true); }
  const isNew = !t; t = t || { id: uid(), kind: 'act', name: '', how: 'show', takes: [], sense: .5 }; const T = S.teaching = { quiet: true }, cv = el('canvas', { width: 640, height: 498, className: 'big-cam' }), badge = el('div', { className: 'badge' }), dots = el('div', { className: 'dots' }), bar = el('i', { className: 'bar tall' }, el('b')), h = el('h2'), p = el('p'), film = el('div', { className: 'film snd' }), extra = el('div', { className: 'opts' }), act = el('div', { className: 'row' }), d = openDialog('teach act', el('div', { className: 'viewer' }, cv, badge, dots, bar), el('div', { className: 'side' }, h, p, film, extra, act)); let alive = true, now = '', sig = ''; for (const x of S.cards) S.players.get(x.id).stop();
  d.onclose = () => { alive = false; d.onclose = null; S.teaching = null; D.rec = D.force = null; D.fresh(); D.learn().then(() => render()); render(); }; const say2 = (a, b) => { h.textContent = a; p.textContent = b; }, btn = (txt, fn, cls = 'btn main') => { const b = el('button', { className: cls, textContent: txt }); b.onclick = () => fn(b); return b; }, link = (txt, fn) => btn(txt, fn, 'link'), fill = x => bar.firstChild.style.transform = `scaleX(${x})`, setDots = (n, of) => dots.replaceChildren(...Array.from({ length: of }, (_, i) => el('i', { className: i < n ? 'f' : '' }))), flag = (s, on) => { badge.textContent = s; badge.classList.toggle('on', !!on); };
  const lineSig = () => { const c = D.chans.get(t.line?.ch); return [isBtn(t.line?.ch, t.line), !!(c?.n0 && c.n1), c?.n1 > c?.n0, D.chans.size].join(); }; // 変わったら、線を決める画面を描き直す
  const firstLine = ch => { // 線の初めの場所。動かしたあとなら、ふだんの値といちばん大きい値の間。静かなら、いまの値の少し上
    const c = D.chans.get(ch), H = (c?.hist.length ? [...c.hist] : [c?.v || 0]).sort((x, y) => x - y), a = H[0], b = H.at(-1), top = Math.max(Math.abs(a), Math.abs(b)), least = c?.frac ? Math.max(.05, top * .1) : b - a >= 3 && top <= 10 ? 1 : 10, mid = H[H.length >> 1], off = H.map(v => Math.abs(v - mid)).sort((x, y) => x - y)[H.length >> 1], up = b - mid, o = { ch, below: false, src: D.mode }; if (c?.n0 && c.n1 && !c.other) return { ...o, at: .5, far: 1 };
    if (up > Math.max(least, off * 5)) return { ...o, at: tidy(mid + up * .4, up), far: tidy(b, up) }; const w = Math.max(b - a, Math.abs(b) * .2, least); return { ...o, at: tidy(b + w * .6, w), far: tidy(b + w * 2, w) };
  };
  handOn(cv, 640, 498, 320, 170); T.tick = () => { const g = cv.getContext('2d'), only = now === 'line' ? t.line?.ch : null; if (D.real) lanes(g, 0, 0, 640, 470, only); else { paintPad(g, 640, 498, 320, 170, 1); lanes(g, 0, 340, 640, 130, only); } if (now === 'line') { drawLine(g); if (lineSig() !== sig) steps.line(true); } }; const drag = cv.onpointerdown;
  const record = async (sec, on) => { const rows = []; let names = []; D.rec = (v, n) => { rows.push(v); names = n.slice(); }; const t0 = performance.now(); while (alive && performance.now() - t0 < sec * 1000) { on?.((performance.now() - t0) / 1000 / sec); await sleep(40); } D.rec = null; on?.(0); names.forEach((_, i) => { const f = rows.find(r => r[i] !== undefined)?.[i] ?? 0; for (const r of rows) r[i] ??= f; }); return { names, rows }; };
  const few = r => { if (r.rows.length >= 60 && r.names.length) return false; say('値が届いていません。機器とのつながりを確かめてください。', true); return true; }, name = el('input', { type: 'text', maxLength: 12, value: t.name, placeholder: '例：こする、たたく、傾ける' }); name.setAttribute('aria-label', '名前');
  const mine = () => t.takes.filter(x => x.src === D.mode), keep = () => { t.name = name.value.trim() || t.name || 'ふるまい' + (S.trigs.filter(x => x.kind === 'act').length + 1); if (!S.trigs.includes(t)) S.trigs.push(t); c.trig = t.id; }, learn = async () => { say2('覚えています…', ''); act.replaceChildren(); extra.replaceChildren(); await sleep(30); return D.learn(); };
  const showFilm = () => film.replaceChildren(...mine().map((x, i) => { const im = el('div', { className: 'smp-play' }, el('img', { src: takeThumb(x), alt: `例${i + 1}` })), q = el('button', { className: 'smp-del', title: 'この例を外す' }, icon('x')); q.setAttribute('aria-label', `例${i + 1}を外す`); q.onclick = async () => { if (mine().length < 2) return say('例は1つ以上残してください。録り直すときは、先に「例を足す」を押します。'); t.takes = t.takes.filter(y => y !== x); showFilm(); await learn(); if (alive) steps.test(); }; return el('div', { className: 'smp' }, im, q); }));
  const perform = async (b, n, onTake) => { b.disabled = true; for (let i = 0; i < n && alive; i++) { flag('用意', false); b.textContent = '用意…'; await sleep(1000); if (!alive) return false; flag('いま！', true); b.textContent = 'やってみせて…'; const r = await record(TAKE_SEC, fill); if (!alive) return false; flag('', false); if (few(r)) return false; onTake(packTake(r, D.mode)); setDots(i + 1, n); b.textContent = '手を離して…'; await sleep(700); } return alive; };
  const next = async () => { if (!D.rests.length) return steps.none(); await learn(); if (alive) steps.test(); };
  const steps = {
    show() { now = 'show'; t.how = 'show'; T.quiet = true; flag('', false); fill(0); const more = mine().length; setDots(0, TAKES); showFilm(); say2(more ? '例を足す' : 'ふるまいを、やってみせて覚えさせる', `ボタンを押したら、「いま！」の合図に合わせて、同じふるまいを${TAKES}回やってみせてください。1回は${TAKE_SEC}秒です。つづく動きは${TAKE_SEC}秒間つづけ、一瞬の動きは、間をあけて2回ほど入れます。` + (D.real ? '' : '（つもりの機器では、左の物をマウスで動かすか、Nキーを押します）'));
      extra.replaceChildren(...(isNew && !more ? [link('やってみせずに、1つの値の線で決める', () => { keep(); steps.line(); })] : more ? [el('p', { className: 'fine', textContent: '強さや速さを変えたり、ほかの人にもやってもらったりすると、いろいろな人に反応しやすくなります。' })] : [])); act.replaceChildren(name, btn('やってみせる', async b => { if (!await perform(b, TAKES, x => { t.takes = [...t.takes, x]; showFilm(); })) { if (alive) steps.show(); return; } t.takes = [...t.takes.filter(x => x.src !== D.mode), ...mine().slice(-12)]; keep(); await next(); })); if (isNew && !t.name) setTimeout(() => name.focus(), 50); },
    none() { now = 'none'; T.quiet = true; flag('', false); setDots(0, 1); film.replaceChildren(); extra.replaceChildren(); say2('「何もない状態」を覚えさせる', '作品を置いたまま、だれもさわらずに4秒待ってください。いまの値を「何もない」とみなし、値の細かな揺れに反応しないようにします。'); act.replaceChildren(btn('さわらずに待つ', async b => { b.disabled = true; b.textContent = 'さわらないで…'; const r = await record(4, fill); if (!alive) return; if (few(r)) return steps.none(); S.act.rest = [...S.act.rest.filter(x => x.src !== D.mode), packTake(r, D.mode)]; setDots(1, 1); if (!mine().length) return t.how === 'line' ? steps.line() : steps.show(); const M = await learn(); if (!alive) return; const used = S.cards.filter(x => outsOn(x).some(([k]) => !/^(light|hue|phonescreen)$/.test(outDef(k)?.kind))); D.real && M && used.length ? steps.shake(used) : steps.test(); })); },
    shake(used = S.cards.filter(x => x.out)) { now = 'shake'; T.quiet = true; flag('', false); dots.replaceChildren(); film.replaceChildren(); extra.replaceChildren(); say2('出力の響きを測る', 'モーターなどを動かしたときに値がどれだけ揺れるかを測り、手の動きと取り違えないようにします。さわらずに、ボタンを押してください。5秒ほど動きます。'); act.replaceChildren(btn('動かして測る', async b => { b.disabled = true; b.textContent = 'さわらないで…'; const L = [.35, .7, 1], ks = [...new Set(used.flatMap(x => outsOn(x).map(([k]) => k).filter(k => !/^(light|hue|phonescreen)$/.test(outDef(k)?.kind))))], got = []; for (let i = 0; i < L.length && alive; i++) { D.force = Object.fromEntries(ks.map(k => [k, L[i]])); await sleep(350); const r = await record(1.4, x => fill((i + x) / L.length)); if (r.rows.length > 40) got.push({ ...packTake(r, D.mode), lv: L[i] }); } D.force = null; if (!alive) return; if (got.length === 3) S.act.shake = [...S.act.shake.filter(x => x.src !== D.mode), ...got]; await sleep(500); await learn(); if (alive) steps.test(); }), btn('とばす', () => steps.test(), 'btn')); },
    test() { if (t.how === 'line') return steps.line(); now = 'test'; T.quiet = false; D.fresh(); dots.replaceChildren(); showFilm(); keep(); const M = D.M, A = M?.acts.find(a => a.id === t.id), odd = check(t, M), bt = [...D.chans].find(([k, c]) => isBtn(k) && c.n0 && c.n1)?.[0]; say2('試してみる', bt ? `「${t.name}」をやってみてください。「${bt}」はボタンのようです。ボタンだけで決めるなら、下の「ボタンで決める」のほうが、連打にも確実に反応します。` : odd || `「${t.name}」をやってみてください。左上に名前が出れば、反応しています。` + (S.trigs.filter(x => x.kind === 'act').length > 1 ? 'ほかのふるまいや、関係のない動きも試します。' : '関係のない動きも試してください。'));
      const seg = el('div', { className: 'seg' }, ...[[null, `自動（${A?.auto === 'hit' ? '一瞬' : 'つづく'}）`], ['keep', 'つづく動き'], ['hit', '一瞬の動き']].map(([k, n]) => { const b = btn(n, async () => { t.type = k; await learn(); if (alive) steps.test(); }, 'btn' + ((t.type || null) === k ? ' main' : '')); b.setAttribute('aria-pressed', (t.type || null) === k); return b; })), r = el('input', { type: 'range', min: 0, max: 1, step: .02, value: t.sense ?? .5 }); r.setAttribute('aria-label', '感じやすさ'); r.oninput = () => t.sense = +r.value; const no = D.mine(S.act.no).length;
      extra.replaceChildren(seg, el('label', { className: 'range' }, el('span', { textContent: '感じやすさ' }), r), waitKnob(t), el('div', { className: 'row fine' }, bt ? link('ボタンで決める', () => { t.line = { ch: bt, at: .5, far: 1, below: false, btn: true, src: D.mode }; steps.line(); }) : null, link('反応してほしくない動きを足す', () => steps.no()), no ? el('span', { textContent: `いま${no}つ` }) : null, no ? link('消す', async () => { S.act.no = S.act.no.filter(x => x.src !== D.mode); await learn(); if (alive) steps.test(); }) : null, D.real && S.cards.some(x => x.out) ? link('出力の響きを測る', () => steps.shake()) : null)); act.replaceChildren(btn('これでよし', () => d.close()), btn('例を足す', () => steps.show(), 'btn'), ...(D.real ? [btn('空の状態を覚え直す', () => steps.none(), 'btn')] : [])); const base = T.tick; if (!T.live) { T.live = true; T.tick = n => { base(n); if (now !== 'test' && now !== 'line') return; const on = [...S.live].filter(([id, L]) => trig(id)?.kind === 'act' && (L.on || performance.now() - (L.hitAt || 0) < 500)).map(([id]) => id), me = on.includes(t.id); flag(on.map(id => trig(id).name).join('・'), me); fill(me ? S.live.get(t.id).s : 0); }; } },
    no() { now = 'no'; T.quiet = true; flag('', false); setDots(0, 1); film.replaceChildren(); extra.replaceChildren(); say2('反応してほしくない動きを教える', `まちがって反応してしまう動きを、${TAKE_SEC}秒やってみせてください。似た動きに反応しにくくなります。どのふるまいにも効きます。`); act.replaceChildren(btn('やってみせる', async b => { if (!await perform(b, 1, x => { S.act.no = [...S.act.no, x].slice(-24); })) return; await learn(); if (alive) steps.test(); }), btn('やめる', () => steps.test(), 'btn')); },
    line(soft) { // 1つの値だけを見る、単純な使い方。ボタンのような0と1だけの値は、線ではなく「押したら」「離したら」で決める
      now = 'line'; t.how = 'line'; T.quiet = false; if (!soft) { if (D.M?.acts.some(x => x.id === t.id)) D.learn(); D.fresh(); flag('', false); dots.replaceChildren(); film.replaceChildren(); } const ks = [...D.chans.keys()]; if (!t.line || !ks.includes(t.line.ch) || t.line.src !== D.mode) { const ch = ks.includes(t.line?.ch) ? t.line.ch : ks[0]; t.line = isBtn(ch) ? { ch, at: .5, far: 1, below: false, btn: true, src: D.mode } : firstLine(ch); }
      const B = isBtn(t.line.ch, t.line); if (B) t.line.btn = true; else if (t.line.btn) { if (t.line.at === .5 && t.line.far === 1) t.line = { ...firstLine(t.line.ch), as: t.line.as }; delete t.line.btn; } keep(); const L = t.line, C = D.chans.get(L.ch) || {}, idle = C.n1 > C.n0 ? 1 : 0; if (B) L.idle = idle; sig = lineSig();
      say2('1つの値の線で決める', !B ? '左のグラフの線を上下に動かします。値が線を超えている間、反応します。もう1本のうすい線が、いちばん強い反応になる所です。' : C.n0 && C.n1 ? `「${L.ch}」を、ボタンとして扱います。離しているときは${idle}、押すと${1 - idle}です。反応の強さは、いつも100%です。` : L.as || D.inKind.has(L.ch) ? `「${L.ch}」を、ボタンとして扱います。ボタンを押してみてください。` : `「${L.ch}」には、まだ${idle}だけが届いています。ボタンなら、押してみてください。ほかの値が届いたら、線で決める画面に変わります。`);
      const seg = (xs, cur, fn) => el('div', { className: 'seg' }, ...xs.map(([k, n]) => { const b = btn(n, () => fn(k), 'btn' + (k === cur ? ' main' : '')); b.setAttribute('aria-pressed', k === cur); return b; })), as = el('select', { title: 'この値を、0と1だけのボタンとして扱うか、線で決めるふつうの値として扱うか' }, ...[['', `自動：${isBtn(L.ch) ? 'ボタン' : 'ふつうの値'}`], ['btn', 'ボタン'], ['num', 'ふつうの値']].map(([k, n]) => el('option', { value: k, textContent: n, selected: k === (L.as || '') }))); as.setAttribute('aria-label', '値の種類'); as.onchange = () => { if (as.value) L.as = as.value; else delete L.as; steps.line(); };
      const sel = el('select', {}, ...ks.map(k => el('option', { value: k, textContent: k, selected: k === L.ch }))), dir = el('select', {}, el('option', { value: '', textContent: '超えたら', selected: !L.below }), el('option', { value: '1', textContent: '下回ったら', selected: L.below })); sel.setAttribute('aria-label', '見る値'); dir.setAttribute('aria-label', '反応する向き'); sel.onchange = () => { t.line = { ch: sel.value, src: null }; steps.line(); }; dir.onchange = () => { L.below = !!dir.value; L.far = L.at + (L.below ? -1 : 1) * Math.abs(L.far - L.at); D.fresh(); }; const num = (k, lab) => { const i = el('input', { type: 'number', value: L[k], step: 'any' }); i.setAttribute('aria-label', lab); i.onchange = () => { if (i.value !== '') L[k] = +i.value; D.fresh(); }; i.dataset.k = k; return el('label', { className: 'num' }, el('span', { textContent: lab }), i); };
      extra.replaceChildren(...(B ? [el('div', { className: 'row gap' }, sel, as), seg([[false, '押したら'], [true, '離したら']], !!L.below, k => { L.below = k; steps.line(); })] : [el('div', { className: 'row gap' }, sel, dir, as), num('at', '線'), num('far', 'いちばん強い所')]), waitKnob(t)); if (soft) return; act.replaceChildren(name, btn('これでよし', () => { keep(); d.close(); }), btn('やってみせて覚えさせる', () => { t.takes ||= []; steps.show(); }, 'btn')); const base = T.tick; if (!T.live) { T.live = true; T.tick = n => { base(n); if (now !== 'test' && now !== 'line') return; const L = S.live.get(t.id); flag(L?.on ? name.value || t.name : '', L?.on); fill(L?.on ? L.s : 0); }; }
    },
  };
  function drawLine(g) { if (isBtn(t.line?.ch, t.line)) return; const m = D.chans.get(t.line?.ch)?.map; if (!m) return; const y = v => clamp(m.y + m.H * .92 - (v - m.a) / (m.b - m.a) * m.H * .84, m.y + 4, m.y + m.H - 4); for (const [k, a] of [['far', .35], ['at', 1]]) { g.globalAlpha = a; g.strokeStyle = '#d6336c'; g.lineWidth = 5; g.setLineDash(k === 'far' ? [10, 10] : []); g.beginPath(); g.moveTo(0, y(t.line[k])); g.lineTo(640, y(t.line[k])); g.stroke(); } g.globalAlpha = 1; g.setLineDash([]); }
  cv.addEventListener('pointerdown', e => { if (now !== 'line' || isBtn(t.line.ch, t.line)) return; const m = D.chans.get(t.line.ch)?.map; if (!m) return; const r = cv.getBoundingClientRect(), v = e2 => m.a + (m.y + m.H * .92 - (e2.clientY - r.top) / r.height * 498) / (m.H * .84) * (m.b - m.a), Y = (e.clientY - r.top) / r.height * 498; if (Y < m.y) return; e.stopImmediatePropagation(); D.pad.down = 0; const w = Math.abs(t.line.far - t.line.at), mv = e2 => { t.line.at = tidy(clamp(v(e2), m.a, m.b), (m.b - m.a) / 2); t.line.far = tidy(t.line.at + (t.line.below ? -w : w), Math.min(w, (m.b - m.a) / 2)); extra.querySelectorAll('input[data-k]').forEach(i => i.value = t.line[i.dataset.k]); }, up = () => { cv.removeEventListener('pointermove', mv); D.fresh(); }; mv(e); cv.addEventListener('pointermove', mv); cv.addEventListener('pointerup', up, { once: true }); }, true);
  steps[step || (isNew ? 'show' : t.how === 'line' ? 'line' : D.takesOf(t).length ? D.rests.length ? 'test' : 'none' : 'show')]();
}
function check(t, M) { // 覚えた結果を見て、うまくいきそうにないときの助言
  const a = M?.acts.find(x => x.id === t.id); if (!a) return 'まだ覚えていません。「例を足す」から、やってみせてください。'; if (a.empty) return '値がほとんど動いていない例があります。センサの場所を変えるか、×で外して、もう少し大きくやってみせてください。';
  const Q = a.type === 'keep' ? M.keep?.[1] : M.hit?.[M.cuts.indexOf(a.L)], g = Q?.g?.find(x => x.id === a.id); if (!g) return ''; let n = 0; const rival = {}; for (const s of g.sets) for (let i = 0; i < s.length; i += 3) { const r = Q.rank(s[i])[0]; n++; if (r.id !== a.id) rival[r.id] = (rival[r.id] || 0) + 1; } const [id, k] = Object.entries(rival).sort((x, y) => y[1] - x[1])[0] || []; if (!id || k / n < .15) return ''; const o = trig(id.replace(/^-/, '')); return o ? `「${o.name}」と似ていて、取り違えるかもしれません。ちがいがはっきりするようにやってみせるか、感じる値を増やしてください。` : id === 'rest' ? '何もない状態と見分けにくいようです。もう少し大きくやってみせるか、センサの場所を変えてください。' : id === 'no' ? '「反応してほしくない動き」と似ています。' : '';
}

/* ===== mock.js ===== */
// 機器のつなぎ先を選ぶ画面と、模擬の機器を動かす小窓。
//   模擬は、公開中の模擬のページ（…/sim/ など）を、選んだときだけ小窓（iframe）に読み込み、本物の機器と同じ Web Serial の形の口でつなぐ。だから、この先の見分けや出力の処理は、本物と模擬を区別しない
//   小窓の中とは window.SIM_BRIDGE で受け渡す（決まりは 受け渡しの決まり.md）。同じ場所（origin）のページどうしでしか使えないので、ダウンロードして開いたファイルでは、模擬だけ選べない
const SIM_HOME = new URL('.', GUIDE), SIM_HERE = location.origin === SIM_HOME.origin, SIM_TEST = DB_NAME !== 'kankaku-henkan', SIM_ASK = new URLSearchParams(location.search).get('sim');
// つなぎ先。上から順に並ぶ。模擬でないものは go に、選んだときの動きを書く
const WAYS = [{ id: 'usb', name: 'USBの機器', note: '本物の micro:bit や Arduino。USBケーブルで挿してから選びます。', go: () => plug() }, { id: 'phone', name: 'スマホ', note: 'スマホの傾き、振り、画面のタッチを使います。スマホのカメラでQRコードを読んでつなぎます。', go: () => openPhone() }, { id: 'arduino', name: '模擬Arduino', note: '画面の中で動く Arduino。圧力センサやモーターなども、画面の中でつなぎます。', at: 'sim/' }, { id: 'microbit', name: '模擬micro:bit', note: '画面の中で動く micro:bit。傾けたり、振ったり、ボタンを押したりできます。', at: 'sim-microbit/' }];
const SIM = { way: null, frame: null, bridge: null, turn: 0, fold: false, mode: null, w: 460 }, SIM_KEEP = REMEMBER.replace(/serial$/, 'simwin'), SIM_BAR = 132, SIM_HEAD = 40; try { Object.assign(SIM, JSON.parse(localStorage.getItem(SIM_KEEP))); } catch (e) { }
const simKeep = () => { try { localStorage.setItem(SIM_KEEP, JSON.stringify({ mode: SIM.mode, w: SIM.w })); } catch (e) { } };

function plugDialog() {
  const off = !navigator.onLine, row = w => {
    const D = S.dev, ph = w.id === 'phone', busy = ph ? D.handy : D.wired, no = busy || w.at && (!SIM_HERE || off), b = el('button', { className: 'way', disabled: !!no }, el('b', { textContent: w.name }), el('span', { textContent: !busy ? w.note : ph || (D.via?.id || 'usb') === w.id ? 'つないでいます。' : 'いまつないでいる機器を切ると、選べます。' })); b.onclick = () => { $('#dlg').close(); w.at ? openSim(w.id) : w.go(); }; return b;
  }, late = el('button', { className: 'link', textContent: 'USBの機器が一覧に出てこないとき' }); late.onclick = () => { $('#dlg').close(); plug(true); };
  openDialog('pick ways', el('h2', { textContent: '機器をつなぐ' }), el('div', { className: 'waylist' }, ...WAYS.map(row)), !SIM_HERE ? el('p', { className: 'fine' }, 'ダウンロードしたファイルでは、模擬は使えません。', el('a', { href: SIM_HOME.href, target: '_blank', rel: 'noopener', textContent: '公開ページのCrossCue' }), 'で選べます。') : off ? el('p', { className: 'fine', textContent: 'いまはネットにつながっていないので、模擬は使えません。模擬は、選んだときにネットから読み込みます。' }) : el('p', { className: 'fine', textContent: '模擬でつくった作品は、あとから本物の機器に替えても使えます。ふるまいは、本物をつないだときに覚え直してください。' }), S.dev.wired ? null : late);
}

/* ---------- 小窓 ---------- */
function buildSim() {
  if ($('#simwin')) return; const btn = (id, fn) => { const b = el('button', { className: 'simbtn', id }); b.onclick = fn; return b; }, grip = el('i', { id: 'simgrip', tabIndex: 0, role: 'separator', title: '引くと、幅が変わります' }); grip.setAttribute('aria-orientation', 'vertical'); grip.setAttribute('aria-label', '小窓の幅。左右の矢印キーでも変えられます');
  document.body.append(el('section', { id: 'simwin' }, grip, el('div', { className: 'simhead' }, el('b', { id: 'simname' }), btn('simform', () => { SIM.mode = simForm() === 'side' ? 'bar' : 'side'; SIM.fold = false; simKeep(); layoutSim(); }), btn('simfold', () => { SIM.fold = !SIM.fold; layoutSim(); }), btn('simclose', async () => { await unplug(); say('模擬を閉じました'); })), el('div', { className: 'simbody' }, el('p', { id: 'simwait', role: 'status' })))); $('#simclose').textContent = '閉じる'; $('#simwin').setAttribute('aria-label', '模擬の機器');
  const set = w => { SIM.w = w; layoutSim(); }; grip.onpointerdown = e => { grip.setPointerCapture(e.pointerId); document.body.classList.add('simdrag'); grip.onpointermove = m => set(innerWidth - m.clientX); grip.onpointerup = grip.onpointercancel = () => { grip.onpointermove = null; document.body.classList.remove('simdrag'); simKeep(); }; e.preventDefault(); }; grip.onkeydown = e => { const d = { ArrowLeft: 24, ArrowRight: -24 }[e.key]; if (d) { e.preventDefault(); e.stopPropagation(); set(SIM.w + d); simKeep(); } };
  const W = $('#simwin'); W.onpointerenter = () => document.body.classList.add('simhover'); W.onpointerleave = () => document.body.classList.remove('simhover'); window.addEventListener('resize', layoutSim);
  document.addEventListener('keydown', e => { const d = $('#dlg'); if (e.key === 'Escape' && d.open && !d.matches(':modal')) { e.preventDefault(); d.close(); } }); $('#dlg').addEventListener('close', () => simShade());
}
const simOn = () => !!SIM.frame && hasDev(), simForm = () => innerWidth < 1000 ? 'bar' : SIM.bridge && !SIM.bridge.view ? 'side' : SIM.mode || (innerWidth >= 1500 ? 'side' : 'bar'); // せまい画面では下。広い画面では、はじめは横
function layoutSim() { // 小窓の置き方に合わせて、CrossCue の場所を空ける
  if (!$('#simwin')) return; const on = simOn(), B = document.body, D = document.documentElement.style, show = B.classList.contains('show'), form = show ? 'bar' : simForm(), side = on && form === 'side' && !SIM.fold; $('#simwin').hidden = !on;
  B.classList.toggle('simon', on); B.classList.toggle('simside', side); B.classList.toggle('simfolded', on && SIM.fold && !show); SIM.w = clamp(SIM.w, 360, Math.max(360, Math.min(760, innerWidth - 640))); const w = side ? SIM.w : 0, room = innerWidth - w, z = side ? clamp(room / 1180, .72, 1) : 1;
  D.setProperty('--simw', w + 'px'); D.setProperty('--simh', (!on || side ? 0 : SIM.fold && !show ? SIM_HEAD : SIM_BAR + SIM_HEAD) + 'px'); D.setProperty('--simz', z.toFixed(3)); B.classList.toggle('tight', side && room / z < 1080); $('#simform').textContent = form === 'side' ? '下に小さく' : '横に広げる'; $('#simform').hidden = innerWidth < 1000 || show || SIM.fold; $('#simfold').textContent = SIM.fold ? 'ひらく' : 'たたむ'; $('#simfold').hidden = show; if (on) { try { SIM.bridge?.view?.(form); } catch (e) { console.warn(e); } } simShade();
}
function simShade() { const d = $('#dlg'), on = simOn() && d.open && !d.matches(':modal'); document.body.classList.toggle('shaded', on); for (const q of ['header', 'main']) $(q).inert = on; } // 画面を開いている間も、小窓の中だけは動かせるようにする
async function openSim(id) {
  const w = WAYS.find(x => x.id === id && x.at); if (!w || !SIM_HERE) return; await extReady(); if (S.dev.wired || SIM.frame) await unplug(); buildSim(); const n = ++SIM.turn, f = el('iframe', { title: w.name, allow: 'clipboard-write' }), L = S.dev.usb; f.src = new URL(`${w.at}?with=crosscue${SIM_TEST ? '&test' : ''}`, SIM_HOME); SIM.way = w; SIM.frame = f; SIM.fold = false; $('#simname').textContent = w.name; $('#simwait').textContent = w.name + 'を読み込んでいます…'; $('#simwait').hidden = false;
  try {
    const came = new Promise((ok, ng) => { f.onload = ok; setTimeout(() => ng(Error('時間切れ')), 30000); }); $('.simbody').append(f); layoutSim(); await came; if (n !== SIM.turn) return; const b = f.contentWindow.SIM_BRIDGE; if (!b?.serial) throw Error('模擬の口がありません'); SIM.bridge = b; if (!b.view) f.contentDocument.head.append(Object.assign(f.contentDocument.createElement('style'), { textContent: 'h1,#appb,#appside{display:none!important}' })); $('#simwait').hidden = true; f.classList.add('up'); layoutSim();
    L.use(b.serial); await L.ask(); if (n !== SIM.turn) return; simWatch(f, n, w); S.dev.via = w; S.dev.use('usb'); try { localStorage.setItem(REMEMBER, JSON.stringify({ via: w.id })); } catch (e) { } plugged(w.name); renderSoon();
  } catch (e) { if (n !== SIM.turn) return; console.error(e); dropSim(); say(`${w.name}を開けませんでした。ネットにつながっているか確かめて、もう一度選んでください。`, true); } finally { showDev(); }
}
function simWatch(f, n, w) { // 小窓の中だけが再読み込みされたとき：前の口は中身ごと消えて、閉じる返事も来ない。待たずに手放し、読み込みが終わったらつなぎ直す
  const L = S.dev.usb, mine = () => n === SIM.turn && SIM.frame === f; f.contentWindow.addEventListener('pagehide', () => { if (mine()) L.drop(); });
  f.onload = async () => { if (!mine()) return; L.drop(); try { const b = f.contentWindow.SIM_BRIDGE; if (!b?.serial) throw Error('模擬の口がありません'); SIM.bridge = b; L.use(b.serial); simWatch(f, n, w); layoutSim(); await L.ask(); } catch (e) { if (!mine()) return; console.error(e); await unplug(); say(w.name + 'が閉じました。もう一度使うときは、「機器をつなぐ」から選んでください。'); } finally { showDev(); } };
}
function dropSim() { // 小窓を消す。中で動いていたものは、全部いっしょに止まる
  if (!SIM.frame) return; SIM.turn++; try { SIM.bridge?.gone?.(); } catch (e) { console.warn(e); } SIM.frame.remove(); SIM.frame = SIM.bridge = SIM.way = null; S.dev.via = null; S.dev.usb.use(navigator.serial); S.dev.usb.id = null; layoutSim();
}

/* ---------- 模擬のページから来たとき（…/?sim=arduino） ---------- */
async function simAsked() {
  const w = EXTRA && WAYS.find(x => x.at && x.id === SIM_ASK); if (!w) return; const u = new URL(location.href); u.searchParams.delete('sim'); history.replaceState(null, '', u); if (!SIM_HERE) return; if (hasDev()) return openSim(w.id);
  const add = async () => { woke = true; await extReady(); S.ext.device = true; extOpened(); render(); await openSim(w.id); }; if (!W.cur?.rev) return add(); // まだ何もつくっていない作品なら、そのまま足す
  const go = (t, cls, fn) => { const b = el('button', { className: cls, textContent: t }); b.onclick = async () => { b.disabled = true; $('#dlg').close(); await fn(); }; return b; };
  openDialog('pick', el('h2', { textContent: w.name + 'と一緒に使う' }), el('p', { textContent: '作品に「センサと機器」の機能を足して、模擬とつなぎます。どの作品で使いますか？' }), el('div', { className: 'row gap' }, go('新しい作品で使う', 'btn main', async () => { if (!await leaveWork()) return confirmLoss(); await blankWork(); await add(); }), go(`「${W.cur.name}」に足す`, 'btn', add)));
}

/* ---------- 前の形（模擬のページの中でアプリを開く形）と、スクリプトの試作ページでつくった作品を写す ---------- */
const SIM_OLD = [...['mogi-arduino', 'mogi-microbit'].map(n => n + (SIM_TEST ? '-test' : '') + '/kankaku-henkan'), 'kankaku-henkan-script' + (SIM_TEST ? '-test' : '')], SIM_DONE = REMEMBER.replace(/serial$/, 'fromsim');
async function oldSimRow(again) { // 元の作品は読むだけで、消したり変えたりしない
  if (!EXTRA || !SIM_HERE || !W.shelf || !indexedDB.databases) return null; const all = []; let done = []; try { done = JSON.parse(localStorage.getItem(SIM_DONE)) || []; } catch (e) { }
  try { const have = new Set((await indexedDB.databases()).map(d => d.name)); for (const n of SIM_OLD) if (have.has(n)) { const s = await Shelf.open(indexedDB, n); try { for (const m of await s.list()) if (!done.includes(m.id)) all.push([n, m]); } finally { s.db.close(); } } } catch (e) { console.warn(e); return null; } if (!all.length) return null;
  const b = el('button', { className: 'link', textContent: 'この一覧に写す' }); b.onclick = async () => {
    b.disabled = true; let n = 0; try { const used = new Set((await W.shelf.list()).map(x => x.name)); for (const name of SIM_OLD) { const L = all.filter(x => x[0] === name); if (!L.length) continue; const s = await Shelf.open(indexedDB, name); try { for (const [, m] of L) { const o = await s.read(m.id); if (!o) continue; let nm = m.name, k = 2; while (used.has(nm)) nm = `${m.name.slice(0, 12)}（試作${k > 2 ? k - 1 : ''}）`, k++; used.add(nm); await W.shelf.write({ ...o.meta, id: uid() + uid().slice(1), name: nm }, o.doc, o.parts, [], 0); done.push(m.id); n++; } } finally { s.db.close(); } } localStorage.setItem(SIM_DONE, JSON.stringify(done)); say(`${n}件を写しました`); } catch (e) { cantSave(e); } again();
  }; return el('div', { className: 'row fine' }, el('span', { textContent: `前に、試作のページでつくった作品が${all.length}件あります：` }), b);
}

/* ===== forget.js ===== */
// 覚えたきっかけ（物・音・ふるまい・値の線）を、1つずつ消す。
//   作品から外し、見分ける側（カメラ・マイク・機器）からも外すので、残りとの取り違えの元にもならない。保存した作品とファイルからも消える
//   消したあと10秒は「元に戻す」を出す。使っていたカードは「きっかけを選ぶ」前の状態に戻り、素材と動き方は残る
const UNDO_MS = 10000; let gone = null; // いま元に戻せるもの {t, i:並びの場所, users:使っていたカード, noise, work, until}
const usersOf = t => S.cards.filter(c => c.trig === t.id), cardLabel = c => '「' + ([mat(c.many && c.set?.length ? c.set[0].pic : c.pic)?.name, c.move === 'own' ? c.own?.name : MOVES[c.move]?.name].filter(Boolean).join('・') || '素材なし') + '」';
const canUndo = () => gone && gone.work === W.cur?.id && performance.now() < gone.until ? gone : null;
function forgetTrig(t) {
  const i = S.trigs.indexOf(t); if (i < 0) return; const users = usersOf(t), L = S.listen; gone = { t, i, users, noise: L.tones.noise.get(t.id), work: W.cur?.id, until: performance.now() + UNDO_MS }; S.trigs = S.trigs.filter(x => x !== t); for (const c of users) { S.players.get(c.id)?.stop(); c.trig = null; }
  if (t.kind === 'obj') S.watch.remove(t.id);
  else if (t.kind === 'snd') { L.sounds = L.sounds.filter(s => s.id !== t.id); L.tones.models.delete(t.id); L.tones.noise.delete(t.id); delete L.lastOn[t.id]; if (L.ev?.hit === t.id) { L.ev.hit = null; L.ev.done = true; } } // 鳴っている途中なら、その音はそこで終わり
  else if (S.dev) { S.dev.gates.delete(t.id); S.dev.learn().then(() => render()); } // ふるまいは、残りだけでまとめて覚え直す
  S.live.delete(t.id); render();
}
async function undoForget() {
  const g = canUndo(); gone = null; if (!g) return; const { t } = g; S.trigs.splice(Math.min(g.i, S.trigs.length), 0, t); for (const c of g.users) if (S.cards.includes(c) && !c.trig) c.trig = t.id; // その間に別のきっかけを選んだカードは、そのまま
  try { if (t.kind === 'obj') { if (t.shots?.length) { S.watch.lock = true; try { await S.watch.build(t.id, t.shots, pause); } finally { S.watch.lock = false; } } } else if (t.kind === 'snd') { if (g.noise !== undefined) S.listen.tones.noise.set(t.id, g.noise); if (t.clips?.length) await S.listen.build(t.id, t.clips); } else await S.dev?.learn(); } finally { render(); }
}
function undoToast() { // 画面を閉じたあとも、残りの時間は下に出しておく
  const g = canUndo(); if (!g) return; say(`「${g.t.name}」を消しました`); const b = el('button', { className: 'link', textContent: '元に戻す' }); b.onclick = async () => { await undoForget(); say(`「${g.t.name}」を元に戻しました`); }; $('#toast').append(b); clearTimeout(say.t); say.t = setTimeout(() => { $('#toast').className = ''; }, Math.max(2500, g.until - performance.now()));
}
function trigItem(x, sel, asking, pick, again) { // 候補1つ。絵を押すと選ぶ。下に、使っているかどうかと「消す」
  if (asking) {
    const users = usersOf(x), yes = el('button', { className: 'btn danger', textContent: '消す' }), no = el('button', { className: 'btn', textContent: 'やめる' }); yes.onclick = () => { forgetTrig(x); again(); }; no.onclick = () => again();
    return el('div', { className: 'trg-ask' }, el('p', {}, el('b', { textContent: `「${x.name}」を消しますか？` })), el('p', { textContent: `${[...new Set(users.map(cardLabel))].join('、')}のカード${users.length}枚で使っています。消すと、そのカードはきっかけを選ぶ前に戻ります。素材とエフェクトは残ります。` }), el('div', { className: 'row' }, yes, no));
  }
  const n = usersOf(x).length, del = el('button', { className: 'link', textContent: '消す' }); del.setAttribute('aria-label', `「${x.name}」を消す`); del.onclick = () => { if (n) return again(x); forgetTrig(x); again(); };
  return el('div', { className: 'trg' }, el('button', { className: 'tile' + (sel ? ' sel' : ''), onclick: () => pick(x) }, x.kind === 'obj' ? el('img', { src: x.thumb, alt: '' }) : el('span', { className: 'none' }, icon(x.kind === 'act' ? 'hand' : 'ear')), el('small', { textContent: x.name })), el('div', { className: 'trg-foot' }, el('small', { className: n ? 'on' : '', textContent: n ? n > 1 ? `使用中（${n}枚）` : '使用中' : '未使用' }), del));
}
function undoBar(again) { const g = canUndo(); if (!g) return null; const b = el('button', { className: 'btn', textContent: '元に戻す' }), bar = el('div', { className: 'undo' }, el('span', { textContent: `「${g.t.name}」を消しました` }), b); bar.setAttribute('role', 'status'); b.onclick = async () => { b.disabled = true; await undoForget(); again(); }; setTimeout(() => bar.remove(), g.until - performance.now()); return bar; }

/* ===== script.js ===== */
// 拡張機能「スクリプト」：短いプログラムを、絵や音の素材として使う。絵は p5.js、音は Tone.js
//   書かれたコードは、アプリとは別の出どころとして扱われる囲い（sandbox の iframe。絵はさらに Worker）の中だけで動く。カメラ、マイク、保存した作品、アプリの画面、通信には届かない
//   絵：1コマずつ合図を送り、できた絵を受けとって、素材の絵（m.el）に写す。舞台から見ると「描いて動く絵」（m.live）と同じ
//   音：①波形にして、ふつうの音の素材（m.buf）と同じに使う　②その場で合成した波を、アプリの音の出口へ流しつづける
//   保存：絵なら止め絵（PNG）、音なら波形（WAV）のファイルの後ろにコードを付ける。スクリプトを知らない版で開くと、止め絵と録音として使え、保存し直してもコードは残る
const hasScript = () => !!S.ext?.script, SC_MARK = 'kankaku-script/1', SC_OK = 'kankaku-henkan-phone-out/script-ok', SC_OK0 = 'kankaku-henkan-script/script-ok', SC_MAX = 200000, SC_BOXES = 6;
const scText = id => $('#' + id).textContent.replaceAll('<\\/script', '</' + 'script'), scLibs = {}, scLib = id => scLibs[id] ||= (async () => new Response(new Blob([b64(id)]).stream().pipeThrough(new DecompressionStream('gzip'))).text())(); // 使うときに初めて広げる
const scMats = () => S.mats.filter(m => m.script);

/* ---------- コードを読む ---------- */
const SC_KNOB = /^(\s*(?:let|var|const)\s+([\p{ID_Start}$_][\p{ID_Continue}$]*)\s*=\s*)(-?\d+(?:\.\d+)?)(\s*;?\s*\/\/\s*(?:つまみ|knob|slider|旋钮)\s*[:：]?\s*(-?\d+(?:\.\d+)?)\s*(?:〜|～|~|-|–|to|\.\.)\s*(-?\d+(?:\.\d+)?)\s*(.*))$/u;
const scKnobs = code => code.split('\n').map((s, i) => { const q = SC_KNOB.exec(s); return q && +q[5] < +q[6] ? { line: i, name: q[2], v: +q[3], lo: +q[5], hi: +q[6], label: q[7].trim() || q[2], step: [q[3], q[5], q[6]].every(x => !x.includes('.')) ? 1 : (+q[6] - +q[5]) / 100 } : null; }).filter(Boolean);
const scTurn = (code, k, v) => { const L = code.split('\n'); L[k.line] = L[k.line].replace(SC_KNOB, (_, a, n, o, z) => a + v + z); return L.join('\n'); }; // つまみを動かすと、コードの数字そのものが変わる
let scAcorn = null; async function scParser() { if (!scAcorn) { const m = { exports: {} }; new Function('exports', 'module', await scLib('lib-acorn'))(m.exports, m); scAcorn = m.exports; } return scAcorn; }
async function scRead(kind, code) { // 書きまちがいを、動かす前に見つける。戻り値は、囲いへ渡す形にしたコード
  const A = await scParser(); let t; try { t = A.parse(code, { ecmaVersion: 'latest', sourceType: 'script' }); } catch (e) { throw { name: 'SyntaxError', msg: e.message, line: e.loc?.line || 1, pos: e.pos ?? 0 }; }
  const tops = t.body.filter(n => n.type === 'VariableDeclaration' && n.kind !== 'const').flatMap(n => n.declarations).filter(d => d.id.type === 'Identifier').map(d => d.id.name), give = ns => ns.map(n => `${n}:typeof ${n}==='function'?${n}:null`).join(), set = `set(__k,__v){switch(__k){${[...new Set(tops)].map(n => `case ${JSON.stringify(n)}:${n}=__v;break;`).join('')}}}`;
  if (kind === 'pic') return `__wrap((function(){${code}\n;return{${give(['preload', 'setup', 'draw', 'onHit', 'mousePressed', 'mouseReleased', 'mouseClicked', 'mouseMoved', 'mouseDragged', 'windowResized'])},${set}}})());`;
  const cuts = [], walk = n => { if (!n || typeof n !== 'object') return; if (Array.isArray(n)) return n.forEach(walk); if (/^(For|ForIn|ForOf|While|DoWhile)Statement$/.test(n.type)) n.body.type === 'BlockStatement' ? cuts.push([n.body.start + 1, '__lap();']) : cuts.push([n.body.start, '{__lap();'], [n.body.end, '}']); if (/Function/.test(n.type) && n.body.type === 'BlockStatement') cuts.push([n.body.body.find(x => !x.directive)?.start ?? n.body.end - 1, '__lap();']); for (const k in n) if (k !== 'type' && typeof n[k] === 'object') walk(n[k]); }; walk(t.body); // 音のほうは、くり返しの中に時計を見る印を入れる
  let s = code; for (const [i, x] of cuts.map((c, i) => [...c, i]).sort((a, b) => b[0] - a[0] || b[2] - a[2])) s = s.slice(0, i) + x + s.slice(i);
  return `__def(function(){return(function(window,self,globalThis,parent,top,frames,document,location,navigator){return(function(){"use strict";${s}\n;return{${give(['onHit', 'onEnd', 'update'])},${set}}})()})()});`;
}
const SC_WIDE = { '（': '(', '）': ')', '｛': '{', '｝': '}', '［': '[', '］': ']', '；': ';', '：': ':', '，': ',', '、': ',', '。': '.', '．': '.', '＝': '=', '＋': '+', '－': '-', 'ー': '-', '＊': '*', '／': '/', '＜': '<', '＞': '>', '“': '"', '”': '"', '‘': "'", '’': "'", '”': '"', '！': '!', '＆': '&', '｜': '|' };
function scOpenAt(code) { // 閉じていないかっこ
  const st = []; let i = 0, line = 1; while (i < code.length) { const c = code[i]; if (c === '\n') line++; if (c === '/' && code[i + 1] === '/') { while (i < code.length && code[i] !== '\n') i++; continue; } if (c === '/' && code[i + 1] === '*') { const e = code.indexOf('*/', i); if (e < 0) return null; line += code.slice(i, e).split('\n').length - 1; i = e + 2; continue; } if (c === '"' || c === "'" || c === '`') { let j = i + 1; while (j < code.length && code[j] !== c) { if (code[j] === '\\') j++; if (code[j] === '\n') line++; j++; } i = j + 1; continue; } if ('({['.includes(c)) st.push([c, line]); if (')}]'.includes(c)) st.pop(); i++; } return st.at(-1) || null;
}
const scNear = (w, list) => { let best = null, bd = Math.max(1, w.length >> 2) + 1; const a = w.toLowerCase(); for (const n of list) { if (Math.abs(n.length - w.length) > 2) continue; const b = n.toLowerCase(), D = Array.from({ length: b.length + 1 }, (_, i) => i); for (let i = 1; i <= a.length; i++) { let p = D[0]; D[0] = i; for (let j = 1; j <= b.length; j++) { const q = D[j]; D[j] = Math.min(D[j] + 1, D[j - 1] + 1, p + (a[i - 1] !== b[j - 1])); p = q; } } const d = D[b.length] + (n === w ? 9 : 0); if (d < bd) { bd = d; best = n; } } return best; };
const SC_WORDS = 'setup draw preload onHit onEnd update power amount speed count age hit loud sensor createCanvas background clear fill noFill stroke noStroke strokeWeight ellipse circle rect square line point triangle quad arc bezier curve beginShape endShape vertex curveVertex text textSize textAlign textFont push pop translate rotate scale random noise noiseSeed randomSeed map constrain lerp dist sin cos tan atan2 sqrt pow abs floor ceil round min max radians degrees width height frameCount deltaTime frameRate mouseX mouseY mouseIsPressed color lerpColor colorMode red green blue alpha hue saturation brightness createVector createGraphics image loadPixels updatePixels pixels blendMode rectMode ellipseMode angleMode noLoop loop millis pixelDensity windowWidth windowHeight box sphere torus plane cylinder cone rotateX rotateY rotateZ createShader shader normalMaterial ambientLight directionalLight pointLight filter erase noErase CENTER CORNER RADIANS DEGREES HSB RGB WEBGL ADD SCREEN BLEND PI TWO_PI HALF_PI TAU LEFT RIGHT TOP BOTTOM CLOSE Tone audio out Math console'.split(' ');
function scWhy(e, code) { // 英語のエラーを、直し方のわかる言葉に
  const L = e.line ? `${e.line}行目：` : '', m = e.msg || e.message || ''; let q;
  if (e.name === 'SyntaxError') { const c = code[e.pos]; if (SC_WIDE[c]) return `${L}全角の「${c}」があります。半角の「${SC_WIDE[c]}」にしてください。`; const o = scOpenAt(code); if (o && (e.pos >= code.trimEnd().length - 1 || /Unexpected token/.test(m) && e.pos >= code.length - 3)) return `${o[1]}行目：ここで開いた「${o[0]}」が、閉じていません。`; if (/Unterminated string/.test(m)) return `${L}文字の終わりの「"」か「'」がありません。`; if (/Unterminated comment/.test(m)) return `${L}「/*」で始めた説明が、「*/」で終わっていません。`; if ((q = /Identifier '(.+)' has already/.exec(m))) return `${L}「${q[1]}」という名前を、2回作っています。`; if (/Unexpected token/.test(m) && c) return `${L}「${c === '\n' ? '行の終わり' : c}」の前に、足りないものがあるようです。かっこ、「,」、「;」を確かめてください。`; return `${L}書き方がまちがっているようです。かっこや記号を確かめてください。`; }
  if ((q = /^(.+) is not defined/.exec(m))) { const n = scNear(q[1], [...SC_WORDS, ...(code.match(/[\p{ID_Start}$_][\p{ID_Continue}$]*/gu) || []).filter(x => x !== q[1])]); return `${L}「${q[1]}」という名前が見つかりません。${n ? `「${n}」ではありませんか？` : 'つづり（大文字と小文字も）を確かめてください。'}`; }
  if ((q = /(\S+) is not a function/.exec(m))) return `${L}「${q[1]}」は、命令として使えません。つづりを確かめてください。`; if ((q = /Cannot read properties of (undefined|null) \(reading '(.+?)'\)/.exec(m))) return `${L}まだ中身のない物の「${q[2]}」を読もうとしています。`; if (/Assignment to constant/.test(m)) return `${L}const で作った物は変えられません。let にしてください。`; if (/before initialization/.test(m)) return `${L}まだ作られていない名前を使っています。let の行を、使う所より上に置いてください。`;
  if ((q = /Cannot set properties of (?:undefined|null) \(setting '(.+?)'\)/.exec(m))) return `${L}まだ中身のない物の「${q[1]}」を変えようとしています。`; if (/^NOTHERE load/.test(m)) return `${L}ネットやファイルからは読み込めません。絵や音は、コードの中で作ってください。`;
  if ((q = /^NOTHERE (\S+)/.exec(m))) return `${L}「${q[1]}」は、このアプリの中では使えません。`; if (m === 'NOMAIN') return 'setup と draw が見つかりません。function setup() { … } と function draw() { … } を書いてください。'; if (m === 'TOOBIG') return '絵が大きすぎます。createCanvas の数字を小さくしてください。'; if (m === 'LOOP') return `${L}終わらない繰り返しがあるようなので、止めました。while や for を確かめてください。`; if (m === 'MOVED') return 'ほかのページへ移ろうとしたので、止めました。'; if (m === 'NOSOUND') return '音の準備ができませんでした。ページを開き直してください。'; if (m === 'HEAVY') return '1コマに時間がかかりすぎるので、止めました。数や大きさを減らしてください。'; if (/call stack/.test(m)) return `${L}命令が自分自身を呼びつづけています。`; if (/buffer is either not set or not loaded|Failed to fetch|NetworkError|Content Security|cross-origin/i.test(m)) return `${L}ネットやファイルからは読み込めません。絵や音は、コードの中で作ってください。`;
  return `${L}${m}`;
}

/* ---------- 囲い ---------- */
function scFrame(html, sound) { // allow-scripts だけの sandbox：アプリとは別の出どころになり、保存した作品にも画面にも触れない
  const f = el('iframe', { className: 'scbox', title: 'スクリプトの部屋', tabIndex: -1 }); f.setAttribute('sandbox', 'allow-scripts'); f.setAttribute('aria-hidden', 'true'); if (sound) f.setAttribute('allow', 'autoplay *'); if (sound) html = scText('sc-frame-out').replace('/*IN*/', () => JSON.stringify(html).replaceAll('<', '\\u003c')); f.srcdoc = html.replaceAll('NONCE', uid() + uid()); document.body.append(f); return f;
}
const scHome = { f: null, up: null, runs: new Map() }; // 絵の部屋（Worker）を作る囲いは1つを使い回す
addEventListener('message', e => { if (!scHome.f || e.source !== scHome.f.contentWindow) return; const m = e.data; if (m?.t === 'bad') scHome.runs.get(m.id)?.gone(String(m.s)); });
function scPicHome() {
  return scHome.up ||= (async () => { const [p5] = await Promise.all([scLib('lib-p5')]), f = scHome.f = scFrame(scText('sc-frame-pic')); await new Promise((ok, ng) => { const tm = setTimeout(() => ng(Error('囲いを作れませんでした')), 9000); addEventListener('message', function on(e) { if (e.source !== f.contentWindow) return; if (e.data?.t === 'hi') f.contentWindow.postMessage({ t: 'lib', parts: [scText('sc-pic-pre'), '\n', p5, '\n', scText('sc-pic-run')] }, '*'); if (e.data?.t === 'up') { clearTimeout(tm); removeEventListener('message', on); ok(); } }); }); return f; })().catch(e => { scHome.f?.remove(); scHome.f = scHome.up = null; throw e; });
}
class PicRun { // 絵のスクリプト1つぶん
  constructor(cv, tell) { Object.assign(this, { cv, g: cv.getContext('2d'), tell, state: 'off', id: uid(), busy: 0, ticks: 0, next: 0, ms: 0, n: 0, lap: 16 }); }
  async start(code) {
    this.end(); const no = this.no = {}; this.state = 'boot'; this.n = this.ms = this.slow = 0; this.err = null; this.code = code;
    try { const body = await scRead('pic', code), f = await scPicHome(); if (this.no !== no) return; const ch = new MessageChannel(); this.id = uid(); scHome.runs.set(this.id, this); this.port = ch.port1; ch.port1.onmessage = e => this.no === no && this.hear(e.data); f.contentWindow.postMessage({ t: 'new', id: this.id }, '*', [ch.port2]); this.busy = performance.now() + 5000; this.ticks = 0; this.port.postMessage({ t: 'run', code: body, pix: /pixels|loadPixels|\bget\(|\bset\(/i.test(code), ...this.vals }); }
    catch (e) { if (this.no === no) this.fail(e); }
  }
  vals = { power: 0, amount: .6, speed: .5, count: 0, age: 0, loud: 0, sens: {} };
  hear(m) {
    if (!m || typeof m !== 'object') return; if (m.t === 'ready') { this.state = 'run'; this.busy = 0; this.next = 0; } else if (m.t === 'wait') this.busy = 0;
    else if (m.t === 'pic' && m.b instanceof ImageBitmap) { this.busy = 0; const b = m.b, w = Math.min(b.width, 4096), h = Math.min(b.height, 4096); if (this.cv.width !== w || this.cv.height !== h) { this.cv.width = w; this.cv.height = h; } this.g.globalCompositeOperation = 'copy'; this.g.drawImage(b, 0, 0); b.close(); const ms = clamp(+m.ms || 0, 0, 1e4); this.ms += (ms - this.ms) * (this.n++ ? .15 : 1); this.rest = !!m.rest; this.shown = performance.now(); if (this.ms > 250 && this.n > 6) return this.fail({ msg: 'HEAVY' }); if (this.n === 1) this.tell?.('first'); }
    else if (m.t === 'err') this.fail({ name: String(m.name), msg: String(m.msg), line: +m.line || 0 }); else if (m.t === 'log') this.tell?.('log', String(m.s).slice(0, 300));
  }
  gone(s) { this.fail({ name: 'Error', msg: s }); }
  fail(e) { this.end(); this.state = 'err'; this.err = scWhy(e, this.code || ''); this.tell?.('err', this.err); }
  pull(now, v) { // 1コマ進める。前のコマが返るまでは、次を頼まない
    Object.assign(this.vals, v); if (this.state === 'boot' || this.busy) { if (this.busy && ++this.ticks > 30 && now - this.busy > 2000) this.fail({ msg: 'LOOP' }); return; } if (this.state !== 'run' || now < this.next) return; this.busy = now; this.ticks = 0; this.next = now + Math.max(this.lap - 4, this.ms * 1.3); this.port.postMessage({ t: 'go', now, ...this.vals });
  }
  set(k, v) { this.port?.postMessage({ t: 'set', k, v }); }
  end() { this.no = null; this.busy = 0; if (this.port) { this.port.close(); this.port = null; scHome.f?.contentWindow.postMessage({ t: 'end', id: this.id }, '*'); scHome.runs.delete(this.id); } this.state = 'off'; }
}
let scJoined = null; const scJoin = ctx => scJoined?.ctx === ctx ? scJoined.p : (scJoined = { ctx, p: ctx.audioWorklet.addModule(URL.createObjectURL(new Blob([`registerProcessor('from-script',class extends AudioWorkletProcessor{constructor(){super();this.q=[];this.n=0;this.at=0;this.go=false;this.v=0;this.miss=0;this.port.onmessage=e=>{const p=e.ports[0];if(p)p.onmessage=m=>{const b=m.data;if(!(b instanceof Float32Array)||b.length!==512)return;this.q.push(b);this.n+=256;while(this.n>4096){this.q.shift();this.n-=256;this.at=0}}}}process(_,O){const o=O[0],L=o[0],R=o[1];if(!this.go&&this.n>=${1024})this.go=true;for(let i=0;i<128;i++){if(this.go&&!this.q.length){this.go=false;this.miss++}let l=0,r=0;if(this.go){const b=this.q[0];l=b[this.at];r=b[256+this.at];if(++this.at>=256){this.q.shift();this.n-=256;this.at=0}}this.v+=((this.go?1:0)-this.v)*.02;L[i]=Number.isFinite(l)?Math.max(-1.5,Math.min(1.5,l))*this.v:0;if(R)R[i]=Number.isFinite(r)?Math.max(-1.5,Math.min(1.5,r))*this.v:0}return true}});`], { type: 'text/javascript' }))) }).p;
class SndRun { // 音のスクリプト1つぶん
  constructor(tell) { Object.assign(this, { tell, state: 'off', waves: [], gates: new Map(), wait: new Map(), k: 0, used: 0, open: false }); }
  vals = { power: 0, amount: .6, speed: .5, count: 0, sens: {} };
  async start(code, opt) {
    this.end(); const no = this.no = {}; this.up = false; this.state = 'boot'; this.err = null; this.code = code; this.opt = { ...opt }; this.waves = []; this.fresh = /random|noise|sensor/i.test(code); const ctx = S.ctx;
    try {
      const [body, lib] = await Promise.all([scRead('snd', code), scLib('lib-snd')]); if (this.no !== no) return; const f = this.f = scFrame(scText('sc-frame-snd').replace('/*LIB*/', () => lib.replaceAll('</script', '<\\/script')), true), send = this.send = (m, t) => f.contentWindow?.postMessage(m, '*', t);
      this.on = e => { if (this.no !== no || e.source !== f.contentWindow) return; const m = e.data; if (!m || typeof m !== 'object') return; if (m.t === 'hi') this.up = true; if (m.t === 'hi') send({ t: 'run', code: body, worklet: opt.live || /Pluck|Freeverb|JCReverb|BitCrusher|CombFilter/.test(code) }); else if (m.t === 'ready') this.ready(); else if (m.t === 'wave') this.got(m); else if (m.t === 'live') { this.state = 'run'; this.lat = +m.lat || 0; this.tell?.('first'); } else if (m.t === 'err') this.fail({ name: String(m.name), msg: String(m.msg), line: +m.line || 0 }); else if (m.t === 'log') this.tell?.('log', String(m.s).slice(0, 300)); else if (m.t === 'pong') this.heard = performance.now(); }; addEventListener('message', this.on); this.heard = performance.now(); this.pinged = 0; let seen = 0; f.addEventListener('load', () => { if (seen++ && this.no === no) this.fail({ msg: 'MOVED' }); }); setTimeout(() => { if (this.no === no && !this.up) this.fail({ msg: 'NOSOUND' }); }, 12000);
    } catch (e) { if (this.no === no) this.fail(e); }
  }
  async ready() { const no = this.no; for (const p of [1, .65, .35]) { await this.render(p); if (this.no !== no) return; } if (!this.opt.live) { this.state = 'run'; this.tell?.('first'); return; }
    const ctx = S.ctx; await scJoin(ctx); if (this.no !== no) return; const ch = new MessageChannel(); this.node = new AudioWorkletNode(ctx, 'from-script', { numberOfInputs: 0, numberOfOutputs: 1, outputChannelCount: [2] }); this.node.port.postMessage(0, [ch.port1]); this.send({ t: 'live', sr: ctx.sampleRate, ...this.vals }, [ch.port2]); this.awake = true; this.used = performance.now(); }
  render(p) { return new Promise(ok => { const id = ++this.k; this.wait.set(id, { ok, p }); this.send({ t: 'render', id, sec: this.opt.sec || 2, sr: S.ctx.sampleRate, ...this.vals, power: p }); }); }
  got(m) { // できた波を、ふつうの音の素材と同じ形にそろえる
    const w = this.wait.get(m.id); if (!w || !(m.x instanceof Float32Array)) return; this.wait.delete(m.id); const x = m.x, sr = S.ctx.sampleRate; let mx = 0; for (const v of x) { const a = Math.abs(v); if (a > mx) mx = a; } if (w.p === 1 || !this.gain) { this.gain = mx > 1e-4 ? Math.min(12, .8 / mx) : 1; this.quiet = mx < .002; }
    let z = x.length - 1; while (z > 0 && Math.abs(x[z]) < mx * .003) z--; let a = 0; while (a < z && Math.abs(x[a]) < mx * .02) a++; a = Math.max(0, a - Math.round(.004 * sr)); const n = Math.max(Math.round(.05 * sr), z - a), y = new Float32Array(n), F = Math.round(.012 * sr), g = Math.min(this.gain, mx ? .95 / mx : 1); for (let i = 0; i < n; i++) y[i] = (x[a + i] || 0) * g * Math.min(1, (n - i) / F); const b = S.ctx.createBuffer(1, n, sr); b.copyToChannel(y, 0); const at = this.waves.findIndex(q => q.p === w.p); at < 0 ? this.waves.push({ p: w.p, b }) : this.waves[at].b = b; this.ms = +m.ms || 0; w.ok(); this.tell?.('wave', w.p);
  }
  get buf() { return this.waves.find(w => w.p === 1)?.b; }
  play(buf, { ctx, out, at, hit }) { // 反応したとき。波形にする場合は強さに近い波を選び、次のために作り直しておく
    this.used = performance.now(); if (this.state !== 'run') return buf; if (!this.opt.live) { const w = this.waves.reduce((a, b) => Math.abs(b.p - hit) < Math.abs(a.p - hit) ? b : a); if (this.fresh && !this.wait.size) setTimeout(() => this.state === 'run' && this.render(w.p), 60); return w.b; }
    this.rouse(); let g = this.gates.get(out); if (!g) { g = ctx.createGain(); g.gain.value = 0; this.node.connect(g).connect(out); this.gates.set(out, g); } g.shut = false; g.gain.cancelScheduledValues(at); g.gain.setTargetAtTime(.85, at, .006); this.send({ t: 'hit', ...this.vals, power: hit, count: ++this.vals.count }); return { off() { }, push() { }, kill() { } }; // 止めるのは scriptTick が見て行う
  }
  rouse() { if (this.awake === false) { this.send({ t: 'wake' }); this.awake = true; } this.used = performance.now(); }
  close(out, fast, speed = .5) { const g = this.gates.get(out); if (!g || g.shut) return; g.shut = true; const t = S.ctx.currentTime; this.send({ t: 'end', ...this.vals }); fast ? g.gain.setTargetAtTime(0, t, .03) : g.gain.setTargetAtTime(0, t + .8, TAIL(speed) / 3.5); }
  source() { // 「何もないとき」の背景として、鳴らしつづける口
    const r = this, g = S.ctx.createGain(); g.gain.value = 0; return { connect(k) { r.node?.connect(g); g.connect(k); return k; }, start() { r.steady = (r.steady || 0) + 1; r.rouse(); g.gain.setTargetAtTime(1 / BG_GAIN * .6, S.ctx.currentTime, .3); r.send({ t: 'hit', ...r.vals, count: ++r.vals.count }); }, stop(t) { r.steady--; setTimeout(() => { try { r.node?.disconnect(g); } catch (e) { } g.disconnect(); }, Math.max(0, (t - S.ctx.currentTime) * 1000 + 50)); } };
  }
  tick(now, v) {
    Object.assign(this.vals, v); if (this.state === 'off' || this.state === 'err') return; if (this.opt.live && this.state === 'run') { const busy = this.steady > 0 || [...this.gates.values()].some(g => !g.shut); if (busy) this.used = now; if (now - this.used < 6000) this.send({ t: 'go', ...this.vals }); else if (this.awake && now - this.used > 60000) { this.send({ t: 'sleep' }); this.awake = false; } }
    if (this.send && now - this.pinged > 1000) { if (this.pinged && now - this.pinged > 1800) this.heard = now; else if (this.heard && now - this.heard > 4500) return this.fail({ msg: 'LOOP' }); this.pinged = now; this.send({ t: 'ping', n: 0 }); }
  }
  set(k, v) { this.send?.({ t: 'set', k, v }); }
  fail(e) { this.end(); this.state = 'err'; this.err = scWhy(e, this.code || ''); this.tell?.('err', this.err); }
  end() { this.no = null; if (this.on) removeEventListener('message', this.on); this.on = null; if (this.f) { const f = this.f; this.send?.({ t: 'bye' }); setTimeout(() => f.remove(), 120); } this.f = this.send = null; try { this.node?.disconnect(); } catch (e) { } this.node = null; for (const g of this.gates.values()) g.disconnect(); this.gates.clear(); for (const w of this.wait.values()) w.ok(); this.wait.clear(); this.state = 'off'; }
}

/* ---------- 素材として持つ ---------- */
const scHash = async s => Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', new TextEncoder().encode(s))).slice(0, 12), v => v.toString(16).padStart(2, '0')).join(''), scOkList = () => [SC_OK0, SC_OK].flatMap(k => { try { const a = JSON.parse(localStorage.getItem(k)); return Array.isArray(a) ? a : []; } catch (e) { return []; } }); // 0：試作ページで、この人が書いたか「動かす」を押したコード
async function scAllow(code) { const h = await scHash(code), a = scOkList().filter(x => x !== h); a.push(h); try { localStorage.setItem(SC_OK, JSON.stringify(a.slice(-600))); } catch (e) { } } // このブラウザで書いた、または「動かす」を押したコード
const scClean = o => { if (!o || typeof o.code !== 'string' || o.code.length > SC_MAX || !['pic', 'snd'].includes(o.kind)) return null; return { kind: o.kind, code: o.code, live: !!o.live, sec: clamp(+o.sec || 2, .2, 12), thing: !!o.thing }; };
async function scPack(blob, sc) { const j = new TextEncoder().encode(JSON.stringify(sc)), z = new TextEncoder().encode(SC_MARK + String(j.length).padStart(10, '0')); return new Blob([blob, j, z], { type: blob.type }); } // 絵や音のファイルの後ろに付ける
async function scriptIn(blob) { try { const n = SC_MARK.length + 10; if (!(blob instanceof Blob) || blob.size < n + 20) return null; const z = await blob.slice(-n).text(); if (!z.startsWith(SC_MARK)) return null; const k = +z.slice(-10); if (!(k > 0 && k < SC_MAX * 4 && k < blob.size - n)) return null; const sc = scClean(JSON.parse(await blob.slice(blob.size - n - k, blob.size - n).text())); return sc && { sc, head: blob.slice(0, blob.size - n - k, blob.type) }; } catch (e) { return null; } }
function scStamp(u) { // 一覧の小さな絵に、スクリプトの印を付ける
  return new Promise(ok => { const im = new Image(); im.onload = () => { const c = newCanvas(160, 120), g = c.getContext('2d'); g.drawImage(im, 0, 0); g.fillStyle = '#1d1a26'; g.beginPath(); g.roundRect ? g.roundRect(6, 6, 40, 24, 12) : g.rect(6, 6, 40, 24); g.fill(); g.fillStyle = '#ffd94a'; g.font = '700 15px ui-monospace,Menlo,Consolas,monospace'; g.textAlign = 'center'; g.fillText('</>', 26, 23); ok(c.toDataURL('image/png')); }; im.onerror = () => ok(u); im.src = u; });
}
async function addScript({ sc, head }, name, id = uid(), blob) { // 止め絵や録音の部分は、動かす前と、動かさないときに使う
  const m = { id, name, kind: sc.kind, script: sc, blob, live: sc.kind === 'pic' }; if (sc.kind === 'pic') { const c = m.el = newCanvas(960, 540); try { const im = await createImageBitmap(head); c.width = im.width; c.height = im.height; c.getContext('2d').drawImage(im, 0, 0); } catch (e) { } m.cut = sc.thing; Object.defineProperties(m, { w: { get: () => c.width, enumerable: true }, h: { get: () => c.height, enumerable: true } }); m.paint = (age, voice) => { m.seen = performance.now(); m.voice = voice; }; m.run = new PicRun(c, (t, s) => scTell(m, t, s)); m.thumb = await scStamp(thumb(c)); }
  else { let b; try { b = await S.ctx.decodeAudioData(await head.arrayBuffer()); } catch (e) { b = S.ctx.createBuffer(1, Math.round(S.ctx.sampleRate * .3), S.ctx.sampleRate); } m.run = new SndRun((t, s) => scTell(m, t, s)); m.still = b; Object.defineProperty(m, 'buf', { enumerable: true, get() { const q = m.run.buf || m.still; q.by = m; return q; } }); m.thumb = await scStamp(waveThumb(b)); }
  m.ok = scOkList().includes(await scHash(sc.code)); const i = S.mats.findIndex(x => x.id === id); if (i >= 0) { scEnd(S.mats[i]); S.stage?.forget(id); S.mats[i] = m; } else S.mats.push(m); if (S.ext) S.ext.script = true; return m;
}
const scEnd = m => m.run?.end(), scStart = m => m.kind === 'pic' ? m.run.start(m.script.code) : m.run.start(m.script.code, m.script);
function scTell(m, t, s) { if (t !== 'err') return; m.tries = (m.tries || 0) + 1; console.warn(m.name, s); if (!document.body.classList.contains('show') && !S.coding) say(`スクリプト「${m.name}」が止まりました。${s}`, true); }
const playScript = (buf, o) => buf.by.run.play(buf, o); // motion.js の playMove から呼ばれる

/* ---------- 毎コマ：反応の強さとセンサの値を配り、次のコマを頼む ---------- */
const scFeel = new WeakMap(); let scLook = 0, scBase = 0, scPace = 0, scPaceAt = 0;
function scOf(p, now, dt) { // カード1枚の「いま」：強さ、反応した回数、反応してからの秒数
  let q = scFeel.get(p); if (!q) scFeel.set(p, q = { v: 0, n: 0, k: 0 }); const k = p.kicks.at(-1), on = p.on && p.c.on !== false; if (k && k.t !== q.k) { q.k = k.t; q.n++; q.at = now; q.h = k.h; if (on) q.v = Math.max(q.v, k.h); } const to = on ? p.level : 0; q.v += (to - q.v) * Math.min(1, dt / (to > q.v ? .03 : .12)); if (q.v < .004) q.v = 0; return q; // 反応した瞬間は、onHit() で強さをそのまま読めるように、なめらかにせず一度に上げる
}
const scSens = () => { const o = {}; if (S.dev && hasDev()) for (const [k, c] of S.dev.chans) o[k] = c.v; return o; };
function scriptTick(now, dt) {
  const all = scMats(), ed = S.coding; if (!all.length && !ed) return; const sens = scSens(), P = S.cards.map(c => S.players.get(c.id)).filter(Boolean), feel = P.map(p => [p, scOf(p, now, dt)]), any = feel.reduce((a, [, q]) => ({ v: Math.max(a.v, q.v), n: a.n + q.n, at: Math.max(a.at, q.at || 0) }), { v: 0, n: 0, at: 0 }), uses = new Map(), use = (id, p) => { if (id) (uses.get(id) || uses.set(id, []).get(id)).push(p); };
  for (const p of P) { if (p.many) for (const x of p.c.set || []) { use(x.pic, x.pic === p.picId ? p : null); use(x.snd, x.snd === p.sndId ? p : null); } else { use(p.c.pic, p); use(p.c.snd, p); } } for (const o of [S.bg, S.intro]) { use(o.pic, 'all'); use(o.snd, 'all'); }
  let boot = all.some(m => m.run.state === 'boot'), n = 0;
  for (const m of all) {
    const u = uses.get(m.id); if (!u || !m.ok) { if (m.run.state !== 'off' && m.run.state !== 'err') scEnd(m); continue; } const mine = feel.filter(([p]) => u.includes(p)), q = u.includes('all') ? any : mine.reduce((a, [, f]) => ({ v: Math.max(a.v, f.v), n: a.n + f.n, at: Math.max(a.at, f.at || 0) }), { v: 0, n: 0, at: 0 }), c = mine[0]?.[0].c, v = { power: q.v, count: q.n, age: q.at ? (now - q.at) / 1000 : 0, amount: c?.power ?? .6, speed: c?.speed ?? .5, loud: m.voice || 0, sens }; n++;
    if (m.run.state === 'off' && !boot && n <= SC_BOXES + 6) { boot = true; Object.assign(m.run.vals, v); scStart(m); } else if (m.run.state === 'err' && (m.tries || 0) < 3 && q.n !== m.failAt && document.body.classList.contains('show')) { m.failAt = q.n; m.run.state = 'off'; } // 見せている間に止まったら、次の反応で動かし直す（3回まで）
    if (m.kind === 'pic') { m.run.lap = scPace; if (now - (m.seen || -1e9) < 200 || !m.run.n) m.run.pull(now, v); } else { const { count, ...w } = v; m.run.tick(now, w); if (m.script.live) for (const [out, g] of m.run.gates) { const p = P.find(p => p.lapG === out); if (!p) m.run.close(out, true); else if (!p.on && !g.shut) m.run.close(out, !p.kicks.length, p.c.speed); } }
  }
  // 見分けが遅くなってきたら、絵のコマ数を下げる
  const drawing = all.some(m => m.kind === 'pic' && now - (m.seen || -1e9) < 200); if (S.cam && S.lookMs) { scLook += (S.lookMs - scLook) * .05; if (!drawing) scBase = scBase ? scBase + (scLook - scBase) * .02 : scLook; } if (now - scPaceAt > 1500) { scPaceAt = now; const slow = drawing && scBase && scLook > scBase * 1.5 + 12; scPace = slow ? Math.min(66, Math.max(33, scPace * 1.5)) : drawing ? scPace : Math.max(16, scPace * .7); if (!scPace) scPace = 16; }
  ed?.tick(now, dt, sens);
}
async function scriptOpened() { // 作品を開いたあと：知らないコードが入っていたら、動かしてよいか確かめる
  const L = scMats().filter(m => !m.ok); if (!L.length) return; S.ext.script = true; const go = el('button', { className: 'btn main', textContent: '動かす' }), no = el('button', { className: 'btn', textContent: '動かさない' }), d = openDialog('pick', el('h2', { textContent: 'この作品には、スクリプトが入っています' }), el('p', { textContent: `${L.map(m => `「${m.name}」`).join('、')}は、だれかが書いたプログラムで動く素材です。作った人が分かる作品だけ、動かしてください。スクリプトは、カメラやマイク、ほかの作品、ネットには触れない場所で動きます。` }), ...L.map(m => el('details', { className: 'scsee' }, el('summary', { textContent: `「${m.name}」のコードを見る` }), el('pre', { textContent: m.script.code }))), el('div', { className: 'row gap' }, go, no), el('p', { className: 'fine', textContent: '動かさないときは、止まった絵と、録ってある音で開きます。' })); go.onclick = async () => { for (const m of L) { await scAllow(m.script.code); m.ok = true; } d.close(); render(); }; no.onclick = () => d.close();
}

/* ===== demos.js ===== */
// 見本のコード。どれも、数字の行のつまみを動かすだけで遊べる
const SC_DEMOS = [
{ kind: 'pic', name: '粒', code: `// 反応が強いほど、たくさんの粒が飛び出す
let ryou = 12;      // つまみ 1〜40 粒の量
let hayasa = 6;     // つまみ 1〜15 飛ぶ速さ
let omosa = 0.1;    // つまみ -0.2〜0.5 重さ
let iro = 40;       // つまみ 0〜360 色
let tsubu = [];

function setup() {
  createCanvas(960, 540);
  colorMode(HSB, 360, 100, 100, 1);
  noStroke();
}

function draw() {
  clear(); // 背景は透明
  // power は反応の強さ（0〜1）
  for (let i = 0; i < ryou * power; i++) {
    let muki = random(TWO_PI);
    let v = random(0.3, 1) * hayasa * (0.4 + power);
    tsubu.push({
      x: width / 2, y: height / 2,
      vx: cos(muki) * v, vy: sin(muki) * v,
      ookisa: random(6, 34), nokori: 1,
      iro: (iro + random(-25, 25) + 360) % 360
    });
  }
  for (let t of tsubu) {
    t.x += t.vx;
    t.y += t.vy;
    t.vy += omosa;
    t.nokori -= 0.012;
    fill(t.iro, 75, 100, t.nokori);
    circle(t.x, t.y, t.ookisa);
  }
  tsubu = tsubu.filter(t => t.nokori > 0).slice(-900);
}
` },
{ kind: 'pic', name: '波紋', code: `// 反応するたびに、輪が1つ広がる
let hayasa = 5;     // つまみ 1〜15 広がる速さ
let futosa = 14;    // つまみ 1〜40 線の太さ
let kasanari = 4;   // つまみ 1〜8 輪の重なり
let wa = [];

function setup() {
  createCanvas(960, 540);
  noFill();
}

// 反応した瞬間に1回だけ動く
function onHit() {
  wa.push({
    x: random(width * 0.25, width * 0.75),
    y: random(height * 0.25, height * 0.75),
    r: 0, tsuyosa: 0.4 + power * 0.6
  });
}

function draw() {
  background(12, 34, 64);
  for (let w of wa) {
    w.r += hayasa;
    for (let k = 0; k < kasanari; k++) {
      let r = w.r - k * 34;
      if (r < 0) continue;
      let koi = 255 * w.tsuyosa * max(0, 1 - r / 620);
      stroke(140, 220, 255, koi);
      strokeWeight(futosa * (1 - k / kasanari));
      circle(w.x, w.y, r * 2);
    }
  }
  wa = wa.filter(w => w.r < 800);
}
` },
{ kind: 'pic', name: 'ゆらぐ模様', code: `// ノイズで作る、流れる模様。反応すると激しく波打つ
let komakasa = 0.006; // つまみ 0.002〜0.02 模様の細かさ
let shizuka = 0.15;   // つまみ 0〜1 ふだんの動き
let hageshisa = 3;    // つまみ 0〜8 反応したときの激しさ
let iro = 190;        // つまみ 0〜360 色
let toki = 0;

function setup() {
  createCanvas(960, 540);
  colorMode(HSB, 360, 100, 100);
  noFill();
  strokeWeight(3);
}

function draw() {
  background((iro + 40) % 360, 60, 14);
  toki += 0.01 * (shizuka + power * hageshisa);
  for (let y = -20; y < height + 40; y += 16) {
    let n0 = noise(y * 0.01, toki);
    stroke((iro + n0 * 90) % 360, 70, 55 + n0 * 45);
    beginShape();
    for (let x = -20; x <= width + 40; x += 24) {
      let n = noise(x * komakasa, y * komakasa, toki);
      curveVertex(x, y + (n - 0.5) * (90 + power * 260));
    }
    endShape();
  }
}
` },
{ kind: 'snd', name: 'FMの音', sec: 2, code: `// FM音源。反応が強いほど、明るく、にごった音になる
let takasa = 220;   // つまみ 60〜880 音の高さ
let nigori = 14;    // つまみ 0〜40 にごり
let bairitsu = 1.4; // つまみ 0.5〜8 倍率
let nagasa = 0.6;   // つまみ 0.05〜1.5 のばす時間

const synth = new Tone.FMSynth({
  envelope: { attack: 0.005, decay: 0.3, sustain: 0.2, release: 0.5 },
  modulationEnvelope: { attack: 0.005, decay: 0.4, sustain: 0.1, release: 0.4 }
}).toDestination();

// 反応した瞬間に鳴らす
function onHit() {
  synth.harmonicity.value = bairitsu;
  synth.modulationIndex.value = nigori * power;
  synth.triggerAttackRelease(takasa, nagasa, Tone.now(), 0.3 + power * 0.7);
}
` },
{ kind: 'snd', name: '毎回ちがう和音', sec: 4, code: `// 反応するたびに、ちがう和音が鳴る
let oto = 4;         // つまみ 1〜6 音の数
let zurashi = 0.09;  // つまみ 0〜0.4 ずらす時間
let hibiki = 0.35;   // つまみ 0〜0.9 響き

const kaidan = ["C4", "D4", "E4", "G4", "A4", "C5", "D5", "E5", "G5"];
const nokosu = new Tone.FeedbackDelay(0.22, 0.4).toDestination();
nokosu.wet.value = hibiki;
const synth = new Tone.PolySynth(Tone.Synth, {
  oscillator: { type: "triangle" },
  envelope: { attack: 0.01, decay: 0.2, sustain: 0.3, release: 1 }
}).connect(nokosu);
synth.volume.value = -8;

function onHit() {
  // 順番をまぜて、はじめのいくつかを使う
  let erabu = [...kaidan].sort(() => Math.random() - 0.5).slice(0, oto);
  erabu.forEach((o, i) => {
    synth.triggerAttackRelease(o, 0.5, Tone.now() + i * zurashi, 0.4 + power * 0.6);
  });
}
` },
{ kind: 'snd', name: '強さで変わるドローン', live: true, code: `// 鳴りつづける低い音。反応が強いほど、大きく明るくなる
let takasa = 65;     // つまみ 40〜220 音の高さ
let zure = 0.6;      // つまみ 0〜4 うなり
let akarusa = 2400;  // つまみ 200〜6000 いちばん明るいとき

const mado = new Tone.Filter(200, "lowpass").toDestination();
const ryou = new Tone.Gain(0).connect(mado);
const a = new Tone.Oscillator(takasa, "sawtooth").connect(ryou).start();
const b = new Tone.Oscillator(takasa, "sawtooth").connect(ryou).start();
const c = new Tone.Oscillator(takasa * 1.5, "triangle").connect(ryou).start();

// 1秒に60回動く
function update() {
  a.frequency.rampTo(takasa, 0.1);
  b.frequency.rampTo(takasa + zure, 0.1);
  c.frequency.rampTo(takasa * 1.5, 0.1);
  mado.frequency.rampTo(150 + power * akarusa, 0.08);
  ryou.gain.rampTo(power * 0.5, 0.12);
}
` },
{ kind: 'pic', name: '伸びる枝', code: `// 反応するたびに、木が1本生える。反応が強いほど、大きく枝分かれする
let magari = 24;    // つまみ 5〜60 枝の開き
let hayasa = 1;     // つまみ 0.3〜3 伸びる速さ
let hana = 10;      // つまみ 0〜30 花の大きさ
let iro = 335;      // つまみ 0〜360 花の色
let ki = [];

function setup() {
  createCanvas(960, 540);
  colorMode(HSB, 360, 100, 100, 1);
}

// 枝を1本足して、その先でまた2つに分かれる
function eda(t, x, y, kaku, nagasa, nokori, toki) {
  let x2 = x + cos(kaku) * nagasa;
  let y2 = y + sin(kaku) * nagasa;
  t.eda.push({ x, y, x2, y2, toki, futosa: nokori * 1.7, saki: nokori <= 1 });
  if (nokori <= 1) return;
  for (let muki of [-1, 1]) {
    let k = kaku + radians(muki * magari * random(0.5, 1.3));
    eda(t, x2, y2, k, nagasa * random(0.7, 0.88), nokori - 1, toki + 7);
  }
}

function onHit() {
  let t = { eda: [], toki: 0 };
  let dan = floor(4 + power * 5); // 枝分かれの回数
  eda(t, random(width * 0.2, width * 0.8), height, -HALF_PI, 45 + power * 65, dan, 0);
  ki.push(t);
  ki = ki.slice(-4);
}

function draw() {
  clear(); // 背景は透明
  for (let t of ki) {
    t.toki += hayasa;
    let koi = constrain((260 - t.toki) / 60, 0, 1); // 最後は消える
    for (let e of t.eda) {
      let n = constrain((t.toki - e.toki) / 7, 0, 1); // 0〜1 で伸びる
      if (n === 0) continue;
      let x = lerp(e.x, e.x2, n);
      let y = lerp(e.y, e.y2, n);
      stroke(28, 45, 50, koi);
      strokeWeight(e.futosa);
      line(e.x, e.y, x, y);
      if (e.saki && n === 1) {
        noStroke();
        fill(iro, 45, 100, koi * 0.85);
        circle(x, y, hana * min(1, (t.toki - e.toki - 7) / 20));
      }
    }
  }
  ki = ki.filter(t => t.toki < 260);
}
` },
{ kind: 'pic', name: 'ほどける立体', code: `// 小さな箱でできた立体（3D）。反応が強いほど、大きくほどけて、また集まる
let kazu = 5;       // つまみ 2〜7 1列の箱の数
let hirogari = 2.2; // つまみ 0.5〜5 ほどける大きさ
let mawari = 0.01;  // つまみ 0〜0.05 回る速さ
let iro = 200;      // つまみ 0〜360 色
let hiraki = 0;
let kaku = 0;

function setup() {
  createCanvas(960, 540, WEBGL); // WEBGL にすると3Dになる
  colorMode(HSB, 360, 100, 100);
  noStroke();
}

function draw() {
  clear(); // 背景は透明
  hiraki = lerp(hiraki, power, 0.12); // なめらかに追いかける
  kaku += mawari * (1 + hiraki * 4);
  ambientLight(0, 0, 55);
  directionalLight(0, 0, 90, 0.4, 0.7, -1);
  rotateX(kaku * 0.7);
  rotateY(kaku);
  let n = floor(kazu);
  let haba = 200 / n;
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      for (let k = 0; k < n; k++) {
        let x = (i - (n - 1) / 2) * haba;
        let y = (j - (n - 1) / 2) * haba;
        let z = (k - (n - 1) / 2) * haba;
        // 箱ごとに、離れる大きさを変える
        let h = 1 + hiraki * hirogari * noise(i * 0.9, j * 0.9, k * 0.9 + kaku * 0.3);
        push();
        translate(x * h, y * h, z * h);
        rotateX(hiraki * (i - j) * 0.8);
        rotateZ(hiraki * (k - i) * 0.8);
        fill((iro + (i + j + k) * 9) % 360, 65, 100);
        box(haba * 0.86);
        pop();
      }
    }
  }
}
` },
{ kind: 'snd', name: 'はねる球', sec: 4, code: `// 球を落とした音。反応が強いほど、高いところから落ちて、長くはねる
let takasa = 180;       // つまみ 60〜600 音の高さ
let hanekaeri = 0.75;   // つまみ 0.4〜0.85 はね返り
let takaku = 1.06;      // つまみ 0.9〜1.2 はねるたびの高さの変わり方

const synth = new Tone.MembraneSynth({
  pitchDecay: 0.012,
  octaves: 2,
  envelope: { attack: 0.001, decay: 0.16, sustain: 0, release: 0.05 }
}).toDestination();

function onHit() {
  let toki = Tone.now();
  let aida = 0.12 + power * 0.42; // はじめの間。だんだん短くなる
  let oto = takasa;
  let tsuyosa = 0.3 + power * 0.7;
  while (aida > 0.03) {
    synth.triggerAttackRelease(oto, 0.05, toki, tsuyosa);
    toki += aida;
    aida *= hanekaeri;
    tsuyosa *= 0.9;
    oto *= takaku;
  }
}
` },
];

/* ===== code.js ===== */
// スクリプトを書く画面：左に試し見とつまみ、右にコード。書きかえると、少し待って自動で動き直す
const SC_LICENSE = 'https://www.634nakajima.com/kankaku-henkan/script/LICENSES.txt', SC_GUIDE = 'https://www.634nakajima.com/kankaku-henkan/script/guide.html';
const SC_KEYS = /^(let|const|var|function|if|else|for|while|do|return|new|of|in|break|continue|switch|case|default|class|this|true|false|null|undefined|typeof|try|catch|throw|async|await)$/, SC_MINE = /^(power|hit|onHit|onEnd|update|count|age|amount|speed|loud|sensor)$/, scKnown = new Set(SC_WORDS);
function scPaint(code, bad) { // 色分け
  const f = document.createDocumentFragment(), re = /(\/\/[^\n]*|\/\*[\s\S]*?(?:\*\/|$))|("(?:\\.|[^"\\\n])*"?|'(?:\\.|[^'\\\n])*'?|`(?:\\[\s\S]|[^`\\])*`?)|(\d+(?:\.\d+)?)|([\p{ID_Start}$_][\p{ID_Continue}$]*)|([\s\S])/gu; let row = el('div'), n = 1, q; const put = (t, cls) => { t.split('\n').forEach((s, i) => { if (i) { row.append('\n'); f.append(row); row = el('div'); n++; if (n === bad) row.className = 'bad'; } if (s) row.append(cls ? el('i', { className: cls, textContent: s }) : s); }); }; if (bad === 1) row.className = 'bad';
  while ((q = re.exec(code))) q[1] ? put(q[1], /^\/\/\s*(つまみ|knob|slider|旋钮)/.test(q[1]) ? 'k' : 'c') : q[2] ? put(q[2], 's') : q[3] ? put(q[3], 'n') : q[4] ? put(q[4], SC_KEYS.test(q[4]) ? 'w' : SC_MINE.test(q[4]) ? 'm' : scKnown.has(q[4]) ? 'f' : '') : put(q[5], ''); row.append('\n'); f.append(row); return f;
}
function codeBox(value, change) { // 字を書く欄。色分けした字を下に敷き、その上に、透明な字の入力欄を重ねる
  const back = el('pre', { className: 'back' }), nums = el('pre', { className: 'nums' }), t = el('textarea', { value, spellcheck: false, wrap: 'off', maxLength: SC_MAX }), box = el('div', { className: 'codebox' }, nums, el('div', { className: 'codein' }, back, t)); back.setAttribute('aria-hidden', 'true'); nums.setAttribute('aria-hidden', 'true'); for (const [k, v] of [['autocapitalize', 'off'], ['autocomplete', 'off'], ['autocorrect', 'off'], ['aria-label', 'コード']]) t.setAttribute(k, v);
  let bad = 0; const show = () => { back.replaceChildren(scPaint(t.value, bad)); nums.textContent = Array.from({ length: t.value.split('\n').length }, (_, i) => i + 1).join('\n') + '\n'; move(); }, move = () => { back.style.transform = `translate(${-t.scrollLeft}px,${-t.scrollTop}px)`; nums.style.transform = `translateY(${-t.scrollTop}px)`; }, type = s => { if (!document.execCommand('insertText', false, s)) { t.setRangeText(s, t.selectionStart, t.selectionEnd, 'end'); t.dispatchEvent(new Event('input')); } }; let ime = false;
  t.onscroll = move; t.oninput = () => { bad = 0; show(); if (!ime) change(); }; t.addEventListener('compositionstart', () => { ime = true; }); t.addEventListener('compositionend', () => { ime = false; change(); });
  t.onkeydown = e => { if (e.isComposing) return; if (e.key === 'Tab' && !e.shiftKey && !box.leave) { e.preventDefault(); type('  '); } else if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); box.leave = true; say('もう一度 Tab を押すと、次の部品へ移ります'); } else if (e.key === 'Enter' && !e.metaKey && !e.ctrlKey) { const L = t.value.slice(0, t.selectionStart).split('\n').at(-1), ind = /^\s*/.exec(L)[0] + (/[{([]\s*$/.test(L) ? '  ' : ''); if (ind) { e.preventDefault(); type('\n' + ind); } } if (e.key !== 'Escape' && e.key !== 'Tab') box.leave = false; };
  Object.assign(box, { get: () => t.value, put: v => { const [a, b, x, y] = [t.selectionStart, t.selectionEnd, t.scrollLeft, t.scrollTop]; t.value = v; t.setSelectionRange(a, b); t.scrollLeft = x; t.scrollTop = y; show(); }, mark: n => { bad = n; show(); }, area: t }); show(); return box;
}
function codeDialog(c, kind, set, m) {
  const pic = kind === 'pic', D = SC_DEMOS.filter(d => d.kind === kind), sc = m ? { ...m.script } : { kind, code: D[0].code, live: !!D[0].live, sec: D[0].sec || 2, thing: !!D[0].thing }; let name = m?.name || D[0].name, touched = false, named = !!m, done = false, run, held = false, v = 0, n = 0, at = 0, tm = 0, auto = 0, snap = null, snapAt = 0, bad = '', S0 = S.teaching; for (const x of S.cards) S.players.get(x.id)?.stop(); S.ctx.resume();
  const cv = newCanvas(960, 540), note = el('p', { className: 'scnote' }), logs = el('pre', { className: 'sclog', hidden: true }), knobs = el('div', { className: 'scknobs' }), out = S.ctx.createGain(); note.setAttribute('role', 'status'); out.connect(S.out);
  const tell = (t, s) => { if (t === 'log') { logs.hidden = false; logs.textContent = (logs.textContent + s + '\n').split('\n').slice(-8).join('\n'); return; } if (t === 'err') return oops(s); if (t === 'first') { fine(); if (!pic) wave(); else if (!n) { auto = performance.now() + 900; n++; at = performance.now(); v = +strong.value; } } if (t === 'wave') wave(); }, oops = s => { bad = s; note.textContent = s; note.className = 'scnote bad'; const q = /^(\d+)行目/.exec(s); box.mark(q ? +q[1] : 0); }, fine = () => { bad = ''; note.className = 'scnote'; note.textContent = pic ? '' : run.quiet ? '音がほとんど出ていません。onHit() の中で鳴らしているか、確かめてください。' : ''; };
  const wave = () => { const b = run.buf; if (!b) return; const im = new Image(); im.onload = () => { const g = cv.getContext('2d'); g.fillStyle = '#ffd94a'; g.fillRect(0, 0, cv.width, cv.height); g.drawImage(im, 180, 0, 600, 450 + 90); }; im.src = waveThumb(b); };
  const start = () => { clearTimeout(tm); logs.textContent = ''; logs.hidden = true; if (!run) run = pic ? new PicRun(cv, tell) : new SndRun(tell); note.className = 'scnote'; note.textContent = '準備しています…'; run.start(box.get(), sc); }, later = (ms = 700) => { clearTimeout(tm); tm = setTimeout(start, ms); };
  const change = () => { touched = true; sc.code = box.get(); dial(); later(); }, box = codeBox(sc.code, change);
  const dial = () => { const K = scKnobs(box.get()), sig = K.map(k => [k.line, k.name, k.lo, k.hi, k.label]).join(); if (sig === dial.sig) { K.forEach((k, i) => { const r = knobs.children[i]; if (r && document.activeElement !== r.querySelector('input')) { r.querySelector('input').value = k.v; r.querySelector('b').textContent = k.v; } }); return; } dial.sig = sig;
    knobs.replaceChildren(...K.map((k, i) => { const r = el('input', { type: 'range', min: k.lo, max: k.hi, step: k.step, value: k.v }), b = el('b', { textContent: k.v }); r.setAttribute('aria-label', k.label); r.oninput = () => { const q = scKnobs(box.get())[i]; if (!q) return; const v = +(+r.value).toFixed(3); b.textContent = v; touched = true; sc.code = scTurn(box.get(), q, v); box.put(sc.code); if ((pic || sc.live) && run.state === 'run' && !/^\s*const/.test(sc.code.split('\n')[q.line])) run.set(q.name, v); else later(pic ? 250 : 120); }; return el('label', { className: 'range' }, el('span', { textContent: k.label }), r, b); })); };
  const strong = el('input', { type: 'range', min: .1, max: 1, step: .05, value: .75 }); strong.setAttribute('aria-label', '反応の強さ'); const poke = el('button', { className: 'btn main poke' }, icon('play'), '反応させる'), down = e => { e?.preventDefault?.(); if (held) return; held = true; n++; at = performance.now(); v = Math.max(v, +strong.value); poke.classList.add('on'); if (!pic && run?.buf) { S.listen.played(); const t = S.ctx.currentTime + .005; if (sc.live) run.play(run.buf, { ctx: S.ctx, out, at: t, hit: +strong.value }); else { down.src?.stop(); const s = down.src = S.ctx.createBufferSource(); s.buffer = run.play(run.buf, { ctx: S.ctx, out, at: t, hit: +strong.value }); s.connect(out); s.start(t); } } }, up = () => { if (!held) return; held = false; poke.classList.remove('on'); if (sc.live) run?.close(out, false, .5); };
  poke.onpointerdown = e => { try { poke.setPointerCapture(e.pointerId); } catch (x) { } down(e); }; poke.onpointerup = poke.onpointercancel = up; poke.onkeydown = e => { if ((e.key === ' ' || e.key === 'Enter') && !e.repeat) down(e); }; poke.onkeyup = up; poke.onblur = up; poke.title = '押している間、反応しつづけます';
  const M = { x: .5, y: .5, down: false }; cv.className = 'sccv'; cv.onpointermove = e => { const r = cv.getBoundingClientRect(); M.x = clamp((e.clientX - r.left) / r.width); M.y = clamp((e.clientY - r.top) / r.height); }; cv.onpointerdown = () => { M.down = true; }; cv.onpointerup = cv.onpointerleave = () => { M.down = false; };
  const demo = el('select', {}, el('option', { value: '', textContent: '見本から選ぶ' }), ...D.map((d, i) => el('option', { value: i, textContent: d.name }))); demo.setAttribute('aria-label', '見本'); demo.onchange = () => { const d = D[demo.value]; demo.value = ''; if (!d) return; if (touched && !confirmSwap()) return; Object.assign(sc, { code: d.code, live: !!d.live, sec: d.sec || 2, thing: !!d.thing }); if (!named) nm.value = name = d.name; box.put(d.code); box.area.scrollTop = 0; touched = false; dial(); way(); start(); }; let sure = 0; const confirmSwap = () => { if (performance.now() - sure < 5000) return true; sure = performance.now(); say('いまのコードは消えます。よければ、もう一度、見本を選んでください。'); return false; };
  const nm = el('input', { type: 'text', maxLength: 14, value: name }); nm.setAttribute('aria-label', '名前'); nm.oninput = () => { named = true; name = nm.value.trim() || name; };
  const ways = el('div', { className: 'scway' }), way = () => { const opt = (xs, cur, fn, lab) => { const s = el('select', {}, ...xs.map(([k, t]) => el('option', { value: k, textContent: t, selected: String(k) === String(cur) }))); s.setAttribute('aria-label', lab); s.onchange = () => { touched = true; fn(s.value); }; return el('label', {}, el('span', { textContent: lab }), s); }; ways.replaceChildren(...(pic ? [opt([[0, '画面いっぱい'], [1, '物としてまん中に']], sc.thing ? 1 : 0, x => { sc.thing = x === '1'; }, '出し方')] : [opt([[0, '波形にして鳴らす'], [1, 'その場で鳴らしつづける']], sc.live ? 1 : 0, x => { sc.live = x === '1'; way(); start(); }, '鳴らし方'), sc.live ? null : opt([.5, 1, 1.5, 2, 3, 4, 6, 8].map(x => [x, x + '秒']), [.5, 1, 1.5, 2, 3, 4, 6, 8].reduce((a, b) => Math.abs(b - sc.sec) < Math.abs(a - sc.sec) ? b : a), x => { sc.sec = +x; start(); }, '作る長さ')].filter(Boolean)), el('p', { className: 'fine', textContent: pic ? '' : sc.live ? '反応の強さやセンサの値で、音が変わりつづけます。エフェクトは、絵にだけ掛かります。' : '反応1回ぶんの音を先に作ります。「ぽよん」などのエフェクトが、音にも掛かります。' })); };
  const guide = el('a', { className: 'scguide', href: SC_GUIDE, target: '_blank', rel: 'noopener', textContent: 'スクリプトの書き方' }), help = el('details', { className: 'schelp' }, el('summary', { textContent: '使える名前' }), el('dl', {}, ...SC_HELP[kind].flatMap(([k, t]) => [el('dt', { textContent: k }), el('dd', { textContent: t })])), el('p', { className: 'fine' }, pic ? 'p5.js 1.11.13（LGPL-2.1）を、手を加えずに使っています。' : 'Tone.js 15.1.22（MIT）を使っています。', el('a', { href: SC_LICENSE, target: '_blank', rel: 'noopener', textContent: '使用条件' })));
  const keep_ = async () => { // 残す：止め絵か録音を付けて、素材にする
    done = true; sc.code = box.get(); const q = scClean({ ...sc, kind }); if (!q) { done = false; return say('コードが長すぎます', true); } let head; if (pic) { let t = snap; if (!t) { const k = Math.min(1, 640 / cv.width); t = newCanvas(Math.max(1, Math.round(cv.width * k)), Math.max(1, Math.round(cv.height * k))); t.getContext('2d').drawImage(cv, 0, 0, t.width, t.height); } head = await new Promise(ok => t.toBlob(ok, 'image/png')); } else { for (let i = 0; i < 25 && !run?.buf && run?.state !== 'err'; i++) await sleep(100); head = scWav(run?.buf); }
    await scAllow(q.code); const blob = await scPack(head, q), x = await addScript({ sc: q, head }, name, m?.id, blob); set(x);
  }, d = openDialog('coding', el('div', { className: 'scleft' }, el('div', { className: 'scview' }, cv), el('div', { className: 'row' }, poke, el('label', { className: 'range' }, el('span', { textContent: '強さ' }), strong)), knobs, ways, help, guide), el('div', { className: 'scright' }, el('div', { className: 'row schead' }, nm, demo), box, note, logs, el('div', { className: 'row' }, el('button', { className: 'btn main', textContent: 'これでよし', onclick: e => { e.currentTarget.disabled = true; keep_(); } }), el('button', { className: 'btn', textContent: 'はじめから動かす', onclick: start }), el('button', { className: 'link', textContent: 'やめる', onclick: () => { done = true; d.close(); } }))));
  S.teaching = { quiet: true }; S.coding = { tick(now, dt, sens) { if (!run) return; const to = held || now < auto ? +strong.value : 0; v += (to - v) * Math.min(1, dt / (to > v ? .03 : .12)); if (v < .004) v = 0; const o = { power: v, amount: c.power ?? .6, speed: c.speed ?? .5, loud: 0, age: at ? (now - at) / 1000 : 0, sens }; if (pic) { if (run.state === 'run' && v > .3 && now - at > 350 && now - snapAt > 400) { snapAt = now; const k = Math.min(1, 640 / cv.width); snap ||= newCanvas(1, 1); snap.width = Math.max(1, Math.round(cv.width * k)); snap.height = Math.max(1, Math.round(cv.height * k)); snap.getContext('2d').drawImage(cv, 0, 0, snap.width, snap.height); } run.lap = scPace; run.pull(now, { ...o, count: n, mouse: M }); if (run.state === 'run' && !bad && run.n > 10) { const t = run.ms > 45 ? `重めです（1コマ${Math.round(run.ms)}ミリ秒）。数や大きさを減らすと、なめらかになります。` : ''; if (note.textContent !== t) note.textContent = t; } } else run.tick(now, o); } };
  d.onclose = () => { d.onclose = null; clearTimeout(tm); up(); S.coding = null; S.teaching = S0; const r = run; if (!done && touched) { S.coding = null; keep_().then(() => say(`「${name}」を残しました`)).finally(() => r?.end()); } else r?.end(); setTimeout(() => out.disconnect(), 3000); };
  way(); dial(); start(); return d;
}
function scWav(buf) { const sr = buf?.sampleRate || 44100, x = buf ? buf.getChannelData(0) : Float32Array.from({ length: 13230 }, (_, i) => Math.sin(i * .06) * .4 * (1 - i / 13230)), n = x.length, b = new DataView(new ArrayBuffer(44 + n * 2)), s = (o, t) => [...t].forEach((c, i) => b.setUint8(o + i, c.charCodeAt(0))); s(0, 'RIFF'); b.setUint32(4, 36 + n * 2, true); s(8, 'WAVEfmt '); b.setUint32(16, 16, true); b.setUint16(20, 1, true); b.setUint16(22, 1, true); b.setUint32(24, sr, true); b.setUint32(28, sr * 2, true); b.setUint16(32, 2, true); b.setUint16(34, 16, true); s(36, 'data'); b.setUint32(40, n * 2, true); for (let i = 0; i < n; i++) b.setInt16(44 + i * 2, clamp(x[i], -1, 1) * 32767, true); return new Blob([b.buffer], { type: 'audio/wav' }); }
function scriptRow(c, kind, set, row, b) { // 素材を選ぶ画面に足すボタン
  if (!hasScript()) return; const m = mat(c[kind]); if (m?.script) row.prepend(b('code', '「' + m.name + '」のコード', () => codeDialog(c, kind, set, m))); row.append(b('code', 'スクリプトを書く', () => codeDialog(c, kind, set)));
}
ICON.code = 'M8 6l-6 6 6 6M16 6l6 6-6 6M14 4l-4 16';
const SC_HELP = {
  pic: [['power', '反応の強さ（0〜1）。反応していないときは0'], ['onHit()', 'この名前で命令を作ると、反応した瞬間に1回動く'], ['hit', '反応した瞬間のコマだけ true'], ['age', '最後に反応してからの秒数'], ['count', '反応した回数'], ['sensor("touch")', '機器から届いた値。sensor("touch", 0, 1023) と書くと0〜1に直る'], ['amount・speed', 'カードの「つよさ」「はやさ」（0〜1）'], ['loud', 'このカードの音の、いまの大きさ（0〜1）'], ['let a = 50; // つまみ 0〜100 大きさ', '数字の行の後ろに、最小〜最大と名前を書くと、つまみになる'], ['clear()', '背景を透明にする。下の絵が見える']],
  snd: [['onHit()', '反応した瞬間に1回動く。ここで音を鳴らす'], ['update()', '1秒に60回動く。音を少しずつ変えるときに使う'], ['onEnd()', '反応が終わったときに動く（その場で鳴らすときだけ）'], ['power', '反応の強さ（0〜1）'], ['count', '反応した回数'], ['sensor("touch")', '機器から届いた値。sensor("touch", 0, 1023) と書くと0〜1に直る'], ['amount・speed', 'カードの「つよさ」「はやさ」（0〜1）'], ['Tone', 'Tone.js の命令。最後に .toDestination() を付けると聞こえる'], ['audio・out', 'Web Audio をそのまま使うとき。音は out へつなぐ'], ['let a = 50; // つまみ 0〜100 大きさ', '数字の行の後ろに、最小〜最大と名前を書くと、つまみになる']],
};

/* ===== works.js ===== */
// 作品の自動保存と一覧。ファイルを意識せずに、つくったものがそのまま残る
const partKey = new WeakMap(), keyFor = o => { let k = partKey.get(o); if (!k) partKey.set(o, k = uid() + uid().slice(1)); return k; }, setKey = (o, k) => (partKey.set(o, k), o);
const clipPart = c => ({ n: c.f.length, f: Float32Array.from(c.f.flatMap(a => Array.from(a))), bg: Float32Array.from(c.bg), peak: c.peak, tone: c.tone ? { p: c.tone.map(v => [...v]), level: c.tone.level } : null, wav: c.wav ? Int16Array.from(c.wav, v => clamp(v, -1, 1) * 32767) : null });
const clipFrom = p => { const w = p.f.length / p.n, o = { f: Array.from({ length: p.n }, (_, i) => p.f.slice(i * w, i * w + w)), bg: p.bg, peak: p.peak }; if (p.tone) { o.tone = p.tone.p; o.tone.level = p.tone.level; } if (p.wav) o.wav = Float32Array.from(p.wav, v => v / 32767); return o; };
function outline() { // いまの作品の組み立て（軽い）と、必要な部品の一覧
  const use = new Map(), ref = (o, make) => { const k = keyFor(o); use.set(k, () => make(o)); return k; }, shot = s => ref(s, s => s.jpg), clip = c => ref(c, clipPart);
  const doc = { v: 2, ...ownDoc(), ...extDoc(), intro: S.intro, bg: S.bg, noneWith: S.noneWith, cards: S.cards, trigs: S.trigs.map(t => t.kind === 'act' ? { ...t } : ({ id: t.id, kind: t.kind, name: t.name, thumb: t.thumb, shots: (t.shots || []).map(shot), clips: (t.clips || []).map(clip) })), noneObj: S.watch.none.map(shot), noneSnd: S.listen.noneClips.map(clip), floor: S.none.snd ? S.listen.floor0 ?? S.listen.floor : 0, toneNoise: [...S.listen.tones.noise],
    mats: S.mats.filter(m => m.blob).map(m => ({ id: m.id, name: m.name, kind: m.kind, video: !!m.video, key: ref(m, async m => ({ type: m.blob.type, buf: await m.blob.arrayBuffer() })) })), lost: S.lost || [] };
  for (const m of doc.lost) use.set(m.key, () => null); if (!S.none.obj) doc.noneObj = []; if (!S.none.snd) doc.noneSnd = []; return { doc, use };
}
function workThumb() { // 一覧に出す絵：背景の上に、カードの絵を並べる
  const c = newCanvas(240, 160), g = c.getContext('2d'), put = (m, x, y, w, h, cover) => { try { const k = (cover ? Math.max : Math.min)(w / m.w, h / m.h), W = m.w * k, H = m.h * k; g.save(); g.beginPath(); g.rect(x, y, w, h); g.clip(); g.drawImage(m.el, x + (w - W) / 2, y + (h - H) / 2, W, H); g.restore(); } catch (e) { g.restore(); } }; g.fillStyle = '#ffd94a'; g.fillRect(0, 0, 240, 160); const b = mat(bgNow('pic')); if (b?.el) put(b, 0, 0, 240, 160, true);
  const P = S.cards.map(x => mat(x.many && x.set?.length ? x.set[0].pic : x.pic)).filter(m => m?.el).slice(0, 4), n = P.length, w = n > 2 ? 104 : n > 1 ? 104 : 200; P.forEach((m, i) => put(m, n === 1 ? 20 : 12 + i % 2 * 112, n > 2 ? 10 + (i >> 1) * 72 : 20, w, n > 2 ? 68 : 120)); return c.toDataURL('image/jpeg', .75);
}
const W = { shelf: null, cur: null, busy: Promise.resolve(), stop: false, fail: null }; // cur: {id, name, rev, sig, written:Set, free}
const saveNote = (t, bad) => { const n = $('#saved'); if (n.textContent !== t) n.textContent = t; n.className = bad ? 'bad' : ''; };
const newName = async () => { const L = W.shelf ? await W.shelf.list().catch(() => []) : [], n = new Set(L.map(x => x.name)); let i = 1; while (n.has('作品' + i)) i++; return '作品' + i; };
const freshWork = async name => { W.cur?.free(); const id = uid() + uid().slice(1); W.cur = { id, name: name || await newName(), rev: 0, sig: '', written: new Set(), free: await holdWork(id) || (() => 0) }; $('#wname').value = W.cur.name; saveNote(''); };
function saveNow() { const p = W.busy.then(saveOnce); W.busy = p.catch(() => 0); return p; }
async function saveOnce() {
  const w = W.cur; if (!w || W.stop) return; const { doc, use } = outline(), sig = JSON.stringify(doc); if (sig === w.sig && w.name === w.saved) return true;
  if (!W.shelf) { W.fail = W.fail || Error('保存の場所を開けません'); return cantSave(W.fail); }
  try {
    saveNote('保存しています…'); const add = new Map(); for (const [k, make] of use) if (!w.written.has(k)) { const v = await make(); if (v) add.set(k, v); } if (W.cur !== w || W.stop) return;
    const meta = { id: w.id, name: w.name, at: Date.now(), thumb: workThumb() }, drop = [...w.written].filter(k => !use.has(k)), name = w.name, r = await W.shelf.write(meta, JSON.parse(sig), add, drop, w.rev);
    if (r === 'conflict') { // ほかのタブで書きかえられていた：上書きせず、別の作品として残す
      const id = uid() + uid().slice(1); w.free(); w.id = id; w.rev = 0; w.written = new Set(); w.sig = ''; w.name = name.replace(/（別のタブ）$/, '') + '（別のタブ）'; w.free = await holdWork(id) || (() => 0); $('#wname').value = w.name; say('同じ作品が別のタブで変わっていたので、こちらは「' + w.name + '」として残しました'); return saveOnce();
    }
    w.rev = r; w.sig = sig; w.saved = name; w.written = new Set(use.keys()); W.fail = null; saveNote('保存しました'); return true;
  } catch (e) { console.error(e); return cantSave(e); }
}
function cantSave(e) { // 黙って失わない：理由と、残す方法を出す
  const first = !W.fail || W.fail !== W.told; W.fail = e; saveNote('保存できていません', true); if (first) { W.told = e; say((e.name === 'QuotaExceededError' ? 'このPCの空きが足りず、保存できませんでした。使わない作品を消すか、' : 'このブラウザの中に保存できませんでした。') + '右上の「作品」から「ファイルに書き出す」で残してください。', true); } return false;
}
setInterval(() => { if (!W.cur || W.stop || S.loading) return; const { doc } = outline(), s = JSON.stringify(doc) + W.cur.name; if (s === W.last && s !== W.cur.sig + W.cur.saved && s !== W.tried) { W.tried = W.shelf ? '' : s; if (!W.saving) { W.saving = saveNow().then(ok => { if (!ok) W.tried = s; }).finally(() => { W.saving = null; }); } } W.last = s; }, 500);
const hurry = () => { if (W.cur && !W.stop && !S.loading) saveNow(); }; document.addEventListener('visibilitychange', () => { if (document.hidden) hurry(); }); window.addEventListener('pagehide', hurry);
window.addEventListener('beforeunload', e => { if (W.fail && W.cur && W.taken !== JSON.stringify(outline().doc) && JSON.stringify(outline().doc) !== W.cur.sig) { e.preventDefault(); e.returnValue = ''; } });

async function startWorks() { // はじめに：前回の続きを開く。なければ新しい作品
  try { W.shelf = await Shelf.open(); navigator.storage?.persist?.().catch(() => 0); } catch (e) { console.error(e); W.fail = e; }
  let bad = ''; const tell = () => bad && say(`前回の「${bad}」を開けませんでした。右上の「作品」の一覧に残してあります。`, true);
  if (W.shelf) for (const m of await W.shelf.list().catch(() => [])) { const r = await openWork(m.id, true); if (r === true) return tell(); if (r === null) bad = bad || m.name; }
  await blankWork(); tell();
}
function clearWork() { ownClear(); extClear(); S.open.stop(true); Object.assign(S.intro, newIntro()); S.players.forEach(p => p.stop()); S.cards = []; S.players.clear(); S.trigs = []; S.live.clear(); S.watch.reset(); S.watch.objects.slice().forEach(x => S.watch.remove(x.id)); S.listen.sounds = []; S.listen.tones.models.clear(); S.listen.tones.still = []; S.listen.tones.noise = new Map(); S.listen.noneClips = []; S.listen.none = null; S.watch.none = []; S.mats = S.mats.filter(m => m.sample); Object.assign(S.bg, newBg()); S.noneWith = {}; S.none = { obj: false, snd: false }; S.lost = []; }
async function blankWork(name, make = () => addCard({ pic: 'mochi', snd: 'po', move: 'poyon' })) { W.stop = true; clearWork(); await S.listen.setExtra([]); make(); await freshWork(name); W.cur.sig = JSON.stringify(outline().doc); W.cur.saved = W.cur.name; W.stop = false; render(); } // 何か変えるまでは、一覧に出さない
async function leaveWork() { const w = W.cur; if (!w) return true; return await saveNow() !== false || W.taken === JSON.stringify(outline().doc); } // 保存できないときも、ファイルに書き出してあれば離れてよい
async function openWork(id, quiet) {
  if (W.cur?.id === id) return true; const free = await holdWork(id); if (!free) { if (!quiet) say('この作品は、別のタブで開いています', true); return false; }
  const o = await W.shelf.read(id).catch(() => null); if (!o) { free(); return null; } W.stop = true; if (!quiet) say('開いています…');
  try {
    const { doc, parts, meta } = o, got = k => { const v = parts.get(k); if (v === undefined) throw Error('見本か素材が足りません'); return v; }, clip = k => setKey(clipFrom(got(k)), k); S.lost = doc.lost || [];
    await loadWork({ app: FILE_TAG, ...doc, mats: doc.mats.map(m => { const p = got(m.key); return { ...m, blob: new Blob([p.buf], { type: p.type }) }; }), trigs: doc.trigs.map(t => !t.shots ? t : ({ ...t, shots: t.shots.map(k => ({ jpg: got(k), key: k })), clips: t.clips.map(clip) })), noneObj: doc.noneObj.map(k => ({ jpg: got(k), key: k })), noneSnd: doc.noneSnd.map(clip) });
    W.cur?.free(); W.cur = { id, name: meta.name, saved: meta.name, rev: meta.rev, written: new Set(parts.keys()), free, sig: '' }; W.cur.sig = JSON.stringify(outline().doc); $('#wname').value = meta.name; saveNote('保存しました'); W.last = ''; W.stop = false; extOpened(); if (!quiet) say(`「${meta.name}」を開きました`); return true;
  } catch (e) { console.error(e); free(); W.cur?.free(); W.cur = null; if (quiet) return null; say('この作品は開けませんでした', true); await blankWork(); return false; }
}
$('#wname').onchange = e => { const v = e.target.value.trim(); if (!W.cur) return; if (!v) e.target.value = W.cur.name; else W.cur.name = v.slice(0, 20); }; $('#wname').onkeydown = e => { if (e.key === 'Enter') e.target.blur(); };
$('#works').onclick = () => worksDialog();
const whenOf = t => { const d = new Date(t), n = new Date(), hm = d.getHours() + ':' + String(d.getMinutes()).padStart(2, '0'), day = Math.round((new Date(n).setHours(0, 0, 0, 0) - new Date(t).setHours(0, 0, 0, 0)) / 864e5); return day === 0 ? '今日 ' + hm : day === 1 ? 'きのう ' + hm : (d.getMonth() + 1) + '月' + d.getDate() + '日'; };
async function worksDialog() {
  await leaveWork(); const L = W.shelf ? await W.shelf.list().catch(() => []) : [], held = await heldWorks(), again = () => worksDialog(), box = el('div', { className: 'grid works' }), act = (txt, fn) => { const b = el('button', { className: 'link', textContent: txt }); b.onclick = fn; return b; };
  box.append(el('button', { className: 'tile new', onclick: async () => { if (!await leaveWork()) return confirmLoss(); $('#dlg').close(); await blankWork(); $('#cards').scrollIntoView(); } }, el('span', { className: 'none', textContent: '＋' }), el('b', { textContent: '新しく作る' })));
  for (const m of L) {
    const mine = m.id === W.cur?.id, other = !mine && held.has(LOCK(m.id)), a = el('div', { className: 'work' + (mine ? ' sel' : '') }), show = () => {
      const open = el('button', { className: 'tile', disabled: other, onclick: async () => { if (!mine && !await leaveWork()) return confirmLoss(); $('#dlg').close(); await openWork(m.id); } }, el('img', { src: m.thumb, alt: '' }), el('b', { textContent: m.name }), el('small', { textContent: other ? '別のタブで開いています' : mine ? 'いま開いています' : whenOf(m.at) }));
      a.replaceChildren(open, el('div', { className: 'acts' }, other ? null : act('名前', () => { const i = el('input', { type: 'text', value: m.name, maxLength: 20 }); i.setAttribute('aria-label', '作品の名前'); let once = false; const ok = async () => { if (once) return; once = true; const v = i.value.trim(); if (v && v !== m.name) { if (mine) { W.cur.name = v; $('#wname').value = v; await saveNow(); } else await W.shelf.rename(m.id, v); } again(); }; i.onblur = ok; i.onkeydown = e => { if (e.key === 'Enter') { e.preventDefault(); ok(); } }; a.replaceChildren(el('img', { src: m.thumb, alt: '' }), i); i.focus(); i.select(); }),
        act('複製', async () => { try { const n = new Set(L.map(x => x.name)); let name = m.name + 'のコピー', k = 2; while (n.has(name)) name = m.name + 'のコピー' + k++; await W.shelf.copy(m.id, uid() + uid().slice(1), name); } catch (e) { cantSave(e); } again(); }),
        other ? null : act('消す', () => { const yes = el('button', { className: 'btn danger', textContent: '消す' }), no = el('button', { className: 'btn', textContent: 'やめる' }); no.onclick = show; yes.onclick = async () => { if (mine) { W.stop = true; await W.busy; } const f = mine ? null : await holdWork(m.id); if (!mine && !f) return again(); await W.shelf.remove(m.id); f?.(); if (mine) await blankWork(); again(); }; a.replaceChildren(el('p', { textContent: `「${m.name}」を消しますか？ 元には戻せません。` }), el('div', { className: 'row' }, yes, no)); no.focus(); })));
    }; show(); box.append(a);
  }
  openDialog('pick shelf', el('h2', { textContent: '作品' }), box, el('p', { className: 'fine', textContent: W.shelf ? '作品は、このブラウザの中に自動で保存されます。同じPCとブラウザを使う人にも見えます。閲覧データを消したり、プライベートウィンドウを閉じたりすると消えます。' : 'このブラウザの中には保存できません。ファイルに書き出して残してください。' }), el('div', { className: 'row fine' }, el('span', { textContent: '別のPCへ移すとき・控えを取るとき：' }), act('ファイルに書き出す', download), act('ファイルから読み込む', () => $('#openf').click())), EXTRA ? el('div', { className: 'row fine' }, el('span', { textContent: 'センサや機器を使った作品をつくるとき：' }), act('拡張機能', () => extDialog())) : '', await oldSimRow(again) || '');
}
async function importWork(f) { // これまでの作品ファイルも読める。いまの作品はそのまま残り、新しい作品として加わる
  const o = JSON.parse(await f.text()); if (o.app !== FILE_TAG && o.app !== EXT_TAG) throw Error('このアプリの作品ファイルではありません'); if (!await leaveWork() && !confirmLoss()) return false; W.stop = true;
  try { S.lost = []; await loadWork(o); await freshWork((o.name || f.name.replace(/\.json$/i, '')).slice(0, 20)); W.stop = false; extOpened(); await saveNow(); return true; } catch (e) { await blankWork(); throw e; }
}
const confirmLoss = () => { say('いまの作品がまだ保存できていません。先に「ファイルに書き出す」で残してください。', true); return false; };
// 読み込みが終わるまでは、始めるボタンを押せないようにしておく
$('#go').disabled = $('#goless').disabled = false; $('#startNote').textContent = '映像と音はこのPCの中だけで使い、どこにも送りません。';

/* ---------- 試作ページだけの入口：1つ押すと、見本の作品を開いて、スマホをつなぐ画面まで進む ---------- */
{
  const b = el('button', { className: 'btn', id: 'gophone', textContent: '見本で試す（スマホが震えて光る）' }), g = $('#goless'), same = () => b.disabled = g.disabled; b.style.cssText = 'display:block;margin:14px auto'; g.before(b); same(); new MutationObserver(same).observe(g, { attributes: true });
  b.onclick = async () => { g.click(); for (let i = 0; i < 200 && (!S.ctx || !W.cur); i++) await sleep(50); await demoWork(DEMOS.find(x => x[0] === 'スマホが震えて光る')); await sleep(200); openPhone(); };
}
