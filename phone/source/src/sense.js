// スマホのセンサの値を、micro:bit と同じ単位と向きの行にする
//   加速度　1000 で 1g。画面を上にして平らに置くと paz が -1000、右を下げると pax が +、上の端を持ち上げると pay が -
//   iPhone と Android は、加速度の符号が反対に届く。機種の名前だけに頼らず、別に届く「傾きの角度」と見比べて決める
const GRAV = 9.80665, RAD = Math.PI / 180, num = v => typeof v === 'number' && isFinite(v);
const upOf = (beta, gamma) => { const b = beta * RAD, g = gamma * RAD; return [-Math.cos(b) * Math.sin(g), Math.sin(b), Math.cos(b) * Math.cos(g)]; }; // 角度から分かる「上」の向き（右、画面の上、手前）
const isApple = (n = globalThis.navigator) => /iPhone|iPad|iPod/.test(n?.userAgent || '') || /Mac/.test(n?.platform || '') && n?.maxTouchPoints > 1;
class Sense {
  constructor(apple) { this.sign = apple ? 1 : -1; this.first = this.sign; this.vote = 0; this.seen = 0; this.a = this.g = null; this.up = null; this.fingers = new Map(); this.main = null; this.tap = false; this.v = 0; this.last = null; this.send = { move: true, turn: true, touch: true }; }
  orient(beta, gamma) { if (num(beta) && num(gamma)) this.up = upOf(beta, gamma); }
  motion(a, r) { // a：重力こみの加速度（m/s²）　r：回る速さ（度/秒）
    this.a = a && num(a.x) && num(a.y) && num(a.z) ? [a.x, a.y, a.z] : null; this.g = r && num(r.alpha) && num(r.beta) && num(r.gamma) ? [r.alpha, r.beta, r.gamma] : null; const A = this.a, U = this.up;
    if (A && U && Math.abs(Math.hypot(...A) - GRAV) < 1.2) { const d = (A[0] * U[0] + A[1] * U[1] + A[2] * U[2]) / GRAV; if (Math.abs(d) > .85) { this.seen++; this.vote = Math.max(-25, Math.min(25, this.vote - Math.sign(d))); if (Math.abs(this.vote) >= 12) this.sign = Math.sign(this.vote); } } // 動かしていないときだけ見比べる。静止した値が「上」と同じ向きなら、符号を返す
  }
  /* さわる。x, y は画面の中の位置（0〜1、左上が0）。angle は画面の回り具合。値は、スマホを縦に持ったときの向きにそろえる */
  static place(x, y, angle = 0) { let X = x * 2 - 1, Y = 1 - y * 2; const q = ((angle % 360) + 360) % 360; if (q === 90) [X, Y] = [Y, -X]; else if (q === 180) [X, Y] = [-X, -Y]; else if (q === 270) [X, Y] = [-Y, X]; const c = v => Math.round(Math.max(-1, Math.min(1, v)) * 1000); return [c(X), c(Y)]; }
  touch(id, x, y, t, angle) { const p = Sense.place(x, y, angle); if (!this.fingers.has(id)) this.tap = true; this.fingers.set(id, p); if (this.main === null || !this.fingers.has(this.main)) { this.main = id; this.last = null; } if (id === this.main) { if (this.last && t > this.last.t) { const dt = t - this.last.t, s = Math.hypot(p[0] - this.last.p[0], p[1] - this.last.p[1]) / 2 / dt * 1000, k = 1 - Math.exp(-dt / 40); this.v += (s - this.v) * k; } if (!this.last || t > this.last.t) this.last = { p, t }; } }
  lift(id) { this.fingers.delete(id); if (id === this.main) { this.main = this.fingers.keys().next().value ?? null; this.last = null; this.v = 0; } }
  liftAll() { this.fingers.clear(); this.main = null; this.last = null; this.v = 0; }
  row(t) { // いまの値を1行に。離したあとでも、前の行のあとに触れていたら1回は「さわった」を送る（短いタップを落とさない）
    const o = [], r = Math.round, z = v => r(v) || 0; if (this.send.move && this.a) { const k = this.sign * 1000 / GRAV; o.push(['pax', z(this.a[0] * k)], ['pay', z(this.a[1] * k)], ['paz', z(this.a[2] * k)]); } if (this.send.turn && this.g) o.push(['pgx', z(this.g[0])], ['pgy', z(this.g[1])], ['pgz', z(this.g[2])]);
    if (this.send.touch) { if (this.last && t - this.last.t > 60) this.v *= .6; const on = this.fingers.size, p = this.main !== null && this.fingers.get(this.main) || [0, 0]; o.push(['pt', on || this.tap ? 1 : 0], ['pn', on || (this.tap ? 1 : 0)], ['px', p[0]], ['py', p[1]], ['pv', r(Math.min(this.v, 20000))]); this.tap = false; } return o.map(([k, v]) => k + ':' + v).join(',');
  }
}
