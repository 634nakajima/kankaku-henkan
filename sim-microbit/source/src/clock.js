// 模擬の時計。シミュレータの中の「待つ」「いま何ミリ秒」を、ぜんぶこの時計で動かす。画面が重くても、ボードの中の時間は狂わない
class Clock {
  constructor() { this.T = 0; this.q = []; this.id = 0; this.cpu = 0; this.stir = false; const C = this; this.Date = class extends Date { static now() { C.cpu += .01; return 1.7e12 + C.T + C.cpu; } }; this.perf = { now: () => C.T + C.cpu }; }
  at(fn, t, every = 0, args = []) { const o = { id: ++this.id, t, fn, every, args }; let i = this.q.length; while (i && this.q[i - 1].t > t) i--; this.q.splice(i, 0, o); return o.id; }
  // V2 の「休む」は、4ミリ秒おきの見回りで目を覚ます（codal の SCHEDULER_TICK_PERIOD_US = 4000）
  tick(ms) { return ms > 0 ? Math.ceil((Math.floor(this.T + this.cpu) + ms) / 4 - 1e-9) * 4 : this.T; }
  set = (fn, ms = 0, ...a) => this.at(fn, this.tick(+ms || 0), 0, a);
  every = (fn, ms = 0, ...a) => { ms = Math.max(1, +ms || 0); return this.at(fn, this.T + ms, ms, a); };
  clear = id => { const i = this.q.findIndex(o => o.id === id); if (i >= 0) this.q.splice(i, 1); };
  wipe() { this.q.length = 0; this.cpu = 0; }
  fire() { let n = 0; while (this.q.length && this.q[0].t <= this.T && n++ < 500) { const o = this.q.shift(); if (o.every) { o.t += o.every; let i = this.q.length; while (i && this.q[i - 1].t > o.t) i--; this.q.splice(i, 0, o); } this.stir = true; o.fn(...o.args); } }
}
const clock = new Clock();
