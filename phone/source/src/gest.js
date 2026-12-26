// 定番の指の操作を、スマホの側で見分ける：上下左右のスワイプ、タップ、ダブルタップ、長押し、ピンチ（広げる・縮める）
//   指の動きを間引かずに見られ、2本めの指も分かるので、パソコンへ送ってから見分けるより早くて確か。覚えさせる手順は要らない
//   向きと長さは、画面に見えている向きと、ブラウザの長さ（CSSのpx。およそ63で1cm）で見る。スマホを横にして画面が回れば、上もいっしょに回る
//   ・スワイプ：指を離すのを待たず、速く NEAR だけ動いた所で決める。1回さわる間に1回だけ。遅く動かしたとき、少し動かしてから速めたとき（なぞる動き）は、数えない
//   ・タップ：離したとき。ダブルタップを使う作品でだけ、2回めが来ないと分かるまで（GAP）待つ
//   ・長押し：HOLD だけ動かさずにさわったら始まり、離すまで続く　・ピンチ：指の間が変わったら始まり、離すか、逆へ動かすまで続く。強さは、広げた（縮めた）長さ
const GEST = { NEAR: 40, FAST: .65, NEAR_UP: 22, SHORT: 500, SIDE: 1.5, LATE: 350, SLOP: 14, HOLD: 500, GAP: 260, SPREAD: 26, RATE: 1.14, FULL: 230 };
class Gest { // tell(種類, 段階, 強さ)　段階：hit 一瞬、on 始まり、up 続いている、off 終わり　強さ：0〜100
  constructor(tell) { this.tell = tell; this.F = new Map(); this.dbl = false; this.wait = null; this.live = null; this.reset(); }
  reset() { this.dirty = null; this.mode = ''; this.trail = []; this.start = null; this.gone = 0; } // mode：'' まだ決まらない／two 2本／done もう決まった・数えない
  down(id, x, y, t) {
    this.tick(t); const n = this.F.size; this.F.set(id, { x, y }); if (!n) { this.reset(); this.start = { x, y, t }; this.trail = [{ x, y, t }]; this.second = !!this.wait && Math.hypot(x - this.wait.x, y - this.wait.y) < 70; if (this.second) this.wait.at = Infinity; return; } // second：ダブルタップの2回めかもしれない
    if (n === 1) { this.end(); if (this.mode === '' ) { this.mode = 'two'; this.base = this.span(); } else this.mode = 'done'; } else if (n >= 2 && this.mode === 'two') { this.end(); this.base = this.span(); }
  }
  span() { const [a, b] = [...this.F.values()]; return Math.hypot(a.x - b.x, a.y - b.y); }
  move(id, x, y, t) {
    const f = this.F.get(id); if (!f) return; f.x = x; f.y = y; if (this.mode === 'two') { f.new = true; this.dirty ??= t; if ([...this.F.values()].every(q => q.new)) this.pinch(); return; } if (this.mode !== '' || this.F.size !== 1) return; const S = this.start, T = this.trail; T.push({ x, y, t }); while (T.length > 2 && t - T[1].t > 90) T.shift();
    const far = Math.hypot(x - S.x, y - S.y); if (!this.gone && far > GEST.SLOP) this.gone = t; this.swipe(x, y, t, GEST.NEAR);
  }
  swipe(x, y, t, near, lift) { // 始めからのずれと、直前の動きが、同じ向きにそろっているか
    const S = this.start, a = this.trail[0], X = x - S.x, Y = y - S.y, dt = t - a.t, h = Math.abs(X) > Math.abs(Y), m = h ? X : Y, o = h ? Y : X; if (Math.abs(m) < near || Math.abs(m) < GEST.SIDE * Math.abs(o) || dt < 8) return false;
    if (!lift && this.gone && t - this.gone > GEST.LATE) { this.mode = 'done'; return false; } const v = (h ? x - a.x : y - a.y) / dt * Math.sign(m); if (lift ? t - S.t > GEST.SHORT : v < GEST.FAST) return false;
    this.mode = 'done'; this.flush(); this.tell(h ? m > 0 ? 'right' : 'left' : m > 0 ? 'down' : 'up', 'hit', Math.round(100 * Math.min(1, .45 + .55 * Math.max(0, v - GEST.FAST) / 1.6))); return true;
  }
  pinch() { // 2本の知らせは1本ずつ届く。そろうか、少し待ってから（tick）見る。片方だけ新しいまま見ると、2本で同じ向きに動かしたときに、間が変わったように見える
    for (const f of this.F.values()) f.new = false; this.dirty = null; const d = this.span(), B = this.base, L = this.live?.k; if (L) { const open = L === 'open'; this.top = open ? Math.max(this.top, d) : Math.min(this.top, d); if (open ? this.top - d > GEST.SPREAD && this.top / d > GEST.RATE : d - this.top > GEST.SPREAD && d / this.top > GEST.RATE) { const top = this.top; this.end(); this.base = top; return this.pinch(); } return this.live.s = this.size(d); }
    const k = d - B > GEST.SPREAD && d > B * GEST.RATE ? 'open' : B - d > GEST.SPREAD && B > d * GEST.RATE ? 'close' : null; if (!k) return; this.top = d; this.flush(); this.begin(k, this.size(d));
  }
  size(d) { return Math.round(100 * Math.min(1, .3 + .7 * Math.abs(d - this.base) / GEST.FULL)); }
  begin(k, s) { this.live = { k, s }; this.tell(k, 'on', s); }
  end() { if (!this.live) return; const { k } = this.live; this.live = null; this.tell(k, 'off', 0); }
  up(id, t) {
    if (!this.F.has(id)) return; this.tick(t); const f = this.F.get(id); if (this.dirty != null && this.mode === 'two') this.pinch(); this.F.delete(id); this.end(); if (this.F.size) { this.mode = 'done'; return; } if (this.mode !== '') return this.reset();
    const S = this.start; if (Math.hypot(f.x - S.x, f.y - S.y) <= GEST.SLOP && !this.gone) this.tap(f, t); else { this.swipe(f.x, f.y, t, GEST.NEAR_UP, true); this.flush(); } this.reset(); // 短いとき、ゆっくりめのときは、離したところで、始めからのずれで決める（SHORT より長くさわっていたら数えない）
  }
  tap(f, t) { if (!this.dbl) return this.tell('tap', 'hit', 100); if (this.wait && this.second) { this.wait = null; return this.tell('dbl', 'hit', 100); } this.flush(); this.wait = { x: f.x, y: f.y, at: t + GEST.GAP }; }
  flush() { if (this.wait) { this.wait = null; this.tell('tap', 'hit', 100); } } // 待っていた1回めを、ふつうのタップとして出す
  tick(t) { if (this.dirty != null && this.mode === 'two' && t - this.dirty >= 12) this.pinch(); if (this.wait && t >= this.wait.at) this.flush(); if (this.F.size === 1 && this.mode === '' && !this.gone && t - this.start.t >= GEST.HOLD) { this.mode = 'done'; this.flush(); this.begin('hold', 100); } }
  cancel() { this.F.clear(); this.end(); this.flush(); this.reset(); } // 電話、戻る操作、画面が消えたなど。さわっていた分は数えない
  set(dbl) { this.dbl = dbl; if (!dbl) this.flush(); }
}
