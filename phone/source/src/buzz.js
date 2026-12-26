// スマホの側：パソコンから届いた「振動の強さ」と「画面の色」を出す
//   ブラウザの振動は、入り切りと長さしか選べず、強さは変えられない。入れる長さと休む長さの割合で、強弱に見せる
//   Chromeでは、鳴っている途中で頼み直すと、いったん止まってから鳴り直す（vibration_controller.cc）。そこで、1つ鳴り終わるたびに、そのときの強さで次の1つを頼む。強さは段にせず、少しずつ変わる
//   止め忘れを防ぐ：パソコンから0.5秒届かなければ、自分で止める。続けて鳴らすときも、1回に頼むのは5秒まで
const BUZZ_WAYS = [ // x：強さ 0〜1 → [入れる長さ, 休む長さ]（ミリ秒）。休みが0なら、切れ目なく鳴らす
  { name: 'つづけて鳴らす', note: '切れ目なし。強さは変わりません', at: () => [0, 0] },
  { name: '強いときはつづけて、弱いときはすき間', note: 'なめらかさと強弱の中間', at: x => x > .72 ? [0, 0] : [30 + 20 * x, 5 + 20 * (1 - x / .72)] },
  { name: 'とても細かく刻む', note: '1回が0.02秒より短い', at: x => x > .86 ? [0, 0] : [5 + 10 * x, 3 + 8 * (1 - x / .86)] },
  { name: 'つぶの間かくで変える', note: '弱いとぽつぽつ、強いとつながる', at: x => x > .93 ? [0, 0] : [24, 10 + 150 * (1 - x / .93) ** 1.6] }], BUZZ_LONG = 5000, buzzWay = n => BUZZ_WAYS[n - 1] ? n : 2;
class Buzz { // vib(ミリ秒)：鳴らす。0で止める
  constructor(vib, now = () => performance.now(), later = (f, ms) => setTimeout(f, ms), drop = id => clearTimeout(id)) { Object.assign(this, { vib, now, later, drop }); this.way = 2; this.want = 0; this.x = 0; this.at = now(); this.heard = -1e9; this.till = 0; this.long = false; this.job = null; this.demo = null; this.slip = 0; }
  set(v) { this.want = v > .005 ? Math.min(1, v) : 0; this.heard = this.now(); if (!this.demo) this.step(); }
  pick(n) { this.way = buzzWay(n); if (this.long) this.end(); this.step(); }
  try(n, done) { this.halt(); this.pick(n); this.demo = { at: this.now(), done }; this.step(); } // 見本：4秒で、弱→強→弱
  get aim() { const D = this.demo, t = this.now(); if (D) { const u = (t - D.at) / 4000; if (u >= 1) { this.demo = null; this.want = 0; D.done?.(); return 0; } return .08 + .92 * Math.sin(Math.PI * u) ** 1.2; } if (this.want && t - this.heard > 500) { this.want = 0; this.halt(); } return this.want; }
  step() { // 30ミリ秒ごとと、値が届いたとき
    const a = this.aim, t = this.now(), dt = Math.min(100, t - this.at); this.at = t; if (!this.x && a) this.x = a / 2; this.x += Math.max(-dt / 200, Math.min(dt / 60, a - this.x)); if (this.x < .02 && !a) { this.x = 0; if (this.long || this.job) this.end(); return; } // 強くなるのは0.06秒、弱くなるのは0.2秒かけて。一瞬だけ0になっても切れない
    if (this.long) { if (!BUZZ_WAYS[this.way - 1].at(Math.min(1, this.x + .08))[1] && this.till - t > 300) return; this.long = false; } // 境目で行き来しないよう、少し下がるまでは続けて鳴らす
    if (!this.job) this.go();
  }
  go() { // 1つ鳴らして、鳴り終わったら次を頼む
    this.job = null; if (this.x <= 0) return; let [on, off] = BUZZ_WAYS[this.way - 1].at(this.x); on = Math.round(on); off = Math.round(off); if (!off) { this.long = true; this.till = this.now() + BUZZ_LONG; this.vib(BUZZ_LONG); return; } const due = this.now() + on + off; this.vib(on); this.job = this.later(() => { this.slip = Math.max(0, Math.min(12, this.slip + (this.now() - due) * .2)); this.job = null; this.step(); }, Math.max(on + 1, on + off - this.slip)); // slip：時計の遅れ。いつも遅れるぶん、早めに頼む
  }
  end() { if (this.job) this.drop(this.job); this.job = null; this.long = false; this.vib(0); }
  halt() { this.demo = null; this.want = this.x = 0; if (this.long || this.job) this.end(); } // すぐ止める
  stop() { this.halt(); }
}
const readOut = s => { const m = /^=(\d+) b(\d+)(?:\/(\d+))?(?: c([0-9a-f]{6})\.(\d+))?$/.exec(s); return m && { n: +m[1], buzz: Math.min(1, m[2] / 100), way: +m[3] || 0, col: m[4] ? '#' + m[4] : null, part: Math.min(1, (m[5] || 0) / 100) }; }; // 「=12 b40/2 cff8800.100」：番号、振動の強さと震え方（0はスマホで選んだもの）、色と光る高さ
const glowOf = o => !o?.col || o.col === '#000000' || !o.part ? '#000' : o.part >= 1 ? o.col : `linear-gradient(to top,${o.col} ${Math.round(100 * o.part)}%,#000 ${Math.min(100, Math.round(100 * o.part) + 6)}%)`;
