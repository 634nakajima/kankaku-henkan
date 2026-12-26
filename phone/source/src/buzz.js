// スマホの側：パソコンから届いた「振動の強さ」と「画面の色」を出す
//   ブラウザの振動は、長さと間隔しか選べない。短い入り切りをくり返し、入っている割合（duty）で強弱をつける。10段階
//   止め忘れを防ぐ：1回に頼む長さは1秒まで。パソコンから0.5秒届かなければ、自分で止める
const BUZZ_GAP = 30, buzzStep = v => v > .005 ? Math.min(10, Math.max(1, Math.ceil(v * 10 - 1e-6))) : 0;
function buzzPattern(q, gap = BUZZ_GAP, ms = 1000) { // q：1〜10 → [入, 切, 入, 切, …]
  const on = Math.max(6, Math.round(gap * (.2 + .08 * q))), off = gap - on; if (q >= 10 || off < 4) return [ms]; const n = Math.min(49, Math.max(1, Math.floor(ms / gap))); return Array.from({ length: 2 * n }, (_, i) => i % 2 ? off : on);
}
class Buzz {
  constructor(vib, now = () => performance.now()) { this.vib = vib; this.now = now; this.q = 0; this.want = 0; this.gap = this.g = BUZZ_GAP; this.at = -1e9; this.till = 0; this.heard = 0; this.ok = true; }
  set(v, gap) { this.want = buzzStep(v); if (gap) this.gap = Math.max(12, Math.min(120, gap)); this.heard = this.now(); this.step(); }
  step() { // 30ミリ秒ごとと、値が届いたとき
    const t = this.now(); if (this.want && t - this.heard > 500) this.want = 0; if (!this.want) { if (this.q) { this.q = 0; this.till = 0; this.vib(0); } return; }
    if (this.want === this.q && this.gap === this.g && this.till - t > 150) return; if (t - this.at < this.gap) return; // 入り切りの途中で切りかえると、弱い震えが強く感じられる。1回ぶんは待つ
    const p = buzzPattern(this.want, this.gap); this.q = this.want; this.g = this.gap; this.at = t; this.till = t + p.reduce((a, b) => a + b, 0); this.ok = this.vib(p) !== false;
  }
  stop() { this.want = 0; this.step(); }
}
const readOut = s => { const m = /^=(\d+) b(\d+)(?:\/(\d+))?(?: c([0-9a-f]{6})\.(\d+))?$/.exec(s); return m && { n: +m[1], buzz: Math.min(1, m[2] / 100), gap: +m[3] || 0, col: m[4] ? '#' + m[4] : null, part: Math.min(1, (m[5] || 0) / 100) }; }; // 「=12 b40/30 cff8800.100」：番号、振動の強さと細かさ、色と光る高さ
const glowOf = o => !o?.col || o.col === '#000000' || !o.part ? '#000' : o.part >= 1 ? o.col : `linear-gradient(to top,${o.col} ${Math.round(100 * o.part)}%,#000 ${Math.min(100, Math.round(100 * o.part) + 6)}%)`;
