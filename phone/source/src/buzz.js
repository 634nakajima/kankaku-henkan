// スマホの側：パソコンから届いた「1回の震え」と「画面の色」を出す
//   ブラウザの振動は、入り切りと長さしか選べず、強さは変えられない。続けて鳴らして止める形は、先生のAndroidでは長引いて感じられた。そこで、反応の始まりに、決まった長さを1回だけ頼む（2026-12-26）
//   長さを先に渡すので、止める合図の遅れや抜けは関係しない。長い予約も残らない。途中で切れたときと、画面が隠れたときだけ、vibrate(0) で止める
const HIT_MAX = 2000;
class Buzz { // vib(ミリ秒)：鳴らす。0で止める
  constructor(vib, now = () => performance.now()) { this.vib = vib; this.now = now; this.till = 0; this.id = 0; }
  get on() { return this.now() < this.till; }
  hit(ms, id) { if (!id || id === this.id) return; this.id = id; ms = Math.min(HIT_MAX, ms); if (!ms) return this.stop(); this.till = this.now() + ms; this.vib(ms); } // 同じ番号は、念のための送り直し
  stop() { if (this.on) { this.till = 0; this.vib(0); } }
}
const readOut = s => { const m = /^=(\d+) b(\d+)(?:\.(\d+))?(?: c([0-9a-f]{6})\.(\d+))?$/.exec(s); return m && { n: +m[1], ms: +m[2], hit: +m[3] || 0, col: m[4] ? '#' + m[4] : null, part: Math.min(1, (m[5] || 0) / 100) }; }; // 「=12 b200.7 cff8800.100」：番号、震える長さ（ミリ秒）と何回目か、色と光る高さ
const glowOf = o => !o?.col || o.col === '#000000' || !o.part ? '#000' : o.part >= 1 ? o.col : `linear-gradient(to top,${o.col} ${Math.round(100 * o.part)}%,#000 ${Math.min(100, Math.round(100 * o.part) + 6)}%)`;
