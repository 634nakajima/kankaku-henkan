// スマホの側：パソコンから届いた「震えるか」と「画面の色」を出す
//   ブラウザの振動は、入り切りと長さしか選べず、強さは変えられない。細かい入り切りで強弱に見せるのは、先生のAndroidでは途切れて感じられたので、やめた（2026-12-26）。反応の間、続けて鳴らす
//   Chromeでは、鳴っている途中で頼み直すと、いったん止まってから鳴り直す（vibration_controller.cc）。だから、頼むのは鳴らし始めと、10秒（頼める上限）ごとだけにする
//   止め忘れを防ぐ：パソコンから0.5秒届かなければ、自分で止める。画面が隠れたときと、切れたときも止める
const BUZZ_LONG = 10000;
class Buzz { // vib(ミリ秒)：鳴らす。0で止める
  constructor(vib, now = () => performance.now()) { this.vib = vib; this.now = now; this.want = this.on = false; this.heard = -1e9; this.till = 0; }
  set(v) { this.want = v > 0; this.heard = this.now(); this.step(); }
  step() { // 30ミリ秒ごとと、値が届いたとき
    const t = this.now(); if (this.want && t - this.heard > 500) this.want = false; if (!this.want) { if (this.on) { this.on = false; this.vib(0); } return; }
    if (!this.on || this.till - t < 60) { this.on = true; this.till = t + BUZZ_LONG; this.vib(BUZZ_LONG); }
  }
  stop() { this.want = false; this.step(); }
}
const readOut = s => { const m = /^=(\d+) b(\d+)(?:\/\d+)?(?: c([0-9a-f]{6})\.(\d+))?$/.exec(s); return m && { n: +m[1], buzz: +m[2] > 0, col: m[3] ? '#' + m[3] : null, part: Math.min(1, (m[4] || 0) / 100) }; }; // 「=12 b100 cff8800.100」：番号、震えるか、色と光る高さ
const glowOf = o => !o?.col || o.col === '#000000' || !o.part ? '#000' : o.part >= 1 ? o.col : `linear-gradient(to top,${o.col} ${Math.round(100 * o.part)}%,#000 ${Math.min(100, Math.round(100 * o.part) + 6)}%)`;
