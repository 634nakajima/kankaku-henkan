/* スマホだけが震えているときの番人：モーターの番人（4秒ごとに1.1秒の休み）より、短い間隔で確かめる */
//   振りつづける間は「1.2秒ふるえる → 短く休んで、まだ振っているかを見る」をくり返す。手を止めれば、長くて2秒ほどで震えも止まる。まだ振っていると分かったら、休みはそこで終わる
//   soft：いま震えているのがスマホだけか　sure：最後に手の動きを確かめた時刻
const PHONE_PACE = { settle: .45, after: 1.2, gap: 1.15 }, MOTOR_PACE = { settle: SETTLE, after: GAP_AFTER, gap: GAP };
Guard.prototype.look = function (t, level, M, on, soft, sure = -1e9) {
  const dt = this.last === null ? 0 : clamp(t - this.last, 0, .2); this.last = t; if (level > .03) { // スマホの震えは0.2秒かけて弱まるので、落ち着くのを待つ時間に入れてある
    this.at = t; this.soft = !!soft; } const P = this.soft ? PHONE_PACE : MOTOR_PACE; this.shaky = t - this.at < P.settle; this.blind = this.shaky && !M?.safe; this.deaf = t - this.at < P.settle && !M?.hitSafe;
  if (this.soft && t < this.gap && sure > this.at) this.gap = t; if (on) this.busy += dt; else if (t > this.gap) this.busy = 0; if (this.busy > P.after) { this.busy = 0; this.gap = t + P.gap; } return this.blind;
};
