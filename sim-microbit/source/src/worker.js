// 別の作業場（Worker）で、実物と同じ速さで動かす。画面が重くても、ボードの時計は止まらない
const B = new Board(SIM); let going = false, busy = false, speed = 1, used = 0, seen = 0, last = 0, told = 0, mute = false; const ch = new MessageChannel(), drops = []; ch.port1.onmessage = () => drops.shift()?.(); const settle = () => new Promise(r => { drops.push(r); ch.port2.postMessage(0); }); // 約束（Promise）の続きが全部終わるまで待つ
B.onTx = (u, baud) => postMessage({ tx: u, baud }); B.onError = e => postMessage({ crash: e });
// 時計合わせ：Worker の setTimeout は、パソコンによっては0.2秒おきにしか来ない。画面の描き替え、主画面からの合図、届いた文字のどれでも進める
async function step() {
  if (busy) return; busy = true; try { const now = performance.now(); let n = Math.floor(now - last); if (n > 0) { const m = Math.min(n, 300); last += n; for (let i = 0; i < m; i++) { clock.stir = false; const t = performance.now(); B.tick(); used += performance.now() - t; if (clock.stir) { const t = performance.now(); await settle(); used += Math.min(1, performance.now() - t); } } seen += n; speed += (m / n - speed) * Math.min(1, n / 500); }
    if (now - told > 15) { told = now; const r = B.report(); r.speed = speed; r.busy = seen > 200 ? used / seen : 0; if (seen > 1000) { used /= 2; seen /= 2; } postMessage({ now: r }); } } finally { busy = false; }
}
const byTime = () => { step(); setTimeout(byTime, 4); }, byFrame = () => { step(); requestAnimationFrame(byFrame); };
onmessage = ({ data: d }) => {
  if (d.tick) { if (going) step(); return; }
  if (d.load) { B.load(d.load); if (!going) { going = true; last = performance.now(); byTime(); if (typeof requestAnimationFrame === 'function') byFrame(); } }
  if (d.boot !== undefined) B.boot(d.boot); if (d.power !== undefined) { B.off = !d.power; if (B.off) B.stop(); else B.boot(300); } if (d.rx) { step(); if (!B.off) B.type(d.rx); }
  if (d.sensor) { const s = B.sensors[d.sensor.i]; if (d.sensor.kind !== undefined) s.kind = d.sensor.kind; if (d.sensor.hand) Object.assign(s.hand, d.sensor.hand); }
  if (d.out) Object.assign(B.outs[d.out.i], d.out.set); if (d.body) { if (d.body.tilt) Object.assign(B.imu.tilt, d.body.tilt); if (d.body.jolt !== undefined) B.imu.jolt = d.body.jolt; if (d.body.push) B.imu.push = d.body.push; }
  if (d.btn) B.press(d.btn.k, d.btn.on); if (d.light !== undefined) B.light.v = d.light; if (d.sound !== undefined) B.sound.v = d.sound; if (d.head !== undefined) B.head = d.head;
  if (d.go !== undefined) B.hand.go(d.go); if (d.echo !== undefined) B.echo = d.echo; if (d.ping) postMessage({ pong: d.ping, count: B.count, lost: B.count.lost });
};
