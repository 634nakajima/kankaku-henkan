// 別の作業場（Worker）で、実物と同じ速さで動かす。画面が重くても、機器の時計は止まらない
const B = new Board(AVR); let going = false, speed = 1, used = 0, seen = 0, buf = [], baud = 0, last = 0, told = 0;
B.onTx = (b, r) => { buf.push(b); baud = r; };
const flushTx = () => { if (!buf.length) return; const u = Uint8Array.from(buf); buf = []; postMessage({ tx: u, baud }, [u.buffer]); };
// 時計合わせ：Worker の setTimeout は、パソコンによっては0.2秒おきにしか来ない。画面の描き替え、主画面からの合図、届いた文字のどれでも進める
function step() {
  const now = performance.now(); let n = Math.floor(now - last); if (n > 0) { const m = Math.min(n, 300); last += n; const t = performance.now(); B.run(m); used += performance.now() - t; seen += n; speed += (m / n - speed) * Math.min(1, n / 500); flushTx(); }
  if (now - told > 15) { told = now; const r = B.report(); r.speed = speed; r.busy = seen > 200 ? used / seen : 0; if (seen > 1000) { used /= 2; seen /= 2; } postMessage({ now: r }); }
}
const byTime = () => { step(); setTimeout(byTime, 4); }, byFrame = () => { step(); requestAnimationFrame(byFrame); };
onmessage = ({ data: d }) => {
  if (d.tick) { if (going) step(); return; }
  if (d.load) { B.load(d.load); B.reset(d.wait ?? 0); if (!going) { going = true; last = performance.now(); byTime(); if (typeof requestAnimationFrame === 'function') byFrame(); } }
  if (d.reset !== undefined) { buf = []; B.reset(d.reset); } if (d.rx) { step(); B.send(d.rx); }
  if (d.sensor) { const s = B.sensors[d.sensor.i]; if (d.sensor.kind !== undefined) s.kind = d.sensor.kind; if (d.sensor.pin !== undefined) s.pin = d.sensor.pin; if (d.sensor.hand) Object.assign(s.hand, d.sensor.hand); }
  if (d.out) Object.assign(B.outs[d.out.i], d.out.set); if (d.imu) { const { on, ...o } = d.imu; if (on !== undefined && on !== B.imu.on) { B.imu.on = on; if (on) B.imu.power(); } if (o.tilt) Object.assign(B.imu.tilt, o.tilt); if (o.jolt !== undefined) B.imu.jolt = o.jolt; }
  if (d.go !== undefined) B.hand.go(d.go); if (d.echo !== undefined) B.echo = d.echo; if (d.ping) postMessage({ pong: d.ping, count: B.count });
};
