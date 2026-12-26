// 模擬のボード。中身は Microsoft MakeCode の micro:bit シミュレータ（MIT）で、画面・時計・シリアル通信・部品をこちらで受け持つ
const PIN = { P0: 100, P1: 101, P2: 102, P8: 108 }, IN_PINS = ['P0', 'P1'], OUT_PINS = ['P2', 'P8'];
class Board {
  constructor(px) {
    this.px = px; this.sensors = [new Sensor(), new Sensor()]; this.imu = new Imu(); this.hand = new Hand(this.sensors, this.imu); this.outs = OUT_PINS.map(pin => ({ pin, kind: 'none', motor: new Motor(), horn: new Horn(), now: 0, duty: 0, us: 0 }));
    this.light = { v: .5, now: 128 }; this.sound = { v: .06, now: 14 }; this.echo = 0; this.ms = 0; this.code = null; this.rt = null; this.wait = 1e12; this.onTx = () => 0; this.onError = () => 0; this.btn = {}; this.line = { in: [], out: [], end: 0, inEnd: 0 }; this.baud = 115200; this.count = { boot: 0, lost: 0 }; this.patch();
  }
  get b() { return this.rt?.board; }
  get alive() { return !!this.rt && !this.rt.dead && !this.crash; }
  load(code) { this.code = code; this.boot(300); }
  boot(wait) { this.stop(); this.crash = null; this.wait = wait; } // 書きこんだあと、電気が入ってからプログラムが始まるまで
  stop() { if (this.rt) { this.rt.kill?.(); this.rt.dead = true; } this.rt = null; clock.wipe(); this.line = { in: [], out: [], end: 0, inEnd: 0 }; this.rx = { buf: '', size: 20, delims: '', ready: false, waits: [] }; for (const o of this.outs) o.duty = o.us = 0; this.tog = false; }
  start() {
    const { px } = this; this.count.boot++; this.baud = 115200; let rt; const oops = e => { if (this.rt !== rt || this.crash) return; const at = where(rt); this.crash = { message: String(e?.message || e), at }; clock.wipe(); this.face(); this.onError(this.crash); };
    try { rt = this.rt = new px.Runtime({ type: 'run', id: 'mogi', code: this.code, yieldDelay: 1 }); rt.errorHandler = oops; const b = rt.board; b.hardwareVersion = 2; b.runOptions = {}; b.viewHost = { getView: () => ({ querySelector: () => null }), removeEventListeners() { }, screenshotAsync: async () => null }; for (const p of b.edgeConnectorState.pins) if (p) p.sv = 0; rt.run(() => 0); this.pose(); clock.stir = true; } catch (e) { oops(e); }
  }
  face() { const I = this.b?.ledMatrixState; if (!I) return; I.disabled = false; I.brigthness = 255; I.image.clear(); for (const [x, y] of [[0, 4], [1, 3], [2, 3], [3, 3], [4, 4], [0, 0], [1, 0], [0, 1], [1, 1], [3, 0], [4, 0], [3, 1], [4, 1]]) I.image.set(x, y, 255); } // 止まったときの顔（実物と同じく、困った顔）
  /* ---------- もとのシミュレータにない所、ちがう所を差し替える ---------- */
  patch() {
    const { px } = this, S = px.serial, me = this, cbOf = () => px.getResume(), soon = cb => { const rt = me.rt; Promise.resolve().then(() => { if (me.rt === rt && !me.crash) cb(); }); };
    // シリアル通信（もとのシミュレータは、送るだけで、受けとる側が空になっている）
    const send = (u, cb) => { const L = me.line, t = clock.T + clock.cpu; L.end = Math.max(t, L.end) + u.length * 10000 / me.baud; if (u.length) L.out.push({ t: L.end, u }); const left = L.end - t; if (left < .4) soon(cb); else clock.at(() => cb(), L.end); };
    S.writeString = s => { const cb = cbOf(); send(new TextEncoder().encode(s ?? ''), cb); }; S.writeBuffer = b => { const cb = cbOf(); send(Uint8Array.from(b?.data || []), cb); };
    S.onDataReceived = (d, fn) => { const R = me.rx; R.delims = d || ''; me.b.bus.listen(12, 1, fn); R.ready = true; };
    const until = d => { const B = me.rx.buf; let i = 0; while (i < B.length && !d.includes(B[i])) i++; if (i >= B.length) return null; me.rx.buf = B.slice(i + 1); return B.slice(0, i); };
    S.readUntil = d => { const R = me.rx, cb = cbOf(); R.ready = true; const s = until(d || ''); if (s !== null) return soon(() => cb(s)); R.waits.push(() => { const s = until(d || ''); if (s === null) return false; cb(s); return true; }); };
    S.readString = () => { const R = me.rx, s = R.buf; R.ready = true; R.buf = ''; return s; };
    S.readBuffer = n => { const R = me.rx, cb = cbOf(); R.ready = true; n |= 0; const get = k => { const s = R.buf.slice(0, k), o = px.pins.createBuffer(k); for (let i = 0; i < s.length; i++) o.data[i] = s.charCodeAt(i); R.buf = R.buf.slice(k); return o; }; if (n <= 0 || R.buf.length >= n) return soon(() => cb(get(n <= 0 ? R.buf.length : n))); R.waits.push(() => { if (R.buf.length < n) return false; cb(get(n)); return true; }); };
    S.setRxBufferSize = n => { me.rx.size = n & 255; me.rx.buf = ''; }; S.setTxBufferSize = () => 0; S.setBaudRate = r => { me.baud = r; }; S.redirectToUSB = () => { me.away = false; me.baud = 115200; }; S.redirect = (t, r, b) => { me.away = t !== 1001; me.baud = b; };
    // 待つ。送り終わっていない文字があれば、その分も待つ
    const owe = () => { const n = me.line.end - clock.T - clock.cpu; return n < .5 ? 0 : n; }, pause = ms => { const cb = cbOf(); px.runtime.schedule(() => cb(), Math.max(0, ms || 0) + owe() || .01); };
    px.basic.pause = px.thread.pause = pause; px.basic.forever = px.thread.forever = a => { px.thread.typeCheck(a); const rt = px.runtime, go = () => { if (rt.dead || me.rt !== rt || me.crash) return; rt.runFiberAsync(a).then(() => clock.set(go, 20 + owe())); }; go(); };
    if (px.loops) { if (px.loops.pause) px.loops.pause = pause; }
    if (px.control) { px.control.waitMicros = us => { clock.cpu += Math.max(0, us) / 1000; }; px.control.reset = () => { clock.at(() => me.boot(100), clock.T); }; }
    // 端子。センサの値は模擬の部品から読み、出力は部品へわたす
    const PF = px.PinFlags, G = id => px.getPin(id), P = px.pins, own = id => me.sensors[id - 100]; for (const [name, fn] of Object.entries({
      analogReadPin: id => { const p = G(id); if (!p) return -1; clock.cpu += .05; p.mode = PF.Analog | PF.Input; const s = own(id); return s ? s.read() : Math.round(300 + 40 * gauss()); },
      digitalReadPin: id => { const p = G(id); if (!p) return -1; p.mode = PF.Digital | PF.Input; const s = own(id); if (!s || s.kind === 'none') return p.pull === 1 ? 1 : 0; const x = s.read(); p.hi = p.hi ? x > 300 : x > 700; return p.hi ? 1 : 0; },
      setPull: (id, v) => { const p = G(id); if (p) p.pull = v; },
      digitalWritePin: (id, v) => { const p = G(id); if (!p) return; p.mode = PF.Digital | PF.Output; p.sv = 0; p.value = v ? 1023 : 0; },
      analogWritePin: (id, v) => { const p = G(id); if (!p) return; p.mode = PF.Analog | PF.Output; p.sv = 0; p.value = clamp(v | 0, 0, 1023); },
      analogSetPeriod: (id, us) => { const p = G(id); if (!p) return; p.period = us | 0; },
      servoWritePin: (id, v) => { const p = G(id); if (!p) return; p.mode = PF.Analog | PF.Output; p.period = 20000; p.sv = 500 + clamp(v | 0, 0, 180) / 180 * 2000; },
      servoSetPulse: (id, us) => { const p = G(id); if (!p) return; p.mode = PF.Analog | PF.Output; p.period = 20000; p.sv = us | 0; } })) P[name] = fn;
    // 音は鳴らさない（鳴っている長さだけ待つ）
    const A = px.AudioContextManager; if (A) for (const k of ['tone', 'stop', 'stopAll', 'mute', 'setCurrentToneGain', 'setListenerPosition', 'sendMidiMessage']) A[k] = () => 0; if (px.codal?.music) { px.codal.music.__stopSoundExpressions = () => 0; px.codal.music.__playSoundExpression = (n, wait) => { const cb = cbOf(); clock.set(() => cb(), wait ? 500 : .01); }; }
    px.pins.setAudioPinEnabled = on => { px.pins.edgeConnectorSoundDisabled = !on; };
    px.Runtime.postMessage = () => 0;
  }
  event(id, ev) { clock.stir = true; this.b?.bus.queue(id, ev); }
  /* ---------- 画面からの操作 ---------- */
  press(name, on) { // A、B、touch（V2の、さわるところ）
    const b = this.b, B = this.btn; if (!!B[name] === on) return; B[name] = on; if (!this.alive) return; const s = b.buttonPairState, q = { A: s.aBtn, B: s.bBtn, touch: b.logoTouch }[name], tell = (q, on) => { q.pressed = on; if (on) { q.since = this.ms; this.event(q.id, 1); } else { this.event(q.id, 2); this.event(q.id, this.ms - q.since > 1000 ? 4 : 3); } }; tell(q, on); if (name !== 'touch') { const both = !!(B.A && B.B); if (both !== !!s.abBtn.pressed) tell(s.abBtn, both); }
  }
  type(bytes) { const L = this.line; for (const c of bytes) { L.inEnd = Math.max(clock.T, L.inEnd) + 10000 / this.baud; L.in.push([L.inEnd, c]); } }
  hear() { // 届いた文字を、線の速さで1つずつ受けとる
    const L = this.line, R = this.rx; let n = 0; while (n < L.in.length && L.in[n][0] <= clock.T) { const c = String.fromCharCode(L.in[n++][1]); this.rxAt = this.ms; if (!this.alive || this.away) continue; if (R.ready) { if (R.buf.length < R.size) R.buf += c; else this.count.lost++; } if (R.delims.includes(c)) this.event(12, 1); } if (!n) return; L.in.splice(0, n); if (R.waits.length) { const w = R.waits; R.waits = []; clock.stir = true; for (const f of w) if (!f()) R.waits.push(f); }
  }
  say() { const L = this.line; let n = 0; while (n < L.out.length && L.out[n].t <= clock.T) { this.txAt = this.ms; if (!this.away) this.onTx(L.out[n].u, this.baud); n++; } if (n) L.out.splice(0, n); }
  pose() { // 加速度は1秒に50回、新しくなる
    const b = this.b, A = b?.accelerometerState?.accelerometer; if (!A) return; const r = A.sampleRange * 1024, a = this.imu.a, x = clamp(a[0] * 1023, -r, r), y = clamp(-a[1] * 1023, -r, r), z = clamp(-a[2] * 1023, -r, r), g = Math.abs(x) + Math.abs(y); this.acc = [Math.round(x), Math.round(y), Math.round(z)]; A.update(-x, -y, z); clock.stir = true;
  }
  pinsOut() {
    let shake = 0; const E = this.b?.edgeConnectorState, PF = this.px.PinFlags; for (const o of this.outs) {
      const p = this.alive || this.crash ? E?.getPin(PIN[o.pin]) : null, out = p && p.mode & PF.Output, per = p?.period || 20000; o.duty = out ? p.sv ? p.sv / per : p.value / 1023 : 0; const us = out ? p.sv || (p.mode & PF.Analog ? o.duty * per : 0) : 0; o.us = per >= 10000 && per <= 30000 && us > 380 && us < 2700 ? us : 0;
      if (o.kind === 'none') { o.now = 0; o.motor.step(0); } else if (o.kind === 'servo') o.now = o.horn.step(544 + (o.us - 500) * .928, o.us > 0); else if (o.kind === 'motor') shake = Math.max(shake, o.now = o.motor.step(o.duty)); else o.now = o.duty;
    } return shake;
  }
  tick() { // 1ミリ秒
    this.ms++; clock.T = Math.max(clock.T + 1, clock.T + clock.cpu); clock.cpu = 0; if (this.off) return; const e = this.pinsOut() * this.echo; this.hand.step(); for (const s of this.sensors) s.step(this.ms, e); this.imu.step(this.ms, e);
    const L = this.light, N = this.sound; L.now = follow(L.now, clamp(255 * L.v, 0, 255), 60); N.now = follow(N.now, clamp(255 * N.v + (this.hand.kind === 'tap' && this.hand.t < .06 ? 150 : 0), 0, 255), N.v * 255 > N.now ? 12 : 60);
    if (this.wait > 0) { if (--this.wait <= 0 && this.code) this.start(); return; } const b = this.b; if (!b) return;
    if (this.ms % 20 === 0 && !this.crash) { this.pose(); const x = this.sensors; b.lightSensorState.lightLevel = clamp(Math.round(L.now + gauss() * .8), 0, 255); b.microphoneState.setLevel(clamp(Math.round(N.now + Math.abs(gauss()) * 1.5), 0, 255)); x.forEach((s, i) => { const p = b.edgeConnectorState.getPin(100 + i), on = Math.max(s.hand.on, s.act.on) > .5 && s.kind !== 'none'; if (on !== p.touched) { p.touched = on; this.event(p.id, on ? 1 : 2); if (!on) this.event(p.id, 3); } }); }
    this.hear(); if (!this.crash) clock.fire(); this.say();
  }
  leds() { const I = this.b?.ledMatrixState; if (!I || I.disabled || this.off) return null; const k = (I.brigthness ?? 255) / 255, d = I.image.data, grey = I.displayMode === this.px.DisplayMode.greyscale; return Array.from({ length: 25 }, (_, i) => d[i] ? k * (grey ? d[i] / 255 : 1) : 0); }
  report() { const lit = t => this.ms - (t ?? -1e9) < 40; return { ms: this.ms, wait: this.wait, off: !!this.off, crash: !!this.crash, leds: this.leds(), x: this.sensors.map(s => Math.round(clamp(s.x || 0, 0, 1023))), outs: this.outs.map(o => o.now), duty: this.outs.map(o => o.duty), us: this.outs.map(o => o.us), roll: this.imu.roll, pitch: this.imu.pitch, a: this.imu.a, acc: this.acc || [0, 0, -1023], light: Math.round(this.light.now), sound: Math.round(this.sound.now), tx: lit(this.txAt), rx: lit(this.rxAt), btn: this.btn }; }
}
// 止まった場所（自分のプログラムの何行目か）を、わかる範囲で返す
function where(rt) { try { for (let s = rt.currFrame; s; s = s.parent) { const i = s.fn?.info; if (i?.fileName === 'main.ts') return i.line + 1; } } catch (e) { } return 0; }
