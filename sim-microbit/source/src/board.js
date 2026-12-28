// 模擬ボード。中身は Microsoft MakeCode の micro:bit シミュレータ（MIT）で、画面・時計・シリアル通信・部品をこちらで受け持つ
// V2 の PWM は、部品1つを全部の端子で分けあう。同時に4本までで、くり返しの長さ（周期）は共通（codal の NRF52Pin.cpp、NRF52PWM.cpp）
class Pwm {
  constructor() { this.map = [-1, -1, -1, -1]; this.last = 3; this.low = [0, 0, 0, 0]; this.set(20000); }
  set(us) { let t = 16 * us, n = 0; while (t >> n >= 32768) n++; this.period = us; this.range = t >> n; }
  write(id, v) { let c = this.map.indexOf(id); if (c < 0) { c = this.last = (this.last + 1) % 4; this.map[c] = id; } this.low[c] = this.range * (1 - v / 1024); } // 5本目を使うと、いちばん古い端子の信号が止まる
  time(us) { const was = this.range; this.set(us); for (let c = 0; c < 4; c++) this.low[c] *= this.range / was; }
  servo(id, us) { if (this.period !== 20000) this.set(20000); this.write(id, 1024 * us / 20000); } // 実物も、ここではほかの端子の強さを直さない
  free(id) { const c = this.map.indexOf(id); if (c >= 0) this.map[c] = -1; }
  duty(id) { const c = this.map.indexOf(id); return c < 0 ? 0 : clamp(1 - this.low[c] / this.range); }
}
class Board {
  constructor(px) {
    this.px = px; this.sensors = [new Sensor(), new Sensor()]; this.imu = new Imu(); this.hand = new Hand(this.sensors, this.imu); this.outs = Array.from({ length: 6 }, () => ({ pins: [], kind: 'none', motor: new Motor(), horn: new Horn(), stepper: new Stepper(), now: 0, duty: 0, us: 0, at: 0, was: 0, on: false, px: null })); this.pwm = new Pwm();
    this.light = { v: .5, now: 128 }; this.sound = { v: .06, now: 14 }; this.head = 0; this.echo = 0; this.ms = 0; this.code = null; this.rt = null; this.wait = 1e12; this.onTx = () => 0; this.onError = () => 0; this.btn = {}; this.line = { in: [], out: [], end: 0, inEnd: 0 }; this.baud = 115200; this.count = { boot: 0, lost: 0 }; this.patch();
  }
  get b() { return this.rt?.board; }
  get alive() { return !!this.rt && !this.rt.dead && !this.crash; }
  load(code) { this.code = code; this.boot(300); }
  boot(wait) { this.stop(); this.crash = null; this.wait = wait; } // 書きこんだあと、電気が入ってからプログラムが始まるまで
  stop() { if (this.rt) { this.rt.kill?.(); this.rt.dead = true; } this.rt = null; clock.wipe(); this.line = { in: [], out: [], end: 0, inEnd: 0 }; this.rx = { buf: '', size: 20, delims: '', ready: false, waits: [] }; this.dma = { b: [], p: 0, wake: 0 }; this.mask = [0, 0]; for (const o of this.outs) { o.duty = o.us = 0; o.stepper.stop(); if (this.off) o.px = null; } this.pwm = new Pwm(); }
  start() {
    const { px } = this; this.count.boot++; this.baud = 115200; let rt; const oops = e => { if (this.rt !== rt || this.crash) return; const at = where(rt); this.crash = { message: String(e?.message || e), at }; clock.wipe(); this.face(); this.onError(this.crash); };
    try { rt = this.rt = new px.Runtime({ type: 'run', id: 'mogi', code: this.code, yieldDelay: 1 }); rt.errorHandler = oops; const b = rt.board; b.hardwareVersion = this.old ? 1 : 2; b.runOptions = {}; b.viewHost = { getView: () => ({ querySelector: () => null }), removeEventListeners() { }, screenshotAsync: async () => null }; for (const p of b.edgeConnectorState.pins) if (p) p.sv = 0; rt.run(() => 0); this.pose(); clock.stir = true; } catch (e) { oops(e); }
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
    const PF = px.PinFlags, G = id => px.getPin(id), P = px.pins, own = id => me.sensors[id - 100], leave = (id, p, mode) => { if (p.mode & PF.Analog && p.mode & PF.Output) me.pwm.free(id); p.mode = mode; }, analog = p => { p.mode = PF.Analog | PF.Output; }; for (const [name, fn] of Object.entries({
      analogReadPin: id => { const p = G(id); if (!p) return -1; clock.cpu += .05; leave(id, p, PF.Analog | PF.Input); const s = own(id); return s ? s.read() : Math.round(300 + 40 * gauss()); },
      digitalReadPin: id => { const p = G(id); if (!p) return -1; leave(id, p, PF.Digital | PF.Input); const s = own(id); if (!s || s.kind === 'none') return p.pull === 1 ? 1 : 0; const x = s.read(); p.hi = p.hi ? x > 300 : x > 700; return p.hi ? 1 : 0; },
      setPull: (id, v) => { const p = G(id); if (p) p.pull = v; },
      digitalWritePin: (id, v) => { const p = G(id); if (!p) return; clock.cpu += .003; leave(id, p, PF.Digital | PF.Output); p.value = v ? 1023 : 0; for (const o of me.outs) if (o.kind === 'stepper') { const k = o.pins.indexOf(id - 100); if (k >= 0) o.stepper.q.push([clock.T + clock.cpu, k, !!v]); } },
      analogWritePin: (id, v) => { const p = G(id); if (!p || v < 0 || v > 1023) return; analog(p); me.pwm.write(id, v | 0); },
      analogSetPeriod: (id, us) => { const p = G(id); if (p && p.mode & PF.Analog && p.mode & PF.Output) me.pwm.time(us | 0); },
      servoWritePin: (id, v) => { const p = G(id); if (!p) return; analog(p); me.pwm.servo(id, 500 + clamp(v | 0, 0, 180) / 180 * 2000); },
      servoSetPulse: (id, us) => { const p = G(id); if (!p) return; analog(p); me.pwm.servo(id, us | 0); } })) P[name] = fn;
    // NeoPixel。1粒3バイトを、割りこみを止めて一気に送る（pxt-microbit の light.cpp と sendbuffernrf52.s）。送る長さは、0 の桁が1.12、1 の桁が1.39マイクロ秒
    px.sendBufferAsm = (buf, id) => { const d = buf?.data; if (!d?.length || !G(id)) return; P.digitalWritePin(id, 0); clock.cpu += .3; const from = clock.T + clock.cpu; let us = 0; for (const b of d) { us += 8.96; for (let x = b; x; x &= x - 1) us += .27; } clock.cpu += us / 1000; me.mask = [from, from + us / 1000]; for (const o of me.outs) if (o.kind === 'neopixel' && o.pins[0] === id - 100) { if (!o.px || o.px.length < d.length) { const n = new Uint8Array(d.length); if (o.px) n.set(o.px); o.px = n; } o.px.set(d); } };
    // 音は鳴らさない（鳴っている長さだけ待つ）
    const A = px.AudioContextManager; if (A) for (const k of ['tone', 'stop', 'stopAll', 'mute', 'setCurrentToneGain', 'setListenerPosition', 'sendMidiMessage']) A[k] = () => 0; if (px.codal?.music) { px.codal.music.__stopSoundExpressions = () => 0; px.codal.music.__playSoundExpression = (n, wait) => { const cb = cbOf(); clock.set(() => cb(), wait ? 500 : .01); }; }
    for (const k of ['logoIsPressed', 'soundLevel']) { const f = px.input[k]; px.input[k] = () => { if (me.old) throw Error('V1 にはない命令です'); return f(); }; } // old：V1 のまね（試験だけで使う）
    px.pins.setAudioPinEnabled = on => { px.pins.edgeConnectorSoundDisabled = !on; };
    px.Runtime.postMessage = () => 0;
  }
  event(id, ev) { clock.stir = true; this.b?.bus.queue(id, ev); }
  /* ---------- 画面からの操作 ---------- */
  press(name, on) { // A、B、touch（V2の、さわるところ）
    const b = this.b, B = this.btn; if (!!B[name] === on) return; B[name] = on; if (!this.alive) return; const s = b.buttonPairState, q = { A: s.aBtn, B: s.bBtn, touch: b.logoTouch }[name], tell = (q, on) => { q.pressed = on; if (on) { q.since = this.ms; this.event(q.id, 1); } else { this.event(q.id, 2); this.event(q.id, this.ms - q.since > 1000 ? 4 : 3); } }; tell(q, on); if (name !== 'touch') { const both = !!(B.A && B.B); if (both !== !!s.abBtn.pressed) tell(s.abBtn, both); }
  }
  type(bytes) { const L = this.line; for (const c of bytes) { L.inEnd = Math.max(this.ms, L.inEnd) + 10000 / this.baud; L.in.push([L.inEnd, c]); } }
  hear() { // 届いた文字を、線の速さで1つずつ受けとる
    // V2 は、32文字の箱に自動で受けとり、「1文字届いた」の合図が来るたびに1文字ずつ取り出す。割りこみが止まっている間に何文字届いても、合図は1つ。残りは、次の文字が届くか、箱がいっぱいになるまで取り出されない（codal の NRF52Serial.cpp）
    const L = this.line, R = this.rx, D = this.dma; let n = 0, got = 0; const take = () => { const c = String.fromCharCode(D.b[D.p++]); got++; if (R.ready) { if (R.buf.length < R.size) R.buf += c; else this.count.lost++; } if (R.delims.includes(c)) this.event(12, 1); }, serve = one => { if (one && D.p < D.b.length) take(); while (D.b.length >= 32) { while (D.p < 32) take(); D.b.splice(0, 32); D.p = 0; } }, wake = t => { if (D.wake && t >= D.wake) { D.wake = 0; serve(true); } };
    while (n < L.in.length && L.in[n][0] <= this.ms) { const [t, c] = L.in[n++]; this.rxAt = this.ms; if (!this.alive || this.away) continue; wake(t); D.b.push(c); if (t >= this.mask[0] && t < this.mask[1]) D.wake = this.mask[1]; else serve(true); } wake(this.ms); if (n) L.in.splice(0, n); if (!got) return; if (R.waits.length) { const w = R.waits; R.waits = []; clock.stir = true; for (const f of w) if (!f()) R.waits.push(f); }
  }
  say() { const L = this.line; let n = 0; while (n < L.out.length && L.out[n].t <= this.ms) { this.txAt = this.ms; if (!this.away) this.onTx(L.out[n].u, this.baud); n++; } if (n) L.out.splice(0, n); }
  pose() { // 加速度は1秒に50回、新しくなる
    const b = this.b, A = b?.accelerometerState?.accelerometer; if (!A) return; const r = A.sampleRange * 1024, a = this.imu.a, x = clamp(a[0] * 1023, -r, r), y = clamp(-a[1] * 1023, -r, r), z = clamp(-a[2] * 1023, -r, r), g = Math.abs(x) + Math.abs(y); this.acc = [Math.round(x), Math.round(y), Math.round(z)]; A.update(-x, -y, z); clock.stir = true;
  }
  pinsOut() { // 端子に出ている電気から、部品を動かす
    let shake = 0; const E = this.b?.edgeConnectorState, PF = this.px.PinFlags, live = this.alive || this.crash; for (const o of this.outs) {
      if (!o.pins.length || o.kind === 'none') { o.now = o.duty = o.us = 0; o.motor.step(0); continue; } if (o.kind === 'stepper') { if (!live) o.stepper.bits = 0; o.now = o.stepper.run(this.ms - 1, this.ms, this.ms); continue; } if (o.kind === 'neopixel') { o.now = o.px ? o.px.reduce((a, b) => a + b, 0) / o.px.length / 255 : 0; continue; }
      const id = 100 + o.pins[0], p = live ? E?.getPin(id) : null, out = p && p.mode & PF.Output, an = out && p.mode & PF.Analog, per = this.pwm.period; o.duty = !out ? 0 : an ? this.pwm.duty(id) : p.value ? 1 : 0; const us = an ? o.duty * per : 0; o.us = per >= 10000 && per <= 30000 && us > 380 && us < 2700 ? us : 0;
      if (o.kind === 'servo') o.now = o.horn.step(544 + (o.us - 500) * .928, o.us > 0); else if (o.kind === 'pwm') { shake = Math.max(shake, o.motor.step(o.duty)); o.now = o.duty; } else if (o.kind === 'switch') { const on = o.duty >= .5; if (on !== o.on) { o.was = on ? 0 : this.ms - o.at; o.at = this.ms; o.on = on; } o.now = on ? 1 : 0; } else o.now = o.duty;
    } return shake;
  }
  tick() { // 1ミリ秒
    this.ms++; clock.T = Math.max(this.ms, clock.T + clock.cpu); clock.cpu = 0; const busy = clock.T >= this.ms + 1; /* 前の仕事が、まだ終わっていない */ if (this.off) return; const e = this.pinsOut() * this.echo; this.hand.step(); for (const s of this.sensors) s.step(this.ms, e); this.imu.step(this.ms, e);
    const L = this.light, N = this.sound; L.now = follow(L.now, clamp(255 * L.v, 0, 255), 60); N.now = follow(N.now, clamp(255 * N.v + (this.hand.kind === 'tap' && this.hand.t < .06 ? 150 : 0), 0, 255), N.v * 255 > N.now ? 12 : 60);
    if (this.wait > 0) { if (--this.wait <= 0 && this.code) this.start(); return; } const b = this.b; if (!b) return;
    if (this.ms % 20 === 0 && !this.crash) { this.pose(); const x = this.sensors; if (b.compassState) b.compassState.heading = this.head; b.lightSensorState.lightLevel = clamp(Math.round(L.now + gauss() * .8), 0, 255); b.microphoneState.setLevel(clamp(Math.round(N.now + Math.abs(gauss()) * 1.5), 0, 255)); x.forEach((s, i) => { const p = b.edgeConnectorState.getPin(100 + i), on = Math.max(s.hand.on, s.act.on) > .5 && s.kind !== 'none'; if (on !== p.touched) { p.touched = on; this.event(p.id, on ? 1 : 2); if (!on) this.event(p.id, 3); } }); }
    this.hear(); if (!this.crash && !busy) clock.fire(); this.say();
  }
  leds() { const I = this.b?.ledMatrixState; if (!I || I.disabled || this.off) return null; const k = (I.brigthness ?? 255) / 255, d = I.image.data, grey = I.displayMode === this.px.DisplayMode.greyscale; return Array.from({ length: 25 }, (_, i) => d[i] ? k * (grey ? d[i] / 255 : 1) : 0); }
  report() { const lit = t => this.ms - (t ?? -1e9) < 40; return { ms: this.ms, wait: this.wait, off: !!this.off, crash: !!this.crash, leds: this.leds(), x: this.sensors.map(s => Math.round(clamp(s.x || 0, 0, 1023))), outs: this.outs.map(o => o.now), duty: this.outs.map(o => o.duty), us: this.outs.map(o => o.us), period: this.pwm.period, pix: this.outs.map(o => o.kind === 'neopixel' ? o.px : 0), held: this.outs.map(o => o.on ? this.ms - o.at : o.was), steps: this.outs.map(o => o.kind === 'stepper' ? { bits: o.stepper.bits, deg: (o.stepper.th - o.stepper.zero) / TURN_STEPS * 360, rpm: o.stepper.rate / TURN_STEPS * 60, slip: this.ms - o.stepper.slipAt < 900 } : 0), roll: this.imu.roll, pitch: this.imu.pitch, a: this.imu.a, acc: this.acc || [0, 0, -1023], light: Math.round(this.light.now), sound: Math.round(this.sound.now), tx: lit(this.txAt), rx: lit(this.rxAt), btn: this.btn }; }
}
// 止まった場所（自分のプログラムの何行目か）を、わかる範囲で返す
function where(rt) { try { for (let s = rt.currFrame; s; s = s.parent) { const i = s.fn?.info; if (i?.fileName === 'main.ts') return i.line + 1; } } catch (e) { } return 0; }
