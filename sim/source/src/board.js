// 模擬の Arduino Uno。CPU（ATmega328P）は avr8js が機械語を1つずつ実行し、ここではその足に部品をつなぐ
const MHZ = 16e6, MS = 16000, PIN_AT = [['D', 0], ['D', 1], ['D', 2], ['D', 3], ['D', 4], ['D', 5], ['D', 6], ['D', 7], ['B', 0], ['B', 1], ['B', 2], ['B', 3], ['B', 4], ['B', 5]];
class Board {
  constructor(A) { this.A = A; this.sensors = Array.from({ length: 6 }, () => new Sensor()); this.imu = new Imu(); this.hand = new Hand(this.sensors, this.imu); this.outs = Array.from({ length: 6 }, () => ({ pin: -1, kind: 'none', motor: new Motor(), horn: new Horn(), stepper: new Stepper(), now: 0 })); this.echo = 0; this.ms = 0; this.flash = new Uint16Array(16384).fill(0xffff); this.onTx = () => 0; this.rx = []; this.wall = 0; this.count = { tx: 0, rx: 0, lost: 0, over: 0 }; this.reset(0); }
  load(bytes) { const f = new Uint8Array(32768).fill(255); f.set(bytes.subarray(0, 32768)); this.flash = new Uint16Array(f.buffer); this.reset(0); }
  reset(wait = 1000) { // USBでつながれたときの Uno は、まず書きこみ待ちのプログラムが約1秒動き、そのあとスケッチが始まる
    const A = this.A, c = this.cpu = new A.CPU(this.flash, 2048); this.rx.length = 0; this.ports = { B: new A.AVRIOPort(c, A.portBConfig), C: new A.AVRIOPort(c, A.portCConfig), D: new A.AVRIOPort(c, A.portDConfig) }; this.timers = [A.timer0Config, A.timer1Config, A.timer2Config].map(t => new A.AVRTimer(c, t)); this.uart = new A.AVRUSART(c, A.usart0Config, MHZ); this.adc = new A.AVRADC(c, A.adcConfig); this.twi = new A.AVRTWI(c, A.twiConfig, MHZ); this.spi = new A.AVRSPI(c, A.spiConfig, MHZ); this.eeprom = new A.AVREEPROM(c, this.mem ||= new A.EEPROMMemoryBackend(1024)); for (const o of this.outs) o.stepper.stop(); this.clock = new A.AVRClock(c, MHZ); this.dog = new A.AVRWatchdog(c, A.watchdogConfig, this.clock);
    this.uart.onByteTransmit = b => { this.count.tx++; this.txAt = this.ms; this.onTx(b, this.uart.baudRate); }; this.fifo = []; this.onWire = false;
    { const h = c.writeHooks[0xc1]; c.writeHooks[0xc1] = (v, o, ...a) => { const had = c.data[0xc0] & 128, q = h(v, o, ...a); if (had && v & 16) c.setInterruptFlag(this.uart.RXC); return q; }; const g = c.writeHooks[0xc0]; c.writeHooks[0xc0] = (v, o, ...a) => { const had = c.data[0xc0] & 0xa0, q = g(v, o, ...a); c.data[0xc0] |= had; return q; }; } // avr8js は、送信の準備をするたびに、まだ読んでいない受信の印（読むだけのビット）まで消してしまう。実物では消えないので、残す
    this.adc.onADCRead = q => { const v = q.type === A.ADCMuxInputType.SingleEnded ? this.sensors[q.channel]?.read() ?? 0 : q.type === A.ADCMuxInputType.Constant ? q.voltage / 5 * 1024 : 0; c.addClockEvent(() => this.adc.completeADCRead(Math.min(1023, v)), this.adc.sampleCycles); };
    this.wire(); this.pins = PIN_AT.map(() => ({ hi: false, at: 0, sum: 0, duty: 0, us: 0, pulse: -1e9 })); for (const L of 'BD') this.ports[L].addListener((v, o) => this.edge(L, v, o)); this.wait = wait; this.next = 0; this.gen = this.lull = 0; this.saved = 0; this.words = new Int32Array(c.data.buffer); this.snap = new Int32Array(576); const add = c.addClockEvent; c.addClockEvent = (f, n) => { this.gen++; return add.call(c, f, n); }; for (const r of [0x46, 0x84, 0x85, 0xb2, 0xc6]) { const h = c.readHooks[r]; if (h) c.readHooks[r] = x => { this.gen++; const v = h(x); if (r === 0xc6) this.give(); return v; }; } this.asleep = false;
  }
  wire() { // I2C。1バイトにかかる時間も、決められた速さどおりに進める
    const T = this.twi, c = this.cpu, I = this.imu, late = (bits, fn) => c.addClockEvent(fn, Math.max(1, Math.round(bits * MHZ / T.sclFrequency))); let me = false; T.eventHandler = { start: () => late(1, () => T.completeStart()), stop: () => { me = false; T.completeStop(); }, connectToSlave: (a, w) => late(9, () => { me = I.on && a === 0x68; if (me) I.connect(w); T.completeConnect(me); }), writeByte: v => late(9, () => { if (me) I.write(v); T.completeWrite(me); }), readByte: () => late(9, () => T.completeRead(me ? I.read() : 0xff)) };
  }
  edge(L, v, o) { this.gen++; const d = v ^ o, now = this.cpu.cycles, from = L === 'D' ? 0 : 8; for (let b = 0; b < (from ? 6 : 8); b++) if (d >> b & 1) { const p = this.pins[from + b], hi = !!(v >> b & 1); if (hi) { p.gap = now - (p.up ?? -1e9); p.at = p.up = now; } else { p.sum += now - p.at; const us = (now - (p.up ?? now)) / 16; if (us > 380 && us < 2700 && p.gap > 12 * MS) { p.us = us; p.pulse = this.ms; } } p.hi = hi; for (const o of this.outs) if (o.kind === 'stepper') { const n = from + b - o.pin; if (n >= 0 && n < 4) o.stepper.q.push([now, n, hi]); } } }
  send(bytes) { if (this.wait > 0) { this.count.lost += bytes.length; return; } for (const b of bytes) this.rx.push(b); this.feed(); }
  // 届く文字は、線の上を決められた速さで1つずつ来て、Uno の中の小さな待ち場所（2文字と、受けている途中の1文字）に入る。それでも読むのが間に合わなければ、実物と同じく落ちる
  feed() { const u = this.uart, c = this.cpu; if (this.onWire || !this.rx.length || !u.rxEnable) return; const b = this.rx.shift(); this.onWire = true; c.addClockEvent(() => { this.onWire = false; this.count.rx++; this.rxAt = this.ms; if (this.fifo.length < 3) this.fifo.push(b); else this.count.over++; this.give(); this.feed(); }, u.cyclesPerChar); }
  give() { const c = this.cpu; if (this.fifo.length && !(c.data[0xc0] & 128)) { this.uart.rxByte = this.fifo.shift(); c.setInterruptFlag(this.uart.RXC); } }
  tick() { // 部品を1ミリ秒進める
    let shake = 0; for (const o of this.outs) { const p = this.pins[o.pin]; if (!p || o.kind === 'none') { o.now = o.motor.step(0); continue; } if (o.kind === 'stepper') { o.now = o.stepper.run(this.next - MS, this.next, this.ms); continue; } if (o.kind === 'servo') o.now = o.horn.step(p.us, this.ms - p.pulse < 60); else if (o.kind === 'motor') shake = Math.max(shake, o.now = o.motor.step(p.duty)); else o.now = p.duty; }
    this.ms++; const e = shake * this.echo; this.hand.step(); this.sensors.forEach((s, i) => { s.step(this.ms, e); const hi = s.kind === 'button' && !s.down; if (hi !== s.pinHi || s.port !== this.ports.C) { s.pinHi = hi; s.port = this.ports.C; s.port.setPin(i, hi); } }); this.imu.step(this.ms, e);
  }
  // 同じ所をぐるぐる待っているだけの間（millis を見続ける、ADC の終わりを待つ、など）は、まとめて時計だけ進める。
  // 同じ番地に、レジスタも記憶もまったく同じ状態で戻り、その間に時計を読まず、出力も変えず、予約も増えていないときだけ。次の予約（タイマーなど）の手前で止めるので、結果は1つずつ実行したのと同じになる
  go(c, end, one) {
    const W = this.words, S = this.snap; let at = -1, sp = 0, from = 0, gen = 0; while (c.cycles < end) {
      one(c); const e = c.nextClockEvent; if (e && e.cycles <= c.cycles || c.nextInterrupt >= 0 && c.data[95] & 128) { c.tick(); at = -1; this.lull = 0; continue; }
      if (at < 0) { if (c.cycles < this.lull || c.data[0x60] & 8) continue; at = c.pc; sp = c.data[93] | c.data[94] << 8; from = c.cycles; gen = this.gen; S.set(W); continue; }
      if (c.pc === at) { let same = gen === this.gen && sp === (c.data[93] | c.data[94] << 8); for (let i = 0; same && i < 576; i++) if (W[i] !== S[i]) same = false; if (same) { const T = c.cycles - from, k = Math.floor((Math.min(end, e ? e.cycles : end) - c.cycles - 1) / T); if (k > 0) { c.cycles += k * T; this.saved += k * T; } at = -1; this.lull = c.cycles + 3 * T + 64; continue; } }
      if (c.cycles - from > 1500) { at = -1; this.lull = c.cycles + 1500; }
    }
  }
  run(ms) {
    const { avrInstruction } = this.A; for (let m = 0; m < ms; m++) {
      if (this.wait > 0) { this.wait--; this.tick(); continue; } const c = this.cpu, end = this.next += MS; this.go(c, end, avrInstruction);
      if (this.rx.length) this.feed(); if (++this.slot >= 4 || this.slot === undefined || isNaN(this.slot)) { this.slot = 0; const now = c.cycles, n = now - (this.from ?? now - 4 * MS); if (n > 0) for (const p of this.pins) { if (p.hi) { p.sum += now - p.at; p.at = now; } p.duty += (Math.min(1, p.sum / n) - p.duty) * .6; if (p.duty < .002) p.duty = 0; p.sum = 0; } this.from = now; }
      this.tick();
    }
  }
  report() { const lit = t => this.ms - (t ?? -1e9) < 30; return { ms: this.ms, wait: this.wait, duty: this.pins.map(p => p.duty), us: this.pins.map(p => this.ms - p.pulse < 60 ? p.us : 0), outs: this.outs.map(o => o.now), steps: this.outs.map(o => o.kind === 'stepper' ? { rpm: o.stepper.rate / TURN_STEPS * 60, deg: (o.stepper.th - o.stepper.zero) / TURN_STEPS * 360, bits: o.stepper.bits, slip: this.ms - o.stepper.slipAt < 900 } : null), x: this.sensors.map(s => s.kind === 'button' ? +!!s.down : Math.round(clamp(s.x || 0, 0, 1023))), roll: this.imu.roll, pitch: this.imu.pitch, a: this.imu.a, off: this.wait > 1e6, L: this.wait > 1e6 ? 0 : this.wait > 0 ? (this.wait > 700 && this.wait % 100 > 50 ? 1 : 0) : this.pins[13].duty, tx: lit(this.txAt), rx: lit(this.rxAt) }; }
}
