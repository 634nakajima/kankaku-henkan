// 模擬の部品。実物の部品を測ったものではなく、手ざわりの傾向をまねたもの
const clamp = (v, a = 0, b = 1) => v < a ? a : v > b ? b : v, gauss = () => { let s = 0; for (let i = 0; i < 6; i++) s += Math.random(); return (s - 3) / .7071; };
const follow = (v, to, ms) => v + (to - v) * (1 - Math.exp(-1 / ms)); // 1ミリ秒ごとに、to へ近づく

// センサ1つ。hand は画面からの操作（v：0〜1 の位置や力、speed：こする速さ、on：さわっているか）
class Sensor {
  constructor() { this.kind = 'none'; this.hand = { v: 0, speed: 0, on: 0 }; this.act = { v: 0, speed: 0, on: 0 }; this.level = 0; this.s = 0; this.touch = 0; this.w = 0; this.w2 = 0; this.drift = Math.random() * 6; this.bounce = 0; this.was = 0; this.float = 300 + Math.random() * 200; }
  step(ms, shake) { // 1ミリ秒進める。shake：モーターの震え（0〜1）
    const h = this.hand, a = this.act, v = Math.max(h.v, a.v), sp = Math.max(h.speed, a.speed), on = Math.max(h.on, a.on); this.drift = clamp(this.drift + gauss() * .02, -14, 14); let x = 0;
    if (this.kind === 'knob') x = this.level = follow(this.level, 1023 * v, 12);
    else if (this.kind === 'light') { this.level = follow(this.level, 90 + 820 * v, 45); x = this.level + 3 * Math.sin(ms * .628); } // 部屋の明かりのちらつき（100Hz）
    else if (this.kind === 'press') { this.s = follow(this.s, v, v > this.s ? 14 : 28); const f = Math.max(0, this.s * (1 + .02 * this.w) + shake * .05 * (1 + this.s) * Math.sin(ms * 1.08)); this.w = follow(this.w, gauss() * 5, 18); x = 1023 * f * 9 / (1 + f * 9) + 2; } // 圧力センサと10kΩで分けた電圧。強く押すほど伸びが鈍る
    else if (this.kind === 'thread') { this.touch = follow(this.touch, on, 25); this.s = follow(this.s, clamp(sp), sp > this.s ? 12 : 55); this.w = follow(this.w, gauss() * 11 * this.s, 9); this.w2 = follow(this.w2, gauss() * 2.4, 60); x = 250 + this.drift + this.w2 * 3 + this.touch * 95 + this.w * 62 + shake * 60 * Math.sin(ms * 1.08 + 1); } // 導電糸：毛どうしの触れ合いで、こするとばらばらに変わる
    else if (this.kind === 'button') { const p = v > .5; if (p !== this.was) { this.was = p; this.bounce = 4; } if (this.bounce > 0) this.bounce--; this.down = this.bounce > 0 ? Math.random() < .5 : p; x = this.down ? 0 : 1023; } // ピンと GND の間に入れる。押すと 0V、放すと Arduino の中の抵抗で 5V になる // 押した瞬間は、数ミリ秒ばたつく
    else { this.float = clamp(this.float + gauss() * 9 + (430 - this.float) * .004, 0, 1023); x = this.float; } // 何もつながっていないピンは、ふらふらした値になる
    this.x = x;
  }
  read() { return clamp(Math.round(this.x + gauss() * .7), 0, 1023); }
}

// 動きのセンサ MPU-6050 のまね。メーカーの登録番地のうち、使う所だけ
class Imu {
  constructor() { this.on = false; this.tilt = { x: 0, y: 0 }; this.jolt = 0; this.act = { roll: 0, pitch: 0, x: 0, y: 0, z: 0 }; this.roll = this.pitch = this.vr = this.vp = 0; this.a = [0, 0, 1]; this.g = [0, 0, 0]; this.off = [gauss() * 1.2, gauss() * 1.2, gauss() * 1.2]; this.shakeT = 0; this.power(); }
  power() { this.reg = new Uint8Array(128); this.reg[0x6b] = 0x40; this.reg[0x75] = 0x68; this.ptr = 0; this.first = true; }
  step(ms, shake) { // tilt：画面で傾けた角度（度）、jolt：振っているか
    const A = this.act, tr = this.tilt.x + A.roll, tp = this.tilt.y + A.pitch, k = .004, d = .11; this.vr += (tr - this.roll) * k - this.vr * d; this.vp += (tp - this.pitch) * k - this.vp * d; this.roll += this.vr; this.pitch += this.vp; this.shakeT = follow(this.shakeT, this.jolt, 40);
    const r = this.roll * Math.PI / 180, p = this.pitch * Math.PI / 180, j = this.shakeT * 1.3 * Math.sin(ms * .024), b = shake * .28 * Math.sin(ms * 1.08);
    this.a = [Math.sin(r) * Math.cos(p) + A.x + j + b, Math.sin(p) + A.y + j * .3 + b * .6, Math.cos(r) * Math.cos(p) + A.z + b]; this.g = [this.vp * 1000 + this.off[0], this.vr * 1000 + this.off[1], this.off[2] + j * 25]; for (let i = 0; i < 3; i++) this.a[i] += gauss() * .004, this.g[i] += gauss() * .06;
  }
  latch() { if (this.reg[0x6b] & 0x40) { this.reg.fill(0, 0x3b, 0x49); return; } const A = 16384 >> (this.reg[0x1c] >> 3 & 3), G = 131 / (1 << (this.reg[0x1b] >> 3 & 3)), put = (at, v) => { v = clamp(Math.round(v), -32768, 32767) & 0xffff; this.reg[at] = v >> 8; this.reg[at + 1] = v & 255; }; for (let i = 0; i < 3; i++) { put(0x3b + i * 2, this.a[i] * A); put(0x43 + i * 2, this.g[i] * G); } put(0x41, (26 - 36.53) * 340); }
  connect(write) { if (write) this.first = true; else this.latch(); }
  write(v) { if (this.first) { this.ptr = v & 127; this.first = false; } else { if (this.ptr === 0x6b && v & 0x80) this.power(); else if (this.ptr !== 0x75) this.reg[this.ptr] = v; this.ptr = this.ptr + 1 & 127; } }
  read() { const v = this.reg[this.ptr]; this.ptr = this.ptr + 1 & 127; return v; }
}

// まとめて動かす：つないだセンサを、1つの手の動きのように同時に動かす。毎回すこしずつ変わる
class Hand {
  constructor(sensors, imu) { this.S = sensors; this.I = imu; this.kind = null; this.t = 0; this.amp = 0; }
  go(kind) { if (kind) { this.kind = kind; this.t = 0; this.v = .85 + Math.random() * .3; this.f = .88 + Math.random() * .24; this.ph = Math.random() * 6; this.hold = true; } else this.hold = false; }
  step() {
    const k = this.kind; if (!k) return; const t = this.t += .001, tapping = k === 'tap'; this.amp = tapping ? 1 : follow(this.amp, this.hold ? 1 : 0, this.hold ? 60 : 90); let press = 0, speed = 0, on = 0, roll = 0, pitch = 0, x = 0, y = 0, z = 0, knob = null; const a = this.amp, v = this.v, w = 2 * Math.PI * this.f;
    if (k === 'rub') { const s = Math.sin(w * 1.9 * t + this.ph); speed = a * v * Math.abs(Math.cos(w * 1.9 * t + this.ph)); press = a * (.10 + .05 * s); on = a; x = a * .05 * s; roll = a * 2.5 * s; }
    else if (k === 'press') { press = a * .62 * v; on = a * .7; pitch = a * 2; }
    else if (k === 'shake') { const s = Math.sin(w * 3.4 * t); x = a * 1.15 * v * s; y = a * .35 * v * Math.sin(w * 3.4 * t + 1.1); roll = a * 14 * s; speed = a * .12; }
    else if (tapping) { const u = t * 1000; press = u < 70 ? .85 * v * Math.sin(Math.PI * u / 70) : 0; on = u < 70 ? .8 : 0; z = u < 160 ? 1.7 * v * Math.exp(-u / 28) * Math.sin(u * .26) : 0; speed = u < 40 ? .5 : 0; }
    for (const q of this.S) { q.act.v = q.kind === 'press' ? press : q.kind === 'button' ? (press > .3 ? 1 : 0) : 0; q.act.speed = speed; q.act.on = on; } Object.assign(this.I.act, { roll, pitch, x, y, z });
    if (tapping ? t > .4 : !this.hold && a < .004) { this.kind = null; this.amp = 0; for (const q of this.S) q.act = { v: 0, speed: 0, on: 0 }; Object.assign(this.I.act, { roll: 0, pitch: 0, x: 0, y: 0, z: 0 }); }
  }
}

// 出力の部品。受けとった電気（duty：入っている時間の割合、us：サーボの合図の長さ）から、動きを作る
class Motor { constructor() { this.v = 0; this.run = false; } step(duty) { if (duty > .24) this.run = true; else if (duty < .13) this.run = false; this.v = follow(this.v, this.run ? .25 + .75 * duty : 0, this.run ? 45 : 70); return this.v; } } // 弱すぎると回り出さない
class Horn { constructor() { this.deg = 0; } step(us, live) { if (live) { const to = clamp((us - 544) / 1856) * 180, d = to - this.deg; this.deg += clamp(d, -.5, .5); } return this.deg; } } // 1秒に500度まで（60度を0.12秒）
// ステッピングモーター 28BYJ-48 と ULN2003 の基板。4本の合図で流れる電気から、中の回転子の動きを計算する。
// 速すぎる合図や急な動き出しには付いていけず、段を飛ばす（脱調）。力や重さは測ったものではなく、資料の「600段／秒をこえて動き出せ、1000段／秒をこえて回れる」に合うように決めた
const TURN_STEPS = 4075.77; // 歯車の歯の数から計算した、軸1回転の段数（資料の 1/64 は丸めた数）
class Stepper {
  constructor() { this.th = 0; this.stop(); this.w = 0; this.i = [0, 0, 0, 0]; this.field = 0; this.lost = 0; this.slipAt = -1e9; this.rate = 0; }
  stop() { this.bits = 0; this.q = []; this.zero = this.th; this.calm = 0; } // zero：電源が入ったときの向き
  move(dt) { // dt 秒進める
    const h = 5e-5; for (let left = dt; left > 1e-9; left -= h) {
      const d = Math.min(h, left), k = d / .0005; let x = 0, y = 0; for (let c = 0; c < 4; c++) { this.i[c] += ((this.bits >> c & 1) - this.i[c]) * k; if (c & 1) y += c === 1 ? this.i[c] : -this.i[c]; else x += c === 0 ? this.i[c] : -this.i[c]; }
      const e = this.th * Math.PI / 4, pull = STEP_K * (y * Math.cos(e) - x * Math.sin(e)); if (this.w === 0 && Math.abs(pull) < STEP_F) continue; const w = this.w + (pull - STEP_D * this.w - Math.sign(this.w || pull) * STEP_F) * d; this.w = w * this.w < 0 && Math.abs(pull) < STEP_F ? 0 : w; this.th += this.w * d;
    }
  }
  run(from, to, ms) { // CPU の時計で from から to まで。q には、その間に変わったピンが入っている
    let t = from; for (const [at, bit, hi] of this.q) { if (!this.bits) this.calm = ms + 80; const a = Math.min(Math.max(at, t), to); this.move((a - t) / MHZ); t = a; this.bits = hi ? this.bits | 1 << bit : this.bits & ~(1 << bit); const p = PHASE[this.bits]; if (p !== undefined) { let d = (p - this.field) % 8; if (d > 4) d -= 8; if (d <= -4) d += 8; this.field += d; } } this.q.length = 0; this.move((to - t) / MHZ);
    this.rate = follow(this.rate, this.w, 60); const m = Math.round((this.field - this.th) / 8); if (m) { this.field -= m * 8; if (this.bits && ms > this.calm) { this.lost += Math.abs(m); this.slipAt = ms; } } // 電気が入った直後は、近い段に吸いよせられるだけなので、脱調に数えない
    return this.th / TURN_STEPS * 360;
  }
}
const STEP_K = 120000, STEP_D = 110, STEP_F = 3000, PHASE = { 1: 0, 3: 1, 2: 2, 6: 3, 4: 4, 12: 5, 8: 6, 9: 7 };
// NeoPixel（WS2812B）のテープ。1本の線に来る合図の長さを、CPUの時計（1/16マイクロ秒）で測って読む
// 高い時間が約0.56マイクロ秒より長ければ1、短ければ0。緑・赤・青の順の24個で1粒ぶん。50マイクロ秒とぎれると、受けとった色がいっせいに出る
class Strip {
  constructor() { this.now = new Uint32Array(144); this.off(); }
  off() { this.now.fill(0); this.buf = []; this.bits = this.acc = 0; this.up = -1; this.last = 0; this.shows = 0; }
  edge(t, hi) { if (hi) { this.run(t); this.up = t; return; } if (this.up < 0) return; this.acc = this.acc << 1 | (t - this.up >= 9 ? 1 : 0); this.up = -1; this.last = t; if (++this.bits === 24) { const c = this.acc & 0xffffff; this.buf.push((c >> 8 & 255) << 16 | c >> 16 << 8 | c & 255); this.bits = this.acc = 0; } }
  run(t) { if (t - this.last < 800 || this.up >= 0) return; if (this.buf.length) { this.now.set(this.buf.slice(0, 144)); this.shows++; this.buf = []; } this.bits = this.acc = 0; }
  look(n) { let mA = n, lit = 0; const c = Array.from(this.now.subarray(0, n)); for (const x of c) { mA += ((x >> 16) + (x >> 8 & 255) + (x & 255)) / 255 * 20; if (x) lit++; } return { c, lit, mA, shows: this.shows }; } // 1粒の1色で約20mA、消えていても約1mA（部品の資料の目安）
}
