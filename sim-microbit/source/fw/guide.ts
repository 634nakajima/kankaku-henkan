// CrossCue 拡張機能：micro:bit 用（MakeCode の JavaScript に貼る）
// 本体のセンサと、端子につないだ物の値を送り、アプリから届いた強さで出力を動かす
//   送る      ax:-12,ay:30,az:-998,a:0,b:1,touch:0,s1:523,s2:410     受けとる  o1:0〜100、o2:0〜100
//             c1:ff8800（NeoPixel の色。明るさもこの中に入っている）

// ---- ここを、使う物に合わせて書きかえる ----
const MOTION = true        // 傾きと振り（ax ay az。1000 で 1g）
const BUTTONS = true       // ボタン（a b。押すと 1）
const TOUCH = true         // 金色のロゴをさわる（touch。さわると 1。V2 だけ）
const LIGHT = false        // 明るさ（light。0〜255）
const SOUND = false        // まわりの音の大きさ（sound。0〜255。V2 だけ）
const DIRECTION = false    // 方角（north 北、east 東。そちらを向くほど大きい。-1000〜1000）。使う前に準備が要る
const HEADING = false      // 方角を角度で（heading。0〜359。北が0、東が90）。北をまたぐと、0と359の間で値が飛ぶ
// 端子。はじめは全部切ってある。つないでいない端子を true にすると、でたらめな値が届く
const TOUCH_P0 = false     // P0 と GND にさわる（t0。両方にさわると 1）
const TOUCH_P1 = false     // P1 と GND にさわる（t1。両方にさわると 1）
const PIN_P0 = false       // P0 につないだセンサ（s1。0〜1023）
const PIN_P1 = false       // P1 につないだセンサ（s2。0〜1023）
// 出力。o1、o2… の順に、種類と端子の番号を、同じ数だけ書く（2 なら P2）
// はじめは "none"（なし）。["screen"] にすると、本体の画面が、反応の強さで光る
const KIND = ["none"]
const PIN = [2]
// "pwm"＝強さ（モーター、ペルチェなど）　"switch"＝入/切（リレーなど）　"servo"＝サーボ　"light"＝LEDや明かり
// "screen"＝本体の画面に出した絵の明るさ　"meter"＝本体の画面の点を、下から順に増やす（どちらも PIN は使わない。画面は1つなので、どちらか1つ）
// "neopixel"＝NeoPixel（WS2812 など。1本だけ。下の「NeoPixel を使うとき」も書きかえる）
// "stepper"＝ステッピングモーターを回し続ける　"stepangle"＝その角度を決める。前に - を付けると逆回り
// 使える端子は 2、8、13、14、15、16。センサをつながなければ 0 と 1 も使える
// 強さ・サーボ・LED は、合わせて4つまで。入/切は、残りの端子ならいくつでも
// ステッピングモーターは端子を4本使う。13 と書くと P13〜P16、0 と書くと P0・P1・P2・P8 を IN1〜IN4 へ
// "screen" で光らせる絵。# の所が光る。. と # を書きかえると、絵が変わる
const PICTURE = images.createImage(`
. # . # .
# # # # #
# # # # #
. # # # .
. . # . .
`)
const FAST = 500           // ステッピングモーターのいちばん速い速さ（段／秒。約4096段で1回転）
const TURN = 360           // "stepangle" のとき、100 で何度まで回すか
// NeoPixel を使うとき：MakeCode の「拡張機能」で neopixel を足し、下の4行の頭の // を消す
let shine: (i: number, color: number) => void = null
let send: () => void = null
//const strip = neopixel.create(100 + PIN[KIND.indexOf("neopixel")], 16, NeoPixelMode.RGB)
//strip.setBrightness(255)
//shine = (i, color) => strip.setPixelColor(i, color)
//send = () => strip.show()
const PIXELS = 16          // 粒の数。上の行の 16 も、同じ数にする
const AMPS = 400           // NeoPixel に使ってよい電流（mA）。超えそうなときは暗くする。電源に合わせる
// ------------------------------------------------

const V2 = control.hardwareVersion().charAt(0) != "1"
const power = KIND.map(k => 0)
const servos_ = KIND.indexOf("servo") >= 0
let heard = 0
let told = -1000

// ---- ステッピングモーター（28BYJ-48 と ULN2003 の基板）----
// micro:bit の「休む」は、4ミリ秒ごとにしか目を覚まさない。そこで、起きるたびに約3ミリ秒のあいだ、
// 決めた時刻に1段ずつ進め、残りの時間で、値を読んだり送ったりする
const START = 300          // 止まった所から、いきなり出してよい速さ（段／秒）
const RAMP = 1500          // それより上は、1秒にこれだけ速くする
const COIL = [1, 3, 2, 6, 4, 12, 8, 9]  // IN1〜IN4 に電気を流す順番（8段で1周）
class StepMotor {
    pins: number[]
    back: boolean          // 逆回り
    turns: boolean         // 角度を決める
    at = 0                 // いまの位置と、目あての位置（段）
    to = 0
    way = 1                // 進む向き
    speed = 0              // いまの速さ（段／秒）
    gap = 0                // 1段の長さと、次の段までの時間（マイクロ秒）
    wait = 0
    phase = 0
    rest = 0               // 止まった時刻
    live = true            // コイルに電気が流れているか

    constructor(public i: number) {
        this.pins = PIN[i] == 0 ? [0, 1, 2, 8] : [PIN[i], PIN[i] + 1, PIN[i] + 2, PIN[i] + 3]
        this.back = KIND[i].charAt(0) == "-"
        this.turns = KIND[i].indexOf("stepangle") >= 0
        this.coils(COIL[0])  // はじめに少しだけ電気を流し、中の磁石をそろえる
    }
    coils(bits: number) {
        for (let k = 0; k < 4; k++) pins.digitalWritePin(100 + this.pins[k], (bits >> k) & 1)
    }
    step() {
        this.at += this.way
        this.phase = (this.phase + (this.back ? -this.way : this.way)) & 7
        this.coils(COIL[this.phase])
        if (this.turns && this.at == this.to && this.speed <= START) this.speed = 0  // 着いた。速いときは止まりきれないので、行きすぎてから戻る
    }
    plan(ms: number) {     // 次の速さを決める。ms は、前に決めてからの時間
        const now = input.runningTime()
        const more = Math.idiv(RAMP * ms, 1000)
        let want = 0
        if (!this.turns) {
            want = Math.idiv(FAST * power[this.i], 100)
        } else {
            const left = Math.abs(this.to - this.at)
            const way = this.to < this.at ? -1 : 1
            const brake = Math.idiv(this.speed * this.speed - START * START, 2 * RAMP)
            if (left == 0 && this.speed <= START) this.speed = 0
            else if (way != this.way && (this.speed > 0 || now - this.rest < 50)) want = 0  // 向きを変える前に、いちど止まる
            else {
                this.way = way
                want = left > brake ? FAST : Math.min(START, FAST)
            }
        }
        const was = this.speed
        if (want > was) this.speed = Math.min(want, Math.max(was + more, START))
        else if (want < was) this.speed = was - more > START ? Math.max(want, was - more) : want
        if (this.speed > 0) {
            this.gap = Math.idiv(1000000, this.speed)
            if (was == 0) this.wait = 0
            else if (this.wait > this.gap) this.wait = this.gap
            if (!this.live) {
                this.live = true
                this.coils(COIL[this.phase])
                this.wait = 3000
            }
            this.rest = now
        } else if (this.live && now - this.rest > 200) {  // 止まったら電気を切る（熱くなるのを防ぐ）
            this.live = false
            this.coils(0)
        }
    }
}
const motors: StepMotor[] = []

function runMotors() {
    const WORK = V2 ? 3000 : 4500      // 1回起きるたびに、段を進めるのに使う時間（V1 は6ミリ秒ごと）
    let last = input.runningTimeMicros()
    let planned = input.runningTime()
    while (true) {
        const ms = input.runningTime() - planned
        if (ms >= 10) {
            planned += ms
            for (let m of motors) m.plan(ms)
        }
        const from = input.runningTimeMicros()
        while (true) {
            const now = input.runningTimeMicros()
            const gone = (now - last) & 0x3fffffff
            last = now
            let next: StepMotor = null
            for (let m of motors) {
                m.wait -= gone
                if (m.speed > 0 && (!next || m.wait < next.wait)) next = m
            }
            if (!next) break
            const used = (now - from) & 0x3fffffff
            if (used + next.wait > WORK + 400) break       // 次に起きたときにまわす
            if (next.wait > 0) control.waitMicros(Math.max(1, Math.min(next.wait, WORK - used)))
            next.step()
            next.wait = Math.max(next.wait + next.gap, Math.idiv(next.gap * 7, 10))
        }
        basic.pause(0)
    }
}
// ----------------------------------------------------------------

let tint = 0xffffff          // NeoPixel のいまの色
function paint(value: number) {  // value％ぶんの粒を、いまの色で光らせる
    if (!send) return
    const lit = Math.idiv(256 * PIXELS * value, 100)
    const r = (tint >> 16) & 255, g = (tint >> 8) & 255, b = tint & 255
    const need = Math.idiv((r + g + b) * 20 * Math.idiv(lit + 255, 256), 255)  // 1粒の1色で約20mA
    const room = Math.max(AMPS - PIXELS, 0)                                   // 消えていても、1粒に約1mA使う
    const k = need > room ? Math.idiv(256 * room, need) : 256
    for (let i = 0; i < PIXELS; i++) {
        const q = (Math.constrain(lit - 256 * i, 0, 256) * k) >> 8            // 端の粒は、途中の明るさにする
        shine(i, (((r * q) >> 8) << 16) | (((g * q) >> 8) << 8) | ((b * q) >> 8))
    }
    send()
}

// 本体の画面を、value％の明るさか、点の数で光らせる
function screen(value: number, meter: boolean) {
    let bright = Math.idiv(255 * value, 100)
    if (!V2 && LIGHT) bright = value >= 50 ? 255 : 0   // V1 で明るさを測るときは、点の濃さを変えられない
    const dots = Math.idiv(25 * value + 99, 100)       // 0 のときだけ、全部消える
    for (let y = 0; y < 5; y++) {
        for (let x = 0; x < 5; x++) {
            const on = meter ? (4 - y) * 5 + x < dots : PICTURE.pixel(x, y)
            led.plotBrightness(x, y, on ? (meter ? 255 : bright) : 0)
        }
    }
}

function drive(i: number, value: number) {
    power[i] = Math.constrain(value, 0, 100)
    const kind = KIND[i]
    const pin = 100 + PIN[i]
    if (kind.indexOf("step") >= 0) {   // 速さは、次に起きたときに決まる
        for (let m of motors) if (m.i == i) m.to = Math.idiv(Math.idiv(4096 * TURN, 360) * power[i], 100)
    } else if (kind == "servo") {
        pins.servoWritePin(pin, Math.round(power[i] * 1.8))
    } else if (kind == "switch") {
        pins.digitalWritePin(pin, power[i] >= 50 ? 1 : 0)  // 50以上で入
    } else if (kind == "neopixel") {
        paint(power[i])
    } else if (kind == "screen" || kind == "meter") {
        screen(power[i], kind == "meter")
    } else if (kind != "none") {
        pins.analogWritePin(pin, Math.round(power[i] * 10.23))
    }
}

// 4回読んで平均し、細かい雑音をならす
function read(pin: AnalogReadWritePin): number {
    let sum = 0
    for (let i = 0; i < 4; i++) {
        sum += pins.analogReadPin(pin)
    }
    return Math.round(sum / 4)
}

// 値と出力の種類をアプリに知らせる「# out o1=pwm,o2=light」「# in a=button,b=button,touch=button」
function tell() {
    let outs = ""
    for (let i = 0; i < KIND.length; i++) {
        const kind = KIND[i] == "screen" || KIND[i] == "meter" ? "light" : KIND[i].replace("-", "")  // 本体の画面は、アプリでは LED と同じ扱い
        if (kind != "none") outs += ",o" + (i + 1) + "=" + kind
    }
    if (outs) serial.writeLine("# out " + outs.substr(1))
    let ins = ""
    if (BUTTONS) ins += ",a=button,b=button"
    if (TOUCH && V2) ins += ",touch=button"
    if (TOUCH_P0) ins += ",t0=button"
    if (TOUCH_P1) ins += ",t1=button"
    if (ins) serial.writeLine("# in " + ins.substr(1))
}

serial.redirectToUSB()
serial.setBaudRate(BaudRate.BaudRate115200)
serial.setRxBufferSize(128)
serial.setWriteLinePadding(0)
input.setAccelerometerRange(AcceleratorRange.FourG)
for (let i = 0; i < KIND.length; i++) {
    if (KIND[i].indexOf("step") >= 0) motors.push(new StepMotor(i))
    else drive(i, 0)
}
// 方角の準備。まだのときだけ、画面に「TILT TO FILL SCREEN」と流れる。ボードを傾けて全部の点をつけると、終わって先へ進む
// 済んだ準備はボードが覚える。やり直すときは、A を押したまま電源を入れ直す（またはリセットする）
if (DIRECTION || HEADING) {
    basic.pause(200)
    if (input.buttonIsPressed(Button.A)) input.calibrateCompass()
    else input.compassHeading()
}
// 強さと LED は、1秒に1000回の点滅で変える。サーボを使うときは、全部が1秒に50回になる（部品のつくりで、別々にはできない）
if (!servos_) {
    for (let i = 0; i < KIND.length; i++) {
        if (KIND[i] == "pwm" || KIND[i] == "light") pins.analogSetPeriod(100 + PIN[i], 1000)
    }
}
if (motors.length > 0) control.inBackground(runMotors)

serial.onDataReceived(serial.delimiters(Delimiters.NewLine), function () {
    let line = serial.readUntil(serial.delimiters(Delimiters.NewLine))
    for (let part of line.split(",")) {
        let kv = part.split(":")
        let i = parseInt(kv[0].substr(1)) - 1
        if (kv.length == 2 && kv[0].charAt(0) == "c") tint = parseInt(kv[1], 16)  // 色は、すぐ後ろの o1 などといっしょに届く
        if (kv.length == 2 && kv[0].charAt(0) == "o" && i >= 0 && i < KIND.length) {
            drive(i, parseInt(kv[1]))
            heard = input.runningTime()
        }
    }
})

// 1秒に50回、値を送る
loops.everyInterval(20, function () {
    let text = ""
    if (MOTION) {
        text += ",ax:" + input.acceleration(Dimension.X) + ",ay:" + input.acceleration(Dimension.Y) + ",az:" + input.acceleration(Dimension.Z)
    }
    if (BUTTONS) {
        text += ",a:" + (input.buttonIsPressed(Button.A) ? 1 : 0) + ",b:" + (input.buttonIsPressed(Button.B) ? 1 : 0)
    }
    if (TOUCH && V2) text += ",touch:" + (input.logoIsPressed() ? 1 : 0)  // V1 で読むとプログラムが止まるので、V2 のときだけ
    if (LIGHT) text += ",light:" + input.lightLevel()
    if (SOUND && V2) text += ",sound:" + input.soundLevel()
    if (DIRECTION || HEADING) {
        const h = input.compassHeading()
        if (h >= 0) {                  // 準備の途中は、マイナスの数が返る
            if (DIRECTION) text += ",north:" + Math.round(1000 * Math.cos(h * Math.PI / 180)) + ",east:" + Math.round(1000 * Math.sin(h * Math.PI / 180))
            if (HEADING) text += ",heading:" + h
        }
    }
    if (TOUCH_P0) text += ",t0:" + (input.pinIsPressed(TouchPin.P0) ? 1 : 0)
    else if (PIN_P0) text += ",s1:" + read(AnalogReadWritePin.P0)
    if (TOUCH_P1) text += ",t1:" + (input.pinIsPressed(TouchPin.P1) ? 1 : 0)
    else if (PIN_P1) text += ",s2:" + read(AnalogReadWritePin.P1)
    if (text) serial.writeLine(text.substr(1))

    let now = input.runningTime()
    if (now - told >= 1000) {          // 1秒に1回。あとからつないだアプリにも伝わる
        told = now
        tell()
    }
    // 0.5秒たよりがなければ、モーターや LED を止める（サーボと角度は、最後に決めた所のまま）
    if (now - heard > 500) {
        for (let i = 0; i < KIND.length; i++) {
            if (power[i] > 0 && KIND[i] != "servo" && KIND[i].indexOf("stepangle") < 0) drive(i, 0)
        }
    }
})
