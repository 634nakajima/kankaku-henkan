// 感覚変換アプリ 拡張機能：micro:bit 用（MakeCode の JavaScript に貼る）
// 本体のセンサと、端子につないだ物の値を送り、アプリから届いた強さで出力を動かす
//   送る      ax:-12,ay:30,az:-998,a:0,b:1,s1:523,s2:410     受けとる  o1:0〜100、o2:0〜100

// ---- ここを、使う物に合わせて書きかえる ----
const MOTION = true        // 傾きと振り（ax ay az。1000 で 1g）
const BUTTONS = true       // ボタン（a b。押すと 1）
const LIGHT = false        // 明るさ（light。0〜255）
const SOUND = false        // まわりの音の大きさ（sound。0〜255。V2 だけ）
const PIN_P0 = true        // P0 につないだセンサ（s1。0〜1023）。つながないときは false
const PIN_P1 = true        // P1 につないだセンサ（s2。0〜1023）。つながないときは false
// 出力の種類："pwm"＝強さ（振動モーター、DCモーター、ペルチェなど）、"switch"＝入/切（リレー、SSRなど）、
// "light"＝LEDや明かり、"servo"＝サーボ、"none"＝なし。前の版の "motor" は "pwm" と同じ
// モーターやリレーは、端子に直接つながず、ドライバと別の電源を通す
const O1: string = "pwm"   // P2 につなぐ物
const O2: string = "light" // P8 につなぐ物
// ------------------------------------------------

const V2 = control.hardwareVersion().charAt(0) != "1"
let o1 = 0
let o2 = 0
let heard = 0
let told = -1000

function drive(pin: AnalogPin, onoff: DigitalPin, kind: string, value: number) {
    if (kind == "servo") {
        pins.servoWritePin(pin, Math.round(value * 1.8))
    } else if (kind == "switch") {
        pins.digitalWritePin(onoff, value >= 50 ? 1 : 0)
    } else if (kind != "none") {
        pins.analogWritePin(pin, Math.round(value * 10.23))
    }
}

function apply(name: string, value: number) {
    value = Math.constrain(value, 0, 100)
    if (name == "o1") {
        o1 = value
        drive(AnalogPin.P2, DigitalPin.P2, O1, value)
    } else if (name == "o2") {
        o2 = value
        drive(AnalogPin.P8, DigitalPin.P8, O2, value)
    }
    heard = input.runningTime()
}

// 4回読んで平均し、細かい雑音をならす
function read(pin: AnalogReadWritePin): number {
    let sum = 0
    for (let i = 0; i < 4; i++) {
        sum += pins.analogReadPin(pin)
    }
    return Math.round(sum / 4)
}

serial.redirectToUSB()
serial.setBaudRate(BaudRate.BaudRate115200)
serial.setRxBufferSize(64)
serial.setWriteLinePadding(0)
input.setAccelerometerRange(AcceleratorRange.FourG)
apply("o1", 0)
apply("o2", 0)
// 強さと明かりは、1秒に1000回の点滅で強さを変える
if (O1 == "pwm" || O1 == "motor" || O1 == "light") pins.analogSetPeriod(AnalogPin.P2, 1000)
if (O2 == "pwm" || O2 == "motor" || O2 == "light") pins.analogSetPeriod(AnalogPin.P8, 1000)

serial.onDataReceived(serial.delimiters(Delimiters.NewLine), function () {
    let line = serial.readUntil(serial.delimiters(Delimiters.NewLine))
    for (let part of line.split(",")) {
        let kv = part.split(":")
        if (kv.length == 2) {
            apply(kv[0], parseInt(kv[1]))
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
    if (LIGHT) text += ",light:" + input.lightLevel()
    if (SOUND && V2) text += ",sound:" + input.soundLevel()
    if (PIN_P0) text += ",s1:" + read(AnalogReadWritePin.P0)
    if (PIN_P1) text += ",s2:" + read(AnalogReadWritePin.P1)
    if (text) serial.writeLine(text.substr(1))

    let now = input.runningTime()
    // 1秒に1回、値と出力の種類をアプリに知らせる
    if (now - told >= 1000) {
        told = now
        let outs = ""
        if (O1 != "none") outs += ",o1=" + (O1 == "motor" ? "pwm" : O1)
        if (O2 != "none") outs += ",o2=" + (O2 == "motor" ? "pwm" : O2)
        if (outs) serial.writeLine("# out " + outs.substr(1))
        if (BUTTONS) serial.writeLine("# in a=button,b=button")
    }
    // 0.5秒たよりがなければ、出力を止める（サーボは、いまの角度のまま）
    if (now - heard > 500) {
        if (o1 > 0 && O1 != "servo") apply("o1", 0)
        if (o2 > 0 && O2 != "servo") apply("o2", 0)
    }
})
