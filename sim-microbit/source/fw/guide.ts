// 感覚変換アプリ 拡張機能：micro:bit 用（MakeCode の JavaScript に貼る）
// 中に入っている加速度センサと、P0・P1 につないだセンサの値をまとめて送り、届いた数で出力を動かす
//   送る      s1:523,s2:410,ax:-12,ay:30,az:-998     受けとる  o1:0〜100、o2:0〜100

// ---- ここを、つなぐ物に合わせて書きかえる ----
const PINS = true          // P0・P1 にセンサをつながないときは false
const O1_SERVO = false     // P2 の出力をサーボにするときは true（false ならモーターや LED）
const O2_SERVO = false     // P8 の出力をサーボにするときは true
// ------------------------------------------------

let o1 = 0
let o2 = 0
let last = 0

function drive(pin: AnalogPin, servo: boolean, value: number) {
    if (servo) {
        pins.servoWritePin(pin, Math.round(value * 1.8))
    } else {
        pins.analogWritePin(pin, Math.round(value * 10.23))
    }
}

function apply(name: string, value: number) {
    value = Math.constrain(value, 0, 100)
    if (name == "o1") {
        o1 = value
        drive(AnalogPin.P2, O1_SERVO, value)
    } else if (name == "o2") {
        o2 = value
        drive(AnalogPin.P8, O2_SERVO, value)
    }
    last = input.runningTime()
}

serial.redirectToUSB()
serial.setBaudRate(BaudRate.BaudRate115200)
serial.setRxBufferSize(64)
input.setAccelerometerRange(AcceleratorRange.FourG)
apply("o1", 0)
apply("o2", 0)
if (!O1_SERVO) pins.analogSetPeriod(AnalogPin.P2, 1000)
if (!O2_SERVO) pins.analogSetPeriod(AnalogPin.P8, 1000)

serial.onDataReceived(serial.delimiters(Delimiters.NewLine), function () {
    let line = serial.readUntil(serial.delimiters(Delimiters.NewLine))
    for (let part of line.split(",")) {
        let kv = part.split(":")
        if (kv.length == 2) {
            apply(kv[0], parseInt(kv[1]))
        }
    }
})

basic.forever(function () {
    let text = ""
    if (PINS) {
        let a = 0
        let b = 0
        // 4回読んで平均し、細かい雑音をならす
        for (let i = 0; i < 4; i++) {
            a += pins.analogReadPin(AnalogReadWritePin.P0)
            b += pins.analogReadPin(AnalogReadWritePin.P1)
        }
        text = "s1:" + Math.round(a / 4) + ",s2:" + Math.round(b / 4) + ","
    }
    // 1000 で 1g（地面に置いたときの重さ）
    text += "ax:" + input.acceleration(Dimension.X) + ",ay:" + input.acceleration(Dimension.Y) + ",az:" + input.acceleration(Dimension.Z)
    serial.writeLine(text)
    // 0.5秒たよりがなければ、モーターや LED を止める（サーボは、いまの角度のまま）
    if (input.runningTime() - last > 500) {
        if (o1 > 0 && !O1_SERVO) {
            o1 = 0
            drive(AnalogPin.P2, false, 0)
        }
        if (o2 > 0 && !O2_SERVO) {
            o2 = 0
            drive(AnalogPin.P8, false, 0)
        }
    }
    basic.pause(10)
})
