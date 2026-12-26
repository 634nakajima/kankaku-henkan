// ひとりで動く：アプリもパソコンもいらない（電池だけで動かせる）
// 振ると P2 が動いてハートが光り、A を押している間は P8 が動く

// ---- ここを、使う物に合わせて書きかえる ----
const O1: string = "motor" // P2 につなぐ物："motor"、"light"、"servo"、"none"
const O2: string = "light" // P8 につなぐ物：同じ
// ------------------------------------------------

function drive(pin: AnalogPin, kind: string, value: number) {
    if (kind == "servo") {
        pins.servoWritePin(pin, Math.round(value * 1.8))
    } else if (kind != "none") {
        pins.analogWritePin(pin, Math.round(value * 10.23))
    }
}

drive(AnalogPin.P2, O1, 0)
drive(AnalogPin.P8, O2, 0)
if (O1 == "motor" || O1 == "light") pins.analogSetPeriod(AnalogPin.P2, 1000)
if (O2 == "motor" || O2 == "light") pins.analogSetPeriod(AnalogPin.P8, 1000)
basic.showIcon(IconNames.SmallHeart)

input.onGesture(Gesture.Shake, function () {
    drive(AnalogPin.P2, O1, 100)
    basic.showIcon(IconNames.Heart)
    basic.pause(300)
    drive(AnalogPin.P2, O1, 0)
    basic.showIcon(IconNames.SmallHeart)
})

basic.forever(function () {
    drive(AnalogPin.P8, O2, input.buttonIsPressed(Button.A) ? 100 : 0)
})
