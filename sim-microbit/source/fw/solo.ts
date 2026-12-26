// ひとりで動く：アプリもパソコンもいらない（電池だけで動かせる）
// 振ると o1 が動いてハートが光り、A を押している間は o2 が動く

// ---- ここを、使う物に合わせて書きかえる ----
// 出力。o1、o2 の順に、種類と端子の番号を書く（2 なら P2）
const KIND = ["pwm", "light"]
const PIN = [2, 8]
// "pwm"＝強さ（モーター、ペルチェなど）　"switch"＝入/切（リレーなど）　"servo"＝サーボ　"light"＝LEDや明かり
// ------------------------------------------------

function drive(i: number, value: number) {
    if (i >= KIND.length) return
    const pin = 100 + PIN[i]
    if (KIND[i] == "servo") {
        pins.servoWritePin(pin, Math.round(value * 1.8))
    } else if (KIND[i] == "switch") {
        pins.digitalWritePin(pin, value >= 50 ? 1 : 0)
    } else if (KIND[i] != "none") {
        pins.analogWritePin(pin, Math.round(value * 10.23))
    }
}

for (let i = 0; i < KIND.length; i++) drive(i, 0)
if (KIND.indexOf("servo") < 0) {   // サーボを使うときは、全部が1秒に50回の点滅になる
    for (let i = 0; i < KIND.length; i++) {
        if (KIND[i] == "pwm" || KIND[i] == "light") pins.analogSetPeriod(100 + PIN[i], 1000)
    }
}
basic.showIcon(IconNames.SmallHeart)

input.onGesture(Gesture.Shake, function () {
    drive(0, 100)
    basic.showIcon(IconNames.Heart)
    basic.pause(300)
    drive(0, 0)
    basic.showIcon(IconNames.SmallHeart)
})

basic.forever(function () {
    drive(1, input.buttonIsPressed(Button.A) ? 100 : 0)
})
