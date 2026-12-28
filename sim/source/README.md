# 模擬Arduinoの元のプログラム

- `fw/` … 模擬の中で動かしている2つのスケッチ（`app.ino`、`solo.ino`）と、組み立て方
- `src/` … ページの元のプログラム
- `test/` … 試験

## スケッチの組み立て直し

Ubuntu 24.04 の `gcc-avr`、`avr-libc`、`arduino-core-avr` と、[Servo](https://github.com/arduino-libraries/Servo) 1.3.0、[Adafruit NeoPixel](https://github.com/adafruit/Adafruit_NeoPixel) 1.15.1 を使います。`SERVO=…/Servo/src PIXEL=…/Adafruit_NeoPixel python3 fw/make.py` で `fw/programs.json` ができます（`~/sim/fw` に置いた場合の場所で書いてあります）。

画面でピンや数を変えたときは、スケッチの「つなぐ物に合わせて書きかえる」の表にあたる数字だけを、機械語の中で書きかえます。そのために、表だけを変数にして組み立てています。同じ設定で元のスケッチをそのまま組み立てたものと、同じ動きになることを `test/same.js` で確かめています。

## ページの組み立て

`npm i avr8js@0.21.1` のあと、`AVR8JS=…/avr8js/dist/cjs python3 src/bundle.py 出力フォルダ`。つなぎ方のくわしい説明は `../guide.html` にあり、`node src/page.js 出力フォルダ` は前のページからの案内を作ります。

`src/fast.py` は avr8js の2か所を速くします。`test/exact.js` で、元のものと同じ結果になるかを比べます。

`src/bread/` は、ブレッドボードの配線図の元です。`figs.js` の1つの表から、絵、手順、つながりの試験（`test/bread.js`）を作ります。`../guide.html` の図も、同じ元から作っています。
