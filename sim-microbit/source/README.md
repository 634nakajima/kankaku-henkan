# 模擬ボード（micro:bit のプログラム用）の元のプログラム

Microsoft MakeCode の micro:bit シミュレータとコンパイラ（どちらも MIT License）を、画面の中のボードとして使えるようにしたものです。

- `fw/` … 用意したプログラム。`guide.ts`（アプリとつなぐ。つなぎ方のページと同じもの）、`solo.ts`（ひとりで動く）
- `src/` … ページの元のプログラム
- `test/` … 画面なしの試験

## 組み立て

`vendor/` に、npm の次の2つから4つのファイルと、GitHub の次の2つの中身（LICENSE も）を置きます。

- `pxt-core@13.3.3` の `built/web/pxtsim.js` と `built/web/pxtworker.js`
- `pxt-microbit@9.1.3` の `built/sim.js` と `built/target.json`
- `microsoft/pxt-neopixel` の v0.7.7（`vendor/pxt-neopixel/`）と `microsoft/pxt-ws2812b` の v0.1.1（`vendor/pxt-ws2812b/`）

`node src/target.js vendor/target.json vendor/target-small.json` のあと、`python3 src/bundle.py out` で `out/index.html` ができます。

## 試験

`node test/behave.js` は、値、合図、時間切れ、ボタン、サーボ、書きまちがいなどを確かめます。`node test/page.js` は、組み立てたページの中身だけで動くかを確かめます。

## もとのシミュレータから変えた所

- 時計を、ページの負荷で狂わない模擬の時計に替えた（`clock.js`）
- シリアル通信の受信は、もとは空なので作った。文字の速さ、受信の箱の大きさ、送り終わるまでの待ちも、micro:bit V2 の公開プログラム（codal）に合わせた（`board.js`、`target.js`）
- 端子の読み書きを、画面の部品につないだ（`board.js`、`parts.js`）
- ボードの絵は使わず、描き直した（`look.js`）
- つなぎ方のページ（guide.html）の micro:bit 用プログラムが変わったら、`python3 test/guide.py guide.html --take` で `fw/guide.ts` に取り込む。違ったままだと、画面の説明に「新しくなりました」と出る
- 出力は、模擬Arduino と同じく信号の種類（強さ、入/切、サーボ、ステッピング、LED）で分ける。`src/board.js` の `Pwm` は、V2 の「同時に4本まで、くり返しの長さは共通」をまねる（codal-nrf52 の `NRF52Pin.cpp`）
- つなぎ方のページのプログラムは、はじめは何もつながない設定（`KIND = ["none"]`）。模擬は、画面の部品の選び方を文に写すので（`ui.js` の `fit`）、はじめから o1 に「強さ」、o2 に LED がつながる
- 本体の画面（`"screen"`、`"meter"`）は端子を使わない。`pinsOf` が空になり、カードの絵は、ボードのLEDの値をそのまま写す
- 方角は、つまみの値を `compassState.heading` に入れる。準備（傾けて点をつける）は出さない。端子にさわるのは、部品「端子にさわる」を選ぶと `TOUCH_P0`、`TOUCH_P1` に写る
- `test/step.js` はステッピングモーターの試験。`COST=1.5 FAST=500,600 node test/step.js` で、1行送るたびの計算が重いときも見られる
- NeoPixel は、本物の拡張機能（pxt-neopixel）をそのまま組み込み、最後の「テープへ送る」だけを `src/board.js` の `sendBufferAsm` で受ける。送る間は割りこみが止まることと、そのときのシリアルの受けとり方も、V2 の公開プログラムに合わせた。`test/neo.js` で試す
- CrossCue の小窓（`?with=crosscue`）の中では、`window.SIM_BRIDGE`（`v`、`kind`、`serial`、`view('side'|'bar')`、`gone()`）でつながる。模擬Arduino と共通の決まり（版1）。単独のページの「CrossCueと一緒に使う」は、`../?sim=microbit` へ移る
