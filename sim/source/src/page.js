// 前の版のつなぎ方ガイド（wiring.html）の場所に、いまのページ（../guide.html）への案内を置く： node page.js 出力フォルダ
require('fs').writeFileSync(process.argv[2] + '/wiring.html', `<!DOCTYPE html>
<html lang="ja"><head><meta charset="utf-8"><title>部品のつなぎ方</title><meta name="viewport" content="width=device-width,initial-scale=1"><style>body{margin:0;min-height:100vh;display:grid;place-content:center;padding:24px;background:#e8f3f4;color:#1d1a26;font:500 17px/1.8 "Hiragino Maru Gothic ProN","BIZ UDPGothic","Yu Gothic UI",Meiryo,sans-serif;text-align:center}a{color:inherit;font-weight:700}</style></head><body>
<p>つなぎ方の説明は、アプリのページにまとめました。</p><p><a id="go" href="../guide.html">センサと機器のつなぎ方</a></p><p><a href="./">模擬Arduinoへ</a></p>
<script>const u = '../guide.html' + (/^#(pwm|switch|servo|stepper|light|button|pins)$/.test(location.hash) ? location.hash : ''); document.getElementById('go').href = u; location.replace(u);</script></body></html>`);
