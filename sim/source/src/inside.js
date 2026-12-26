// CrossCue との受け渡し。CrossCue の小窓の中で開かれたときだけ、window.SIM_BRIDGE に口を置く（決まりは 受け渡しの決まり.md）
// 単独のページとして開いたときは、部品を試すページのまま動く
function view(form) { if (form === 'bar') document.querySelectorAll('dialog[open]').forEach(d => d.close()); document.body.classList.toggle('big', form === 'bar'); wires(); } // side：横の小窓、bar：下の帯（センサと出力だけ）
if (INSIDE) { document.body.classList.add('withapp'); view('side'); window.SIM_BRIDGE = { v: 1, kind: 'arduino', serial: simSerial, view, gone() { CABLE.port?.end(); CABLE.port = null; } }; }
else if (location.hash === '#app') location.replace(ENTRY); // 前の形の「アプリを並べた状態」のアドレス
$('#appb').onclick = () => { location.href = ENTRY; }; new ResizeObserver(() => wires()).observe($('#sim')); document.fonts?.ready.then(() => wires());
