// CrossCue との受け渡し（模擬Arduino と共通の決まり、版1）。CrossCue の小窓の中で開かれたときだけ、window.SIM_BRIDGE に口を置く。単独で開いたときは、部品を試すページのまま動く
const ENTRY = '../?sim=microbit';
function view(form) { if (form === 'bar') document.querySelectorAll('dialog[open]').forEach(d => d.close()); document.body.classList.toggle('big', form === 'bar'); wires(); } // side：横の小窓、bar：下の帯（センサと出力だけ）
if (INSIDE) window.SIM_BRIDGE = { v: 1, kind: 'microbit', serial: simSerial, view, gone() { CABLE.port?.end(); CABLE.port = null; } };
else if (location.hash === '#app') location.replace(ENTRY); // 試作4までの「アプリを並べた状態」のアドレス
$('#appb').onclick = () => { location.href = ENTRY; }; new ResizeObserver(() => wires()).observe($('#sim')); document.fonts?.ready.then(() => wires());
