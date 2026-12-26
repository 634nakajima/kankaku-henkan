// スマホの画面
const $ = s => document.querySelector(s), show = id => { for (const x of ['p-none', 'p-start', 'p-qr', 'pad', 'p-end']) $('#' + x).hidden = x !== id; $('#lic').hidden = id === 'pad' || id === 'p-qr'; }, FAKE = /[?&]fake\b/.test(location.search); // ?fake：試験用。センサの代わりに、作った値を送る
const S = new Sense(isApple()), G = new Giver({ change, order }), nowT = () => performance.now(); let shownAt = 0, reply = '', lock = null, moveAt = -1e9, sentAt = -1e9, motionOK = true, began = 0;
const turn = () => typeof window.orientation === 'number' ? window.orientation : screen.orientation?.angle || 0;
function change(s) {
  if (s !== 'on') quiet(); if (s === 'bye' || s === 'off') outs([]);
  if (s === 'on') { show('pad'); $('#pad').classList.remove('lost'); $('#state').textContent = 'つながっています'; hello(); awake(); fit(); } else if (s === 'lost') { show('pad'); $('#pad').classList.add('lost'); $('#state').textContent = '切れました。つなぎ直しています…'; } else if (s === 'bye') { show('p-end'); $('#endname').textContent = 'パソコンの側で切れました'; sleepy(); }
}
function order(s) { if (s[0] === '~') { if (canBuzz() && use.includes('buzz') && !document.hidden) { shownAt2 = nowT(); B.run(s); } return; } if (s[0] === '=') return play(readOut(s)); if (s.startsWith('outs')) return outs(s.split(' ').slice(1)); if (s.startsWith('want ')) { const w = s.split(' ').slice(1); for (const k in S.send) S.send[k] = w.includes(k); $('#padname').textContent = [S.send.move && '傾ける、振る', S.send.turn && '回す', S.send.touch && 'さわる'].filter(Boolean).join('、') || '何も送っていません'; $('#padnote').hidden = !S.send.touch; } }
const hello = () => G.say('info ' + JSON.stringify({ kind: isApple() ? 'iPhone・iPad' : /Android/.test(navigator.userAgent) ? 'Android' : 'そのほか', motion: nowT() - moveAt < 1000, flip: S.sign !== S.first, seen: S.seen, rate: Math.round(rate), buzz: canBuzz(), way }));
/* 出力：振動と画面の色 */
const canBuzz = () => FAKE ? !/[?&]nobuzz\b/.test(location.search) : typeof navigator.vibrate === 'function' && G.me?.os === 2, B = new Buzz(p => FAKE ? ((window.buzzLog ||= []).push([Math.round(nowT()), p]), true) : canBuzz() && navigator.vibrate(p)); let outN = 0, use = [], shown = null, shownAt2 = 0;
function outs(L) { use = L; outN = 0; B.id = 0; $('#feel').hidden = !L.includes('buzz') || !canBuzz(); const on = L.includes('screen'); $('#pad').classList.toggle('stage', on); $('#cant').hidden = !L.includes('buzz') || canBuzz(); if (!L.includes('buzz')) B.stop(); glow(null); }
function glow(o) { shown = o; const lit = !!o && o.part > 0 && o.col !== '#000000'; $('#glow').style.background = glowOf(o); $('#pad').classList.toggle('lit', lit); }
function play(o) { if (!o || o.n <= outN) return; outN = o.n; shownAt2 = nowT(); if (use.includes('screen')) glow(o); }
const quiet = () => { B.stop(); if (shown) glow(null); }; setInterval(() => { if (nowT() - shownAt2 > 300) { if (shown) glow(null); B.stop(); } }, 30); // パソコンの便りが途切れたら、色も震えも自分で止める
/* 震えを頼んでいる間だけ、画面の上に印を出す。印が消えても震えていれば、スマホの側の止まり方が原因 */
(function mark() { requestAnimationFrame(mark); const m = $('#mark'); if (m.hidden === B.on) m.hidden = !B.on; })();
/* 震え方をくらべる。way：1と2は出力のバーにその場で合わせる、3と4は先に決めた並びを渡す。奇数はすーっなどを粒で表し、偶数は震わせない。選んだものは、このスマホに覚えて、パソコンに知らせる */
const FEEL = 'kankaku-phone-way', FEELS = [['すーっなど、ゆるやかなエフェクト', ['1 つぶで震える', '2 震えない'], () => (way - 1) % 2, i => (way > 2 ? 3 : 1) + i], ['震えのタイミング', ['3 バーに合わせる', '4 先にまとめて送る'], () => way > 2 ? 1 : 0, i => i * 2 + 1 + (way - 1) % 2]]; var way = 1; try { way = [1, 2, 3, 4].find(n => n === +localStorage.getItem(FEEL)) || 1; } catch (e) { }
for (const [title, names, at, to] of FEELS) { const h = document.createElement('span'); h.textContent = title; $('#feel').append(h); names.forEach((name, i) => { const b = document.createElement('button'); b.textContent = name; b.at = () => at() === i; b.onclick = () => { way = to(i); try { localStorage.setItem(FEEL, way); } catch (e) { } feelMark(); if (G.state === 'on') hello(); }; $('#feel').append(b); }); }
function feelMark() { for (const b of $('#feel').querySelectorAll('button')) b.setAttribute('aria-pressed', b.at()); } feelMark();
/* センサ */
let rate = 0, prev = 0; const onMotion = (a, r) => { const t = nowT(); if (a && a.x !== null) moveAt = t; if (prev) rate += (1000 / Math.max(1, t - prev) - rate) * .05; prev = t; S.motion(a, r); if (t - moveAt < 500) send(t); };
function send(t) { if (G.state !== 'on' || t - sentAt < 8) return; sentAt = t; const s = S.row(t); if (s) G.row(s, t); } // センサの値が届くたびに送る（毎秒およそ60回）
setInterval(() => { const t = nowT(); if (t - moveAt > 100) send(t); }, 20); // 動きのセンサがないときは、こちらの間隔で送る
setInterval(() => { if (G.state === 'on') { G.row('# in pax=value,pay=value,paz=value,pgx=value,pgy=value,pgz=value,pt=button,pn=value,px=value,py=value,pv=value'); hello(); } }, 1000);
async function ask() { // iPhone は、ボタンを押したその時にだけ、許可をたずねられる
  const L = [globalThis.DeviceMotionEvent, globalThis.DeviceOrientationEvent].filter(E => typeof E?.requestPermission === 'function').map(E => E.requestPermission().catch(e => (console.warn(e), 'denied'))); motionOK = (await Promise.all(L)).every(x => x === 'granted');
  if (FAKE) { let k = 0; const f = () => { const t = nowT() / 1000, w = window.fakeMove?.(t) || { b: 25 * Math.sin(t * 2), g: 20 * Math.cos(t * 1.7), a: [0, 0, 0] }, u = upOf(w.b, w.g), q = isApple() ? -G0 : G0; S.orient(w.b, w.g); onMotion({ x: u[0] * q + (w.a[0] || 0) * (q < 0 ? 1 : -1), y: u[1] * q + (w.a[1] || 0) * (q < 0 ? 1 : -1), z: u[2] * q + (w.a[2] || 0) * (q < 0 ? 1 : -1) }, { alpha: 50 * Math.cos(t * 2), beta: -34 * Math.sin(t * 1.7), gamma: 0 }); }; const G0 = 9.80665; setInterval(f, 1000 / 60); return; }
  addEventListener('deviceorientation', e => S.orient(e.beta, e.gamma)); addEventListener('devicemotion', e => onMotion(e.accelerationIncludingGravity, e.rotationRate));
}
/* 画面が消えないようにする */
async function awake() { try { lock = await navigator.wakeLock?.request('screen'); } catch (e) { lock = null; } } const sleepy = () => { lock?.release?.().catch(() => 0); lock = null; };
document.addEventListener('visibilitychange', () => { if (document.hidden) { S.liftAll(); quiet(); return; } if (G.state === 'on' || G.state === 'lost' || G.state === 'show') { awake(); G.poke(); } });
/* さわる */
const pad = $('#pad'), at = e => { const r = pad.getBoundingClientRect(); return [(e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height]; }, touch = e => { S.touch(e.pointerId, ...at(e), e.timeStamp || nowT(), turn()); };
pad.addEventListener('pointerdown', e => { if (e.target.closest('#stop,#feel')) return; e.preventDefault(); try { pad.setPointerCapture(e.pointerId); } catch (x) { } touch(e); dot(e); }); pad.addEventListener('pointermove', e => { if (S.fingers.has(e.pointerId)) { touch(e); dot(e); } }); for (const n of ['pointerup', 'pointercancel', 'lostpointercapture']) pad.addEventListener(n, e => { S.lift(e.pointerId); spots.delete(e.pointerId); });
for (const n of ['touchstart', 'touchmove', 'gesturestart', 'contextmenu', 'selectstart']) pad.addEventListener(n, e => { if (!e.target.closest?.('#stop,#feel')) e.preventDefault(); }, { passive: false });
const spots = new Map(), dc = $('#dots'), dg = dc.getContext('2d'); const dot = e => { spots.set(e.pointerId, [e.clientX, e.clientY]); }; function fit() { const k = Math.min(2, devicePixelRatio || 1); dc.width = innerWidth * k; dc.height = innerHeight * k; dg.setTransform(k, 0, 0, k, 0, 0); } addEventListener('resize', fit); (function paint() { requestAnimationFrame(paint); if (pad.hidden) return; dg.clearRect(0, 0, innerWidth, innerHeight); if (pad.classList.contains('stage')) return; dg.fillStyle = '#fff'; dg.strokeStyle = '#1d1a26'; dg.lineWidth = 4; for (const [x, y] of spots.values()) { dg.beginPath(); dg.arc(x, y, 44, 0, 7); dg.fill(); dg.stroke(); } })();
/* 流れ */
async function start() {
  const b = $('#go'); b.disabled = true; try { awake(); const wait = ask(); await wait; if (!globalThis.RTCPeerConnection) throw Error('NORTC'); const real = (() => { try { return unpack(location.hash.slice(1)).ask; } catch (e) { return false; } })(); let cam = null; if (real && isApple()) try { cam = await navigator.mediaDevices.getUserMedia({ video: true }); } catch (e) { console.warn(e); } // iPhone は番地を隠すので、うまくいかなかったあとだけカメラの許可をもらい、本当の番地を入れる。映像は使わず、すぐに止める
    try { reply = await G.answer(location.hash.slice(1)); } finally { cam?.getTracks().forEach(t => t.stop()); } drawReply(); shownAt = nowT(); lookNet(); setTimeout(() => { if (!FAKE && nowT() - moveAt > 1200) note(motionOK ? '動きのセンサの値が届いていません。このまま続けると、画面をさわった値だけを送ります。' : '動きのセンサが許可されませんでした。このまま続けると、画面をさわった値だけを送ります。傾きも使うときは、このページを閉じ、QRコードを読み直して「許可」を選んでください。'); }, 1300); }
  catch (e) { console.error(e); show('p-end'); $('#endname').textContent = 'つなぐ用意ができませんでした'; $('#endnote').textContent = e.message === 'NORTC' ? 'このブラウザでは使えません。iPhoneはSafari、AndroidはChromeで、QRコードを読み直してください。' : /前の版/.test(e.message) ? 'パソコンのページが古い版です。パソコンのページを再読み込みして、新しいQRコードを読んでください。' : e.message === 'NOHOST' ? 'Wi-Fiにつながっているか確かめて、QRコードを読み直してください。' : 'QRコードが古いか、途中で切れています。パソコンに出ているQRコードを、もう一度読んでください。'; } b.disabled = false;
}
const note = t => { $('#note').textContent = t; $('#note').hidden = false; };
function drawReply() { show('p-qr'); $('#note').hidden = $('#stuck').hidden = true; const q = qrcode(0, 'M'); q.addData(reply, 'Byte'); q.make(); const n = q.getModuleCount(), k = 12, w = (n + 8) * k, c = $('#qr'), g = c.getContext('2d'); c.width = c.height = w; g.fillStyle = '#fff'; g.fillRect(0, 0, w, w); g.fillStyle = '#000'; for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) if (q.isDark(y, x)) g.fillRect((x + 4) * k, (y + 4) * k, k, k); }
$('#go').onclick = start; $('#stop').onclick = () => { quiet(); G.close(); outs([]); show('p-end'); $('#endname').textContent = '切りました'; sleepy(); }; $('#copy').onclick = async () => { try { await navigator.clipboard.writeText(reply); $('#copy').textContent = 'コピーしました'; } catch (e) { $('#copy').textContent = 'コピーできませんでした'; } setTimeout(() => $('#copy').textContent = '文字でコピー', 1800); };
const SET17 = 'スマホの「設定」→「アプリ」→「Chrome」→「権限」→「付近のデバイス」を「許可する」にします。Android 17からは、これが要ります。項目がなければ、とばします。許可したら、この画面に戻ってください。';
async function lookNet() { // QRコードを見せている間、パソコンと通信できているかを見て、進まないときの案内を出す
  if (G.state !== 'show') return; const d = await G.diag().catch(() => null); if (d) { $('#live').textContent = d.back ? 'パソコンとの通信が通りました' : d.got ? 'パソコンの合図が届きました。返事を待っています' : ''; $('#diag').textContent = d.text; if (nowT() - shownAt > 25000 && !d.back) { $('#stuckhow').textContent = (G.me?.os === 2 ? SET17 : '') + '2台を同じWi-Fiにつなぎ、スマホのVPNは切ります。'; $('#stuck').hidden = false; } } setTimeout(lookNet, 1000);
}
$('#diagcopy').onclick = async () => { try { await navigator.clipboard.writeText((await G.diag()).text); $('#diagcopy').textContent = 'コピーしました'; } catch (e) { $('#diagcopy').textContent = 'コピーできませんでした'; } setTimeout(() => $('#diagcopy').textContent = 'いまの様子をコピー', 1800); };
$('#askios').hidden = !isApple(); device().then(d => { $('#a17').hidden = !(d.os === 2 && !(d.ver > 10 && d.ver < 17) && !/Samsung|Firefox/.test(d.browser)); });
const first = () => show(location.hash.length > 60 ? 'p-start' : 'p-none'); addEventListener('hashchange', () => { G.close(); first(); }); addEventListener('pagehide', () => { if (G.state === 'on') G.say('bye'); }); first();
if ('serviceWorker' in navigator && location.protocol === 'https:') navigator.serviceWorker.register('sw.js').catch(() => 0); // 一度開いたスマホでは、ネットにつながらない所でもこのページが開く
