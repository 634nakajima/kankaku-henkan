// 感覚変換アプリを、同じ画面の中に並べる。アプリのファイルは書きかえず、読み込むときに USB の口だけを模擬に差し替える
const APPS = window.SIM_APPS || ['../index.html'], WIDE = 1180; let frame = null, appUrl = null;
const SHIM = `<script>(()=>{const up=parent.SIM_BRIDGE;if(!up)return;Object.defineProperty(navigator,'serial',{value:up.serial,configurable:true});
const P='mogi-arduino/';for(const n of ['open','deleteDatabase']){const f=IDBFactory.prototype[n];IDBFactory.prototype[n]=function(name,...a){return f.call(this,P+name,...a)}}
for(const n of ['getItem','setItem','removeItem']){const f=Storage.prototype[n];Storage.prototype[n]=function(k,...a){return f.call(this,P+k,...a)}}
if(navigator.locks){const L=LockManager.prototype,r=L.request,q=L.query;L.request=function(k,...a){return r.call(this,P+k,...a)};L.query=async function(){const o=await q.call(this),c=l=>(l||[]).filter(x=>x.name.startsWith(P)).map(x=>({...x,name:x.name.slice(P.length)}));return{held:c(o.held),pending:c(o.pending)}}}
addEventListener('pagehide',()=>up.gone())})()<\/script>`; // 保存の名前にも印を付け、ふだんのページの作品と混ざらないようにする
window.SIM_BRIDGE = { serial: simSerial, gone: () => { CABLE.port?.end(); CABLE.port = null; } };
async function openApp() {
  document.body.classList.add('withapp'); $('#appside').hidden = false; $('#appb').hidden = true; layout(); const box = $('#appbox'), wait = $('#appwait'); frame?.remove(); frame = null; SIM_BRIDGE.gone(); wait.hidden = false; wait.textContent = 'アプリを読み込んでいます（約9MB）…'; $('#appnote').textContent = '';
  try {
    if (location.protocol === 'file:') throw Error('公開ページから開いてください。ファイルを直接開いたときは、アプリを読み込めません。'); let text = null, from = ''; for (const u of APPS) { const url = new URL(u, location.href), r = await fetch(url, { cache: 'no-cache' }); if (!r.ok) continue; const t = await r.text(); if (/EXT_TAG = /.test(t)) { text = t; from = url.href; break; } } if (!text) throw Error('機器とつなげる版のアプリが、まだ公開されていません。');
    const m = /<head[^>]*>/i.exec(text), at = m ? m.index + m[0].length : 0; text = text.slice(0, at) + `<base href="${from}">` + SHIM + text.slice(at); if (appUrl) URL.revokeObjectURL(appUrl); appUrl = URL.createObjectURL(new Blob([text], { type: 'text/html' }));
    frame = el('iframe', { title: '感覚変換アプリ', allow: 'camera; microphone; autoplay; fullscreen; clipboard-write' }); frame.onload = () => { wait.hidden = true; const v = /試作版[\d.]+/.exec(text); $('#appnote').textContent = (v ? v[0] + '　' : '') + 'ここで作った作品は、ふだんのページとは別に保存されます'; }; box.append(frame); frame.src = appUrl; layout();
  } catch (e) { console.warn(e); wait.replaceChildren(el('p', { textContent: 'アプリを読み込めませんでした。' + (/^[\x00-\x7f]+$/.test(e.message) ? '通信を確かめて、「読み直す」を押してください。' : e.message) })); }
}
function closeApp() { frame?.remove(); frame = null; SIM_BRIDGE.gone(); document.body.classList.remove('withapp'); $('#appside').hidden = true; $('#appb').hidden = false; layout(); if (!CABLE.holder) monitorOn(); }
function layout() { if (frame) { const b = $('#appbox'), w = b.clientWidth, h = b.clientHeight, k = Math.min(1, w / WIDE); Object.assign(frame.style, { width: w / k + 'px', height: h / k + 'px', transform: `scale(${k})` }); } wires(); }
$('#appb').onclick = openApp; $('#appre').onclick = openApp; $('#appx').onclick = closeApp; new ResizeObserver(layout).observe($('#sim')); new ResizeObserver(layout).observe($('#appbox')); document.fonts?.ready.then(layout); if (location.hash === '#app') openApp();
