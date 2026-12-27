// スマホの画面の部品：パソコンから並びと絵を受け取り、さわった値を、センサの値と同じ行に入れて送る
//   パソコン→スマホ　「ui {…}」並び（空なら部品なし）　「uiimg 番号 何個目 全部で 種類|中身」絵を小さく分けたもの
//   スマホ→パソコン　「uineed 番号…」持っていない絵　「uiok 回」出した
const uiGot = new Map(), uiURL = new Map(); let uiOwn = null;
const U = new UiBoard(document.querySelector('#ui'), { change: (c, v) => { if (v === 0 || v === 1) { sentAt = -1e9; send(nowT()); } }, angle: () => turn() }); // 押した、離したは、次の行を待たずにすぐ送る
function uiClean(m) { // 届いた並びを確かめる
  const n = (v, a, b) => Math.min(b, Math.max(a, Math.round(+v) || 0)), wide = !!m.wide, C = wide ? UI_ROWS : UI_COLS, R = wide ? UI_COLS : UI_ROWS, hex = (v, d) => /^#[0-9a-f]{6}$/i.test(v) ? v : d; return { wide, bg: hex(m.bg, '#e8f3f4'), items: (Array.isArray(m.items) ? m.items : []).slice(0, UI_MAX).filter(p => ['button', 'switch', 'slider', 'xy', 'pic', 'text'].includes(p?.k) && (!UI_TOUCH.includes(p.k) || UI_NAME.test(p.c))).map(p => { const w = n(p.w, 1, C), h = n(p.h, 1, R); return { k: p.k, c: p.c, t: String(p.t ?? '').slice(0, 40), x: n(p.x, 0, C - w), y: n(p.y, 0, R - h), w, h, col: hex(p.col, '#ffffff'), img: p.img ? String(p.img) : '', fit: p.fit === 'cover' ? 'cover' : 'contain', v0: p.v0, back: !!p.back }; }) };
}
function uiOrder(s) {
  if (s.startsWith('uiimg ')) { const i = s.indexOf('|'), [, k, a, n, type] = s.slice(0, i).split(' '); if (!(+n > 0 && +n < 2000)) return; let q = uiGot.get(k); if (!q || q.n !== +n) uiGot.set(k, q = { n: +n, L: [], got: 0 }); if (q.L[+a] === undefined) { q.L[+a] = s.slice(i + 1); q.got++; } if (q.got < q.n) return; uiGot.delete(k); try { const b = atob(q.L.join('')), u = Uint8Array.from(b, c => c.charCodeAt(0)), url = URL.createObjectURL(new Blob([u], { type: /^image\/(webp|png|jpeg)$/.test(type) ? type : 'image/png' })); if (uiURL.has(k)) URL.revokeObjectURL(uiURL.get(k)); uiURL.set(k, url); U.picture(k, url); } catch (e) { console.warn(e); } return; }
  if (!s.startsWith('ui ')) return; let m; try { m = JSON.parse(s.slice(3)); } catch (e) { return; } const P = uiClean(m), pad = $('#pad'), was = U.on; $('#ui').hidden = !P.items.length; pad.classList.toggle('face', P.items.length > 0); pad.style.setProperty('--face', P.bg); pad.style.setProperty('--faceink', uiInk(P.bg)); U.set(P.items.length ? P : null, m.v, uiOwn !== m.own); uiOwn = m.own; if (was !== U.on) fit();
  const need = [...new Set(P.items.map(p => p.img).filter(Boolean))], miss = need.filter(k => !uiURL.has(k)); for (const [k, u] of uiURL) if (uiURL.size > 30 && !need.includes(k)) { URL.revokeObjectURL(u); uiURL.delete(k); U.pics.delete(k); } if (miss.length) G.say('uineed ' + miss.join(' ')); G.say('uiok ' + (+m.r || 0));
}
for (const n of ['resize', 'orientationchange']) addEventListener(n, () => { U.layout(); U.paint(); }); new ResizeObserver(() => { U.layout(); U.paint(); }).observe(U.box);
