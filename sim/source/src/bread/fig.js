// 図1つぶんの中身（図・使う物・つなぐ順番・プログラムで書く所・気をつけること）。つなぎ方のページと、模擬のArduinoが同じ物を使う
const D = require('./draw'), { svg, solve } = require('./render'), { T, O, R, I, X, Y } = D;
const chip = t => t.replace(/\{(\w+)\}/g, '<b class="h">$1</b>');
const extOf = (f, sol) => sol.some(i => i.p === 'battery') ? '電池の＋' : sol.some(i => i.p === 'supply') && !['relay', 'mosfet'].includes(f.id) ? '5Vの電源の＋' : '';
const lastOf = (f, ext) => ['relay', 'mosfet'].includes(f.id) ? 'もう一度図と見比べてから、USB、部品用の電源の順に入れる。' : f.id === 'neopixel' ? 'もう一度図と見比べてから、5Vの電源、USB の順に入れる。' : ext === '電池の＋' ? 'もう一度図と見比べてから、USB をつなぎ、最後に電池を入れる。' : ext ? 'もう一度図と見比べてから、USB をつなぎ、最後に5Vの電源を入れる。' : 'もう一度図と見比べてから、USB をつなぐ。';
// h：小見出しの大きさ、href：板の絵を使い回すか、notes：残す注意の番号（なければ全部）、side：手順の下に足す物、prog：プログラムの欄を出すか
function body(f, { h = 'h3', href = true, notes, side = '', prog = true } = {}) {
  const sol = solve(f), ext = extOf(f, sol), H = s => `<${h}>${s}</${h}>`, N = notes ? notes.map(i => f.notes[i]) : f.notes;
  return `<div class="figtwo"><div class="figpic"><div class="scroll">${svg(f, { href })}</div>
<div class="play" hidden><button data-a="prev" aria-label="1つ前へ">◀</button><button data-a="play" class="go">1本ずつ見る</button><button data-a="next" aria-label="1つ先へ">▶</button><button data-a="all">全部</button><button data-a="net" aria-pressed="false">つながりの色</button><button data-a="big" aria-pressed="false">大きくする</button></div>
<p class="cap" aria-live="polite" hidden></p><p class="key" hidden>同じ色の穴は、つながっています。青は GND、赤は Arduino の 5V${ext ? `、橙は${ext}` : ''}、ほかの色は合図です。</p></div>
<div class="txt">${H('使う物')}<ul class="kit">${f.kit.map(k => { const [a, b] = k.split('|'); return `<li>${a}${b ? `<small>${b}</small>` : ''}</li>`; }).join('')}</ul>
${H('つなぐ順番')}<p class="off">USB と電源は、抜いたまま進めます。</p><ol class="steps">${sol.map(i => `<li data-n="${i.n}">${chip(i.t)}</li>`).join('')}<li class="end">${lastOf(f, ext)}</li></ol>${side}</div></div>
${prog ? H('プログラムで書く所') + (f.prog ? `<pre>${f.prog.join('\n')}</pre>` : '') + `<p>${f.progNote}</p>` : ''}
${N.length ? `${H('気をつけること')}<ul>${N.map(n => `<li>${n}</li>`).join('')}</ul>` : ''}`;
}
const steps = f => solve(f).length;
// ピンを変えた図。map は {D5:'D3'} の形。線の行き先、番号の文、プログラムの例を、まとめて同じ番号にする
const pinName = p => p[0] === 'D' ? p.slice(1) + '番' : p;
function withPins(f, map) {
  const from = Object.keys(map), num = Object.fromEntries(from.map(k => [pinName(k), pinName(map[k])])), re = new RegExp(`<b>(${from.map(pinName).join('|')})</b>`, 'g'), t = s => s.replace(re, (_, a) => `<b>${num[a]}</b>`);
  const first = from[0], code = s => s.replace(new RegExp(`\\{${first.replace('D', '')}\\}`), `{${map[first].replace('D', '')}}`), up = p => p[0] === 'D';
  const G = { motor: [180, 496], led: [444, 484], button: [516, 484], neopixel: [444, 484], servo: [504, 330], relay: [576, 330], mosfet: [600, 330] }, n0 = +map[first].slice(1);
  const items = f.items.map(it => {
    const o = { ...it, t: t(it.t) }, w = it.w; if (!w || !map[w[0]]) return o; const to = map[w[0]]; o.w = [to, w[1]];
    if (up(w[0]) && G[f.id]) o.bd = G[f.id];
    if (up(w[0]) && !up(to)) o.via = ['y', 962, 'x', 814, ...it.via]; // A の番号は下の段。右を回って上へ
    if (f.id === 'stepper') { const k = from.indexOf(w[0]); o.via = ['y', n0 === 8 ? 525 : n0 < 8 ? 486 + 15 * k : 531 - 15 * k]; }
    return o;
  });
  return { ...f, items, prog: f.prog && f.prog.map(code), nets: f.nets.map(g => g.map(k => map[k] || k)) };
}
const bar = (x, y, w, h, c) => `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="9" fill="${c}"/>`;
// ブレッドボードの見方の図
const look = `<svg viewBox="0 0 816 488" role="img" aria-label="ブレッドボードの中のつながり方">${'<use href="#bb"/>'}`
  + bar(X(2) - 12, Y['T+'] - 10, 696, 20, '#ff9a9a') + bar(X(2) - 12, Y['T-'] - 10, 696, 20, '#8fb4ff') + bar(X(2) - 12, Y['B+'] - 10, 696, 20, '#ff9a9a') + bar(X(2) - 12, Y['B-'] - 10, 696, 20, '#8fb4ff')
  + [6, 7, 8, 9].map((c, i) => bar(X(c) - 10, Y.j - 10, 20, 116, ['#b2f2bb', '#d0bfff', '#ffec99', '#a5d8ff'][i]) + bar(X(c) - 10, Y.e - 10, 20, 116, ['#ffd8a8', '#99e9f2', '#fcc2d7', '#d8f5a2'][i])).join('') + '<use href="#bh"/>' + [1, 5, 10, 15, 20, 25, 30].map(c => T(X(c), 97.5, c, 16, { f: '#8a8577' }) + T(X(c), 404, c, 16, { f: '#8a8577' })).join('')
  + D.pill(480, 160, '縦の5つは、中でつながっている', null, 23) + D.pill(480, 244, '溝の上と下は、つながっていない', null, 23) + D.pill(480, 328, 'となりの列とは、つながっていない', null, 23)
  + `<path d="M296 160H270M296 328H270" stroke="${I}" stroke-width="3"/>` + '</svg>';
const wireArt = (m) => `<svg class="wa" viewBox="0 0 200 40" aria-hidden="true"><path d="M52 20C90 0 110 40 148 20" fill="none" stroke="${I}" stroke-width="11"/><path d="M52 20C90 0 110 40 148 20" fill="none" stroke="#2f9e44" stroke-width="7"/>${[[8, 1], [148, m]].map(([x, male], i) => (male ? `<path d="${i ? 'M178 20h18' : 'M4 20h20'}" stroke="#9aa1a9" stroke-width="4" stroke-linecap="round"/>` : '') + R(i ? 146 : 22, 11, 34, 18, '#34303f', { r: 3, s: 2 }) + (male ? '' : `<rect x="172" y="16" width="8" height="8" fill="#cfd4da"/>`)).join('')}</svg>`;
// モーターなどに足すダイオードの向き
const diode = `<div class="dio"><svg viewBox="0 0 560 210" role="img" aria-label="ダイオードの向き。帯のある側をOUT＋、もう片方をOUT−につなぐ">`
  + `<path d="M120 50H424M120 160H424" fill="none" stroke="${I}" stroke-width="9" stroke-linecap="round"/><path d="M120 50H424" stroke="#e03131" stroke-width="6" stroke-linecap="round"/><path d="M120 160H424" stroke="#1c7ed6" stroke-width="6" stroke-linecap="round"/>`
  + `<path d="M250 50V160" stroke="${I}" stroke-width="6"/><path d="M250 50V160" stroke="#c4cad1" stroke-width="3"/>` + R(233, 72, 34, 66, '#2b2833', { r: 5, s: 3 }) + `<rect x="234.5" y="80" width="31" height="11" fill="#f1f3f5"/>` + O(250, 50, 6, I, 0) + O(250, 160, 6, I, 0)
  + R(20, 28, 100, 44, '#3b7ded', { r: 5 }) + T(70, 57, 'OUT＋', 21, { f: '#fff' }) + R(20, 138, 100, 44, '#3b7ded', { r: 5 }) + T(70, 167, 'OUT−', 21, { f: '#fff' })
  + R(404, 34, 140, 142, '#ffe3e8', { r: 12, s: 3 }) + T(474, 100, 'モーター', 21) + T(474, 126, '電磁弁', 21)
  + T(280, 92, '帯のある側が＋', 17, { a: 'start' }).replace('<text', '<text') + T(280, 128, 'ダイオード', 17, { a: 'start', w: 500 }) + '</svg><p>ダイオードは、部品と<b>並べて</b>、部品の近くにつなぎます。<b>帯のある側を OUT＋</b> へ。逆にすると、動かしたときに大きな電気が流れて危険です。部品が使う電気に耐える品を選びます。強さを細かく変えるときは、速く切り替わる種類（ショットキー、小さなモーターなら 1N5819 など）が向きます。</p></div>';
const choose = `<div class="choose"><h3>リレーとどちらを使うか</h3><ul><li><b>MOSFET：</b>強さを変えたいとき。音がせず、速いくり返しにも強い。直流だけで、＋と−の向きがあります。</li><li><b>リレー：</b>入れるか切るかだけでよいとき、または Arduino と部品の電気を切り離したいとき。カチッと音がします。</li></ul></div>`;
// 1本ずつ見る動き。root の中の .fig に付ける
const js = `const bindFigs=root=>{let timer=0,cur=null;const stop=()=>{clearInterval(timer);timer=0;root.querySelectorAll('.go').forEach(b=>b.textContent='1本ずつ見る')};
root.querySelectorAll('.fig').forEach(f=>{const max=+f.dataset.max,q=s=>f.querySelector(s),cap=q('.cap');let k=0;q('.play').hidden=false;
const show=n=>{k=Math.max(0,Math.min(max,n));f.classList.toggle('stepping',k>0);f.querySelectorAll('[data-n]').forEach(e=>{const m=+e.dataset.n;e.classList.toggle('later',k>0&&m>k);e.classList.toggle('now',k>0&&m===k)});cap.hidden=!k;if(k)cap.innerHTML='<b>'+k+' / '+max+'</b>　'+q('.steps li[data-n="'+k+'"]').innerHTML};
const play=()=>{stop();cur=f;show(k&&k<max?k+1:1);q('.go').textContent='止める';q(".figpic").scrollIntoView({block:'nearest',behavior:'smooth'});timer=setInterval(()=>{if(k>=max)stop();else show(k+1)},3600)};
f.addEventListener('click',e=>{const b=e.target.closest('button'),l=e.target.closest('.steps li[data-n]');if(l){stop();return show(+l.dataset.n)}if(!b)return;const a=b.dataset.a;if(a==='play')return timer&&cur===f?stop():play();if(a==='net'||a==='big'){const on=b.getAttribute('aria-pressed')!=='true';b.setAttribute('aria-pressed',on);if(a==='net'){f.classList.toggle('show-nets',on);q('.key').hidden=!on}else{q('.scroll').classList.toggle('big',on);b.textContent=on?'もとの大きさ':'大きくする'}return}stop();if(a==='prev')show(k>1?k-1:k?1:max);if(a==='next')show(k+1);if(a==='all')show(0)})})}`;
module.exports = { body, steps, withPins, look, wireArt, diode, choose, js, svg };
