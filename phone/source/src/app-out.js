/* ---------- スマホを出力にも使う：振動と画面の色 ---------- */
//   色の決め方と、速い点滅のおさえ方は、NeoPixel と同じ部品（Pixels、Calm、Blinks）を使う。画面は目の近くにあるので、おさえるのを切る設定は出さない
//   振動は「センサに響くおそれのある出力」に数える。番人（Guard）が、震えている間の動きを手の動きと取り違えないようにする。さわった値（pt など）は、震えても変わらないので、そのまま読む
const phoneOuts = () => S.act.outs.filter(o => /^phone/.test(o.kind));
Object.assign(Device.prototype, {
  phoneStep(d, v, c, now) { // 出力1つぶん。tick から、1コマに1回
    const F = this.pout ||= { b: 0, g: 0, s: null }; if (d.kind === 'phonebuzz') { const x = v ? mix(d.lo, d.hi, v) : 0; if (x >= F.b) { F.b = x; F.g = d.way || 0; } return; }
    S.pix.step(d.free ? { ...d, free: false } : d, v, c, now, S.hue.blinks, () => 0); const s = S.pix.get(d.n).show; if (!F.s || s.bri * s.part > F.s.bri * F.s.part) F.s = s;
  },
  phoneSend(now) { // まとめて送る。変わったときはすぐ、続いている間は0.15秒おき、止まるときは念のため3回
    const F = this.pout, K = phoneOuts(), P = this.phone; this.pout = null; const kinds = [...new Set(K.map(o => o.kind.slice(5)))].join(' '); this.face = { b: F?.b || 0, s: F?.s || null }; paintPhone(this.face);
    if (P.state !== 'on') { this.outKinds = null; return; } if (this.outKinds !== kinds) { this.outKinds = kinds; this.outKey = ''; P.say('outs ' + kinds); this.noBuzz = false; } if (!K.length) return;
    if (P.info && P.info.buzz === false && !this.noBuzz && K.some(o => o.kind === 'phonebuzz')) { this.noBuzz = true; say('このスマホは振動できません。画面の色だけが出ます'); this.relist?.(); }
    const s = F?.s, on = s && s.part > 0 && s.bri > 0, key = `b${Math.round(100 * (F?.b || 0))}/${F?.g || 0}` + (on ? ` c${hexRgb(s.col).map(v => Math.round(v * clamp(s.bri)).toString(16).padStart(2, '0')).join('')}.${Math.max(1, Math.round(100 * s.part))}` : ' c000000.0'), live = on || F?.b > 0, was = this.outAt ?? -1e9;
    if (now - was < 25) return; if (key !== this.outKey) this.outLeft = 3; else if (live ? now - was < 150 : this.outLeft <= 0) return; if (!live) this.outLeft--; this.outKey = key; this.outAt = now; P.out(key);
  },
  phoneStop() { if (this.phone?.state === 'on') for (let i = 0; i < 3; i++) this.phone.out('b0 c000000.0'); this.outKey = ''; },
});
Object.defineProperty(Device.prototype, 'softShake', { get() { let n = 0; for (const [k, o] of this.outs) if (!isLamp(k) && o.v > .03) { if (outDef(k)?.kind !== 'phonebuzz') return false; n++; } return n > 0; } }); // いま震えているのが、スマホだけか
Object.defineProperty(Device.prototype, 'canBuzz', { get() { return this.phone.state === 'on' && this.phone.info?.buzz !== false; } });
function addPhoneOuts() { for (const [n, kind] of [['buzz', 'phonebuzz'], ['screen', 'phonescreen']]) { if (S.act.outs.length >= 6 || S.act.outs.some(o => o.kind === kind)) continue; let m = n, i = 2; while (S.act.outs.some(o => o.n === m)) m = n + i++; const { rest, lo, hi } = OUT_KIND[kind]; S.act.outs.push({ n: m, kind, rest, lo, hi }); } }
const phoneNote = o => { const D = S.dev, t = !D.handy ? 'スマホをつなぐと動きます。' : o.kind === 'phonebuzz' ? D.phone.info?.buzz === false ? 'このスマホは振動できません（iPhoneなど）。画面の色だけが出ます。' : 'スマホをサイレントにしていると、震えないことがあります。' : 'スマホの画面いっぱいに色が出ます。速い点滅は、おさえて出します。'; const p = el('p', { className: 'fine', textContent: t }); p.style.gridColumn = '1/-1'; return p; };
const PHONE_WAYS = ['スマホで選んだもの', '1 つづけて鳴らす', '2 強いときはつづけて、弱いときはすき間', '3 とても細かく刻む', '4 つぶの間かくで変える'], phoneWay = (o, test) => { const s = el('select', {}, ...PHONE_WAYS.map((t, i) => el('option', { value: i, textContent: t + (!i && S.dev.phone.info?.way ? `（いまは${S.dev.phone.info.way}番）` : ''), selected: i === (o.way || 0) }))); s.setAttribute('aria-label', `${o.n} 震え方`); s.onchange = () => { o.way = +s.value; o.hand = true; test(); }; return el('label', { title: 'ブラウザの振動は強さを変えられないので、入り切りのしかたで強弱を作ります' }, el('span', { textContent: '震え方' }), s); };
const phoneFace = () => el('span', { className: 'pface', title: 'スマホの画面の色と振動' }, el('i'));
function paintPhone(f) { for (const e of document.querySelectorAll('.pface')) { const s = f.s, k = (s ? s.col + s.bri.toFixed(2) + s.part.toFixed(2) : '') + (f.b > 0); if (e.k === k) continue; e.k = k; const i = e.firstChild; i.style.background = s?.col || '#000'; i.style.opacity = s ? s.bri.toFixed(2) : 0; i.style.height = Math.round(100 * (s?.part || 0)) + '%'; e.classList.toggle('buzz', f.b > 0); } }
