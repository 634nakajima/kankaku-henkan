/* ---------- スマホを出力にも使う：振動と画面の色 ---------- */
//   色の決め方と、速い点滅のおさえ方は、NeoPixel と同じ部品（Pixels、Calm、Blinks）を使う。画面は目の近くにあるので、おさえるのを切る設定は出さない
//   振動は、反応の始まりに短く1回（ブラウザからは強さを変えられず、続けると長引いて感じられる）。「センサに響くおそれのある出力」に数える。番人（Guard）が、震えている間の動きを手の動きと取り違えないようにする。さわった値（pt など）は、震えても変わらないので、そのまま読む
const PHONE_HIT = { 1: 100, 2: 200, 3: 400, 4: 80 }; // 震えの長さ（ミリ秒）。1〜3は反応の始まりに1回、4はエフェクトの拍ごと
class Rattle { // いつ震えるか。エフェクトの余韻や、反応の長さには引きずられない。kick：最後に反応し始めた時刻　v：エフェクトの強さ（いちばん強い所が1）　act：いま反応しているか　beats：拍ごとに震えるか
  constructor(kick = 0) { this.k = kick; this.armed = this.high = false; this.at = -1e9; }
  step(v, act, kick, now, beats) { // 震え始めるなら true
    if (kick > this.k) { this.k = kick; this.at = now; this.armed = this.high = false; return true; } this.k = Math.min(this.k, kick || this.k); // 新しい反応（振り直しで弾んだときも）
    if (v > .5) { const go = this.armed && beats && act && now - this.at > 120; this.high = true; this.armed = false; if (go) { this.at = now; return true; } } else if (v < .3 && this.high) this.armed = true; return false; // 拍：いったん弱くなってから、また強くなったとき
  }
}
const phoneTop = new WeakMap(); // カードごとの、エフェクトのいちばん強い所。エフェクトによっては0.3ほどしかないので、そのまま明るさにすると、指定した色より暗くなる
function phonePeak(c, now) { // 1秒ごとに測り直す（エフェクトやつまみを変えたとき）
  let q = phoneTop.get(c); if (q && now - q.at < 1000) return q.v; const p = S.players.get(c.id), h = c.follow || p?.again ? 1 : .75, buf = p?.env.sound(p.sndId); let v = 0; for (let t = 0; t < 6; t += .02) v = Math.max(v, shapeOf(c, t, h, buf, [{ age: t, h }]) || 0); q = { at: now, v: Math.max(.05, v) }; phoneTop.set(c, q); return q.v;
}
const phoneOuts = () => S.act.outs.filter(o => /^phone/.test(o.kind));
Object.assign(Device.prototype, {
  phoneStep(d, v, c, now) { // 出力1つぶん。tick から、1コマに1回
    if (v && c && !this.force && !S.sketch) v = clamp(v / (phonePeak(c, now) * .9)); // いちばん強い所を1にそろえる。そこでは、指定した色がそのまま出る
    const F = this.pout ||= { b: 0, s: null }; if (d.kind === 'phonebuzz') return this.phoneHit(d, v, now);
    S.pix.step(d.free ? { ...d, free: false } : d, v, c, now, S.hue.blinks, () => 0); const s = S.pix.get(d.n).show; if (!F.s || s.bri * s.part > F.s.bri * F.s.part) F.s = s;
  },
  phoneHit(d, v, now) { // 震えを1回、頼む
    const L = S.cards.filter(c => c.on !== false && outsOn(c).some(([k, m]) => k === d.n && m > 0)).map(c => S.players.get(c.id)), kick = Math.max(0, ...L.map(p => p.kicks.at(-1)?.t || 0)), way = PHONE_HIT[this.phone.info?.way] ? this.phone.info.way : 2, R = this.rattle ||= new Rattle(kick); let ms = 0;
    if (this.force || S.sketch) { if (v > 0 && !this.hand) ms = S.teaching ? 1800 : PHONE_HIT[way]; this.hand = v > 0; R.k = Math.max(R.k, kick); } else { this.hand = false; if (R.step(v, L.some(p => p.on), kick, now, way === 4) && !document.hidden && !S.teaching?.quiet && !S.open.playing) ms = PHONE_HIT[way]; }
    if (ms) { this.hitN = (this.hitN || 0) + 1; this.hitMs = ms; this.hitTill = now + ms; }
  },
  phoneSend(now) { // まとめて送る。変わったときはすぐ、続いている間は0.1秒おき、止まるときは念のため3回。震えは、必ず届くほうの道でも1回
    const F = this.pout, K = phoneOuts(), P = this.phone; this.pout = null; const kinds = [...new Set(K.map(o => o.kind.slice(5)))].join(' '); this.face = { b: now < (this.hitTill || 0) ? 1 : 0, s: F?.s || null }; paintPhone(this.face);
    if (P.state !== 'on') { this.outKinds = null; return; } if (this.outKinds !== kinds) { this.outKinds = kinds; this.outKey = ''; P.say('outs ' + kinds); this.noBuzz = false; } if (!K.length) return;
    if (P.info && P.info.buzz === false && !this.noBuzz && K.some(o => o.kind === 'phonebuzz')) { this.noBuzz = true; say('このスマホは振動できません。画面の色だけが出ます'); this.relist?.(); }
    const s = F?.s, on = s && s.part > 0 && s.bri > 0, key = (this.hitN && now < this.hitTill + 200 ? `b${this.hitMs}.${this.hitN}` : 'b0') + (on ? ` c${hexRgb(s.col).map(v => Math.round(v * clamp(s.bri)).toString(16).padStart(2, '0')).join('')}.${Math.max(1, Math.round(100 * s.part))}` : ' c000000.0'), live = on, was = this.outAt ?? -1e9;
    if (now - was < 25 && !(this.hitN && this.toldN !== this.hitN)) return; if (key !== this.outKey) this.outLeft = 3; else if (live ? now - was < 100 : this.outLeft <= 0) return; if (!live) this.outLeft--; if (this.hitN && this.toldN !== this.hitN && key[1] !== '0') { this.toldN = this.hitN; P.say(`=${(P.outN || 0) + 1} ${key}`); } this.outKey = key; this.outAt = now; P.out(key);
  },
  phoneStop() { if (this.phone?.state === 'on') for (let i = 0; i < 3; i++) this.phone.out('b0 c000000.0'); this.outKey = ''; this.rattle = null; this.hitTill = 0; },
});
Object.defineProperty(Device.prototype, 'phoneShakes', { get() { return performance.now() < (this.hitTill || 0) + 40 && this.canBuzz; } }); // いま、スマホが震えているか
Object.defineProperty(Device.prototype, 'softShake', { get() { if (!this.phoneShakes) return false; for (const [k, o] of this.outs) if (!isLamp(k) && outDef(k)?.kind !== 'phonebuzz' && o.v > .03) return false; return true; } }); // 震えているのが、スマホだけか
Object.defineProperty(Device.prototype, 'canBuzz', { get() { return this.phone.state === 'on' && this.phone.info?.buzz !== false; } });
function addPhoneOuts() { for (const [n, kind] of [['buzz', 'phonebuzz'], ['screen', 'phonescreen']]) { if (S.act.outs.length >= 6 || S.act.outs.some(o => o.kind === kind)) continue; let m = n, i = 2; while (S.act.outs.some(o => o.n === m)) m = n + i++; const { rest, lo, hi } = OUT_KIND[kind]; S.act.outs.push({ n: m, kind, rest, lo, hi }); } }
const phoneNote = o => { const D = S.dev, t = !D.handy ? 'スマホをつなぐと動きます。' : o.kind === 'phonebuzz' ? D.phone.info?.buzz === false ? 'このスマホは振動できません（iPhoneなど）。画面の色だけが出ます。' : '反応の始まりに、短く震えます。強さは変えられないので、強弱は画面の色や明るさで見せます。サイレントにしていると、震えないことがあります。' : 'いちばん強い所で、選んだ色がそのまま出ます。速い点滅は、おさえて出します。暗く感じるときは、スマホの画面の明るさを上げてください（ここからは変えられません）。'; const p = el('p', { className: 'fine', textContent: t }); p.style.gridColumn = '1/-1'; return p; };
const phoneFace = () => el('span', { className: 'pface', title: 'スマホの画面の色と振動' }, el('i'));
function paintPhone(f) { for (const e of document.querySelectorAll('.pface')) { const s = f.s, k = (s ? s.col + s.bri.toFixed(2) + s.part.toFixed(2) : '') + (f.b > 0); if (e.k === k) continue; e.k = k; const i = e.firstChild; i.style.background = s?.col || '#000'; i.style.opacity = s ? s.bri.toFixed(2) : 0; i.style.height = Math.round(100 * (s?.part || 0)) + '%'; e.classList.toggle('buzz', f.b > 0); } }
