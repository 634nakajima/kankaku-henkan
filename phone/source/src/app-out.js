/* ---------- スマホを出力にも使う：振動と画面の色 ---------- */
//   色の決め方と、速い点滅のおさえ方は、NeoPixel と同じ部品（Pixels、Calm、Blinks）を使う。画面は目の近くにあるので、おさえるのを切る設定は出さない
//   振動は、エフェクトの強い所だけ震える並び（ブラウザからは強さを変えられない）。「センサに響くおそれのある出力」に数える。番人（Guard）が、震えている間の動きを手の動きと取り違えないようにする。さわった値（pt など）は、震えても変わらないので、そのまま読む
// 出力のバーが強い所だけ震わせる。先生のAndroidでは、止める命令（vibrate(0)）が効かず、短い震えで上書きすると止まる（2026-12-26に「震えの確かめ」で分かった）。だから、止める所はすべて上書きにする
const PLAN_DT = 5, PLAN_ON = 40, PLAN_FIRST = 80, PLAN_REST = 45, PLAN_CAP = 1000; // 計算の刻み、1回の最短、できれば確保したい長さ、休みの最短、1回に頼む上限（ミリ秒）
const HARD = .5, WEAK = .4, FAINT = .12, grainGap = v => mix(240, 30, clamp((v - FAINT) / .8) ** .8); // 強い所の始まりと終わり、粒を打つ下限。粒の間：弱い所はまばら、強い所は詰まる
const slowRise = (y, dt = PLAN_DT) => { const a = y.findIndex(v => v > HARD); if (a * dt <= 150) return false; const b = y.findIndex((v, i) => i > a && v < WEAK); return ((b < 0 ? y.length : b) - a) * dt > 300; }; // ゆっくり強くなって続くもの（すーっ、とろり、ふわふわ）か。先生が実物でくらべて、粒で表すと決めた
function phonePlan(y, dt = PLAN_DT) { // y：これから先の強さ（いちばん強い所が1）。強い所だけを震わせる並び [[始まり, 長さ], …]（ミリ秒）を返す
  const out = [], R = []; let on = -1; for (let i = 0; i <= y.length; i++) { const v = y[i] ?? 0; if (on < 0 ? v > HARD : v < WEAK) { if (on < 0) on = i; else { R.push([on * dt, (i - on) * dt]); on = -1; } } }
  R.forEach(([t, n], i) => { const p = out.at(-1), next = R[i + 1]?.[0] ?? 1e9, len = Math.max(n, PLAN_ON, Math.min(PLAN_FIRST, next - t - PLAN_REST)); if (p && t < p[0] + p[1] + PLAN_REST - 15) p[1] = Math.max(p[1], t + n - p[0]); else out.push([t, len]); }); // 短い山は、次の山までに余裕があれば、感じとれる長さまでのばす
  return out.map(([t, n]) => [Math.round(t), Math.round(n)]);
}
class PulseGate { // 出力のバーを毎コマ見て、いま頼む震えを決める。返り値：0 何もしない、正の数 その長さだけ震わせる、-1 すぐ止める
  constructor() { this.at = this.till = -1e9; this.gate = 0; this.cap = false; }
  step(v, slow, now, fresh, ahead) { // v：いまの強さ（いちばん強い所が1）　slow：ゆっくり強くなって続くものか（粒で表す）　fresh：新しい反応が来た　ahead()：これから先の強さ
    const live = now < this.till; const ask = (ms, gap) => { this.at = now; this.till = now + ms; this.gate = this.till + gap; return ms; }, halt = rest => { this.till = now; this.gate = now + rest; this.cap = false; return -1; };
    if (slow) { if (live && this.till - now > PLAN_ON) return halt(PLAN_REST); this.cap = false; if (v < FAINT || now < this.gate - 4) return 0; return ask(PLAN_ON, grainGap(v)); }
    if (live) { if (v < WEAK && this.till - now > 60 && !ahead().slice(0, 50 / PLAN_DT).some(x => x > HARD)) return halt(PLAN_REST); if (fresh && now - this.at > 120 && this.till - now > 60) return halt(PLAN_REST); if (!(this.cap && this.till - now < 40 && v > WEAK)) return 0; } // 続けて反応したときは、いったん切って、1回ずつ分かるようにする
    else if (v <= HARD || now < this.gate - 4) return 0;
    const n = phonePlan(ahead())[0], ms = Math.min(PLAN_CAP, n && n[0] < 40 ? n[0] + n[1] : PLAN_FIRST); this.cap = ms >= PLAN_CAP; return ask(ms, this.cap ? 0 : PLAN_REST - 15);
  }
}
function phoneAhead(p, t, now, end) { // カード1枚の、これから先の強さ。t、now、end は音の時計（秒）。end：反応が終わるとみなす時刻。そのあとは0.35秒で消える
  const c = p.c; if (!p.kicks.length || c.on === false) return 0; const last = p.kicks.at(-1).t, s = p.env.sound(p.sndId), vk = end > now ? clamp(1 - (t - end) / .35) : Math.max(0, p.vk - (t - now) / .35); if (!vk) return 0;
  return vk * (p.hits.length > 1 && (c.move === 'none' || ownOnce(c)) ? Math.max(...p.hits.map(k => shapeOf(c, t - k.t, k.h, p.env.sound(k.snd), [{ age: t - k.t, h: k.h }]))) : shapeOf(c, t - last, p.level, s, p.kicks.map(k => ({ age: t - k.t, h: k.h }))));
}
const peaks = new WeakMap(); // カードごとの、エフェクトのいちばん強い所。エフェクトによっては0.3ほどしかないので、そのまま明るさにすると、選んだ明るさに届かない
function peakLook(c, now) { // 1秒ごとに測り直す（エフェクトやつまみを変えたとき）。v：いちばん強い所　slow：ゆっくり強くなって続くものか
  let q = peaks.get(c); if (q && now - q.at < 1000) return q; const p = S.players.get(c.id), h = c.follow || p?.again ? 1 : .75, buf = p?.env.sound(p.sndId), y = []; for (let t = 0; t < 6; t += .02) y.push(shapeOf(c, t, h, buf, [{ age: t, h }]) || 0); const v = Math.max(.05, ...y); q = { at: now, v, slow: slowRise(y.map(x => x / v), 20) }; peaks.set(c, q); return q;
}
const lampLevel = (c, v, now) => clamp(v / (peakLook(c, now).v * .9)); // 光るものとスマホに送る強さ。いちばん強い所を1にそろえるので、そこでは、選んだ色と明るさがそのまま出る
const phoneOuts = () => S.act.outs.filter(o => /^phone/.test(o.kind));
Object.assign(Device.prototype, {
  phoneStep(d, v, c, now) { // 出力1つぶん。tick から、1コマに1回
    const F = this.pout ||= { b: 0, s: null }; if (d.kind === 'phonebuzz') return this.phoneHit(d, v, c, now); // v は、いちばん強い所を1にそろえた強さ（lampLevel）
    S.pix.step(d.free ? { ...d, free: false } : d, v, c, now, S.hue.blinks, () => 0); const s = S.pix.get(d.n).show; if (!F.s || s.bri * s.part > F.s.bri * F.s.part) F.s = s;
  },
  phoneHit(d, v, c, now) { // 出力のバーに、その場で合わせて震わせる
    const X = this.shiver ||= { k: null, till: 0, hand: false, gate: new PulseGate() }, T = S.ctx.currentTime;
    if (this.force || S.sketch) { if (v > 0 && !X.hand) this.phoneRun(X, S.teaching ? 1800 : 200, now); else if (!v && X.hand) this.phoneHalt(X, now); X.hand = v > 0; X.k = null; return; } X.hand = false;
    const off = document.hidden || S.teaching?.quiet || S.open.playing || this.guard.pause && performance.now() / 1000 - this.now < .5, L = off ? [] : S.cards.filter(c => c.on !== false && outsOn(c).some(([k, m]) => k === d.n && m > 0)).map(c => S.players.get(c.id)), kick = Math.max(0, ...L.map(p => p.kicks.at(-1)?.t || 0));
    if (!L.length) { this.phoneHalt(X, now); X.gate = new PulseGate(); X.k ??= 0; return; } const fresh = X.k !== null && kick > X.k; X.k = Math.max(kick, X.k || 0);
    const ahead = () => { const ends = L.map(p => { const least = (p.kicks.at(-1)?.t ?? -1e9) + (p.least || 0); return p.on ? Math.max(least, T + 1.2) : least; }), n = Math.min(900, Math.ceil((Math.max(T, ...ends) - T + .35) * 1000 / PLAN_DT)), top = L.map(p => peakLook(p.c, now).v * .9); return Array.from({ length: n }, (_, i) => Math.max(...L.map((p, j) => phoneAhead(p, T + i * PLAN_DT / 1000, T, ends[j]) / top[j]))); };
    const main = L.find(p => p.c === c) || L.reduce((a, b) => (b.kicks.at(-1)?.t || 0) > (a.kicks.at(-1)?.t || 0) ? b : a), ms = X.gate.step(v, peakLook(main.c, now).slow, now, fresh, ahead); if (ms > 0) this.phoneRun(X, ms, now); else if (ms) this.phoneHalt(X, now);
  },
  phoneRun(X, ms, now) { X.at = now; X.till = now + ms; this.phoneAsk(ms); }, // ms の間だけ震わせる
  phoneHalt(X, now) { if (now < X.till) { X.till = now; this.phoneAsk(''); } }, // 途中で止める。スマホは、短い震えで上書きする
  phoneAsk(ms) { if (this.phone.state !== 'on') return; this.shiverN = (this.shiverN || 0) + 1; const s = `~${this.shiverN} 0 ${ms}`; this.phone.say(s); this.phone.put(this.phone.p?.fast, s); }, // 速い道と、必ず届く道の両方で送る。番号が同じなら、スマホは1回だけ使う
  phonePulse(now, by = 0) { return now < (this.shiver?.till || 0) + by; }, // 震えを頼んでいる間か
  phoneSend(now) { // まとめて送る。変わったときはすぐ、続いている間は0.1秒おき、止まるときは念のため3回
    const F = this.pout, K = phoneOuts(), P = this.phone; this.pout = null; const kinds = [...new Set(K.map(o => o.kind.slice(5)))].join(' '); this.face = { b: this.phonePulse(now, 20) ? 1 : 0, s: F?.s || null }; paintPhone(this.face);
    if (P.state !== 'on') { this.outKinds = null; return; } if (this.outKinds !== kinds) { this.outKinds = kinds; this.outKey = ''; P.say('outs ' + kinds); this.noBuzz = false; } if (!K.length) return;
    if (P.info && P.info.buzz === false && !this.noBuzz && K.some(o => o.kind === 'phonebuzz')) { this.noBuzz = true; say('このスマホは振動できません。画面の色だけが出ます'); this.relist?.(); }
    const s = F?.s, on = s && s.part > 0 && s.bri > 0, key = (this.phonePulse(now, 60) ? 'b1' : 'b0') + (on ? ` c${hexRgb(s.col).map(v => Math.round(v * clamp(s.bri)).toString(16).padStart(2, '0')).join('')}.${Math.max(1, Math.round(100 * s.part))}` : ' c000000.0'), live = on || key[1] === '1', was = this.outAt ?? -1e9;
    if (now - was < 25) return; if (key !== this.outKey) this.outLeft = 3; else if (live ? now - was < 100 : this.outLeft <= 0) return; if (!live) this.outLeft--; this.outKey = key; this.outAt = now; P.out(key);
  },
  phoneStop() { if (this.phone?.state === 'on') for (let i = 0; i < 3; i++) this.phone.out('b0 c000000.0'); this.outKey = ''; if (this.phone && this.shiver) this.phoneHalt(this.shiver, performance.now()); this.shiver = null; },
});
Object.defineProperty(Device.prototype, 'phoneShakes', { get() { return this.phonePulse(performance.now(), 60) && this.canBuzz; } }); // いま、スマホが震えているか
Object.defineProperty(Device.prototype, 'softShake', { get() { if (!this.phoneShakes) return false; for (const [k, o] of this.outs) if (!isLamp(k) && outDef(k)?.kind !== 'phonebuzz' && o.v > .03) return false; return true; } }); // 震えているのが、スマホだけか
Object.defineProperty(Device.prototype, 'canBuzz', { get() { return this.phone.state === 'on' && this.phone.info?.buzz !== false; } });
function addPhoneOuts() { for (const [n, kind] of [['buzz', 'phonebuzz'], ['screen', 'phonescreen']]) { if (S.act.outs.length >= 6 || S.act.outs.some(o => o.kind === kind)) continue; let m = n, i = 2; while (S.act.outs.some(o => o.n === m)) m = n + i++; const { rest, lo, hi } = OUT_KIND[kind]; S.act.outs.push({ n: m, kind, rest, lo, hi }); } }
const phoneNote = o => { const D = S.dev, t = !D.handy ? 'スマホをつなぐと動きます。' : o.kind === 'phonebuzz' ? D.phone.info?.buzz === false ? 'このスマホは振動できません（iPhoneなど）。画面の色だけが出ます。' : '出力のバーが強い所だけ震えます。震えの強さは変えられないので、強弱は画面の色や明るさで見せます。サイレントにしていると、震えないことがあります。' : 'いちばん強い所で、選んだ色がそのまま出ます。速い点滅は、おさえて出します。暗く感じるときは、スマホの画面の明るさを上げてください（ここからは変えられません）。'; const p = el('p', { className: 'fine', textContent: t }); p.style.gridColumn = '1/-1'; return p; };
const phoneFace = () => el('span', { className: 'pface', title: 'スマホの画面の色と振動' }, el('i'));
function paintPhone(f) { for (const e of document.querySelectorAll('.pface')) { const s = f.s, k = (s ? s.col + s.bri.toFixed(2) + s.part.toFixed(2) : '') + (f.b > 0); if (e.k === k) continue; e.k = k; const i = e.firstChild; i.style.background = s?.col || '#000'; i.style.opacity = s ? s.bri.toFixed(2) : 0; i.style.height = Math.round(100 * (s?.part || 0)) + '%'; e.classList.toggle('buzz', f.b > 0); } }
