#!/usr/bin/env python3
# CrossCue 試作版23のソースに「スマホの振動」と「スマホの画面の色」を足す： python3 -I app-out-patch.py アプリのソースの場所 [版の名前]
# 書きかえる所が1つでも見つからなければ、何も書かずに止まる。スマホのページ（phone/）は、別に公開する
import sys,os
here=os.path.dirname(os.path.abspath(__file__)); root=sys.argv[1]; VER=sys.argv[2] if len(sys.argv)>2 else None
R=lambda p:open(p,encoding='utf8').read(); src=lambda f:os.path.join(root,f); E={}
E['src/link.js']=[
 ("add = (c, v) => { for (const [k, max] of outsOn(c)) if (outDef(k).kind === 'switch') {","add = (c, v0) => { for (const [k, m] of outsOn(c)) { const kind = outDef(k).kind, v = /^(hue|neopixel|phone.*)$/.test(kind) ? lampLevel(c, v0, now) : v0, max = kind === 'phonebuzz' ? 1 : m; if (kind === 'switch') {"),
 ("want.set(k, 1); } else if (v * max > (want.get(k) || 0)) { want.set(k, v * max); by.set(k, c); } };","want.set(k, 1); } else if (v * max > (want.get(k) || 0)) { want.set(k, v * max); by.set(k, c); } } };"),
 ("if (d.kind === 'neopixel') {","if (/^phone/.test(d.kind)) { this.phoneStep(d, o.v, by.get(k) || (o.v ? S.cards.find(c => outsOn(c).some(([q]) => q === k)) : null), now); continue; } if (d.kind === 'neopixel') {"),
 ("    if (S.hue) { const tint = new Map();","    this.phoneSend(now);\n    if (S.hue) { const tint = new Map();"),
 ("if (this.real && outDef(k)?.kind !== 'hue') this.usb.put(","if (this.real && !/^(hue|phone.*)$/.test(outDef(k)?.kind)) this.usb.put("),
 ("S.hue?.rest(); }\n  imitate()","S.hue?.rest(); this.phoneStop(); }\n  imitate()"),
 ("this.guard.look(t, this.real ? this.level : 0,","this.guard.look(t, this.real ? Math.max(this.level, this.phoneShakes ? 1 : 0) : 0,"),
 ("this.guard.shaky && [...this.gates.values()].some(g => g.on && g.vague));","this.guard.shaky && [...this.gates.values()].some(g => g.on && g.vague), this.softShake, this.J?.on ? this.J.sure : undefined);"),
 ("for (const [k, o] of this.outs) if (!isLamp(k)) m = Math.max(m, o.v);","for (const [k, o] of this.outs) if (!isLamp(k)) m = Math.max(m, outDef(k)?.kind === 'phonebuzz' && !this.canBuzz ? 0 : o.v);"),
 ("/^(light|hue|neopixel)$/.test(outDef(k)?.kind)","/^(light|hue|neopixel|phonescreen)$/.test(outDef(k)?.kind)"),
 (" other: { name: 'そのほか'"," phonebuzz: { name: 'スマホの振動', rest: 0, lo: 1, hi: 1 }, phonescreen: { name: 'スマホの画面の色', short: 'スマホの画面', rest: 0, lo: .15, hi: 1 }, other: { name: 'そのほか'")]
E['src/ext.js']=[
 ("!/^(light|hue)$/.test(outDef(k)?.kind)","!/^(light|hue|phonescreen)$/.test(outDef(k)?.kind)",2),
 (" : [o.kind === 'hue' ? backSel(o) : kn('rest'"," : o.kind === 'phonebuzz' ? [] : [o.kind === 'hue' ? backSel(o) : o.kind === 'phonescreen' ? null : kn('rest'"),
 ("o.kind === 'neopixel' ? calmSel(o) : null)","o.kind === 'neopixel' ? calmSel(o) : /^phone/.test(o.kind) ? phoneNote(o) : null)"),
 ("S.act.outs.length < 6 && !hueOuts().length ?","S.act.outs.length < 6 && !phoneOuts().length ? go('スマホの振動と画面を足す', () => { addPhoneOuts(); list(); render(); hueLamps(); }) : null, S.act.outs.length < 6 && !hueOuts().length ?"),
 ("...(q.on ? [v, r, o.kind === 'hue' || o.kind === 'neopixel' ? litRow","...(q.on && o.kind !== 'phonebuzz' ? [v, r, o.kind === 'hue' || o.kind === 'neopixel' || o.kind === 'phonescreen' ? litRow"),
 ("move: 'torori', out: true, outMax: .6 }); }]];","""move: 'torori', out: true, outMax: .6 }); }],
  ['スマホが震えて光る', 'marble', () => { // スマホ1台で、入力にも出力にも使う
    S.bg.pic = 'night'; S.act.outs = []; addPhoneOuts(); const both = lit => ({ out: true, outs: { buzz: { on: true, max: 1 }, screen: { on: true, max: 1, ...(lit ? { lit } : {}) } } }), line = (name, L) => { const t = { id: uid(), kind: 'act', name, how: 'line', takes: [], sense: .5, line: { below: false, src: 'usb', ...L } }; S.trigs.push(t); return t.id; };
    addCard({ trig: line('さわる', { ch: 'pt', at: .5, far: 1, btn: true }), pic: 'mochi', snd: 'po', move: 'poyon', outCol: '#ff8fb0', ...both() }); addCard({ trig: line('右に傾ける', { ch: 'pax', at: 350, far: 950 }), pic: 'marble', snd: null, move: 'torori', ...both({ mode: 'both', a: '#2f6bff', b: '#ff4b2b', way: 'near', bri: 1 }) });
  }]];""")]
E['src/light.js']=[("function hsOf(hex)","const litFor = (o, q) => { const L = litOf(q); if (o.kind === 'phonescreen' && !Number.isFinite(q?.lit?.bri)) L.bri = 1; return L; }; // スマホの画面は、はじめから選んだ色どおりの明るさ\nfunction hsOf(hex)"),("const L = litOf(outsOf(c)[o.n]), put","const L = litFor(o, outsOf(c)[o.n]), put"),("o.kind === 'neopixel' ? [...LIT_MODE, ['bar', '光る粒の数']] : LIT_MODE","o.kind === 'neopixel' ? [...LIT_MODE, ['bar', '光る粒の数']] : o.kind === 'phonescreen' ? [...LIT_MODE, ['bar', '光る高さ']] : LIT_MODE")]
E['src/pixel.js']=[("if (c) { p.lit = litOf(outsOf(c)[o.n]);","if (c) { p.lit = litFor(o, outsOf(c)[o.n]);")]
E['src/hue.js']=[("P = pixOuts(); box.hidden = !L.length && !P.length;","P = pixOuts(), F = phoneOuts(); box.hidden = !L.length && !P.length && !F.length;"),("key = [...L, '/', ...P].map","key = [...L, '/', ...P, '/', ...F].map"),("...P.map(pixStrip), ...(L.length","...P.map(pixStrip), ...(F.length ? [phoneFace()] : []), ...(L.length")]
E['guide.py']=[("<li><b>明るさ：</b>色はそのままで、強いほど明るくなります。</li>","<li><b>明るさ：</b>色はそのままで、強いほど明るくなります。エフェクトのいちばん強い所で、選んだ色と明るさがそのまま出ます。</li>"),
 ("線の高さがそのまま色になります。","線のいちばん高い所が、強いときの色になります。"),
 ("明るさ、色、明るさと色、光る粒の数から選びます。色の決め方は","明るさ、色、明るさと色、光る粒の数から選びます。エフェクトのいちばん強い所で、選んだ色と明るさがそのまま出ます。色の決め方は"),
 ("<h3>つながらないとき</h3><ol><li>上の「Androidの許可」","""<h3>スマホを震わせる、光らせる</h3><ol><li>「機器の設定」の「出力」で、「スマホの振動と画面を足す」を押します。</li><li>カードの「エフェクト」の列で、「スマホの振動」と「スマホの画面」にチェックを入れます。</li></ol><p>スマホは、出力のバーが強い所だけ震えます。ブラウザからは強さを変えられないので、強弱は画面の色、明るさ、光る高さで見せます。エフェクトのいちばん強い所で、選んだ色がそのまま出ます。暗く感じるときは、スマホの画面の明るさを上げてください。サイレントにしていると、震えないことがあります。iPhoneは振動できず、画面の色だけが出ます。</p>
<h3>つながらないとき</h3><ol><li>上の「Androidの許可」""")]
if VER: E['build.py']=[("VER='試作版23'",f"VER='{VER}'")]
new={}
for f,L in E.items():
    s=R(src(f))
    for a,b,*n in L:
        if s.count(a)!=(n or [1])[0]: sys.exit(f'{f}：書きかえる所が{s.count(a)}か所あります： {a[:60]}')
        s=s.replace(a,b)
    new[f]=s
if 'phoneOuts' in R(src('src/phone.js')): sys.exit('もう足してあります')
new['src/phone.js']=R(src('src/phone.js')).rstrip()+'\n'+R(os.path.join(here,'src/app-guard.js'))+R(os.path.join(here,'src/app-out.js'))
new['src/style.css']=R(src('src/style.css')).rstrip()+"\n/* スマホの画面のしるし */\n.pface{position:relative;width:24px;height:40px;border:2.500px solid var(--ink);border-radius:7px;background:#000;overflow:hidden;flex:none;margin:2px 4px}.pface i{position:absolute;left:0;right:0;bottom:0;height:0}.pface.buzz{animation:pbuzz .08s infinite alternate}@keyframes pbuzz{from{transform:translateX(-1.500px)}to{transform:translateX(1.500px)}}@media(prefers-reduced-motion:reduce){.pface.buzz{animation:none;outline:3px solid var(--ink);outline-offset:2px}}\n"
for f,s in new.items(): open(src(f),'w',encoding='utf8').write(s)
print('足しました：'+'、'.join(new))
