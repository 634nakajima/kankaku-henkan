#!/usr/bin/env python3
# CrossCue（試作版18。17までは app-patch-17.py）に、スマホ入力を足す： python3 -I app-patch.py アプリのソースの場所
# out/phone-in-app.js と src/app.js を src/phone.js として置き、下の所だけを書きかえる。どれか1つでも見つからなければ、何も書かずに止まる
import sys,os
root=sys.argv[1]; here=os.path.dirname(os.path.abspath(__file__)); R=lambda p:open(p,encoding='utf8').read(); src=lambda f:os.path.join(root,f)
E={'src/link.js':[
 ("setInterval(() => this.imitate(), 10);","this.addPhone(); setInterval(() => this.imitate(), 10);"),
 ("this.usb.state === 'on' && performance.now() - this.lineAt < QUIET_MS","(this.usb.state === 'on' || this.phone.state === 'on') && performance.now() - this.lineAt < QUIET_MS"),
 ("const s = this.usb.state; if (this.via && s === 'lost')","const s = this.usb.state, p = this.phone.state, name = this.via ? this.via.name : '機器'; if (p === 'lost') return ['スマホが切れました', 'スマホの画面が消えていたら、つけてください。自動でつながり直します。']; if (p === 'on' && s === 'lost') return [name + 'が切れました', 'スマホからは値が届いています。']; if (p === 'on' && this.alive) return s === 'on' ? ['つながっています', name + 'とスマホから値が届いています。'] : ['スマホとつながっています', 'スマホから値が届いています。']; if (this.via && s === 'lost')"),
 ("if (this.chans.size >= 16) continue;","if (this.chans.size >= 16) { this.full(k); continue; }"),
 ("changed() { if (this.usb.state !== 'on') this.off();","changed() { if (this.usb.state !== 'on' && this.phone.state !== 'on') this.off();")],
'src/ext.js':[
 ("name: 'センサと機器（micro:bit・Arduino）'","name: 'センサと機器（スマホ・micro:bit・Arduino）'"),
 ("await S.dev.usb.close(); S.dev.use('try');","await S.dev.usb.close(); if (S.dev.handy) S.dev.forget(k => !PHONE_CH.test(k)); else S.dev.use('try');"),
 ("$('#plug').onclick = () => S.dev.real ? unplug() : plugDialog();","$('#plug').onclick = () => S.dev.real ? cutAll() : plugDialog();"),
 ("D.real ? go('切る', async () => { await unplug(); devDialog(); }) : go('機器をつなぐ', () => plugDialog(), 'btn main')","D.handy ? go('スマホを切る', () => { cutPhone(); devDialog(); }) : null, D.wired ? go(D.via ? D.via.name + 'を閉じる' : 'USBを切る', async () => { await unplug(); devDialog(); }) : null, D.handy && D.wired ? null : go(D.real ? 'もう1つつなぐ' : '機器をつなぐ', () => plugDialog(), D.real ? 'btn' : 'btn main')"),
 ("el('h3', { textContent: '届いている値' }), live,","D.handy ? el('h3', { textContent: 'スマホから送る値' }) : null, D.handy ? phoneKnobs() : null, el('h3', { textContent: '届いている値' }), live,")],
'src/mock.js':[
 ("go: () => plug() }, { id: 'arduino'","go: () => plug() }, { id: 'phone', name: 'スマホ', note: 'スマホの傾き、振り、画面のタッチを使います。スマホのカメラでQRコードを読んでつなぎます。', go: () => openPhone() }, { id: 'arduino'"),
 ("const no = w.at && (!SIM_HERE || off), b = el('button', { className: 'way', disabled: !!no }, el('b', { textContent: w.name }), el('span', { textContent: w.note }));","const D = S.dev, ph = w.id === 'phone', busy = ph ? D.handy : D.wired, no = busy || w.at && (!SIM_HERE || off), b = el('button', { className: 'way', disabled: !!no }, el('b', { textContent: w.name }), el('span', { textContent: !busy ? w.note : ph || (D.via?.id || 'usb') === w.id ? 'つないでいます。' : 'いまつないでいる機器を切ると、選べます。' }));"),
 ("覚え直してください。' }), late);","覚え直してください。' }), S.dev.wired ? null : late);"),
 ("S.dev.via = w; S.dev.use('usb');","simWatch(f, n, w); S.dev.via = w; S.dev.use('usb');"),
 ("function dropSim() {","""function simWatch(f, n, w) { // 小窓の中だけが再読み込みされたとき：前の口は中身ごと消えて、閉じる返事も来ない。待たずに手放し、読み込みが終わったらつなぎ直す
  const L = S.dev.usb, mine = () => n === SIM.turn && SIM.frame === f; f.contentWindow.addEventListener('pagehide', () => { if (mine()) L.drop(); });
  f.onload = async () => { if (!mine()) return; L.drop(); try { const b = f.contentWindow.SIM_BRIDGE; if (!b?.serial) throw Error('模擬の口がありません'); SIM.bridge = b; L.use(b.serial); simWatch(f, n, w); layoutSim(); await L.ask(); } catch (e) { if (!mine()) return; console.error(e); await unplug(); say(w.name + 'が閉じました。もう一度使うときは、「機器をつなぐ」から選んでください。'); } finally { showDev(); } };
}
function dropSim() {"""),
 ("if (S.dev.real || SIM.frame) await unplug();","if (S.dev.wired || SIM.frame) await unplug();")],
'guide.py':[
 ('<section id="hue">',R(os.path.join(here,'guide-phone.html')).strip()+'\n<section id="hue">'),
 ('<h4>機器がないとき</h4>','<h4>スマホをつなぐとき</h4><p>「機器をつなぐ」で「スマホ」を選びます。Androidでは、はじめに1回だけ許可が要ります。くわしくは、<a href="#phone">スマホ</a>。</p><h4>機器がないとき</h4>')],
'build.py':[("'link','light'","'link','phone','light'")]}
OUT='--out' in sys.argv # スマホを出力にも使う（振動と画面の色）。先生が試して決めるまでは、付けない
if OUT:
    E['src/link.js']+=[
     ("if (d.kind === 'neopixel') {","if (/^phone/.test(d.kind)) { this.phoneStep(d, o.v, by.get(k) || (o.v ? S.cards.find(c => outsOn(c).some(([q]) => q === k)) : null), now); continue; } if (d.kind === 'neopixel') {"),
     ("    if (S.hue) { const tint = new Map();","    this.phoneSend(now);\n    if (S.hue) { const tint = new Map();"),
     ("if (this.real && outDef(k)?.kind !== 'hue') this.usb.put(","if (this.real && !/^(hue|phone.*)$/.test(outDef(k)?.kind)) this.usb.put("),
     ("S.hue?.rest(); }\n  imitate()","S.hue?.rest(); this.phoneStop(); }\n  imitate()"),
     ("this.guard.shaky && [...this.gates.values()].some(g => g.on && g.vague));","this.guard.shaky && [...this.gates.values()].some(g => g.on && g.vague), this.softShake, this.J?.on ? this.J.sure : undefined);"),
     ("for (const [k, o] of this.outs) if (!isLamp(k)) m =","for (const [k, o] of this.outs) if (!isLamp(k) && (outDef(k)?.kind !== 'phonebuzz' || this.canBuzz)) m ="),
     ("/^(light|hue|neopixel)$/.test(outDef(k)?.kind)","/^(light|hue|neopixel|phonescreen)$/.test(outDef(k)?.kind)"),
     (" other: { name: 'そのほか'"," phonebuzz: { name: 'スマホの振動', rest: 0, lo: .1, hi: 1 }, phonescreen: { name: 'スマホの画面の色', short: 'スマホの画面', rest: 0, lo: .15, hi: 1 }, other: { name: 'そのほか'")]
    E['src/ext.js']+=[
     ("!/^(light|hue)$/.test(outDef(k)?.kind)","!/^(light|hue|phonescreen)$/.test(outDef(k)?.kind)",2),
     ("o.kind === 'hue' ? backSel(o) : kn('rest'","o.kind === 'hue' ? backSel(o) : o.kind === 'phonebuzz' ? phoneGap(o, () => buzz(o.n, .3, 900)) : o.kind === 'phonescreen' ? el('span') : kn('rest'"),
     ("o.kind === 'neopixel' ? calmSel(o) : null)","o.kind === 'neopixel' ? calmSel(o) : /^phone/.test(o.kind) ? phoneNote(o) : null)"),
     ("S.act.outs.length < 6 && !hueOuts().length ?","S.act.outs.length < 6 && !phoneOuts().length ? go('スマホの振動と画面を足す', () => { addPhoneOuts(); list(); render(); hueLamps(); }) : null, S.act.outs.length < 6 && !hueOuts().length ?"),
     ("o.kind === 'hue' || o.kind === 'neopixel' ? litRow","o.kind === 'hue' || o.kind === 'neopixel' || o.kind === 'phonescreen' ? litRow")]
    E['src/ext.js'].append(("const DEMOS = [","""const DEMOS = [['スマホが震えて光る', 'mochi', () => { // スマホ1台で、入力にも出力にも使う
  S.bg.pic = 'night'; S.act.outs = []; addPhoneOuts(); const both = lit => ({ out: true, outs: { buzz: { on: true, max: 1 }, screen: { on: true, max: 1, ...(lit ? { lit } : {}) } } }), line = (name, L) => { const t = { id: uid(), kind: 'act', name, how: 'line', takes: [], sense: .5, line: { below: false, src: 'usb', ...L } }; S.trigs.push(t); return t.id; };
  addCard({ trig: line('さわる', { ch: 'pt', at: .5, far: 1, btn: true }), pic: 'mochi', snd: 'po', move: 'poyon', outCol: '#ff8fb0', ...both() }); addCard({ trig: line('右に傾ける', { ch: 'pax', at: 350, far: 950 }), pic: 'marble', snd: null, move: 'torori', ...both({ mode: 'both', a: '#2f6bff', b: '#ff4b2b', way: 'near', bri: .7 }) });
}], """))
    E['src/light.js']=[("o.kind === 'neopixel' ? [...LIT_MODE, ['bar', '光る粒の数']] : LIT_MODE","o.kind === 'neopixel' ? [...LIT_MODE, ['bar', '光る粒の数']] : o.kind === 'phonescreen' ? [...LIT_MODE, ['bar', '光る高さ']] : LIT_MODE")]
    E['src/hue.js']=[("P = pixOuts(); box.hidden = !L.length && !P.length;","P = pixOuts(), F = phoneOuts(); box.hidden = !L.length && !P.length && !F.length;"),("key = [...L, '/', ...P].map","key = [...L, '/', ...P, '/', ...F].map"),("...P.map(pixStrip), ...(L.length","...P.map(pixStrip), ...(F.length ? [phoneFace()] : []), ...(L.length")]
new={}
for f,L in E.items():
    s=R(src(f))
    for a,b,*n in L:
        if s.count(a)!=(n or [1])[0]: sys.exit(f'{f}：書きかえる所が{s.count(a)}か所あります： {a[:60]}')
        s=s.replace(a,b)
    new[f]=s
css=R(src('src/style.css')); mark='/* スマホ入力 */'
if mark in css: sys.exit('もう足してあります')
new['src/style.css']=css.rstrip()+'\n'+mark+'\n'+R(os.path.join(here,'src/join.css'))+"#dlg.phone{width:min(820px,calc(100vw - 24px))}.pick1{display:inline-flex;gap:8px;align-items:center;min-height:36px;font-weight:700}.pick1 input{width:20px;height:20px;accent-color:var(--ink)}\n"+(".pface{position:relative;width:24px;height:40px;border:2.500px solid var(--ink);border-radius:7px;background:#000;overflow:hidden;flex:none;margin:2px 4px}.pface i{position:absolute;left:0;right:0;bottom:0;height:0}.pface.buzz{animation:pbuzz .08s infinite alternate}@keyframes pbuzz{from{transform:translateX(-1.500px)}to{transform:translateX(1.500px)}}@media(prefers-reduced-motion:reduce){.pface.buzz{animation:none;outline:3px solid var(--ink);outline-offset:2px}}\n" if OUT else '')
new['src/phone.js']=R(os.path.join(here,'out/phone-in-app.js'))+R(os.path.join(here,'src/app.js'))+(R(os.path.join(here,'src/app-guard.js'))+R(os.path.join(here,'src/app-out.js')) if OUT else '')
new['src/licenses.txt']=R(src('src/licenses.txt')).rstrip()+"\n- QR Code Generator for JavaScript 2.0.4（QRコードを作る） … MIT License  Copyright (c) 2009 Kazuhiko Arase https://github.com/kazuhikoarase/qrcode-generator\n"+R(os.path.join(here,'vendor/MIT.txt')).strip()+"\n- jsQR 1.4.0（QRコードを読む） … Apache License 2.0  https://github.com/cozmo/jsQR\nQRコードは、株式会社デンソーウェーブの登録商標です。\n"
for f,s in new.items(): open(src(f),'w',encoding='utf8').write(s)
print('足しました：'+'、'.join(new))
