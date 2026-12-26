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
 ("if (S.dev.real || SIM.frame) await unplug();","if (S.dev.wired || SIM.frame) await unplug();")],
'build.py':[("'link','light'","'link','phone','light'")]}
new={}
for f,L in E.items():
    s=R(src(f))
    for a,b in L:
        if s.count(a)!=1: sys.exit(f'{f}：書きかえる所が{s.count(a)}か所あります： {a[:60]}')
        s=s.replace(a,b)
    new[f]=s
css=R(src('src/style.css')); mark='/* スマホ入力 */'
if mark in css: sys.exit('もう足してあります')
new['src/style.css']=css.rstrip()+'\n'+mark+'\n'+R(os.path.join(here,'src/join.css'))+"#dlg.phone{width:min(820px,calc(100vw - 24px))}.pick1{display:inline-flex;gap:8px;align-items:center;min-height:36px;font-weight:700}.pick1 input{width:20px;height:20px;accent-color:var(--ink)}\n"
new['src/phone.js']=R(os.path.join(here,'out/phone-in-app.js'))+R(os.path.join(here,'src/app.js'))
new['src/licenses.txt']=R(src('src/licenses.txt')).rstrip()+"\n- QR Code Generator for JavaScript 2.0.4（QRコードを作る） … MIT License  Copyright (c) 2009 Kazuhiko Arase https://github.com/kazuhikoarase/qrcode-generator\n- jsQR 1.4.0（QRコードを読む） … Apache License 2.0  https://github.com/cozmo/jsQR\nQRコードは、株式会社デンソーウェーブの登録商標です。\n"
for f,s in new.items(): open(src(f),'w',encoding='utf8').write(s)
print('足しました：'+'、'.join(new))
