#!/usr/bin/env python3
# CrossCue（試作版15.1〜16.1 で確認したソース）に、スマホ入力を足す： python3 -I app-patch.py アプリのソースの場所
# out/phone-in-app.js と src/app.js を src/phone.js として置き、下の所だけを書きかえる。どれか1つでも見つからなければ、何も書かずに止まる
import sys,os
root=sys.argv[1]; here=os.path.dirname(os.path.abspath(__file__)); R=lambda p:open(p,encoding='utf8').read(); src=lambda f:os.path.join(root,f)
E={'src/link.js':[
 ("setInterval(() => this.imitate(), 10);","this.addPhone(); setInterval(() => this.imitate(), 10);"),
 ("this.usb.state === 'on' && performance.now() - this.lineAt < QUIET_MS","(this.usb.state === 'on' || this.phone.state === 'on') && performance.now() - this.lineAt < QUIET_MS"),
 ("const s = this.usb.state; return s === 'on' ?","const s = this.usb.state, p = this.phone.state; if (p === 'lost') return ['スマホが切れました', 'スマホの画面が消えていたら、つけてください。自動でつながり直します。']; if (p === 'on' && this.alive) return s === 'on' ? ['つながっています', '機器とスマホから値が届いています。'] : ['スマホとつながっています', 'スマホから値が届いています。']; return s === 'on' ?"),
 ("changed() { if (this.usb.state !== 'on') this.off();","changed() { if (this.usb.state !== 'on' && this.phone.state !== 'on') this.off();")],
'src/ext.js':[
 ("name: 'センサと機器（micro:bit・Arduino）'","name: 'センサと機器（スマホ・micro:bit・Arduino）'"),
 ("await S.dev.usb.close(); S.dev.use('try');","await S.dev.usb.close(); if (S.dev.handy) S.dev.forget(k => !PHONE_CH.test(k)); else S.dev.use('try');"),
 ("el('button', { className: 'btn', id: 'plug' })","el('div', { className: 'plugs' }, el('button', { className: 'btn', id: 'phoneb' }), el('button', { className: 'btn', id: 'plug' }))"),
 ("$('#plug').onclick = () => S.dev.real ? unplug() : plug();","$('#plug').onclick = () => S.dev.wired ? unplug() : plug(); $('#phoneb').onclick = () => S.dev.handy ? cutPhone() : openPhone();"),
 ("$('#plug').textContent = D.real ? '切る' : 'USBでつなぐ';","$('#plug').textContent = D.wired ? 'USBを切る' : 'USBでつなぐ'; $('#phoneb').textContent = D.handy ? 'スマホを切る' : 'スマホをつなぐ';"),
 ("D.real ? go('切る', async () => { await unplug(); devDialog(); })","D.handy ? go('スマホを切る', () => { cutPhone(); devDialog(); }) : go('スマホをつなぐ', () => openPhone()), D.wired ? go('USBを切る', async () => { await unplug(); devDialog(); })"),
 ("D.real ? null : go('一覧に出てこないとき'","D.wired ? null : go('一覧に出てこないとき'"),
 ("el('h3', { textContent: '届いている値' }), live,","D.handy ? el('h3', { textContent: 'スマホから送る値' }) : null, D.handy ? phoneKnobs() : null, el('h3', { textContent: '届いている値' }), live,")],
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
new['src/style.css']=css.rstrip()+'\n'+mark+'\n'+R(os.path.join(here,'src/join.css'))+"#dlg.phone{width:min(820px,calc(100vw - 24px))}.plugs{display:flex;gap:6px;flex-wrap:wrap;justify-content:flex-end}.pick1{display:inline-flex;gap:8px;align-items:center;min-height:36px;font-weight:700}.pick1 input{width:20px;height:20px;accent-color:var(--ink)}\n"
new['src/phone.js']=R(os.path.join(here,'out/phone-in-app.js'))+R(os.path.join(here,'src/app.js'))
new['src/licenses.txt']=R(src('src/licenses.txt')).rstrip()+"\n- QR Code Generator for JavaScript 2.0.4（QRコードを作る） … MIT License  Copyright (c) 2009 Kazuhiko Arase https://github.com/kazuhikoarase/qrcode-generator\n- jsQR 1.4.0（QRコードを読む） … Apache License 2.0  https://github.com/cozmo/jsQR\nQRコードは、株式会社デンソーウェーブの登録商標です。\n"
for f,s in new.items(): open(src(f),'w',encoding='utf8').write(s)
print('足しました：'+'、'.join(new))
