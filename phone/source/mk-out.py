# 試作「スマホ出力」のページ phone/out/ を作る。土台は公開中の試作版22の写し（同じ中身なので、リポジトリは大きくならない）。保存場所は phone-out で、ふだんの作品とは別
import sys,os,subprocess
root,base=sys.argv[1:3]; os.makedirs('out/out',exist_ok=True)
import re; L=re.findall(r"'(\w+)'",re.search(r'^files=\[(.*?)\]',open(f'{root}/build.py',encoding='utf8').read(),re.M)[1])
js=''.join(f'/* ===== {n}.js ===== */\n'+open(f'{root}/src/{n}.js',encoding='utf8').read()+'\n' for n in L)+open(os.path.dirname(os.path.abspath(__file__))+'/src/out-start.js',encoding='utf8').read()
for a,b in (("DB_NAME = 'kankaku-henkan'","DB_NAME = 'kankaku-henkan-phone-out'"),("'kankaku-henkan/serial'","'kankaku-henkan-phone-out/serial'"),("'kankaku-henkan/hue'","'kankaku-henkan-phone-out/hue'"),("'kankaku-henkan/script-ok'","'kankaku-henkan-phone-out/script-ok'")): assert js.count(a)==1,a; js=js.replace(a,b)
css=open(f'{root}/src/style.css',encoding='utf8').read(); m='/* スマホ入力 */'; f=f'{root}/font-extra.css'
open('out/out/all.js','w').write(js); open('out/out/style.css','w').write(open(f,encoding='utf8').read()+css[css.index(m):])
open('out/out/index.html','w').write('''<!DOCTYPE html><html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="robots" content="noindex"><title>スマホ出力の試作｜CrossCue</title><p id="m" style="font:16px sans-serif;padding:24px">CrossCueを読み込んでいます（約9MB）…</p><script>
(async()=>{try{const[a,j,c]=await Promise.all(['base.html','all.js','style.css'].map(u=>fetch(u,{cache:'no-cache'}).then(r=>{if(!r.ok)throw Error(u);return r.text()})));const i=a.lastIndexOf('<script>',a.indexOf('/* ===== nets.js')),e=a.lastIndexOf('<\\/script>');const h=a.slice(0,i+8).replace(/試作版22/g,'スマホ出力の試作6').replace('</style>',()=>c+'</style>')+j.replace(/<\\/script/g,'<\\\\/script')+a.slice(e);document.open();document.write(h);document.close()}catch(x){console.error(x);m.textContent='読み込めませんでした。通信を確かめて、ページを開き直してください。'}})()</script>''')
subprocess.run(['cp',base,'out/out/base.html'],check=True); print(len(js))
