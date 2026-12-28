#!/usr/bin/env python3
# 1ファイルの index.html に組み立てる： python3 bundle.py 出力フォルダ
from fast import fast,lazy
import re,os,sys,json,base64,urllib.request,urllib.parse
H=os.path.dirname(os.path.abspath(__file__)); R=lambda p:open(p,encoding='utf8').read(); V=os.environ.get('AVR8JS',os.path.expanduser('~/vm/node_modules/avr8js/dist/cjs')); out=sys.argv[1]; os.makedirs(out,exist_ok=True)
mods=['cpu/interrupt','cpu/cpu','cpu/instruction','types']+['peripherals/'+x for x in ('gpio','adc','clock','eeprom','spi','timer','twi','usart','watchdog')]
def mod(m):
    s=R(f'{V}/{m}.js'); s=fast(s) if m=='cpu/instruction' else lazy(s) if m=='peripherals/timer' else s; return f'M[{json.dumps(m)}]=function(exports,require){{{s}\n}};'
avr='/* avr8js 0.21.1  MIT License  Copyright (c) 2019-2025 Uri Shaked  https://github.com/wokwi/avr8js */\nconst AVR=(()=>{const M={},C={},go=(from,p)=>{const a=from.split("/").slice(0,-1);for(const x of p.split("/"))x===".."?a.pop():x!=="."&&a.push(x);const k=a.join("/").replace(/\\.js$/,"");if(!C[k]){C[k]={};if(!M[k])throw Error(k);M[k](C[k],q=>go(k,q))}return C[k]};'+'\n'.join(mod(m) for m in mods)+'const o={};for(const k in M)Object.assign(o,go("",k));return o})();'
work='"use strict";\n'+avr+'\n'+'\n'.join(R(f'{H}/{f}.js') for f in ('parts','board','worker'))
bread='const BREAD=(()=>{const M={},C={},go=p=>{const k=p.replace("./","");if(!C[k]){C[k]={exports:{}};M[k](C[k],C[k].exports,go)}return C[k].exports};\n'+'\n'.join(f'M.{f}=function(module,exports,require){{{R(f"{H}/bread/{f}.js")}\n}};' for f in ('draw','parts','render','figs','fig'))+'\nreturn{figs:go("./figs"),...go("./fig")}})();' # ブレッドボードの配線図。つなぎ方のページと同じ元から作る
js='/* ===== bread ===== */\n'+bread+'\n'+'\n'.join(f'/* ===== {f}.js ===== */\n'+R(f'{H}/{f}.js') for f in ('image','port','look','wiring','ui','inside')); html=R(f'{H}/index.html'); css=R(f'{H}/style.css'); prog=R(f'{H}/../fw/programs.json')
text=html+js+css+prog; need=''.join(sorted({c for c in text if ord(c)>0x7f}|{chr(i) for i in range(32,127)})); cache=f'{H}/font.css'
if not(os.path.exists(cache) and set(need)<=set(R(cache).split('\n',1)[0])):
    o=''
    for i in range(0,len(need),400):
        part=need[i:i+400]; q=urllib.request.Request('https://fonts.googleapis.com/css2?family=Zen+Maru+Gothic:wght@500;700;900&text='+urllib.parse.quote(part),headers={'User-Agent':'Mozilla/5.0 (Macintosh) AppleWebKit/537.36 Chrome/140 Safari/537.36'})
        for b in re.findall(r'@font-face\s*{.*?}',urllib.request.urlopen(q).read().decode(),re.S):
            w=re.search(r'font-weight:\s*(\d+)',b)[1]; u=re.search(r'url\((.*?)\)',b)[1]; rng=','.join('U+%X'%ord(c) for c in part)
            o+=f'@font-face{{font-family:Maru;font-weight:{w};font-display:swap;src:url(data:font/woff2;base64,{base64.b64encode(urllib.request.urlopen(u).read()).decode()}) format("woff2");unicode-range:{rng}}}\n'
    open(cache,'w',encoding='utf8').write('/* '+need.replace('*/','* /')+' */\n'+o)
E=lambda s:s.replace('</script','<\\/script')
# 差し込みは一度だけ。中身に同じ印が出てきても巻き込まない
parts={'/*CSS*/':R(cache).split('\n',1)[1]+css,'<!--DATA-->':f'<script type="application/json" id="programs">{E(prog)}</script>\n<script type="text/plain" id="worker">{E(work)}</script>','/*JS*/':E(js)}
html=re.sub('|'.join(map(re.escape,parts)),lambda m:parts[m[0]],html); open(f'{out}/index.html','w',encoding='utf8').write(html); print(out,round(len(html.encode())/1e3),'KB')
