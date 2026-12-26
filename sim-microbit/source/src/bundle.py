#!/usr/bin/env python3
# 1ファイルの index.html に組み立てる： python3 src/bundle.py 出力フォルダ（先に node src/target.js vendor/target.json vendor/target-small.json）
import re,os,sys,json,base64,subprocess,urllib.request,urllib.parse
H=os.path.dirname(os.path.abspath(__file__)); V=f'{H}/../vendor'; R=lambda p:open(p,encoding='utf8').read(); out=sys.argv[1]; os.makedirs(out,exist_ok=True)
work='"use strict";\n'+subprocess.check_output(['node','-e',f"const L=require({json.dumps(H+'/../test/lib.js')});process.stdout.write(L.simText())"]).decode()+'\n'+R(f'{H}/worker.js')
maker='var pxtTargetBundle='+R(f'{V}/target-small.json')+';\n'+R(f'{V}/pxtworker.js')+'\n;onmessage=async({data:d})=>{let r;try{r=await build(d.src)}catch(e){r={bad:[{line:0,text:String(e&&e.message||e)}]}}postMessage({id:d.id,...r})};\n'+R(f'{H}/compile.js')
prog=json.dumps({k:R(f'{H}/../fw/{f}.ts') for k,f in (('app','guide'),('solo','solo'))},ensure_ascii=False)
js='\n'.join(f'/* ===== {f}.js ===== */\n'+R(f'{H}/{f}.js') for f in ('image','port','look','wiring','ui','app')); html=R(f'{H}/index.html'); css=R(f'{H}/style.css')
text=html+js+css; need=''.join(sorted({c for c in text if ord(c)>0x7f}|{chr(i) for i in range(32,127)})); cache=f'{H}/font.css'
if not(os.path.exists(cache) and set(need)<=set(R(cache).split('\n',1)[0])):
    o=''
    for i in range(0,len(need),400):
        part=need[i:i+400]; q=urllib.request.Request('https://fonts.googleapis.com/css2?family=Zen+Maru+Gothic:wght@500;700;900&text='+urllib.parse.quote(part),headers={'User-Agent':'Mozilla/5.0 (Macintosh) AppleWebKit/537.36 Chrome/140 Safari/537.36'})
        for b in re.findall(r'@font-face\s*{.*?}',urllib.request.urlopen(q).read().decode(),re.S):
            w=re.search(r'font-weight:\s*(\d+)',b)[1]; u=re.search(r'url\((.*?)\)',b)[1]; rng=','.join('U+%X'%ord(c) for c in part)
            o+=f'@font-face{{font-family:Maru;font-weight:{w};font-display:swap;src:url(data:font/woff2;base64,{base64.b64encode(urllib.request.urlopen(u).read()).decode()}) format("woff2");unicode-range:{rng}}}\n'
    open(cache,'w',encoding='utf8').write('/* '+need.replace('*/','* /')+' */\n'+o)
E=lambda s:re.sub(r'<(/script|script|!--)',r'<\\\1',s,flags=re.I) # 文字列の中の </script などで、ページが切れないように
D=lambda s:s.replace('<','\\u003c')
parts={'/*CSS*/':R(cache).split('\n',1)[1]+css,'<!--DATA-->':f'<script type="application/json" id="programs">{D(prog)}</script>\n<script type="text/plain" id="worker">{E(work)}</script>\n<script type="text/plain" id="maker">{E(maker)}</script>','/*JS*/':E(js)}
html=re.sub('|'.join(map(re.escape,parts)),lambda m:parts[m[0]],html); open(f'{out}/index.html','w',encoding='utf8').write(html); print(out,round(len(html.encode())/1e3),'KB')
