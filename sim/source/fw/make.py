#!/usr/bin/env python3
# 2つのスケッチを組み立て、画面で変えられる数字の置き場所と一緒に programs.json にまとめる
# 「つなぐ物に合わせて書きかえる」表だけを別の置き場（変えられる変数）に移し、ほかの行は元のスケッチのまま組み立てる
import re,subprocess,json,os,base64
H=os.path.dirname(os.path.abspath(__file__)); O=os.path.expanduser('~/sim/obj')
N=6 # 出力は6つまで（Uno の ～の印のピンの数）
VARS={'SENSOR':('int',4),'NS':('int',1),'BUTTON':('int',4),'NB':('int',1),'OUT':('int',N),'KIND':('char',N),'NO':('int',1),'EVERY':('int',1),'LIMIT':('int',1),'BACK':('int',1),'STRONG':('int',1),'FAST':('int',1),'TURN':('int',1),'PIXELS':('int',1),'AMPS':('int',1)}
NEO='//#define NEOPIXEL'
def ihex(p):
    m=bytearray(b'\xff'*32768); top=0
    for l in open(p):
        b=bytes.fromhex(l.strip()[1:]); n,a,t=b[0],b[1]<<8|b[2],b[3]
        if t==0: m[a:a+n]=b[4:4+n]; top=max(top,a+n)
    return bytes(m[:top])
out={}
# NeoPixel を使うものは、頭の // を消して別に組み立てる
for name,file in (('app','app'),('solo','solo'),('appN','app'),('soloN','solo')):
    pix=name[-1]=='N'; src=open(f'{H}/{file}.ino',encoding='utf8').read(); assert src.count(NEO)==1; src=src.replace(NEO,NEO[2:]) if pix else src; a=src.index('// ---- ここ'); b=src.index('// ----------------',a); b=src.index('\n',b)+1; block=src[a:b]
    used=[v for v in VARS if re.search(rf'\bint {v}\b|char {v}\b',block) and (pix or v not in ('PIXELS','AMPS'))]
    decl=''.join(f'volatile {VARS[v][0]} {v}[{VARS[v][1]}] = {{1,2,3,4}};\n' if VARS[v][1]>1 else f'volatile {VARS[v][0]} {v} = 1;\n' for v in used)
    body=src[:a]+decl+src[b:].replace('bool on[NO], over[NO], push[NO]','bool on[6], over[6], push[6]'); body=body.replace('servo[NO]','servo[6]').replace('power[NO]','power[6]').replace('bool on[NO]','bool on[6]').replace('st[NO]','st[6]')
    # Arduino IDE と同じく、関数の前触れは要らない順に書いてある
    open(f'{O}/{name}_patch.cpp','w',encoding='utf8').write('#include <Arduino.h>\n'+body); print(subprocess.run([f'{H}/build.sh',f'{O}/{name}_patch.cpp',f'{O}/{name}_patch'],capture_output=True,text=True,check=True).stdout.strip())
    sym={l.split()[2]:int(l.split()[0],16) for l in subprocess.run(['avr-nm',f'{O}/{name}_patch.elf'],capture_output=True,text=True).stdout.splitlines() if len(l.split())==3}
    img=ihex(f'{O}/{name}_patch.hex'); at={v:sym['__data_load_start']+sym[v]-sym['__data_start'] for v in used}
    for v in used: assert img[at[v]]==1,(v,img[at[v]:at[v]+8])
    out[name]={**({} if pix else {'src':src}),'hex':base64.b64encode(img).decode(),'at':{v:[at[v],VARS[v][0],VARS[v][1]] for v in used}}; print(name,len(img),at)
json.dump(out,open(f'{H}/programs.json','w'),ensure_ascii=False)
