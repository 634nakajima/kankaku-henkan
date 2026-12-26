#!/usr/bin/env python3
# fw/guide.ts が、つなぎ方のページ（guide.html）にある micro:bit 用プログラムと同じか確かめる： python3 test/guide.py guide.html [--take]（--take なら取り込む）
import re,sys,html,os
t=open(sys.argv[1],encoding='utf8').read(); f=os.path.dirname(os.path.abspath(__file__))+'/../fw/guide.ts'
p=[x for x in (html.unescape(re.sub(r'<[^>]+>','',m)).strip() for m in re.findall(r'<pre[^>]*>(.*?)</pre>',t.replace('感覚変換アプリ','CrossCue'),re.S)) if 'serial.redirectToUSB' in x]
if len(p)!=1: sys.exit('つなぎ方のページから、プログラムを取り出せない')
if '--take' in sys.argv: open(f,'w',encoding='utf8').write(p[0]+'\n')
if open(f,encoding='utf8').read().strip()!=p[0]: sys.exit('つなぎ方のページのプログラムが変わっている。--take で取り込む')
print('つなぎ方のページと同じ')
