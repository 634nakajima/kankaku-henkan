# 試験用ページ：公開中の試験版の土台に、スマホ入力を足した中身を差し込む（保存場所は phonetest）。 python3 mk-t.py ソース 土台のURL
import sys,os
root,base=sys.argv[1:3]
L='nets mel tone eye motion moves stage play samples aec listen backdrop intro watch store main act pad shape animals link phone light hue pixel stretch own ext mock forget works'.split()
js=''.join(f'/* ===== {n}.js ===== */\n'+open(f'{root}/src/{n}.js',encoding='utf8').read() for n in L).replace('kankaku-henkan-test','kankaku-henkan-phonetest')
js=js.replace("'kankaku-henkan/serial'","'kankaku-henkan-phonetest/serial'").replace("'kankaku-henkan/hue'","'kankaku-henkan-phonetest/hue'").replace("DB_NAME = 'kankaku-henkan'","DB_NAME = 'kankaku-henkan-phonetest'")
os.makedirs('out/t',exist_ok=True);open('out/t/all.js','w').write(js);css=open(f'{root}/src/style.css').read();m='/* スマホ入力 */';css=(open(f'{root}/font-extra.css').read() if os.path.exists(f'{root}/font-extra.css') else '')+css[css.index(m):];open('out/t/style.css','w').write(css)
h=open('out/t/index.html').read();import re
h=re.sub(r"\['[^']*index\.html'|\['[^']*18\.html'",f"['{base}'",h,1);open('out/t/index.html','w').write(h);print(len(js),h[-560:-300])
