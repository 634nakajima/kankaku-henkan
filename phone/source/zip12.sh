#!/bin/sh
# 控え：sh zip12.sh 置き場所 名前
cd "$(dirname "$0")"; python3 - "$1/$2" <<'P'
import zipfile,os,sys,shutil
z=zipfile.ZipFile('/tmp/src.zip','w',zipfile.ZIP_DEFLATED)
for r in ['README.md','build.js','guide-phone.html','app-patch.py','app-out-patch.py','app-patch-17.py','mk-t.py','mk-out.py','mk-out.sh','push.sh','zip12.sh','src','test','vendor','out/phone-in-app.js']:
    [z.write(os.path.join(d,x)) for d,_,f in os.walk(r) for x in f] if os.path.isdir(r) else z.write(r)
z.close();shutil.copy('/tmp/src.zip',sys.argv[1])
P
