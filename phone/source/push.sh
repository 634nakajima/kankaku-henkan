#!/bin/sh
# 公開：phone/ だけを入れ替える。ほかの場所が変わっていたら止まる
set -e; cd "$(dirname "$0")"; node test/unit.js | tail -1; node build.js >/dev/null; R=/home/claude/kankaku-henkan; cd $R; git pull -q --rebase origin main; mkdir -p phone/pc; cd - >/dev/null; cp out/index.html out/sw.js out/LICENSES.txt $R/phone/; cp out/pc/index.html $R/phone/pc/; rm -rf $R/phone/t; [ -z "$TRY" ] || cp -r out/t $R/phone/t; [ -z "$OUT" ] || { rm -rf $R/phone/out; cp -r out/out $R/phone/out; mkdir -p $R/phone/buzz; cp src/buzz-test.html $R/phone/buzz/index.html; }; mkdir -p $R/phone/source; cp -r src test build.js guide-phone.html app-patch.py app-out-patch.py app-patch-17.py mk-t.py mk-out.py mk-out.sh push.sh zip12.sh README.md $R/phone/source/; mkdir -p $R/phone/source/vendor; cp vendor/* $R/phone/source/vendor/; cd $R; git add phone; [ -z "$(git status --porcelain | grep -v ' phone/')" ] || { echo ほかの場所が変わっています; git status --short; exit 1; }
git commit -qm "スマホ入力：$1

Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>"; git pull -q --rebase origin main; git push origin HEAD:main 2>&1 | tail -1
