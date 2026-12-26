#!/bin/sh
# 19のソース（スマホ入力を足して20と同じになる）に当てて、試作ページを組み立てる
set -e; cd "$(dirname "$0")"; node build.js >/dev/null; D=/mnt/project-files/感覚変換アプリ_試作/v8/kankaku-app-v8.html; B=/mnt/project-files/感覚変換アプリ_拡張/試作版20/kankaku-app-v20.html; O=/home/user/ref/o20; rm -rf $O; cp -r /home/user/ref/clean19 $O; python3 -I app-patch.py $O --out >/dev/null; sed -i "s/試作版19/スマホ出力の試作1/g" $O/src/*.js $O/build.py; (cd $O && timeout 50 python3 build.py "$D" /tmp/o20.html --test | tail -1); python3 mk-out.py $O "$B"; node --check out/out/all.js; sh test/syntax.sh
