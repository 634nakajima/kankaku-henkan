#!/bin/sh
# CrossCue 試作版22のソースに出力の差分を当てて、試作ページ phone/out/ を組み立てる
set -e; cd "$(dirname "$0")"; node build.js >/dev/null; V8=/mnt/project-files/感覚変換アプリ_試作/v8/kankaku-app-v8.html; B=/mnt/project-files/感覚変換アプリ_拡張/試作版22/kankaku-app-v22.html; O=/home/user/ref/o22; rm -rf $O; cp -r /home/user/ref/clean22 $O; python3 -I app-out-patch.py $O スマホ出力の試作3 >/dev/null; (cd $O && timeout 50 python3 build.py "$V8" /tmp/o22.html --test | tail -1); python3 mk-out.py $O "$B"; node --check out/out/all.js; sh test/syntax.sh
