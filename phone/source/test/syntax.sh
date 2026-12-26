#!/bin/sh
# 組み立てた3つのファイルが、文として正しいか
cd "$(dirname "$0")/.."; node --check out/phone-in-app.js && node --check out/sw.js; for f in out/index.html out/pc/index.html; do node -e 'const s=require("fs").readFileSync(process.argv[1],"utf8"),i=s.indexOf("<script>")+8;new (require("vm").Script)(s.slice(i,s.lastIndexOf("</script>")).replace(/<\\\/script/g,"</script"));console.log("ok",process.argv[1])' $f; done
