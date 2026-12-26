// MakeCode の定義ファイルから、使う所だけを取り出す（node src/target.js 元 先）
const fs = require('fs'), [, , from, to] = process.argv, t = JSON.parse(fs.readFileSync(from, 'utf8'));
const keep = { id: t.id, nickname: t.nickname, name: t.name, title: t.title, description: '', corepkg: t.corepkg, bundleddirs: t.bundleddirs, cloud: {}, compile: { ...t.compile, compilerExtension: undefined, hasHex: false }, runtime: t.runtime, simulator: {}, serial: {}, appTheme: { id: 'x' }, versions: t.versions, blocksprj: t.blocksprj, tsprj: t.tsprj, bundledpkgs: {} };
for (const p of ['core', 'radio', 'microphone', 'servo']) { const o = keep.bundledpkgs[p] = {}; for (const [f, s] of Object.entries(t.bundledpkgs[p])) if (/\.(ts|json)$/.test(f) || f === 'README.md') o[f] = s.replace(/^\s*\/\/\/? .*\n/gm, m => /\/\/\s*%|\/\/\/\s*</.test(m) ? m : '\n').replace(/\/\*\*[^]*?\*\//g, m => m.replace(/[^\n]/g, '')); for (const f of Object.keys(t.bundledpkgs[p])) if (!(f in o)) o[f] = f.endsWith('.jres') ? '{}' : ''; }
// 文字を送り終わるまで待つ、届くまで待つ、を実物どおりにする
const k = keep.bundledpkgs.core, n = (f, a, b) => { const s = k[f].replace(a, b); if (s === k[f]) throw Error('変わっていない ' + a); k[f] = s; }; for (const x of ['readUntil', 'readBuffer', 'writeString', 'writeBuffer']) n('shims.d.ts', `shim=serial::${x}\n`, `shim=serial::${x} async\n`);
n('shims.d.ts', 'help=control/wait-micros weight=29 async', 'help=control/wait-micros weight=29'); // 短い待ちは、ほかの仕事に譲らず、その場で待つ
fs.writeFileSync(to, JSON.stringify(keep)); console.log(to, Math.round(fs.statSync(to).size / 1e3), 'KB');
