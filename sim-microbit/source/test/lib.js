// 画面なしで、ボードとコンパイラを動かす
const fs = require('fs'), vm = require('vm'), path = require('path'), H = path.join(__dirname, '..'), R = f => fs.readFileSync(path.join(H, f), 'utf8');
const base = () => { const g = { console, TextEncoder, TextDecoder, btoa, atob, URL, setTimeout, clearTimeout, setInterval, clearInterval, performance, MessageChannel, Math, postMessage() { } }; g.self = g; g.globalThis = g; return vm.createContext(g); };
exports.simText = () => { const { wrap } = require('../src/wrap.js'); return R('src/parts.js') + '\n' + R('src/clock.js') + '\n' + wrap(R('vendor/pxtsim.js'), R('vendor/sim.js')) + '\n' + R('src/board.js'); };
exports.compiler = () => { const g = base(); g.pxtTargetBundle = JSON.parse(R(process.env.FULL ? 'vendor/target.json' : 'vendor/target-small.json')); vm.runInContext(R('vendor/pxtworker.js') + '\n' + R('src/compile.js') + '\n;globalThis.build=build', g); return g.build; };
exports.board = () => { const g = base(); vm.runInContext(exports.simText() + '\n;globalThis.B=new Board(SIM);globalThis.clock=clock', g); const B = g.B, out = []; let text = ''; const dec = new TextDecoder(); B.onTx = u => { text += dec.decode(u, { stream: true }); const s = text.split('\n'); text = s.pop(); for (const l of s) out.push([B.ms, l.replace(/\s+$/, '')]); }; const errs = []; B.onError = e => errs.push(e);
  const run = async n => { for (let i = 0; i < n; i++) { g.clock.stir = false; B.tick(); if (g.clock.stir) await new Promise(r => setImmediate(r)); } }; return { B, run, out, errs, say: s => B.type(new TextEncoder().encode(s)) }; };
exports.R = R;
