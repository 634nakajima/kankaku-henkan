const L = require('./lib.js'); (async () => {
  let t = performance.now(); const build = L.compiler(); console.log('compiler load', performance.now() - t | 0); for (const f of ['app', 'guide', 'solo']) { t = performance.now(); const r = await build(L.R('fw/' + f + '.ts')); console.log(f, performance.now() - t | 0, 'ms', r.code?.length, r.bad || ''); if (!r.code) continue; const b = L.board(); b.B.load(r.code); await b.run(3000); console.log(b.errs, b.out.length, b.out.slice(0, 3), b.out.at(-1), b.B.leds()?.map(x => x ? '#' : '.').join('')); } process.exit();
})();
