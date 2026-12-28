const D = require('./draw'), parts = require('./parts'), { X, Y, T, O, R, I, C, pos, r1 } = D;
// 1つの図の、部品と線の形と、つながりを計算する
function solve(f) {
  const items = [...f.items].sort((a, b) => a.n - b.n), made = {}, out = [];
  for (const it of items) if (it.p) made[it.n] = parts[it.p](it);
  for (const it of items) {
    const at = q => { const m = /^(\d*)@(.+)$/.exec(q); if (!m) { const p = pos(q); if (!p) throw Error(f.id + ' 不明な場所 ' + q); return p; } const t = made[m[1] || it.n]?.term?.[m[2]]; if (!t) throw Error(f.id + ' 不明な端子 ' + q); return t; };
    const abs = q => q.replace(/^@/, it.n + '@');
    const ws = [...(it.w ? [it] : []), ...(it.more || [])].map(w => ({ ends: w.w.map(abs), c: w.c, path: D.route(at(w.w[0]), at(w.w[1]), w.via), pts: w.w.map(at) }));
    out.push({ ...it, part: made[it.n], wires: ws });
  }
  return out;
}
const holesOf = s => [...s.legs ? Object.values(s.legs) : []];
// 穴の番号の同じ組：a〜e の縦5つ、f〜j の縦5つ、赤と青の列
const strip = h => /^[a-e]\d+$/.test(h) ? 'L' + h.slice(1) : /^[f-j]\d+$/.test(h) ? 'H' + h.slice(1) : /^[TB][+-]\d+$/.test(h) ? h.slice(0, 2) : ({ GND1: 'GND', GND2: 'GND', GND3: 'GND', V5: '5V' })[h] || h;
function nets(sol) {
  const up = {}, find = a => { while ((up[a] ??= a) !== a) a = up[a]; return a; }, join = (a, b) => up[find(a)] = find(b);
  const names = {}; let rn = 0;
  for (const it of sol) {
    if (it.p) {
      const alias = { fsr: 'sensor', resistor: 'r', supply: 'supply', uln: 'uln', tape: 'load' }[it.p] || it.p;
      it.key = alias === 'r' && names.r ? 'r2' : alias; names[it.key] = 1; names[it.n] = it.key;
      for (const [k, h] of Object.entries(it.part.legs || {})) join(it.key + '.' + k, strip(h));
      for (const [a, b] of it.part.join || []) join(it.key + '.' + a, it.key + '.' + b);
    }
  }
  const node = e => { const m = /^(\d+)@(.+)$/.exec(e); return m ? names[m[1]] + '.' + m[2] : strip(e); };
  for (const it of sol) for (const w of it.wires) join(node(w.ends[0]), node(w.ends[1]));
  return { find, all: () => { const g = {}; Object.keys(up).forEach(k => (g[find(k)] ??= []).push(k)); return Object.values(g); } };
}
function usedCols(sol) { const s = { L: new Set(), H: new Set() }, add = h => { if (/^[a-j]\d+$/.test(h)) s[h[0] < 'f' ? 'L' : 'H'].add(+h.slice(1)); }; for (const it of sol) { let hs = holesOf(it.part || {}); if (it.p === 'ic') hs = [hs[0], hs[7], hs[8], hs[15]]; if (it.p === 'imu') hs = hs.slice(0, 4); hs.forEach(add); for (const w of it.wires) w.ends.forEach(add); } return s; }
function usedPins(sol) { const s = new Set(); for (const it of sol) for (const w of it.wires) for (const e of w.ends) if (e in D.PINS || e in D.LOW) s.add(e); return s; }
const PNAME = { GND1: 'GND', V5: '5V' };
function netLayer(f, sol) {
  const n = nets(sol), five = n.find('5V'), g = n.find('GND'); let s = '', pal = ['#b2f2bb', '#d0bfff', '#ffec99', '#a5d8ff', '#ffd8a8'], used = {}, k = 0;
  const color = id => { const r = n.find(id); if (r === g) return '#8fb4ff'; if (r === five) return '#ff9a9a'; const ext = ['battery.＋', 'supply.＋'].some(q => n.find(q) === r); if (ext) return '#ffb066'; return used[r] ??= pal[k++ % pal.length]; };
  const seen = new Set(); for (const it of sol) { for (const h of holesOf(it.part || {})) seen.add(strip(h)); for (const w of it.wires) for (const e of w.ends) if (pos(e)) seen.add(strip(e)); }
  // 線が1本も来ていない IC の足などは、色を付けない
  const many = {}; for (const it of sol) { for (const h of holesOf(it.part || {})) many[strip(h)] = (many[strip(h)] || 0) + 1; for (const w of it.wires) for (const e of w.ends) many[strip(e)] = (many[strip(e)] || 0) + 1; }
  for (const q of seen) {
    let m; if (many[q] < 2 && !/^[TB]/.test(q)) continue;
    if ((m = /^([LH])(\d+)$/.exec(q))) s += `<rect x="${X(+m[2]) - 10}" y="${(m[1] === 'L' ? Y.e : Y.j) - 10}" width="20" height="116" rx="8" fill="${color(q)}"/>`;
    else if (/^[TB][+-]$/.test(q)) s += `<rect x="${X(2) - 12}" y="${Y[q] - 10}" width="${28 * 24 + 24}" height="20" rx="8" fill="${color(q)}"/>`;
  }
  return s;
}
function svg(f, { href = true, nets: showNets = false } = {}) {
  const sol = solve(f), top = -(f.top || 0), cols = usedCols(sol), pins = usedPins(sol);
  let s = '';
  s += href ? '<use href="#bb"/>' : D.board();
  s += `<g class="nets"${''}>${netLayer(f, sol)}<use href="#bh"/></g>`;
  s += href ? '<use href="#uno"/>' : D.uno();
  // 部品 → 線 → 番号 の順に重ねる
  for (const it of sol) if (it.part) s += `<g class="it part" data-n="${it.n}">${it.part.svg}</g>`;
  const order = [...sol].sort((a, b) => (a.z || 0) - (b.z || 0));
  for (const it of order) if (it.wires.length) s += `<g class="it wire" data-n="${it.n}">${it.wires.map(w => D.cable(D.bend(w.path), w.c) + `<g class="end">${w.pts.map(p => D.plug(p, w.c)).join('')}</g>`).join('')}</g>`;
  // 使う列の番号は黄色い札。ほかは5つおきに薄く
  for (let c = 1; c <= 30; c++) for (const [y, u] of [[91.5, cols.H], [398, cols.L]]) {
    const near = [...u].some(q => Math.abs(q - c) === 1);
    if (u.has(c)) s += `<rect x="${X(c) - 12}" y="${y - 10}" width="24" height="20" rx="5" fill="#ffd94a"/>` + T(X(c), y + 7, c, 19, { w: 900 });
    else if ((c === 1 || c % 5 === 0) && !near) s += T(X(c), y + 6, c, 16, { f: '#8a8577' });
  }
  for (const p of pins) { const up = p in D.LOW, x = D.UX((up ? D.LOW : D.PINS)[p]) - (p === 'GND1' && pins.has('D13') ? 16 : 0), t = PNAME[p] || p.replace(/^D/, ''), y = up ? D.UB - 68 : D.UT + 66, crowd = t !== '5V' && t !== 'GND' && t.length > 1 && [...pins].some(q => q !== p && (q in D.LOW) === up && Math.abs(D.UX((D.PINS[q] ?? D.LOW[q])) - x) < 25), z = crowd ? 17 : 21, w = crowd ? 24 : Math.max(24, D.wide(t) * 21 + 10); s += `<rect x="${r1(x - w / 2)}" y="${y - 14}" width="${r1(w)}" height="28" rx="6" fill="#ffd94a" stroke="${I}" stroke-width="2"/>` + T(x, y + (crowd ? 6 : 7.5), t, z, { w: 900 }); }
  for (const it of sol) { const [x, y] = it.bd; s += `<g class="it bd" data-n="${it.n}">${O(x, y, 16, '#fff', 2.5)}${T(x, y + 7, it.n, it.n > 9 ? 18 : 20, { w: 900 })}</g>`; }
  const h = 1004 - top;
  return `<svg viewBox="0 ${top} 856 ${h}" role="img" aria-label="${f.name}のブレッドボードの配線図">${s}</svg>`;
}
module.exports = { solve, nets, strip, svg, usedPins, usedCols };
