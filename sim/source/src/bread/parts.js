const { P, I, C, X, Y, T, R, O, L, pill, pos, bend, cable, leg, plug } = require('./draw');
const BAND = { 橙: '#f76707', 茶: '#7a4a21', 黒: '#1d1a26', 黄: '#ffd43b', 紫: '#9c36b5', 赤: '#e03131', 金: '#c9a227' };
// それぞれ { svg, legs:{名前:穴}, term:{名前:座標}, join:[中でつながっている組] }
const parts = {
  resistor({ a, b, bands, label, lx = 0, ly = -36 }) {
    const [x1, y1] = pos(a), [x2, y2] = pos(b), h = y1 === y2, m = [(x1 + x2) / 2, (y1 + y2) / 2], w = 62;
    let s = leg(`M${x1} ${y1}L${x2} ${y2}`), g = `<path d="M${-w / 2} -9q0 -4 5 -4h9q3 0 4 3h${w - 36}q1 -3 4 -3h9q5 0 5 4v18q0 4 -5 4h-9q-3 0 -4 -3h-${w - 36}q-1 3 -4 3h-9q-5 0 -5 -4z" fill="#e9cfa2" stroke="${I}" stroke-width="2.5"/>`;
    bands.forEach((c, i) => { const x = [-24, -10, 2, 20][i]; g += `<rect x="${x}" y="${i === 0 || i === 3 ? -11.5 : -8.5}" width="6" height="${i === 0 || i === 3 ? 23 : 17}" fill="${BAND[c]}"/>`; });
    s += `<g transform="translate(${m[0]} ${m[1]})${h ? '' : ' rotate(90)'}">${g}</g>` + O(x1, y1, 4, '#c4cad1', 1.5) + O(x2, y2, 4, '#c4cad1', 1.5);
    return { svg: s + pill(m[0] + lx, m[1] + ly, label, null, 19), legs: { 1: a, 2: b } };
  },
  led({ long, short }) {
    const [xl, y] = pos(long), [xs] = pos(short), d = xl > xs ? 1 : -1, m = (xl + xs) / 2, t = y - 62;
    const s = leg(`M${xl} ${y}V${y - 22}L${xl + d * 7} ${y - 30}V${y - 42}L${xl} ${t + 8}`) + leg(`M${xs} ${y}V${t + 8}`)
      + `<path d="M${m - 27} ${t + 8}h54v-9h-5v-25a22 22 0 0 0 -44 0v25h-5z" fill="#ff6b6b" stroke="${I}" stroke-width="3"/><path d="M${m - 12} ${t - 10}v-14a12 12 0 0 1 8 -11" fill="none" stroke="#ffd6d6" stroke-width="5" stroke-linecap="round"/>`
      + O(xl, y, 4, '#c4cad1', 1.5) + O(xs, y, 4, '#c4cad1', 1.5);
    return { svg: s + pill(xl + d * 48, y + 15, '長い足', null, 15) + pill(xs - d * 38, y + 23, '短い足', null, 15) + pill(m, t - 80, 'LED'), legs: { 長い足: long, 短い足: short } };
  },
  button({ c }) {
    const l = X(c), r = X(c + 2), s = [Y.e, Y.f].map(y => [l, r].map(x => leg(`M${x} ${y}V${(Y.e + Y.f) / 2}`) + O(x, y, 4, '#c4cad1', 1.5)).join('')).join('')
      + R(l - 7, 217, r - l + 14, 54, '#4a4654', { r: 5 }) + O((l + r) / 2, 244, 17, '#ffd94a', 3);
    return { svg: s + pill(r + 58, 244, 'ボタン'), legs: { 左下: 'e' + c, 右下: 'e' + (c + 2), 左上: 'f' + c, 右上: 'f' + (c + 2) }, join: [['左下', '左上'], ['右下', '右上']] };
  },
  fsr({ a, b }) {
    const [x1, y] = pos(a), [x2] = pos(b), m = (x1 + x2) / 2, cy = 122;
    const s = leg(`M${x1} ${y}V262`) + leg(`M${x2} ${y}V262`) + `<path d="M${x1 - 9} 264V176H${x2 + 9}V264z" fill="#d9dde2" stroke="${I}" stroke-width="2.5"/>` + L(`M${x1} 258V180M${x2} 258V180`, '#7b8088', 5)
      + O(m, cy, 62, '#d9dde2', 3) + O(m, cy, 50, '#4a4654', 2) + O(x1, y, 4, '#c4cad1', 1.5) + O(x2, y, 4, '#c4cad1', 1.5);
    return { svg: s + T(m, cy - 2, '圧力', 22, { f: '#fff' }) + T(m, cy + 23, 'センサ', 22, { f: '#fff' }), legs: { 1: a, 2: b } };
  },
  ic({ c }) {
    const x = X(c), e = X(c + 7); let s = '';
    for (let i = 0; i < 8; i++) for (const y of [Y.e, Y.f]) s += leg(`M${x + i * P} ${y}V244`) + O(x + i * P, y, 4, '#c4cad1', 1.5);
    s += R(x - 13, 215, e - x + 26, 58, '#2b2833', { r: 5, s: 3 }) + `<path d="M${x - 13} 233a11 11 0 0 1 0 22z" fill="#fbfaf6" stroke="${I}" stroke-width="2"/>` + O(x + 6, 261, 4.5, '#ffd94a', 0);
    s += T((x + e) / 2 + 6, 243, 'モーター用スイッチ', 15.5, { f: '#fff' }) + T((x + e) / 2 + 6, 262, 'TBD62003APG', 14, { f: '#cfd0d6', w: 500 });
    for (const [n, a, b] of [[1, x + 8, 268], [8, e - 2, 268], [9, e - 2, 230], [16, x + 6, 230]]) if (n > 1) s += T(a, b, n, 13, { f: '#ffd94a' });
    const legs = {}; for (let i = 1; i <= 16; i++) legs[i] = i <= 8 ? 'e' + (c + i - 1) : 'f' + (c + 16 - i);
    return { svg: s, legs };
  },
  motor({ x, y }) {
    return { svg: O(x, y, 50, '#cfd4da', 3) + O(x, y, 38, '#e6e9ec', 2) + T(x, y - 1, '振動', 19) + T(x, y + 20, 'モーター', 17), term: { 線1: [x + 20, y + 48], 線2: [x - 20, y + 48] } };
  },
  battery({ x, y }) {
    const cell = k => R(x + 16, y + 12 + k * 40, 152, 34, k ? '#69db7c' : '#69db7c', { r: 5, s: 2 }) + `<rect x="${x + (k ? 16 : 134)}" y="${y + 13 + k * 40}" width="34" height="32" fill="#c9a227"/>` + R(k ? x + 9 : x + 168, y + 22 + k * 40, 7, 14, '#cfd4da', { r: 2, s: 1.5 });
    return { svg: R(x, y, 184, 98, '#4a4654', { r: 8, s: 3 }) + cell(0) + cell(1) + pill(x + 92, y + 48, '電池 3V', '単3 × 2本', 20), term: { '＋': [x + 62, y + 98], '−': [x + 104, y + 98] } };
  },
  supply({ x, y, label = '5Vの電源', sub = '1A以上のもの', split, flip }) {
    const px = split || flip ? 122 : 62, mx = split || flip ? 62 : 104, my = split ? y : y + 96;
    return { svg: R(x, y, 184, 96, '#e6e9ec', { r: 8, s: 3 }) + T(x + 92, y + (split ? 48 : 36), label, 21) + T(x + 92, y + (split ? 68 : 58), sub, 16, { w: 500 }) + T(x + px, y + 88, '＋', 22, { f: '#e03131' }) + T(x + mx, y + (split ? 24 : 84), '−', 22), term: { '＋': [x + px, y + 96], '−': [x + mx, my] } };
  },
  servo({ x, y }) {
    const px = x - 60, py = y + 150, col = [['brown', '−'], ['red', '＋'], ['orange', '信号']];
    let s = col.map(([c], i) => cable(bend([[x + 30, y + 66 + i * 11], [px + (i - 1) * P, y + 66 + i * 11], [px + (i - 1) * P, py]]), c, 5)).join('').replace(/class="w" /g, '');
    s += R(px - 38, py - 6, 76, 30, '#25222d', { r: 4 });
    s += R(x, y + 34, 226, 20, '#2f6fdb', { r: 4 }) + R(x + 24, y + 22, 178, 100, '#3b7ded', { r: 6, s: 3 }) + O(x + 78, y + 72, 30, '#5b95f5', 2.5) + `<path d="M${x + 66} ${y + 72}l6 -66a7 7 0 0 1 12 0l6 66a12 12 0 0 1 -24 0z" fill="#fff" stroke="${I}" stroke-width="2.5"/>` + O(x + 78, y + 72, 5, '#9aa1a9', 1.5);
    s += T(x + 154, y + 72, 'サーボ', 22, { f: '#fff' }) + T(x + 154, y + 94, 'SG90 など', 15, { f: '#fff', w: 500 });
    return { svg: s, term: { '−': [px - P, py + 24], '＋': [px, py + 24], 信号: [px + P, py + 24] } };
  },
  relay({ x, y }) {
    let s = R(x, y, 220, 150, '#2f6fdb', { r: 6, s: 3 }) + R(x + 56, y + 48, 108, 58, '#5b95f5', { r: 4 }) + T(x + 110, y + 74, 'スイッチの', 17, { f: '#fff' }) + T(x + 110, y + 95, '基板', 17, { f: '#fff' });
    const term = {};
    [['NC', 56], ['COM', 110], ['NO', 164]].forEach(([n, k]) => { s += R(x + k - 25, y - 6, 50, 32, '#2b8a3e', { r: 3, s: 2 }) + O(x + k, y + 9, 9, '#cfd4da', 1.5) + `<path d="M${x + k - 6} ${y + 9}h12" stroke="${I}" stroke-width="2"/>` + T(x + k, y + 42, n, 15, { f: '#fff' }); term[n] = [x + k, y - 6]; });
    [['VCC', 74], ['GND', 110], ['IN', 146]].forEach(([n, k]) => { s += R(x + k - 9, y + 138, 18, 20, '#25222d', { r: 2, s: 1.5 }) + T(x + k, y + 130, n, 15, { f: '#fff' }); term[n] = [x + k, y + 158]; });
    return { svg: s, term };
  },
  load({ x, y }) { return { svg: R(x, y, 170, 92, '#ffe3e8', { r: 12, s: 3 }) + T(x + 85, y + 42, '動かす部品', 21) + T(x + 85, y + 66, '電磁弁、豆電球など', 15, { w: 500 }), term: { a: [x, y + 46], b: [x + 85, y] } }; },
  // 強さを変えるスイッチの基板（MOSFET）。左が太い電気のねじ、右が合図
  mosfet({ x, y }) {
    const term = {}; let s = R(x, y, 300, 158, '#1f5fa8', { r: 6, s: 3 });
    [['OUT＋', 34, 0], ['OUT−', 88, 0], ['DC＋', 34, 1], ['DC−', 88, 1]].forEach(([n, k, low]) => { const yy = low ? y + 158 : y; s += R(x + k - 26, low ? yy - 44 : yy - 6, 52, 50, '#3b7ded', { r: 3, s: 2 }) + O(x + k, low ? yy - 6 : yy + 6, 9, '#cfd4da', 1.5) + `<path d="M${x + k - 6} ${low ? yy - 6 : yy + 6}h12" stroke="${I}" stroke-width="2"/>` + T(x + k, low ? yy - 23 : yy + 35, n, 16, { f: '#fff' }); term[n] = [x + k, low ? yy + 6 : yy - 6]; });
    s += R(x + 130, y + 50, 92, 54, '#2b2833', { r: 4 }) + T(x + 176, y + 74, 'MOSFET', 17, { f: '#fff' }) + T(x + 176, y + 94, '2個入り', 14, { f: '#cfd0d6', w: 500 }) + T(x + 207, y + 30, '強さを変える基板', 17, { f: '#fff' });
    [['GND', 'GND', 58], ['TRIG', 'TRIG/PWM', 118]].forEach(([k, n, d]) => { s += R(x + 284, y + d - 9, 26, 18, '#25222d', { r: 2, s: 1.5 }) + T(x + 278, y + d + (k === 'GND' ? 6 : 20), n, 15, { f: '#fff', a: 'end' }); term[k] = [x + 310, y + d]; });
    return { svg: s, term, join: [['DC＋', 'OUT＋'], ['DC−', 'GND']] };
  },
  tape({ x, y }) { return { svg: R(x, y, 216, 84, '#ffe3e8', { r: 12, s: 3 }) + T(x + 108, y + 38, '動かす部品', 21) + T(x + 108, y + 62, 'LEDテープ、DCモーターなど', 14, { w: 500 }), term: { '＋': [x + 40, y + 84], '−': [x + 216, y + 42] } }; },
  uln({ x, y }) {
    let s = R(x, y, 250, 170, '#2b8a3e', { r: 6, s: 3 }) + R(x + 42, y + 66, 132, 40, '#2b2833', { r: 4 }) + T(x + 108, y + 92, 'ULN2003', 16, { f: '#cfd0d6', w: 500 }) + T(x + 108, y + 54, 'モーターを回す基板', 18, { f: '#fff' });
    const term = {};
    ['IN4', 'IN3', 'IN2', 'IN1'].forEach((n, i) => { const k = 54 + i * P; s += R(x + k - 8, y + 156, 16, 22, '#25222d', { r: 2, s: 1.5 }) + T(x + k + 6, y + 150, n, 15, { f: '#fff', a: 'start', t: `rotate(-90 ${x + k + 6} ${y + 150})` }); term[n] = [x + k, y + 178]; });
    [['−', 192], ['＋', 222]].forEach(([n, k]) => { s += R(x + k - 9, y + 156, 18, 22, '#25222d', { r: 2, s: 1.5 }) + T(x + k, y + 146, n, 22, { f: '#fff' }); term[n] = [x + k, y + 178]; });
    s += R(x + 226, y + 24, 26, 104, '#f1f3f5', { r: 3 });
    return { svg: s, term, sock: [x + 252, y + 34] };
  },
  stepmotor({ x, y, from = [651, -198] }) {
    const c = ['#1c7ed6', '#f783ac', '#f5b800', '#f76707', '#e03131']; let s = '';
    c.forEach((k, i) => { s += cable(`M${from[0]} ${from[1] + i * 20}H${x + 30}`, k, 5).replace(/class="w" /g, ''); });
    s += R(x + 46, y - 20, 48, 188, '#cfd4da', { r: 12, s: 3 }) + O(x + 70, y + 74, 72, '#cfd4da', 3) + O(x + 70, y + 74, 56, '#e6e9ec', 2) + O(x + 70, y + 74, 12, '#c9a227', 2.5);
    s += pill(x + 70, y + 172, 'ステッピングモーター', '28BYJ-48', 17);
    return { svg: s };
  },
  strip({ x, y }) {
    let s = R(x, y, 408, 74, '#2b2833', { r: 5, s: 3 });
    ['#ff6b6b', '#ffa94d', '#ffe066', '#69db7c', '#4dabf7', '#b197fc'].forEach((c, i) => { s += R(x + 92 + i * 54, y + 20, 34, 34, '#fff', { r: 4, s: 1.5 }) + O(x + 109 + i * 54, y + 37, 12, c, 1.5); });
    const term = {};
    [['GND', 14], ['5V', 37], ['DIN', 60]].forEach(([n, k]) => { s += R(x - 6, y + k - 7, 20, 14, '#c9a227', { r: 2, s: 1.5 }) + T(x + 20, y + k + 6, n, 15, { f: '#fff', a: 'start' }); term[n] = [x - 6, y + k]; });
    return { svg: s + pill(x + 240, y - 24, 'NeoPixel のテープ', null, 20), term };
  },
  cap({ a, b, x, y }) {
    const [x1, y1] = pos(a), [x2, y2] = pos(b);
    const s = leg(`M${x1} ${y1}L${x - 11} ${y + 38}`) + leg(`M${x2} ${y2}L${x + 11} ${y + 38}`) + R(x - 29, y - 46, 58, 88, '#28407a', { r: 7, s: 3 }) + `<path d="M${x + 10} ${y - 44}h12q5 0 5 5v74q0 5 -5 5h-12z" fill="#cdd6ea"/>` + T(x + 18, y - 14, '−', 20) + T(x + 18, y + 20, '−', 20) + O(x1, y1, 4, '#c4cad1', 1.5) + O(x2, y2, 4, '#c4cad1', 1.5);
    return { svg: s + pill(x, y - 74, 'コンデンサ', '1000µF', 18), legs: { '＋': a, '−': b } };
  },
  imu({ c }) {
    const x = X(c), names = ['VIN', 'GND', 'SCL', 'SDA', '', '']; let s = R(x - 22, 116, 5 * P + 44, 178, '#7048a8', { r: 7, s: 3 }) + R(x + 34, 178, 52, 52, '#2b2833', { r: 4 }) + O(x - 4, 134, 8, '#fbfaf6', 2) + O(x + 5 * P + 4, 134, 8, '#fbfaf6', 2);
    names.forEach((n, i) => { s += O(x + i * P, Y.e, 7, '#c9a227', 2) + O(x + i * P, Y.e, 2.5, '#c4cad1', 0) + (n ? T(x + i * P + 6, Y.e - 14, n, 15, { f: '#fff', a: 'start', t: `rotate(-90 ${x + i * P + 6} ${Y.e - 14})` }) : ''); });
    const legs = {}; names.forEach((n, i) => legs[n || '空き' + i] = 'e' + (c + i));
    return { svg: s + T(x + 60, 158, '動きのセンサ', 18, { f: '#fff' }), legs };
  },
};
module.exports = parts;
