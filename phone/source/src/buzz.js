// スマホの側：パソコンから届いた「1回の震え」と「画面の色」を出す
//   ブラウザの振動は、入り切りと長さしか選べず、強さは変えられない。先生のAndroidでは vibrate(0) で止まらず、短い震えで上書きすると止まった（2026-12-26）。なぜ効かないかは分かっていない。止める所は、すべて上書きにする
//   頼みは2つの道（速い道と、必ず届く道）から来る。番号の新しいものだけを使う。パソコンの便りが途切れたら、自分で止める
class Buzz { // vib(並び)：鳴らす
  constructor(vib, now = () => performance.now(), later = (f, ms) => setTimeout(f, ms), drop = id => clearTimeout(id)) { Object.assign(this, { vib, now, later, drop }); this.list = []; this.t0 = -1e9; this.id = 0; this.job = null; }
  get left() { return this.t0 + this.list.reduce((a, b) => a + b, 0) - this.now(); }
  get on() { let t = this.now() - this.t0; if (t < 0) return false; for (let i = 0; i < this.list.length; i++) { if (t < this.list[i]) return i % 2 === 0; t -= this.list[i]; } return false; } // いま、震えを頼んでいるか
  run(s) { // 「~7 0 80-40-60」：番号、始まりまでの待ち、震える-休む-…。空なら止める
    const m = /^~(\d+) (\d{1,5}) ([\d-]*)$/.exec(s); if (!m || +m[1] <= this.id) return; this.id = +m[1]; const L = m[3] ? m[3].split('-').map(n => Math.min(2000, +n)).slice(0, 99) : []; if (!L.length) return this.stop();
    if (this.job) this.drop(this.job); this.job = null; if (+m[2] > 0) this.stop(); this.list = L; this.t0 = this.now() + +m[2]; const go = () => { this.job = null; this.vib(L); }; if (+m[2] > 0) this.job = this.later(go, +m[2]); else go();
  }
  stop() { const had = !this.job && this.left > 0; if (this.job) this.drop(this.job); this.job = null; this.list = []; if (had) this.vib(1); } // 短い震えで上書きして止める
}
const readOut = s => { const m = /^=(\d+) b\d+(?:\.\d+)?(?: c([0-9a-f]{6})\.(\d+))?$/.exec(s); return m && { n: +m[1], col: m[2] ? '#' + m[2] : null, part: Math.min(1, (m[3] || 0) / 100) }; }; // 「=12 b0 cff8800.100」：番号、色と光る高さ。b1 は、震えの頼みが残っているしるし（便りを続けるためのもので、スマホは見ない）
function glowOf(o, face) { // face：部品を並べているとき。光っていない所は透かして、背景の色を見せる。弱い光は、黒くせずに薄くする
  const off = face ? 'transparent' : '#000'; if (!o?.col || o.col === '#000000' || !o.part) return off; let c = o.col; if (face) { const v = [1, 3, 5].map(i => parseInt(c.slice(i, i + 2), 16)), k = Math.min(1, Math.max(...v) / 191); c = `rgba(${v.map(x => Math.round(x / k)).join()},${k.toFixed(2)})`; }
  const h = Math.round(100 * o.part); return `linear-gradient(to top,${c} ${h}%,${h >= 100 ? c : off} ${Math.min(100, h + 6)}%)`;
}
