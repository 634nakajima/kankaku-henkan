/* ---------- スマホをセンサとしてつなぐ（部品 PhoneLink と joinBox を、アプリの機器のしくみに渡す） ---------- */
const PHONE_CH = /^p(a[xyz]|g[xyz]|[tnxyv])$/, PHONE_SET = [['move', '傾きと振り'], ['turn', '回転'], ['touch', '画面のタッチ']];
Object.assign(Device.prototype, {
  addPhone() { this.phone = new PhoneLink({ line: (s, t) => s[0] === '#' ? this.told(s) : this.hear(readLine(s), t), change: s => this.phoned(s) }); },
  phoned(s) { // つながったら「機器」のモードにし、切れたら、さわったままの値が残らないように離したことにする
    const was = this.phoneWas; this.phoneWas = s; // 様子の知らせ（info）が1秒ごとに来るので、変わったときだけ描き直す。毎回だと、開いている色の小窓が閉じてしまう
    if (s === 'on') this.use('usb'); else if (s === 'lost' || s === 'off') { const L = [...this.chans.keys()].filter(k => /^p[tnxyv]$/.test(k)); if (L.length) this.hear(L.map(k => [k, 0])); } if (s === 'off') { this.forget(k => PHONE_CH.test(k)); if (this.usb.state === 'off') this.use('try'); } this.changed(); if (s !== was && (s === 'on' || s === 'off')) render();
  },
  full(k) { // 値が16個を超えたら、あとからつないだボードの値が入るように、スマホの「回転」を外す
    if (!this.handy || PHONE_CH.test(k) || !this.phone.want.turn) return; this.phone.choose({ turn: false }); setTimeout(() => this.forget(c => /^pg[xyz]$/.test(c)), 400); say('値は16個までなので、スマホの「回転」を外しました');
  },
  forget(f) { for (const m of [this.chans, this.inKind]) for (const k of [...m.keys()]) if (f(k)) m.delete(k); this.grid.clear(); }, // 来なくなった値の名前を、一覧から外す
});
Object.defineProperties(Device.prototype, { wired: { get() { return this.usb.state !== 'off'; } }, handy: { get() { return this.phone.state === 'on' || this.phone.state === 'lost'; } } }); // wired：USBの機器　handy：スマホ
function openPhone() {
  const D = S.dev, n = [...D.chans.keys()].filter(k => D.real && !PHONE_CH.test(k)).length; if (!D.handy) D.phone.want.turn = n <= 5; // 値は合わせて16個まで。ボードの値が多いときは、回転を外しておく
  const box = joinBox(D.phone, { done: () => { $('#dlg').close(); say(S.trigs.some(t => t.kind === 'act' && !D.ready(t)) ? 'スマホとつながりました。次に、カードの「あと1つ」を押して、覚えさせてください。' : 'スマホとつながりました'); } }); openDialog('pick phone', el('h2', { textContent: 'スマホをつなぐ' }), box);
}
const cutPhone = () => S.dev.phone.close(), cutAll = async () => { if (S.dev.handy) cutPhone(); if (S.dev.wired) await unplug(); }, phoneKnobs = () => el('div', { className: 'row gap' }, ...PHONE_SET.map(([k, name]) => { const i = el('input', { type: 'checkbox', checked: S.dev.phone.want[k] }); i.onchange = () => { S.dev.phone.choose({ [k]: i.checked }); if (!i.checked) setTimeout(() => S.dev.forget(c => PHONE_CH.test(c)), 400); }; return el('label', { className: 'pick1' }, i, name); }));
