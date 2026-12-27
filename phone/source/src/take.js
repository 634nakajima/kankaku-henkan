// パソコンの側：QRコードを出し、返事を読み、届いた値を機器と同じ「1行の文字」にして渡す。アプリに入れる部品（画面は join.js）
//   うまくいかないときは、前のつなぎを待たせたまま、新しいQRコードを出せる（tries）。先につながったものを使い、残りは片づける
const PHONE_PAGE = 'https://www.634nakajima.com/kankaku-henkan/phone/', PHONE_VER = '1.3';
class PhoneLink {
  constructor({ line, change, page }) { this.line = line; this.change = change; this.page = page || PHONE_PAGE; this.state = 'off'; this.tries = []; this.reset(); this.want = { move: true, turn: true, touch: true }; } // state：off / wait（QRを見せている）/ join（返事を読んだ）/ on / lost
  reset() { this.last = 0; this.off = null; this.outN = 0; this.got = this.miss = 0; this.lag = []; this.rtt = []; this.at = -1e9; this.info = null; this.T = this.pc = this.p = this.q = null; }
  set(s) { if (this.state !== s) { this.state = s; this.change?.(s); } }
  async offer(RTC = globalThis.RTCPeerConnection, ask = false) { // スマホに読ませるアドレスを返す。カメラの許可をもらったあとに呼ぶと、本当の番地（192.168.…）が入って、つながりやすい
    if (this.T) this.close(); if (!this.tries.length) this.reset(); while (this.tries.length > 2) this.drop(this.tries.shift()); const pc = new RTC({ iceServers: [] }), t = { pc, p: ports(pc), sid: 1 + Math.floor(Math.random() * 65534), at: performance.now(), q: null, n: 0 }; this.tries.push(t);
    const up = () => { if (t.p.fast.readyState === 'open' && t.p.sure.readyState === 'open' && !this.T && this.tries.includes(t)) { this.T = t; this.pc = pc; this.p = t.p; this.q = t.q; for (const x of this.tries) if (x !== t) this.drop(x); this.tries = [t]; this.tellWant(); this.ping(); this.set('on'); } };
    t.p.fast.onopen = t.p.sure.onopen = up; t.p.fast.onmessage = e => { if (this.T === t) this.hear(e.data); }; t.p.sure.onmessage = e => { if (this.T === t) this.word(e.data); }; t.p.sure.onclose = () => { if (this.T === t && this.state !== 'off') this.set('lost'); };
    await pc.setLocalDescription(await pc.createOffer()); await gathered(pc); if (!this.tries.includes(t)) return null; t.host = hosts(pc.localDescription.sdp); const code = pack(pc.localDescription.sdp, t.sid, false, { ask }); this.set('wait'); if (!this.timer) this.timer = setInterval(() => this.tick(), 500); return this.page + '#' + code;
  }
  drop(t) { setTimeout(() => t.pc.close(), 0); }
  async accept(text) { // 読んだ文字が返事なら受け取る。true：受け取った　文字：受け取れない理由　false：関係のない文字
    let q; const s = text.normalize('NFKC').replace(/[\s\u200b-\u200d\u2060\ufeff]+/g, ''), m = /(?:^|#)([A-Za-z0-9_-]{40,})$/.exec(s); if (!m) return false; try { q = unpack(m[1]); } catch (e) { return /前の版/.test(e.message) ? 'スマホのページが古い版です。スマホのページを閉じて、いま出ているQRコードを読み直してください。' : false; }
    if (!q.answer) return 'これは、スマホで読むほうのQRコードです。スマホの画面に出たQRコードを映してください。'; const t = this.tries.find(x => x.sid === q.sid); if (!t) return '前のQRコードへの返事です。スマホのカメラで、いま出ているQRコードを読み直してください。'; if (t.q) return t.q.fp === q.fp ? 'この返事は、もう読んであります。つながるのを待っています。' : 'スマホの側で作り直された返事です。スマホのカメラで、いま出ているQRコードを読み直してください。';
    t.q = q; t.joinAt = performance.now(); this.q = q; this.set('join'); await t.pc.setRemoteDescription({ type: 'answer', sdp: sdpOf(q) }); return true;
  }
  tick() { const now = performance.now(); if (this.T) this.ping(); if (this.state === 'on' && now - this.at > 2500 && now - (this.onAt || 0) > 4000) this.set('lost'); for (const t of this.tries) if (t.q && (this.T ? this.state === 'lost' : now - t.joinAt > 5000) && ++t.n % 6 === 0) for (const c of cands(t.q, t.n / 6)) t.pc.addIceCandidate(c).catch(() => 0); }
  ping() { this.put(this.p?.fast, '?' + Math.round(performance.now() * 10) / 10); }
  put(ch, s) { try { if (ch?.readyState === 'open') ch.send(s); } catch (e) { } }
  tellWant() { this.onAt = performance.now(); this.put(this.p?.sure, 'want ' + Object.keys(this.want).filter(k => this.want[k]).join(' ')); }
  choose(o) { Object.assign(this.want, o); this.tellWant(); }
  say(s) { this.put(this.p?.sure, s); }
  out(s) { this.put(this.p?.fast, '=' + (this.outN = (this.outN || 0) + 1) + ' ' + s); } // 振動と画面の色。届かないこともあるので、使う側が送り直す
  hear(s) {
    if (!this.pc) return; const now = performance.now(); this.at = now; if (this.state === 'lost') this.set('on'); if (s[0] === '!') { const [a, b] = s.slice(1).split(' ').map(Number), r = now - a; if (!(r >= 0 && r < 5000)) return; this.rtt.push([r, b - (a + r / 2)]); if (this.rtt.length > 40) this.rtt.shift(); this.off = this.rtt.reduce((p, q) => q[0] <= p[0] ? q : p)[1]; return; } // いちばん速く返った回から、2台の時計のずれを決める
    for (const l of s.split('\n')) { const m = /^(\d+),([\d.]+)\|(.*)$/.exec(l); if (!m) continue; const n = +m[1]; if (n <= this.last) continue; if (this.last) this.miss += n - this.last - 1; this.last = n; this.got++; const t = this.off === null ? now : Math.min(now, +m[2] - this.off); if (this.off !== null) { this.lag.push(now - (+m[2] - this.off)); if (this.lag.length > 600) this.lag.shift(); } this.line(m[3], t / 1000); }
  }
  word(s) { if (!this.pc) return; this.at = performance.now(); if (s === 'bye') { this.stop(); return this.set('off'); } if (s.startsWith('ui')) return this.ui?.(s); if (s.startsWith('info ')) { try { this.info = JSON.parse(s.slice(5)); } catch (e) { } this.change?.(this.state); } }
  get stats() { const q = (a, p) => a.length ? a.slice().sort((x, y) => x - y)[Math.min(a.length - 1, Math.floor(a.length * p))] : null; return { got: this.got, miss: this.miss, lag: q(this.lag, .5), lag95: q(this.lag, .95), rtt: q(this.rtt.map(x => x[0]), .5) }; }
  async route() { // どこまで届いているか。スマホの呼びかけ（got）は、返事のQRコードを読む前でも届く
    const o = { sent: 0, got: 0, back: 0 }; for (const t of this.tries) { const r = await tally(t.pc); for (const k in o) o[k] += r[k]; } return { ...o, heard: o.got > 0 || o.back > 0 };
  }
  async diag() { // そのまま送ってもらうための短い記録。番地や名前は入れない
    const me = await device(), r = await this.route(), t = [...this.tries].reverse().find(x => x.q) || this.tries.at(-1), per = async n => { try { return (await navigator.permissions.query({ name: n })).state; } catch (e) { return '-'; } }; return [`スマホ入力${PHONE_VER}`, `PC ${me.name} ${kinds(t?.host)}`, t?.q ? `スマホ ${OS[t.q.os] || '?'}${t.q.ver || ''} ${kinds(t.q.host)}` : 'スマホ 返事はまだ', `合図 受${r.got} 送${r.sent} 返${r.back}`, `状態 ${t?.pc.iceConnectionState || '-'} ${this.tries.length}本目 ${t ? Math.round((performance.now() - t.at) / 1000) : 0}秒`, `許可 カメラ:${await per('camera')} LN:${await per('local-network-access')}`].join('／');
  }
  stop() { clearInterval(this.timer); this.timer = 0; const L = this.tries; this.tries = []; this.T = this.pc = this.p = null; setTimeout(() => L.forEach(t => t.pc.close()), 150); }
  close() { if (!this.tries.length) return; this.put(this.p?.sure, 'bye'); this.stop(); this.set('off'); }
}
