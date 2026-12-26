// パソコンの側：QRコードを出し、返事を読み、届いた値を機器と同じ「1行の文字」にして渡す。アプリに入れる部品（画面は join.js）
const PHONE_PAGE = 'https://www.634nakajima.com/kankaku-henkan/phone/';
class PhoneLink {
  constructor({ line, change, page }) { this.line = line; this.change = change; this.page = page || PHONE_PAGE; this.state = 'off'; this.reset(); this.want = { move: true, turn: true, touch: true }; } // state：off / wait（QRを見せている）/ join（返事を読んだ）/ on / lost
  reset() { this.last = 0; this.off = null; this.got = this.miss = 0; this.lag = []; this.rtt = []; this.at = -1e9; this.info = null; }
  set(s) { if (this.state !== s) { this.state = s; this.change?.(s); } }
  async offer(RTC = globalThis.RTCPeerConnection) { // スマホに読ませるアドレスを返す。カメラの許可をもらったあとに呼ぶと、本当の番地（192.168.…）が入って、つながりやすい
    this.close(); this.reset(); const pc = this.pc = new RTC({ iceServers: [] }), P = this.p = ports(pc); this.sid = 1 + Math.floor(Math.random() * 65534); this.q = null; const up = () => { if (this.pc === pc && P.fast.readyState === 'open' && P.sure.readyState === 'open') { this.tellWant(); this.ping(); this.set('on'); } };
    P.fast.onopen = P.sure.onopen = up; P.fast.onmessage = e => this.hear(e.data); P.sure.onmessage = e => this.word(e.data); P.sure.onclose = () => { if (this.pc === pc && this.state !== 'off') this.set('lost'); };
    await pc.setLocalDescription(await pc.createOffer()); await gathered(pc); if (this.pc !== pc) return null; const code = pack(pc.localDescription.sdp, this.sid, false); this.set('wait'); this.timer = setInterval(() => this.tick(), 500); return this.page + '#' + code;
  }
  async accept(text) { // 読んだ文字が返事なら受け取る。true：受け取った　文字：受け取れない理由　false：関係のないQRコード
    let q; try { const m = /(?:^|#)([A-Za-z0-9_-]{60,})$/.exec(text.trim()); if (!m) return false; q = unpack(m[1]); } catch (e) { return false; } if (!q.answer) return 'これは、スマホで読むほうのQRコードです。スマホの画面に出たQRコードを映してください。'; if (q.sid !== this.sid) return '前のQRコードへの返事です。スマホのカメラで、いま出ているQRコードを読み直してください。'; if (this.state !== 'wait') return false;
    this.q = q; this.joinAt = performance.now(); this.set('join'); await this.pc.setRemoteDescription({ type: 'answer', sdp: sdpOf(q) }); return true;
  }
  tick() { const now = performance.now(); if (this.state === 'on' || this.state === 'lost') this.ping(); if (this.state === 'on' && now - this.at > 2500 && now - (this.onAt || 0) > 4000) this.set('lost'); if ((this.state === 'join' && now - this.joinAt > 5000 || this.state === 'lost') && (this.n = (this.n || 0) + 1) % 6 === 0 && this.q) for (const c of cands(this.q, this.n / 6)) this.pc.addIceCandidate(c).catch(() => 0); }
  ping() { this.put(this.p?.fast, '?' + Math.round(performance.now() * 10) / 10); }
  put(ch, s) { try { if (ch?.readyState === 'open') ch.send(s); } catch (e) { } }
  tellWant() { this.onAt = performance.now(); this.put(this.p?.sure, 'want ' + Object.keys(this.want).filter(k => this.want[k]).join(' ')); }
  choose(o) { Object.assign(this.want, o); this.tellWant(); }
  hear(s) {
    if (!this.pc) return; const now = performance.now(); this.at = now; if (this.state === 'lost') this.set('on'); if (s[0] === '!') { const [a, b] = s.slice(1).split(' ').map(Number), r = now - a; if (!(r >= 0 && r < 5000)) return; this.rtt.push([r, b - (a + r / 2)]); if (this.rtt.length > 40) this.rtt.shift(); this.off = this.rtt.reduce((p, q) => q[0] <= p[0] ? q : p)[1]; return; } // いちばん速く返った回から、2台の時計のずれを決める
    for (const l of s.split('\n')) { const m = /^(\d+),([\d.]+)\|(.*)$/.exec(l); if (!m) continue; const n = +m[1]; if (n <= this.last) continue; if (this.last) this.miss += n - this.last - 1; this.last = n; this.got++; const t = this.off === null ? now : Math.min(now, +m[2] - this.off); if (this.off !== null) { this.lag.push(now - (+m[2] - this.off)); if (this.lag.length > 600) this.lag.shift(); } this.line(m[3], t / 1000); }
  }
  word(s) { if (!this.pc) return; this.at = performance.now(); if (s === 'bye') { const p = this.pc; this.stop(); this.pc = this.p = null; setTimeout(() => p?.close(), 100); return this.set('off'); } if (s.startsWith('info ')) { try { this.info = JSON.parse(s.slice(5)); } catch (e) { } this.change?.(this.state); } }
  get stats() { const q = (a, p) => a.length ? a.slice().sort((x, y) => x - y)[Math.min(a.length - 1, Math.floor(a.length * p))] : null; return { got: this.got, miss: this.miss, lag: q(this.lag, .5), lag95: q(this.lag, .95), rtt: q(this.rtt.map(x => x[0]), .5) }; }
  async route() { // つながらないとき、どこまで届いているかを調べる
    if (!this.pc) return null; const o = { heard: false, sent: 0, got: 0 }; for (const r of (await this.pc.getStats()).values()) if (r.type === 'candidate-pair') { o.sent += r.requestsSent || 0; o.got += (r.requestsReceived || 0) + (r.responsesReceived || 0); if (r.requestsReceived || r.responsesReceived) o.heard = true; } return o;
  }
  stop() { clearInterval(this.timer); }
  close() { this.stop(); const pc = this.pc; if (!pc) return; this.put(this.p?.sure, 'bye'); this.pc = this.p = null; setTimeout(() => pc.close(), 150); this.set('off'); }
}
