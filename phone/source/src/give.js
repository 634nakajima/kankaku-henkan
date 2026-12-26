// スマホの側：パソコンのQRコードの中身から返事を作り、つながったら値を送る
class Giver {
  constructor({ change, order }) { this.change = change; this.order = order; this.state = 'off'; this.n = 0; this.back = []; } // state：off / show（返事を見せている）/ on / lost / bye
  set(s) { if (this.state !== s) { this.state = s; this.change?.(s); } }
  async answer(code, RTC = globalThis.RTCPeerConnection) { // 返事の文字を返す
    this.close(); const q = this.q = unpack(code), me = this.me = await device(); if (q.answer) throw Error('これはスマホに出すほうのQRコードです'); const pc = this.pc = new RTC({ iceServers: [] }), P = this.p = ports(pc); this.n = 0; this.back = [];
    P.fast.onopen = P.sure.onopen = () => { if (P.fast.readyState === 'open' && P.sure.readyState === 'open' && this.pc === pc) { this.heard = Date.now(); this.set('on'); } }; P.fast.onmessage = e => this.got(e.data); P.sure.onmessage = e => this.got(e.data); P.sure.onclose = () => { if (this.pc === pc && this.state !== 'bye') this.set('lost'); };
    await pc.setRemoteDescription({ type: 'offer', sdp: sdpOf(q) }); await pc.setLocalDescription(await pc.createAnswer()); await gathered(pc); if (this.pc !== pc) return null; this.host = hosts(pc.localDescription.sdp); const t = pack(pc.localDescription.sdp, q.sid, true, me); this.set('show'); this.timer = setInterval(() => this.poke(), 3000); return t;
  }
  poke() { // 返事を見せている間と、切れたあとは、相手へ呼びかけ直す（ブラウザは1分ほどで呼びかけをやめるため）。3秒おき
    const pc = this.pc; if (!pc) return; if (this.state === 'on' && Date.now() - this.heard > 3000) this.set('lost'); if (this.state === 'show' || this.state === 'lost') for (const c of cands(this.q, this.call = (this.call || 0) % 5000 + 1)) pc.addIceCandidate(c).catch(() => 0);
  }
  got(s) { if (!this.p) return; this.heard = Date.now(); if (this.state === 'lost') this.set('on'); if (s[0] === '?') return this.put(this.p.fast, '!' + s.slice(1) + ' ' + Math.round(performance.now() * 10) / 10); if (s === 'bye') { this.close(); return this.set('bye'); } this.order?.(s); } // ? は遅れを測る合図。すぐ返す
  put(ch, s) { try { if (ch?.readyState === 'open') { ch.send(s); return true; } } catch (e) { } return false; }
  row(s, t = performance.now()) { // 1行を送る。直前の2行も添えるので、1〜2回届かなくても抜けない。詰まっているときは古い行を捨てる
    this.back.push(`${++this.n},${Math.round(t * 10) / 10}|${s}`); if (this.back.length > 3) this.back.shift(); const c = this.p?.fast; if (!c || c.bufferedAmount > 3000) return false; return this.put(c, this.back.join('\n'));
  }
  async diag() { const r = this.pc ? await tally(this.pc) : { sent: 0, got: 0, back: 0 }; return { ...r, text: ['スマホ入力1.3（スマホ）', this.me?.name, `自分 ${kinds(this.host)}`, `相手 ${kinds(this.q?.host)}`, `合図 受${r.got} 送${r.sent} 返${r.back}`, `状態 ${this.pc?.iceConnectionState || '-'}`].join('／') }; } // どこまで届いているか。番地は入れない
  say(s) { return this.put(this.p?.sure, s); }
  close() { clearInterval(this.timer); const pc = this.pc; if (this.state === 'on') this.say('bye'); this.pc = this.p = null; if (pc) setTimeout(() => pc.close(), 150); this.state = 'off'; }
}
