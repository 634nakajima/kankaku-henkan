// つなぐ情報を、QRコードに入る長さに縮める。ブラウザが作る説明文（SDP、約500文字）のうち、毎回変わる所だけを並べる
//   1バイト目 種類（0x5 と、返事かどうか、番地の許可を頼むか）／2バイト 組の番号／32バイト 相手を確かめる指紋／ICE の名前と合言葉／機種と版（案内を合わせるため）／あて先（IPv4、IPv6、mDNS の名前）
const B64 = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/';
const toB = u => { let s = ''; for (let i = 0; i < u.length; i += 3) { const n = u[i] << 16 | (u[i + 1] || 0) << 8 | (u[i + 2] || 0); s += B64[n >> 18] + B64[n >> 12 & 63] + (i + 1 < u.length ? B64[n >> 6 & 63] : '') + (i + 2 < u.length ? B64[n & 63] : ''); } return s; };
const fromB = s => { const o = []; let n = 0, k = 0; for (const c of s) { const v = B64.indexOf(c); if (v < 0) throw Error('文字が違います'); n = n << 6 | v; k += 6; if (k >= 8) { k -= 8; o.push(n >> k & 255); n &= (1 << k) - 1; } } return Uint8Array.from(o); };
const toUrl = u => toB(u).replace(/\+/g, '-').replace(/\//g, '_'), fromUrl = s => fromB(s.replace(/-/g, '+').replace(/_/g, '/'));
const V4 = /^\d{1,3}(\.\d{1,3}){3}$/, UUID = /^([0-9a-f]{8})-([0-9a-f]{4})-([0-9a-f]{4})-([0-9a-f]{4})-([0-9a-f]{12})\.local$/i;
function v6bytes(a) { const [h, t] = a.split('%')[0].split('::'), q = s => s ? s.split(':').map(x => parseInt(x, 16)) : [], H = q(h), T = q(t), L = t === undefined ? H : [...H, ...Array(8 - H.length - T.length).fill(0), ...T]; if (L.length !== 8 || L.some(x => !(x >= 0 && x < 65536))) throw Error('v6'); return L.flatMap(x => [x >> 8, x & 255]); }
const v6text = b => Array.from({ length: 8 }, (_, i) => (b[i * 2] << 8 | b[i * 2 + 1]).toString(16)).join(':');
function hosts(sdp) { // 使うあて先だけを選ぶ：UDP の host。IPv4 を先に6つまで。IPv4 も名前もないときだけ IPv6
  const L = [...sdp.matchAll(/^a=candidate:\S+ 1 udp (\d+) (\S+) (\d+) typ host/gim)].map(m => ({ pri: +m[1], ip: m[2], port: +m[3] })).filter(c => c.port && !/^(127\.|169\.254\.|::1$|fe80:)/i.test(c.ip)), seen = new Set(), U = L.filter(c => !seen.has(c.ip + c.port) && seen.add(c.ip + c.port)).sort((a, b) => b.pri - a.pri), four = U.filter(c => V4.test(c.ip)).slice(0, 6), names = U.filter(c => /\.local$/i.test(c.ip)).slice(0, 2), six = U.filter(c => c.ip.includes(':')).slice(0, 2);
  return four.length || names.length ? [...four, ...names] : six;
}
function pack(sdp, sid, answer, { ask = false, os = 0, ver = 0 } = {}) {
  const g = r => { const m = r.exec(sdp); if (!m) throw Error('つなぐ情報が足りません'); return m[1].trim(); }, uf = g(/^a=ice-ufrag:(.+)$/m), pw = g(/^a=ice-pwd:(.+)$/m), fp = g(/^a=fingerprint:sha-256 (.+)$/im).split(':').map(x => parseInt(x, 16)), H = hosts(sdp), o = [0x50 | (answer ? 1 : 0) | (ask ? 2 : 0), sid >> 8 & 255, sid & 255, ...fp];
  if (fp.length !== 32) throw Error('指紋の長さが違います'); if (!H.length) throw Error('NOHOST');
  const s = uf + pw, tight = /^[A-Za-z0-9+/]+$/.test(s) && s.length % 4 === 0; o.push((tight ? 128 : 0) | uf.length, pw.length); o.push(...(tight ? fromB(s) : [...s].map(c => c.charCodeAt(0))), os & 255, Math.min(255, ver | 0));
  for (const c of H) { const m = UUID.exec(c.ip); if (V4.test(c.ip)) o.push(4, ...c.ip.split('.').map(Number)); else if (m) o.push(1, ...m.slice(1).join('').match(/../g).map(x => parseInt(x, 16))); else if (c.ip.includes(':')) o.push(6, ...v6bytes(c.ip)); else { const n = c.ip.slice(0, 200); o.push(2, n.length, ...[...n].map(x => x.charCodeAt(0))); } o.push(c.port >> 8, c.port & 255); }
  return toUrl(Uint8Array.from(o));
}
function unpack(text) {
  const b = fromUrl(text); let i = 0; const u8 = () => { if (i >= b.length) throw Error('短すぎます'); return b[i++]; }, take = n => { if (i + n > b.length) throw Error('短すぎます'); return b.subarray(i, i += n); }, kind = u8(); if ((kind & 0xf0) !== 0x50) throw Error((kind & 0xf0) === 0x40 ? '前の版のQRコードです' : 'このアプリのQRコードではありません');
  const sid = u8() << 8 | u8(), fp = [...take(32)], a = u8(), tight = !!(a & 128), ul = a & 127, pl = u8(), n = ul + pl; if (tight && n % 4) throw Error('長さが違います'); const s = tight ? toB(take(n * 3 / 4)) : String.fromCharCode(...take(n)), host = []; if (!/^[\x21-\x7e]+$/.test(s)) throw Error('文字が違います'); const os = u8(), ver = u8();
  while (i < b.length) { const t = u8(); let ip; if (t === 4) ip = [...take(4)].join('.'); else if (t === 6) ip = v6text(take(16)); else if (t === 1) { const h = [...take(16)].map(x => x.toString(16).padStart(2, '0')).join(''); ip = `${h.slice(0, 8)}-${h.slice(8, 12)}-${h.slice(12, 16)}-${h.slice(16, 20)}-${h.slice(20)}.local`; } else if (t === 2) { ip = String.fromCharCode(...take(u8())); if (!/^[\w.-]+$/.test(ip)) throw Error('あて先が違います'); } else throw Error('あて先が違います'); host.push({ ip, port: u8() << 8 | u8() }); }
  if (!host.length) throw Error('あて先がありません'); return { answer: !!(kind & 1), ask: !!(kind & 2), sid, os, ver, uf: s.slice(0, ul), pw: s.slice(ul), fp: fp.map(x => x.toString(16).padStart(2, '0').toUpperCase()).join(':'), host };
}
const candLine = (c, k, n = 0) => `candidate:${k + 1 + n * 10} 1 udp ${2122260223 - k * 256 - n * 2048} ${c.ip} ${c.port} typ host generation 0`; // n：呼びかけ直しの回数。まったく同じ文では、ブラウザが「もう知っている」と読みとばす
const cands = (q, n = 0) => q.host.map((c, k) => ({ candidate: candLine(c, k, n), sdpMid: '0', sdpMLineIndex: 0, usernameFragment: q.uf }));
const sdpOf = q => ['v=0', 'o=- 4611731400430051336 2 IN IP4 127.0.0.1', 's=-', 't=0 0', 'a=group:BUNDLE 0', 'm=application 9 UDP/DTLS/SCTP webrtc-datachannel', 'c=IN IP4 0.0.0.0', 'a=ice-ufrag:' + q.uf, 'a=ice-pwd:' + q.pw, 'a=fingerprint:sha-256 ' + q.fp, 'a=setup:' + (q.answer ? 'active' : 'actpass'), 'a=mid:0', 'a=sctp-port:5000', 'a=max-message-size:262144', ...q.host.map((c, k) => 'a=' + candLine(c, k)), ''].join('\r\n');
// あて先がそろうまで待つ（外のサーバーを使わないので、ふつうは一瞬）
const gathered = (pc, ms = 2500) => pc.iceGatheringState === 'complete' ? Promise.resolve() : new Promise(r => { const f = () => { if (pc.iceGatheringState === 'complete') { clearTimeout(t); pc.removeEventListener('icegatheringstatechange', f); r(); } }, t = setTimeout(r, ms); pc.addEventListener('icegatheringstatechange', f); });
// 2台とも同じ番号の口を開いておく。0：値（着くのを待たず、新しいものを優先）　1：合図（必ず届く）
const ports = pc => ({ fast: pc.createDataChannel('v', { negotiated: true, id: 0, ordered: false, maxRetransmits: 0 }), sure: pc.createDataChannel('c', { negotiated: true, id: 1 }) });

// 機種と版。案内の言葉を選ぶのと、つながらないときの記録に使う
const OS = ['そのほか', 'iPhone・iPad', 'Android', 'Mac', 'Windows'];
async function device(n = globalThis.navigator) { const ua = n?.userAgent || '', d = n?.userAgentData; let os = /iPhone|iPad|iPod/.test(ua) || /Mac/.test(n?.platform || '') && n?.maxTouchPoints > 1 ? 1 : /Android/.test(ua) ? 2 : /Mac/.test(ua) ? 3 : /Windows/.test(ua) ? 4 : 0, ver = 0; try { ver = parseInt((await d?.getHighEntropyValues(['platformVersion']))?.platformVersion) || 0; } catch (e) { } ver ||= +(/(?:OS|Android|Version\/)[ ]?(\d+)/.exec(ua)?.[1] || 0); const b = n?.brave ? 'Brave' : /SamsungBrowser/.test(ua) ? 'Samsung' : /Firefox|FxiOS/.test(ua) ? 'Firefox' : /Edg/.test(ua) ? 'Edge' : /Chrome|CriOS/.test(ua) ? 'Chrome' : /Safari/.test(ua) ? 'Safari' : '?', v = /(?:SamsungBrowser|Firefox|FxiOS|EdgA?|Chrome|CriOS|Version)\/(\d+)/.exec(ua)?.[1] || ''; return { os, ver, browser: b, bver: v, name: `${OS[os]}${ver || ''} ${b}${v}` }; }
const kinds = L => { const c = { v4: 0, v6: 0, 名: 0 }; for (const h of L || []) c[V4.test(h.ip) ? 'v4' : h.ip.includes(':') ? 'v6' : '名']++; return Object.entries(c).filter(x => x[1]).map(x => x.join('×')).join('+') || 'なし'; }; // 番地そのものは出さない
async function tally(pc) { const o = { sent: 0, got: 0, back: 0 }; try { for (const r of (await pc.getStats()).values()) if (r.type === 'candidate-pair') { o.sent += r.requestsSent || 0; o.got += r.requestsReceived || 0; o.back += r.responsesReceived || 0; } } catch (e) { } return o; } // 呼びかけを、送った数、届いた数、返事が来た数
