// 模擬のUSB。ブラウザの Web Serial と同じ形の口をつくり、アプリからは本物の Arduino Uno が挿さっているように見せる
const CABLE = { in: true, holder: null, port: null }, hearers = new Set(); // hearers：シリアルモニタなど、流れる文字をのぞく人
class SimPort extends EventTarget {
  constructor() { super(); this.isOpen = false; this.dtr = false; this.who = null; }
  get connected() { return CABLE.in; }
  getInfo() { return { usbVendorId: 0x2341, usbProductId: 0x0043 }; } // Arduino Uno R3 の番号
  async open({ baudRate } = {}) { if (this.isOpen) throw new DOMException('The port is already open.', 'InvalidStateError'); if (!CABLE.in) throw new DOMException('Failed to open serial port.', 'NetworkError'); if (!(baudRate > 0)) throw new TypeError('baudRate'); this.isOpen = true; this.baud = baudRate; this.makeR(); this.makeW(); CABLE.holder = 'app'; await this.setSignals({ dataTerminalReady: true }); portChanged(); }
  makeR() { this.r = new ReadableStream({ start: c => { this.rc = c; }, cancel: () => { this.r = this.rc = null; } }, { highWaterMark: 1e6 }); }
  makeW() { this.w = new WritableStream({ write: x => { if (!CABLE.in || !this.isOpen) throw new DOMException('The device has been lost.', 'NetworkError'); toBoard(new Uint8Array(x.buffer ? x.buffer.slice(x.byteOffset, x.byteOffset + x.byteLength) : x), this.baud); } }); }
  get readable() { if (!this.isOpen) return null; if (!this.r) this.makeR(); return this.r; }
  get writable() { return this.isOpen ? this.w : null; }
  async setSignals(s) { if (!this.isOpen) throw new DOMException('The port is closed.', 'InvalidStateError'); if (s.dataTerminalReady !== undefined) { if (s.dataTerminalReady && !this.dtr) bootBoard(1000); this.dtr = s.dataTerminalReady; } } // Uno は、つながれた瞬間にはじめから動き直す
  async getSignals() { return { dataCarrierDetect: false, clearToSend: false, ringIndicator: false, dataSetReady: false }; }
  async close() { if (this.r?.locked || this.w?.locked) throw new TypeError('Cannot close a locked port.'); this.end(); }
  async forget() { this.end(); allowed.on = false; }
  end() { if (!this.isOpen) return; this.isOpen = false; this.dtr = false; try { this.rc?.close(); } catch (e) { } this.r = this.rc = null; if (CABLE.holder === 'app') CABLE.holder = null; portChanged(); }
  lose() { if (this.isOpen) { try { this.rc?.error(new DOMException('The device has been lost.', 'NetworkError')); } catch (e) { } this.isOpen = false; this.dtr = false; this.r = this.rc = null; if (CABLE.holder === 'app') CABLE.holder = null; } }
}
// 文字の速さ（baud）が合っていないときは、実物と同じように文字化けさせる
const garble = (u, a, b) => a && b && Math.abs(a / b - 1) > .05 ? u.map(() => Math.random() * 256) : u;
function toBoard(u, baud) { for (const h of hearers) h('in', u); worker.postMessage({ rx: garble(u, baud, boardBaud) }); }
let boardBaud = 115200;
function fromBoard(u, baud) { boardBaud = baud; if (!CABLE.in) return; const P = CABLE.port; if (P?.isOpen) { u = garble(u, P.baud, baud); try { P.rc?.enqueue(u); } catch (e) { } } if (CABLE.holder) for (const h of hearers) h('out', u); }
// 一度えらんだ機器は、実物と同じく、ページを開き直しても選び直さずにつながる
const ALLOW = 'mogi-arduino/allowed', allowed = { get on() { try { return !!localStorage.getItem(ALLOW); } catch (e) { return !!this.v; } }, set on(v) { this.v = v; try { v ? localStorage.setItem(ALLOW, '1') : localStorage.removeItem(ALLOW); } catch (e) { } } };
class SimSerial extends EventTarget { // navigator.serial の代わり
  async requestPort({ filters } = {}) { if (filters?.length && !filters.some(f => (f.usbVendorId === undefined || f.usbVendorId === 0x2341) && (f.usbProductId === undefined || f.usbProductId === 0x43))) throw new DOMException('No port selected by the user.', 'NotFoundError'); if (!CABLE.in) { note('USBケーブルが抜けています。Arduinoの左の差し込み口を押すと、挿さります。'); throw new DOMException('No port selected by the user.', 'NotFoundError'); } CABLE.port ||= new SimPort(); allowed.on = true; if (CABLE.holder === 'monitor') monitorOff(); return CABLE.port; }
  async getPorts() { return CABLE.in && allowed.on ? [CABLE.port ||= new SimPort()] : []; }
  tell(type) { if (!allowed.on) return; const P = CABLE.port ||= new SimPort(); const mk = () => { const e = new Event(type); Object.defineProperty(e, 'target', { value: P }); return e; }; P.dispatchEvent(new Event(type)); this.dispatchEvent(mk()); const f = this['on' + type]; if (typeof f === 'function') f.call(this, mk()); }
}
const simSerial = new SimSerial();
function cable(on) { if (CABLE.in === on) return; CABLE.in = on; if (!on) { if (CABLE.holder === 'monitor') monitorOff(); CABLE.port?.lose(); simSerial.tell('disconnect'); worker.postMessage({ reset: 1e12 }); } else { bootBoard(1000); setTimeout(() => { if (CABLE.in) simSerial.tell('connect'); }, 350); } portChanged(); }
