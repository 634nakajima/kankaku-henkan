/* 試験の道具（公開前に消す） */ var H={};(()=>{const module={};
// 模擬の世界：ぬいぐるみのような物に、圧力センサ・導電糸・IMU（加速度3軸と回転3軸）・つないでいない端子（でたらめな値）が付いているとする
let seed=1;const rnd=()=>(seed=(seed*16807)%2147483647)/2147483647,gs=()=>Math.sqrt(-2*Math.log(rnd()+1e-9))*Math.cos(6.28318*rnd()),U=(a,b)=>a+(b-a)*rnd(),cl=(x,a,b)=>Math.min(b,Math.max(a,x)),env=(t,a,b,r=.06)=>cl((t-a)/r,0,1)*cl((b-t)/r,0,1);
const person=(w=1)=>({amp:Math.exp(gs()*.22*w),tempo:Math.exp(gs()*.16*w),ang:gs()*.25*w,grip:U(20,70),press:Math.exp(gs()*.25*w)}); // 人による違い：強さ・はやさ・向き・握り方
// 動き：t 秒での [圧, 糸の乱れ, 加速度xyz(mg), 回転xyz(dps), 傾き(rad)]
const ACT={
 こする:(P,s)=>{const f=U(1.4,2.6)*P.tempo,A=P.amp*U(.8,1.25),ph=U(0,6);return t=>{const w=Math.sin(6.283*f*t+ph);return{p:(170+70*Math.sin(6.283*2*f*t))*P.press*A,k:1.0*A,a:[45*A*w,25*A*gs(),30*A*gs()],g:[4*w,3*gs(),2*gs()]}}},
 軽くなでる:(P,s)=>{const f=U(.6,1.1)*P.tempo,A=P.amp*U(.8,1.2),ph=U(0,6);return t=>({p:12*A*(1+Math.sin(6.283*f*t+ph)),k:.45*A,a:[6*gs(),4*gs(),5*gs()],g:[gs(),gs(),gs()]})},
 揺らす:(P,s)=>{const f=U(2.6,3.8)*P.tempo,A=700*P.amp*U(.8,1.25),ph=U(0,6),an=P.ang+gs()*.1;return t=>{const w=Math.sin(6.283*f*t+ph)+.25*Math.sin(12.566*f*t);return{p:P.grip+25*Math.abs(w),k:.25,a:[A*w*Math.cos(an),A*w*Math.sin(an),A*.2*Math.cos(6.283*f*t)],g:[20*gs(),90*P.amp*Math.cos(6.283*f*t+ph),25*w]}}},
 傾ける:(P,s)=>{const th=U(.5,.85)*Math.sqrt(P.amp),T=U(.3,.6);return t=>({p:P.grip+4*gs(),k:.12,a:[8*gs(),8*gs(),8*gs()],g:[2*gs(),t<T?th/T*57:2*gs(),2*gs()],tilt:th*cl(t/T,0,1)})},
 押さえる:(P,s)=>{const F=U(520,760)*Math.sqrt(P.press);return t=>({p:F*cl(t/.15,0,1)+10*gs(),k:.2,a:[4*gs(),4*gs(),6*gs()],g:[gs(),gs(),gs()]})},
 たたく:(P,s)=>{const F=U(420,760)*P.press,A=U(260,420)*P.amp,D=U(.05,.09),f=U(17,24);return t=>({p:t<D?F*Math.sin(3.1416*t/D):0,k:t<D*1.5?1.1:0,a:[A*.25*Math.exp(-t/.05)*gs(),A*.2*Math.exp(-t/.05)*gs(),-A*Math.exp(-t/.06)*Math.cos(6.283*f*t)],g:[14*Math.exp(-t/.06)*gs(),14*Math.exp(-t/.06)*gs(),3*gs()],len:.3})},
 振り下ろす:(P,s)=>{const T=U(.24,.36)/P.tempo,A=U(1100,1700)*P.amp,W=U(220,340)*P.amp,an=P.ang;return t=>{const w=t<T?Math.sin(3.1416*t/T):0,st=t>T&&t<T+.12?Math.sin(3.1416*(t-T)/.12):0;return{p:P.grip+60*w,k:.2,a:[A*.5*w*Math.cos(an),A*.5*w*Math.sin(an),-A*w+A*1.1*st],g:[15*gs()*w,W*w-W*.2*st,10*gs()*w],len:T+.15}}},
 // 教えていない動き
 回す:(P,s)=>{const f=U(.7,1.2);return t=>({p:P.grip,k:.2,a:[320*Math.cos(6.283*f*t),320*Math.sin(6.283*f*t),20*gs()],g:[15*gs(),15*gs(),6.283*f*57]})},
 持ち上げて置く:(P,s)=>{const T=U(1.2,1.8);return t=>{const w=t<T?1:0,h=t<.4?Math.sin(6.283*t/.4)*220:t>T-.4&&t<T?-Math.sin(6.283*(t-T+.4)/.4)*220:0,z=t>T?Math.exp(-(t-T)/.05)*200*Math.cos(120*(t-T)):0;return{p:P.grip*w*1.2,k:.2*w,a:[25*gs()*w,25*gs()*w,h+z],g:[12*gs()*w,12*gs()*w,8*gs()*w],tilt:.15*w*Math.sin(2*t),len:T+.2}}},
 横にすべらせる:(P,s)=>{const T=U(.5,.9),A=U(250,450);return t=>({p:P.grip*.7,k:.3,a:[t<T?A*Math.sin(6.283*t/T):0,20*gs(),25*gs()],g:[4*gs(),4*gs(),6*gs()],len:T})},
 つまむ:(P,s)=>{const F=U(180,300);return t=>({p:F*env(t,0,.7,.2),k:.35,a:[10*gs(),10*gs(),14*gs()],g:[3*gs(),3*gs(),2*gs()],len:.7})},
 はじく:(P,s)=>{const F=U(40,110);return t=>({p:t<.04?F:0,k:t<.05?.5:0,a:[60*Math.exp(-t/.03)*gs(),50*Math.exp(-t/.03)*gs(),40*Math.exp(-t/.03)*gs()],g:[4*Math.exp(-t/.05)*gs(),4*gs(),2*gs()],len:.12})},
 机をたたかれる:(P,s)=>{const A=U(60,140);return t=>({p:3*gs(),k:0,a:[A*.3*Math.exp(-t/.1)*gs(),A*.3*Math.exp(-t/.1)*gs(),A*Math.exp(-t/.1)*Math.cos(6.283*28*t)],g:[2*gs(),2*gs(),gs()],len:.3})},
 人が歩く床の揺れ:(P,s)=>{const f=U(1.6,2.1);return t=>{const q=(t*f)%1/f;return{p:2*gs(),k:0,a:[4*gs(),4*gs(),22*Math.exp(-q/.05)*Math.cos(6.283*20*q)],g:[.6*gs(),.6*gs(),.5*gs()]}}},
};
class World{constructor(names){this.names=names;this.t=0;this.pin=300;this.dk=0;this.jump=0;this.p=0;this.o=[U(-3,3),U(-2,2),U(-2,2)];this.mot=0;this.couple=0}
 row(dt,f,ft,level=0){this.t+=dt;const x=f?f(ft):{p:0,k:0,a:[0,0,0],g:[0,0,0]};this.pin+=gs()*14-(this.pin-300)*.01+(rnd()<.02?gs()*120:0);this.dk+=(gs()*.02-this.dk*.002);if(rnd()<dt*30)this.jump=gs();this.p+=(x.p-this.p)*(1-Math.exp(-dt/.015));const th=x.tilt||0;this.mot+=(level-this.mot)*(1-Math.exp(-dt/.06));const m=this.mot*this.couple,b=()=>m*(Math.sin(this.t*6.283*(130+50*this.mot))*.8+gs()*.5);
  const z=Math.sqrt(1-.0),v={s1:cl(8+Math.pow(cl(this.p+m*0+b()*25,0,1200)/1023,.8)*1023+gs()*1.6,0,1023),t1:cl(420+this.dk*15+x.k*(35+75*this.jump)+gs()*4+b()*30,0,1023),ax:x.a[0]+1000*Math.sin(th)+gs()*5+b()*180,ay:x.a[1]+gs()*5+b()*150,az:x.a[2]+1000*Math.cos(th)+gs()*6+b()*200,gx:x.g[0]+this.o[0]+gs()*.35+b()*8,gy:x.g[1]+this.o[1]+gs()*.35+b()*8,gz:x.g[2]+this.o[2]+gs()*.35+b()*6,x9:cl(this.pin,0,1023)};return this.names.map(n=>Math.round(v[n]))}}
const WX={ACT,World,person,U,rnd,gs,setSeed:s=>{seed=s}};
const L=H.log=[];const say_=(...a)=>L.push(a.join(' '));H.ok=(n,v,x='')=>say_(v?'OK ':'NG ',n,x);const ok=H.ok,z=ms=>new Promise(r=>setTimeout(r,ms));H.z=z;
H.until=async(f,ms=10000)=>{const t=performance.now();while(performance.now()-t<ms){if(await f())return performance.now()-t;await z(16)}return -1};const until=H.until;
const oc=AudioNode.prototype.connect;AudioNode.prototype.connect=function(d,...a){if(d instanceof AudioDestinationNode){const c=d.context;if(!c.__m){c.__m=c.createGain();c.__m.gain.value=0;oc.call(c.__m,d)}return oc.call(this,c.__m,...a)}return oc.call(this,d,...a)};
H.err=[];addEventListener('error',e=>H.err.push(e.message));addEventListener('unhandledrejection',e=>H.err.push(String(e.reason&&e.reason.stack||e.reason)));const ce=console.error;console.error=(...a)=>{H.err.push(a.map(String).join(' '));ce(...a)};Element.prototype.requestFullscreen=async()=>{};
H.press=(t,root='#dlg')=>{const b=[...document.querySelectorAll(root+' button')].find(b=>!b.disabled&&b.offsetParent&&b.textContent.includes(t));if(!b)throw Error('ボタンがない '+t+' / '+document.querySelector(root)?.textContent.slice(0,200));b.click()};
H.start=async()=>{document.querySelector('#goless')?.click();await until(()=>document.body.classList.contains('ready'),20000)};
// ---- にせの機器
class Sim{constructor(names,hz=50){this.names=names;this.w=new WX.World(names);this.f=null;this.t0=0;this.lv={};this.sent=[];this.bad=0;this.couple=0;this.hz=hz;this.info={usbVendorId:0x0d28,usbProductId:0x204}}
 getInfo(){return this.info}
 async open(){if(this.gone)throw Error('gone');this.on=true;const me=this;this.readable=new ReadableStream({start(c){me.c=c},cancel(){}});this.writable={getWriter:()=>({write:async b=>{const s=new TextDecoder().decode(b);for(const x of s.trim().split(',')){const m=/^(\w+):(\d+)$/.exec(x);if(!m||+m[2]>100)me.bad++;else{me.lv[m[1]]=+m[2];me.sent.push([performance.now(),m[1],+m[2]]);me.at=performance.now()}}},releaseLock(){}})};this.last=performance.now();this.tm=setInterval(()=>this.step(),20)}
 step(){const n=performance.now(),dt=1/this.hz;let s='';while(n-this.last>=dt*1000){this.last+=dt*1000;if(n-this.at>500)for(const k in this.lv)if(this.lv[k])this.stall=(this.stall||0)+1;const m=Math.max(0,...Object.values(this.lv))/100;this.w.couple=this.couple;const u=(this.last-this.t0)/1000,x=this.f&&this.f(u),live=x&&!(x.len&&u>x.len+.05);const r=this.w.row(dt,live?()=>x:null,0,m);s+=r.map((v,i)=>this.names[i]+':'+v).join(',')+'\r\n'}if(s&&this.c&&!this.mute)try{for(let i=0;i<s.length;i+=37)this.c.enqueue(new TextEncoder().encode(s.slice(i,i+37)))}catch(e){}}
 do(n,P){this.t0=performance.now();this.f=n?WX.ACT[n](P||WX.person()):null}
 async setSignals(){} async close(){clearInterval(this.tm);this.on=false}
 yank(){this.gone=true;clearInterval(this.tm);try{this.c.error(new Error('lost'))}catch(e){}const e=new Event('disconnect');Object.defineProperty(e,'target',{value:this});SER.L.disconnect?.forEach(f=>f(e))}
 back(){this.gone=false;const e=new Event('connect');Object.defineProperty(e,'target',{value:this});SER.L.connect?.forEach(f=>f(e))}}
const SER=H.ser={L:{},ports:[],next:null,addEventListener(k,f){(this.L[k]||=[]).push(f)},async requestPort(){if(!this.next)throw Object.assign(Error('x'),{name:'NotFoundError'});if(!this.ports.includes(this.next))this.ports.push(this.next);return this.next},async getPorts(){return this.ports}};
H.serial=()=>Object.defineProperty(navigator,'serial',{value:SER,configurable:true});H.Sim=Sim;H.WX=WX;
// ---- つもりの機器での試験
H.drag=async(cv,moves,ms=30)=>{const r=cv.getBoundingClientRect(),P=(k,x,y)=>cv.dispatchEvent(new PointerEvent(k,{clientX:r.left+r.width/2+x,clientY:r.top+r.height*.45+y,pointerId:1,bubbles:true}));P('pointerdown',0,0);for(const[x,y]of moves){P('pointermove',x,y);await z(ms)}P('pointerup',0,0)};
H.wave=(sec,A,f)=>Array.from({length:Math.round(sec*33)},(_,i)=>[A*Math.sin(6.283*f*i/33),A*.2*Math.cos(6.283*f*i/33)]);
H.ev=[];const hook=()=>{if(H.hooked)return;H.hooked=1;const o=signal;signal=function(t,id,...a){if(t!=='hold')H.ev.push([+(performance.now()/1000).toFixed(2),t,trig(id)?.name||id]);return o.call(this,t,id,...a)}};H.hook=hook;H.names=()=>H.ev.map(e=>e[1]+' '+e[2]+' '+e[0]).join(' / ');
H.tryTest=async()=>{try{await H.start();await extReady();hook();H.demo=DEMOS[1];demoWork(DEMOS[1]);await until(()=>hasDev()&&S.dev.J&&S.trigs.length===3,15000);await z(1200);const cv=$('#pad');const run=async(n,f,want,wait=1500)=>{H.ev=[];const t=performance.now()/1000;await f();const e=performance.now()/1000;await z(wait);const on=H.ev.filter(x=>x[1]==='on'||x[1]==='hit').map(x=>x[2]),off=H.ev.filter(x=>x[1]==='off').pop();ok(n,want(on),on.join('・')+(off?' 止むまで'+(off[0]-e).toFixed(2)+'s':'')+' 始まるまで'+(H.ev[0]?(H.ev[0][0]-t).toFixed(2):'-'))};
 for(let i=0;i<3;i++)await run('ちょんと押す'+i,()=>H.drag(cv,[]),o=>o.length===1&&o[0]==='たたく');await run('短く押す(80ms)',()=>H.drag(cv,[[0,0],[0,0]],40),o=>o.length===1&&o[0]==='たたく');
 await run('押さえつづける',()=>H.drag(cv,Array(50).fill([0,0]),40),o=>o.length===1&&o[0]==='押さえる');await run('振る',()=>H.drag(cv,H.wave(2.5,75,2.8),30),o=>o.length>=1&&o.every(x=>x==='振る'),2200);
 await run('続けてすぐ、ちょんと押す',()=>H.drag(cv,[]),o=>o.length===1&&o[0]==='たたく');await run('Nキー',async()=>{document.dispatchEvent(new KeyboardEvent('keydown',{code:'KeyN',key:'n'}));await z(2500);document.dispatchEvent(new KeyboardEvent('keyup',{code:'KeyN',key:'n'}))},o=>o.length>0);
 await run('さわらない10秒',()=>z(10000),o=>!o.length,0);ok('エラーなし',!H.err.length,H.err.join('|'));}catch(e){L.push('失敗 '+e.stack)}L.push('おわり')};
})();
