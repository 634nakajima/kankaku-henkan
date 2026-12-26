// ステッピングモーター：速さ・角度・止まり方・電気の切れ方・ほかの仕事への影響
const {Board,A,P,patch}=require('./lib.js');const T=4075.77;
const mk=(c,kinds)=>{const b=new Board(A);b.s='';b.onTx=x=>b.s+=String.fromCharCode(x);b.imu.on=true;c.OUT.forEach((p,i)=>Object.assign(b.outs[i],{pin:p,kind:kinds[i]}));b.load(patch(P.app,{BUTTON:[-1],NB:1,SENSOR:[14,15],NS:2,EVERY:10,FAST:800,TURN:360,...c,NO:c.OUT.length}));b.run(500);return b};
const hold=(b,s,ms)=>{for(let t=0;t<ms;t+=100){b.send(Buffer.from(s+'\n'));b.run(100)}},lines=b=>b.s.split('\n').filter(x=>x[0]==='s').length;
let b=mk({OUT:[5,6,8],KIND:['M','L','R']},['motor','light','stepper']),q=b.outs[2].stepper;
for(const v of [1,10,50,100]){hold(b,'o3:'+v+',o1:60',1500);const a=q.field,n=lines(b);hold(b,'o3:'+v+',o1:60',2000);const f=(q.field-a)/2;console.log('速さ',v,'段/秒',f.toFixed(1),'期待',800*v/100,'回転/分',(f/T*60).toFixed(2),'飛んだ段',q.lost*8,'行/秒',(lines(b)-n)/2,'5番',b.report().duty[5].toFixed(2),'コイル',q.bits)}
b.run(1000);console.log('合図が途切れて1秒：速さ',q.w,'コイル',q.bits,'o1',b.report().duty[5]);
b=mk({OUT:[5,6,8],KIND:['M','L','r']},['motor','light','stepper']);q=b.outs[2].stepper;hold(b,'o3:50',1000);console.log('小文字は逆回り',q.field<0,q.lost);
b=mk({OUT:[8,3],KIND:['A','L']},['stepper','light']);q=b.outs[0].stepper;const go=(v,ms)=>{const L=[];b.send(Buffer.from('o1:'+v+'\n'));let t=0;const to=4096*v/100;while(t<12000&&Math.abs(q.field-to)>.5){b.run(10);t+=10}const at=t;b.run(500);console.log('角度',v,'→',(q.th/T*360).toFixed(1)+'度','段',q.field,'かかった時間',at+'ms','飛び',q.lost,'コイル',q.bits)};go(25);go(100);go(50);go(0);b.send(Buffer.from('o1:100\n'));b.run(1000);b.send(Buffer.from('o1:0\n'));b.run(3500);console.log('途中で引き返す',q.field,q.lost,q.bits);
b=mk({OUT:[8,5],KIND:['R','S'],FAST:1600},['stepper','servo']);q=b.outs[0].stepper;hold(b,'o1:100',2500);console.log('速すぎる設定1600：軸は',(q.rate).toFixed(0),'段/秒　飛び',q.lost,b.report().steps[0]);
b=mk({OUT:[2,8,6],KIND:['R','R','L']},['stepper','stepper','light']);hold(b,'o1:100,o2:37,o3:30',3000);console.log('2台同時',b.outs.slice(0,2).map(o=>[o.stepper.field,o.stepper.lost]),b.report().duty[6].toFixed(2),lines(b)/3.5);
// 1段ごとの間隔のばらつき
b=mk({OUT:[8],KIND:['R']},['stepper']);hold(b,'o1:100',1500);const st=b.outs[0].stepper,push=st.q.push;const G=[];const run=st.run.bind(st);st.run=(f,t,ms)=>{for(const x of st.q)G.push(x[0]/16);return run(f,t,ms)};hold(b,'o1:100',2000);const d=G.slice(1).map((x,i)=>x-G[i]);d.sort((a,b)=>a-b);console.log('800段/秒の間隔(us) 期待1250　最小',d[0].toFixed(0),'中央',d[d.length>>1].toFixed(0),'最大',d.at(-1).toFixed(0),'数',d.length);
// サーボの揺れ
b=mk({OUT:[8,5],KIND:['R','S']},['stepper','servo']);const U=[];b.send(Buffer.from('o1:100,o2:50\n'));b.run(500);for(let i=0;i<40;i++){b.send(Buffer.from('o1:100,o2:50\n'));b.run(20);U.push(+b.report().us[5].toFixed(1))}console.log('回転中のサーボの合図(us)',Math.min(...U),'〜',Math.max(...U));
console.log(b.s.split('\r\n').find(x=>x[0]==='#'));
