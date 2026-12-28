// 配線図：選べるすべてのピンで、線のつながりが期待どおりか、手順の文と番号が合うか
const D='../src/bread/',{solve,nets}=require(D+'render'),figs=require(D+'figs'),F=require(D+'fig');let n=0,bad=0;const ok=(c,m)=>{n++;if(!c){bad++;console.log('✗ '+m)}};
const PWM=[3,5,6,9,10,11],ANY=[2,3,4,5,6,7,8,9,10,11,12,13],J=[['motor','D5',PWM],['mosfet','D5',PWM],['led','D6',PWM],['servo','D9',ANY],['relay','D7',ANY],['neopixel','D6',ANY],['button','D2',[2,4,7,12,8,11,10,9,6,5,3,'A0','A1','A2','A3']],['sensor','A0',['A0','A1','A2','A3']],['stepper','D8',[2,3,4,5,6,7,8,9,10]]];
for(const[id,from,to]of J)for(const p of to){const map=id==='stepper'?Object.fromEntries([0,1,2,3].map(k=>['D'+(8+k),'D'+(p+k)])):{[from]:typeof p==='number'?'D'+p:p},f=F.withPins(figs.find(f=>f.id===id),map),sol=solve(f),N=nets(sol),same=(a,b)=>N.find(a)===N.find(b);
  for(const g of f.nets)for(const a of g)ok(same(a,g[0]),`${id} ${p} ${a}`);for(let i=0;i<f.nets.length;i++)for(let j=0;j<i;j++)ok(!same(f.nets[i][0],f.nets[j][0]),`${id} ${p} ${f.nets[i][0]}`);
  const say=sol.flatMap(i=>[...i.t.matchAll(/<b>(\d+番|A\d)<\/b>/g)].map(m=>m[1])).sort().join(),ends=sol.flatMap(i=>i.wires.flatMap(w=>w.ends)).filter(e=>/^[DA]\d+$/.test(e)).map(e=>e[0]==='D'?e.slice(1)+'番':e).sort().join();ok(say===ends,`${id} ${p} 文 ${say} 線 ${ends}`);F.body(f,{href:false})}
console.log(n+'件、違い'+bad+'件');process.exit(bad?1:0);
