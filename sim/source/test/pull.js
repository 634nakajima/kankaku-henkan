// 部品だけの試験：どの速さまで動き出せるか、少しずつ速くするとどこまで回れるか
const {Stepper}=require('./lib.js');const O=[1,3,2,6,4,12,8,9];
const drive=(rates)=>{const s=new Stepper();let t=0,ph=0,next=0,rate=rates(0);const T=1.2;s.q=[];for(let ms=0;ms<T*1000;ms++){const a=ms*16000,b=a+16000;while(next<b){const p=O[ph],n=O[ph=(ph+1)&7];for(let k=0;k<4;k++)if((p^n)>>k&1||next===0)s.q.push([next,k,!!(n>>k&1)]);next+=16e6/rates(next/16e6)}s.run(a,b,ms)}return[s.field-s.th,s.lost]};
for(const f of [300,400,500,600,700,800,900,1000,1200])console.log('いきなり',f,drive(()=>f).map(x=>+x.toFixed(1)).join(' '));
for(const f of [800,900,1000,1100,1200,1300,1400,1600])console.log('少しずつ',f,drive(t=>Math.min(f,400+1500*t)).map(x=>+x.toFixed(1)).join(' '));
