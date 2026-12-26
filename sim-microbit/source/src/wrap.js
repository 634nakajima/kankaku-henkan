// シミュレータを、模擬の時計だけが見える箱に入れる（画面の部品には触れさせない）
// 使わない「音を出す」ボタンの絵は、使用条件がちがうので取り除く
const bare = s => s.replace(/<svg[^>]*>\s*<!-- Font Awesome[^]*?<\/svg>/g, '');
exports.wrap = (core, sim) => `const SIM=(()=>{const none=undefined,quiet={log(){},debug(){},warn(){},error(){},info(){}};return(function(setTimeout,clearTimeout,setInterval,clearInterval,Date,performance,window,document,navigator,location,postMessage,requestAnimationFrame,console,importScripts,self,localStorage){\n${core}\n;\n${bare(sim)}\n;return pxsim})(clock.set,clock.clear,clock.every,clock.clear,clock.Date,clock.perf,none,none,{},{href:'',hash:'',search:''},()=>0,()=>0,quiet,none,none,none)})();`;
