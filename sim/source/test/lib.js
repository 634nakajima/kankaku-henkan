const fs=require('fs'),path=require('path'),S=__dirname+'/../src/';const src=['parts','board','image'].map(f=>fs.readFileSync(S+f+'.js','utf8')).join('\n');
const A={...require((process.env.AVR8JS||process.env.HOME+'/vm/node_modules/avr8js/dist/cjs')+'/index.js')};for(const f of ['peripherals/adc','cpu/instruction'])Object.assign(A,require((process.env.AVR8JS||process.env.HOME+'/vm/node_modules/avr8js/dist/cjs')+'/'+f+'.js'));
const X=new Function('var location={search:""};'+src+';return{Board,Sensor,Imu,patch,readHex,Motor,Horn,Stepper}')();const P=JSON.parse(fs.readFileSync(__dirname+'/../fw/programs.json','utf8'));
module.exports={...X,A,P,hex:f=>X.readHex(fs.readFileSync(f,'utf8'))};
