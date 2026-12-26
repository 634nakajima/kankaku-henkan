#!/usr/bin/env python3
# avr8js の命令の見分け（100個ほどの if の並び）を、表と switch に作り替えて速くする。1つ1つの命令の中身は元のまま
import re,sys
def fast(s):
    a=s.index('function avrInstruction'); i=s.index('if ((opcode',a); conds=[]; bodies=[]
    while True:
        m=re.compile(r'if \(').match(s,i); assert m,(s[i:i+60]); d=1; j=m.end()
        while d: d+={'(':1,')':-1}.get(s[j],0); j+=1
        conds.append(s[m.end():j-1]); k=s.index('{',j); d=1; e=k+1
        while d: d+={'{':1,'}':-1}.get(s[e],0); e+=1
        bodies.append(s[k+1:e-1]); n=re.compile(r'\s*else (?=if \()').match(s,e)
        if not n: break
        i=n.end()
    tail=s[e:]; out=s[:a]+'const DECODE = new Uint8Array(65536).fill(255);\nfor (let opcode = 0; opcode < 65536; opcode++) DECODE[opcode] = '+' :\n '.join(f'({c}) ? {n}' for n,c in enumerate(conds))+' : 255;\nfunction avrInstruction(cpu) {\n    const opcode = cpu.progMem[cpu.pc];\n    switch (DECODE[opcode]) {\n'+''.join(f'    case {n}: {{{b}    break; }}\n' for n,b in enumerate(bodies))+'    }'+tail
    return out.replace('cpu.pc = (cpu.pc + 1) % cpu.progMem.length;','cpu.pc = cpu.pc + 1 & 0x3fff;') # Uno の大きさ（16384語）に決め打ち
def lazy(s): # タイマーを1目盛りずつ数えず、次に何かが起きる目盛り（一致、あふれ、折り返し）までまとめて数える
    def sub(a,b,n=1):
        nonlocal s; assert s.count(a)==n,(a,s.count(a)); s=s.replace(a,b)
    sub('cpu.addClockEvent(this.count, this.lastCycle + divider - cpu.cycles);','cpu.addClockEvent(this.count, this.lastCycle + divider * this.calm() - cpu.cycles);')
    sub('    reset() {\n        this.divider = 0;','''    calm() {
        const { TOP, tcnt: v, timerMode } = this; if (this.tcntUpdated || v >= TOP && !(timerMode === PWMPhaseCorrect || timerMode === PWMPhaseFrequencyCorrect)) return 1;
        const T = this.hasOCRC ? [this.ocrA, this.ocrB, this.ocrC] : [this.ocrA, this.ocrB]; let d;
        if (timerMode === PWMPhaseCorrect || timerMode === PWMPhaseFrequencyCorrect) { if (this.countingUp) { if (v >= TOP) return 1; d = TOP - v; for (const t of T) if (t > v) d = Math.min(d, t - v); } else { d = v; for (const t of T) if (t < v) d = Math.min(d, v - t); } }
        else { d = v ? TOP + 1 - v : TOP; for (const t of T) if (t > v) d = Math.min(d, t - v); }
        return Math.max(1, d);
    }
    settle() { if (this.divider && !this.updateDivider) this.count(false); }
    again() { if (this.divider && !this.updateDivider) { this.cpu.clearClockEvent(this.count); this.cpu.addClockEvent(this.count, this.lastCycle + this.divider * this.calm() - this.cpu.cycles); } }
    reset() {
        this.divider = 0;''')
    for r in 'ABC': sub(f'(value) => {{\n{"    " if r=="C" else ""}            this.nextOcr{r} = (this.highByteTemp << 8) | value;',f'(value) => {{\n            this.settle(); this.nextOcr{r} = (this.highByteTemp << 8) | value;'); sub(f'                this.ocr{r} = this.nextOcr{r};\n            }}\n        }};' if r!='C' else 'this.ocrC = this.nextOcrC;\n                }\n            };',(f'                this.ocr{r} = this.nextOcr{r};\n            }}\n            this.again();\n        }};' if r!='C' else 'this.ocrC = this.nextOcrC;\n                }\n                this.again();\n            };'))
    sub('this.icr = (this.highByteTemp << 8) | value;','this.settle(); this.icr = (this.highByteTemp << 8) | value; this.again();')
    sub('            this.tcntNext = (this.highByteTemp << 8) | value;','            this.settle(); this.tcntNext = (this.highByteTemp << 8) | value;')
    sub('            this.cpu.data[config.TCCRA] = value;\n            this.updateWGMConfig();','            this.settle(); this.cpu.data[config.TCCRA] = value;\n            this.updateWGMConfig(); this.again();')
    return s
if __name__=='__main__': sys.stdout.write({'fast':fast,'lazy':lazy}[sys.argv[1]](sys.stdin.read()))
