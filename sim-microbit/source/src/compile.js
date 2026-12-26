// プログラムの組み立て（MakeCode のコンパイラを、このページの中の別の作業場で動かす）
pxt.setupSimpleCompile(); const FIX = [['main.ts', '']];
async function build(src) {
  const files = { 'main.ts': src, 'main.blocks': '', 'pxt.json': JSON.stringify({ name: 'mogi', dependencies: { core: '*', radio: '*', microphone: '*', servo: '*', neopixel: '*', ws2812b: '*' }, files: ['main.blocks', 'main.ts'], preferredEditor: 'tsprj' }) }, r = await pxt.simpleCompileAsync(files, { native: false });
  const bad = (r.diagnostics || []).filter(d => d.category === 1 || d.category === undefined).map(d => ({ line: (d.line ?? -1) + 1, col: (d.column ?? -1) + 1, file: d.fileName, text: typeof d.messageText === 'string' ? d.messageText : d.messageText?.messageText || '' }));
  return r.success && r.outfiles['binary.js'] ? { code: r.outfiles['binary.js'] } : { bad: bad.length ? bad : [{ line: 0, text: String(r.errors || '組み立てられませんでした') }] };
}
