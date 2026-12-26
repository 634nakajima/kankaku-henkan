/* ---------- 試作ページだけの入口：1つ押すと、見本の作品を開いて、スマホをつなぐ画面まで進む ---------- */
{
  const b = el('button', { className: 'btn', id: 'gophone', textContent: '見本で試す（スマホが震えて光る）' }), g = $('#goless'), same = () => b.disabled = g.disabled; b.style.cssText = 'display:block;margin:14px auto'; g.before(b); same(); new MutationObserver(same).observe(g, { attributes: true });
  b.onclick = async () => { g.click(); for (let i = 0; i < 200 && (!S.ctx || !W.cur); i++) await sleep(50); await demoWork(DEMOS.find(x => x[0] === 'スマホが震えて光る')); await sleep(200); openPhone(); };
}
