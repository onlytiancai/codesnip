// 检查所有 html 里的几何 DSL 块能否渲染：node tools/check-geo.js [math.html ...]
const fs = require('fs');
const path = require('path');
const G = require('../assets/markdown-geo.js');
const files = process.argv.slice(2).length ? process.argv.slice(2) : ['hmath.html', 'hphysics.html', 'hchemistry.html'];
let bad = 0;
for (const f of files) {
  const p = path.join(__dirname, '..', f);
  if (!fs.existsSync(p)) continue;
  const html = fs.readFileSync(p, 'utf8');
  const blocks = [...html.matchAll(/<script type="text\/geo">([\s\S]*?)<\/script>/g)].map((m) => m[1]);
  const figs = [...html.matchAll(/<figure class="geo[^"]*" data-cap="([^"]*)"/g)].map((m) => m[1]);
  blocks.forEach((b, i) => {
    try { G.renderSVG(b, { maxWidth: 560, maxHeight: 420 }); }
    catch (e) { bad++; console.log(`${f} 图${i + 1}「${figs[i] || ''}」ERR ${e.message}`); }
  });
  const kp = (html.match(/<li class="kp">/g) || []).length;
  const sec = (html.match(/<section class="chapter"/g) || []).length;
  console.log(`${f}: 章节 ${sec}，知识点 ${kp}，DSL 图 ${blocks.length}，figure ${figs.length}`);
}
console.log(bad ? `有 ${bad} 处错误` : '全部通过');
process.exit(bad ? 1 : 0);
