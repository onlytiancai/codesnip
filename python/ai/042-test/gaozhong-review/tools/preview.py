#!/usr/bin/env python3
"""抽出某一章单独渲染，便于手机宽度截图：python3 tools/preview.py math.html math-13"""
import re, sys, pathlib
src, sec_id = sys.argv[1], sys.argv[2]
root = pathlib.Path(__file__).resolve().parent.parent
html = (root / src).read_text(encoding="utf-8")
head = html.split("<main")[0]
scripts = html.split("</main>")[1]
if sec_id == "ALL":
    out = html
else:
    m = re.search(rf'<section class="chapter" id="{sec_id}">(.*?)</section>', html, re.S)
    if not m:
        sys.exit(f"找不到 {sec_id}")
    out = head + '<main class="wrap" style="padding-top:12px"><div style="height:52px"></div>' + "<section class=\"chapter\">" + m.group(1) + "</section></main>" + scripts
out = out.replace('href="assets/', 'href="../assets/').replace('src="assets/', 'src="../assets/')
# 溢出检测：把 scrollWidth / clientWidth 和超宽元素写进 DOM，供 --dump-dom 读取
out = out.replace("</body>", """<script>
setTimeout(()=>{
  const vw=document.documentElement.clientWidth, sw=document.documentElement.scrollWidth;
  const wide=[...document.querySelectorAll('body *')].filter(e=>e.getBoundingClientRect().right>vw+1).slice(0,8).map(e=>e.tagName+'.'+e.className+':'+Math.round(e.getBoundingClientRect().right));
  document.body.insertAdjacentHTML('beforeend',`<div id="ovf" style="display:none">scrollWidth=${sw} clientWidth=${vw} wide=[${wide.join(' | ')}]</div>`);
},1500);
</script></body>""")

(root / "tools" / "_preview.html").write_text(out, encoding="utf-8")
print("tools/_preview.html")
