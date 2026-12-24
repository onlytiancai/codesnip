#!/bin/bash
# 用无头 Chrome 渲染每个页面，统计 KaTeX 错误、SVG 图数量、知识点数量
cd "$(dirname "$0")/.." || exit 1
CHROME="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
for p in index.html hmath.html hphysics.html hchemistry.html; do
  "$CHROME" --headless=new --disable-gpu --no-sandbox --virtual-time-budget=8000 \
    --window-size=390,844 --dump-dom "file://$PWD/$p" 2>/dev/null > "/tmp/zk-$p"
  echo "== $p"
  echo "  katex-error : $(grep -o 'class="katex-error"' "/tmp/zk-$p" | wc -l | tr -d ' ')"
  echo "  katex       : $(grep -o 'class="katex' "/tmp/zk-$p" | wc -l | tr -d ' ')"
  echo "  geo svg     : $(python3 - "$p" <<'PY'
import re,sys
s=open(f"/tmp/zk-{sys.argv[1]}",encoding="utf-8").read()
figs=re.findall(r'<figure class="geo[^"]*"[^>]*>(.*?)</figure>',s,re.S)
ok=sum(1 for f in figs if '<svg' in f)
err=s.count('geo-error')
print(f"{ok}/{len(figs)}  geo-error={err}")
PY
)"
  echo "  fig svg     : $(python3 -c "
import re;s=open('/tmp/zk-$p',encoding='utf-8').read()
f=re.findall(r'<figure class=\"fig[^\"]*\"[^>]*>(.*?)</figure>',s,re.S);print(sum(1 for x in f if '<svg' in x),'/',len(f))")"
  echo "  interactive : $(grep -o 'class="interact"' "/tmp/zk-$p" | wc -l | tr -d ' ') 个, 含 svg: $(python3 -c "
import re;s=open('/tmp/zk-$p',encoding='utf-8').read()
f=re.findall(r'<div class=\"interact\"[^>]*>(.*?)</div>\s*</main>|<div class=\"interact\"[^>]*>(.*?)</section>',s,re.S)
print(sum(1 for a,b in f if '<svg' in a+b))")"
  echo "  kp items    : $(grep -o '<li class="kp' "/tmp/zk-$p" | wc -l | tr -d ' ')"
  echo "  progress    : $(grep -o '已掌握 [0-9]*/[0-9]* 个知识点[^<]*' "/tmp/zk-$p" | head -n 1)"
  echo "  overall     : $(grep -o '总进度[^<]*' "/tmp/zk-$p" | head -n 1)"
done
