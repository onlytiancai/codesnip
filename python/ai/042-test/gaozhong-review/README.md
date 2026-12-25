# 高中数理化总复习

与 `../zhongkao-review/`（初中数理化）同一套结构，独立目录、独立的进度记录（localStorage 键 `hmath-*` / `hphysics-*` / `hchemistry-*`）。

## 打开

直接双击 `index.html`，或 `python3 -m http.server 8000` 后访问 `http://localhost:8000/`。

## 结构

```
index.html        首页：三科入口、进度环、最薄弱章节
hmath.html        高中数学 15 章（人教 A 版必修一二 + 选择性必修一二三），162 个知识点
hphysics.html     高中物理 16 章（必修一二 + 选择性必修一二三），202 个知识点
hchemistry.html   高中化学 14 章 + 附录，184 个知识点
assets/           KaTeX、几何 DSL 渲染器、样式与脚本（与初中版相同，app.js 的学科列表改为从首页卡片读取）
tools/            check-geo.js（DSL 语法）、check-pages.sh（无头 Chrome 统计）、preview.py + _phone.html（单章手机截图）
```

页面写法与初中版一致，见 `../zhongkao-review/README.md`。
