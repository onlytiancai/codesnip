# 初中数理化总复习

静态 HTML 页面，无构建步骤、无外部依赖，直接打开即可。

## 打开

- 直接双击 `index.html`；或
- `python3 -m http.server 8000` 后访问 `http://localhost:8000/`（推荐，localStorage 行为更一致）

## 结构

```
index.html       首页：三科入口、进度环、最薄弱章节、使用说明
math.html        数学 27 章
physics.html     物理 19 章
chemistry.html   化学 12 章 + 附录（55 条必背方程式）
CHECKLIST.md     各章覆盖清单，改内容时对照用
assets/
  katex/         KaTeX 0.16.9（css/js/fonts），来自 pnpm add katex@0.16.9 的 dist
  markdown-geo.js 几何 DSL 渲染器（零依赖），来源 https://m8089zi660tzx.space.mcode.cn/
  geo.js         渲染 <script type="text/geo"> 块 + 5 个互动图
  app.js         KaTeX 渲染、掌握度勾选与进度、目录、回到顶部
  style.css      共享样式
tools/check-geo.js  用 node 检查所有页面里的几何 DSL 能否渲染
```

## 页面写法

每章是一个 `<section class="chapter" id="math-07">`，内部固定顺序：

```html
<ul class="kp-list">
  <li class="kp"><input type="checkbox"><div class="kp-body"><b>名称</b><span class="d">说明</span></div></li>
</ul>
<div class="formula">$$...$$</div>          <!-- 块级公式；行内用 \( ... \) -->
<div class="callout warn"><div class="h">易错点</div><ul><li>…</li></ul></div>
<details class="example"><summary>题目</summary><div class="q">…</div><div class="sol">解析</div></details>
<figure class="geo" data-cap="图注"><script type="text/geo">point A 0 0 …</script></figure>
```

- 公式里的 `<` 写成 `\lt`；化学方程式用 `\ce{...}`，条件写 `->[点燃]`，气体 `^`、沉淀 `v`。
- 几何图用 markdown-geo 的 DSL（`point` `segment` `circle` `angle` `right-angle` `equal` `parallel` `midpoint` `foot` `intersection` …），改完后运行 `node tools/check-geo.js` 检查语法。
- 手写 SVG（电路、光路、受力）直接写在 `<figure class="fig">` 里。
- 互动图：`<div class="interact" id="parabola|pythagoras|lens|ohm|lever">`，内部 `.ctrl .stage .read` 三个容器，由 `geo.js` 填充。

## 掌握度记录

- 知识点 id 由 `app.js` 按「科目-章序号-条目序号」生成（如 `math-07-03`），保存在 localStorage 的 `zk-progress`。
- 章节内增删或调整知识点顺序会让旧记录错位；章节 `id` 不要改。
- 首页通过 localStorage 的 `zk-meta` 读取每科章节数与知识点数。

## 更新 KaTeX

```
pnpm add katex@<版本>
cp -R node_modules/katex/dist/{katex.min.css,katex.min.js,fonts} assets/katex/
cp node_modules/katex/dist/contrib/{auto-render.min.js,mhchem.min.js} assets/katex/
```
