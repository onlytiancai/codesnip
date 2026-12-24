/* 几何 DSL（markdown-geo）渲染 + 交互图 */
(function () {
  'use strict';
  const NS = 'http://www.w3.org/2000/svg';
  const f1 = (v) => (Math.round(v * 10) / 10).toString();

  /* ---------- 静态 DSL 图：<figure class="geo" data-cap="…"><script type="text/geo">…</script></figure> ---------- */
  function renderStatic() {
    document.querySelectorAll('figure.geo script[type="text/geo"]').forEach((s) => {
      const fig = s.closest('figure');
      if (!fig || !window.MarkdownGeo) return;
      try {
        const svg = MarkdownGeo.renderSVG(s.textContent, { maxWidth: 560, maxHeight: 420 });
        fig.innerHTML = svg + `<figcaption>${fig.dataset.cap || ''}</figcaption>`;
      } catch (e) {
        fig.innerHTML = `<pre class="geo-error">作图出错：${e.message}</pre><figcaption>${fig.dataset.cap || ''}</figcaption>`;
      }
    });
  }

  function el(tag, attrs, parent) {
    const n = document.createElementNS(NS, tag);
    for (const k in attrs) n.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(n);
    return n;
  }
  function txt(parent, x, y, str, attrs) {
    const t = el('text', Object.assign({ x, y, 'font-size': 14, fill: '#1f2430', 'text-anchor': 'middle', 'dominant-baseline': 'middle', 'font-family': 'inherit' }, attrs || {}), parent);
    t.textContent = str;
    return t;
  }
  function mkStage(box, cls) {
    const stage = document.querySelector(box);
    if (!stage) return null;
    const svg = el('svg', { viewBox: cls || '0 0 360 260', width: '100%', role: 'img' }, stage);
    return svg;
  }
  function slider(root, id, label, min, max, step, value) {
    const lab = document.createElement('label');
    lab.innerHTML = `<span>${label}</span><input type="range" id="${id}" min="${min}" max="${max}" step="${step}" value="${value}"><output for="${id}">${value}</output>`;
    root.appendChild(lab);
    const input = lab.querySelector('input'), out = lab.querySelector('output');
    return () => { out.textContent = input.value; return parseFloat(input.value); };
  }
  const readOut = (box) => document.querySelector(box);

  /* ---------- 1. 勾股定理 ---------- */
  function pythagoras() {
    const svg = mkStage('#pythagoras .stage');
    if (!svg) return;
    const getA = slider(document.querySelector('#pythagoras .ctrl'), 'py-a', '直角边 a', 1, 4, 0.5, 3);
    const getB = slider(document.querySelector('#pythagoras .ctrl'), 'py-b', '直角边 b', 1, 4, 0.5, 4);
    const read = readOut('#pythagoras .read');
    const draw = () => {
      const a = getA(), b = getB();
      const c = Math.sqrt(a * a + b * b);
      svg.innerHTML = '';
      const u = 30, ox = 90, oy = 190; // 直角顶点
      const g = el('g', { stroke: '#1f2430', 'stroke-width': 2, 'stroke-linejoin': 'round' }, svg);
      // 三角形：直角在左下(ox,oy)，a 沿 x 轴，b 沿 y 轴
      const A = [ox, oy], B = [ox + a * u, oy], C = [ox, oy - b * u];
      const sq = (P, Q, color) => {
        const dx = Q[0] - P[0], dy = Q[1] - P[1];
        let nx = dy, ny = -dx;
        const mx = (P[0] + Q[0]) / 2, my = (P[1] + Q[1]) / 2;
        if ((A[0] - mx) * nx + (A[1] - my) * ny > 0) { nx = -nx; ny = -ny; }
        const R = [Q[0] + nx, Q[1] + ny], S = [P[0] + nx, P[1] + ny];
        el('polygon', { points: `${P} ${Q} ${R} ${S}`, fill: color }, g);
        return [mx + nx / 2, my + ny / 2];
      };
      el('polygon', { points: `${A} ${B} ${C}`, fill: '#fde68a' }, g);
      const ca = sq(A, B, '#bfdbfe'), cb = sq(A, C, '#bbf7d0'), cc = sq(B, C, '#fbcfe8');
      el('path', { d: `M${ox + 10},${oy} v-10 h10`, fill: 'none' }, g);
      txt(svg, ca[0], ca[1], `a²=${f1(a * a)}`, { fill: '#1e40af', 'font-weight': 700 });
      txt(svg, cb[0], cb[1], `b²=${f1(b * b)}`, { fill: '#047857', 'font-weight': 700 });
      txt(svg, cc[0], cc[1], `c²=${f1(c * c)}`, { fill: '#be185d', 'font-weight': 700 });
      read.innerHTML = `\\(a^2+b^2 = ${f1(a * a)}+${f1(b * b)} = ${f1(a * a + b * b)}\\)，\\(c^2 = ${f1(c * c)}\\)`;
      window.renderMathInElement && renderMathInElement(read, { delimiters: [{ left: '\\(', right: '\\)', display: false }], throwOnError: false });
    };
    document.querySelectorAll('#pythagoras input').forEach((i) => i.addEventListener('input', draw));
    draw();
  }

  /* ---------- 2. 二次函数 y = ax² + bx + c ---------- */
  function parabola() {
    const fig = document.querySelector('#parabola');
    if (!fig || !window.MarkdownGeo) return;
    const getA = slider(fig.querySelector('.ctrl'), 'pb-a', 'a', -3, 3, 0.5, 1);
    const getB = slider(fig.querySelector('.ctrl'), 'pb-b', 'b', -4, 4, 0.5, -2);
    const getC = slider(fig.querySelector('.ctrl'), 'pb-c', 'c', -4, 4, 0.5, -1);
    const stage = fig.querySelector('.stage'), read = fig.querySelector('.read');
    const draw = () => {
      const a = getA(), b = getB(), c = getC();
      const lines = ['grid step=1 style=grid', 'axes xlabel=x ylabel=y', 'dots off'];
      const names = [];
      for (let x = -6; x <= 6.01; x += 0.25) {
        const y = a * x * x + b * x + c;
        if (Math.abs(y) > 12) continue;
        const n = 'P' + Math.round((x + 6) * 4);
        lines.push(`point ${n} ${x} ${f1(y)}`);
        names.push(n);
      }
      if (a === 0) {
        // 退化为直线
        lines.length = 3;
        lines.push(`point Q1 -6 ${f1(-6 * b + c)}`, `point Q2 6 ${f1(6 * b + c)}`, 'segment Q1 Q2 style=pkc');
      } else if (names.length > 1) {
        lines.push(`poly ${names.join(' ')} style=pkc`);
        const h = -b / (2 * a), k = a * h * h + b * h + c;
        lines.push(`point V ${f1(h)} ${f1(k)} dot=1`, `label V "顶点(${f1(h)}, ${f1(k)})"`);
        lines.push(`text -5.5 -11.3 "y = ${f1(a)}x² ${b >= 0 ? '+' : '−'} ${f1(Math.abs(b))}x ${c >= 0 ? '+' : '−'} ${f1(Math.abs(c))}" anchor=start style=ink`);
      }
      try { stage.innerHTML = MarkdownGeo.renderSVG(lines.join('\n'), { maxWidth: 560, maxHeight: 420 }); }
      catch (e) { stage.innerHTML = `<pre class="geo-error">${e.message}</pre>`; }
      const d = b * b - 4 * a * c;
      const disc = a === 0 ? 'a=0 时不是二次函数' : (d > 0 ? `Δ=${f1(d)} &gt; 0，与 x 轴有 2 个交点` : d === 0 ? 'Δ=0，与 x 轴有 1 个交点（切点）' : `Δ=${f1(d)} &lt; 0，与 x 轴无交点`);
      read.innerHTML = `<span>开口${a === 0 ? '—' : a > 0 ? '向上 ↑' : '向下 ↓'}，对称轴 x = ${f1(-b / (2 * a))}；${disc}</span>`;
    };
    fig.querySelectorAll('input').forEach((i) => i.addEventListener('input', draw));
    draw();
  }

  /* ---------- 3. 凸透镜成像 ---------- */
  function lens() {
    const svg = mkStage('#lens .stage', '0 0 360 240');
    if (!svg) return;
    const getU = slider(document.querySelector('#lens .ctrl'), 'ln-u', '物距 u (cm)', 2, 16, 0.5, 9);
    const read = readOut('#lens .read');
    const f = 4, k = 10, cx = 180, cy = 150, ho = 3.2;
    const draw = () => {
      const u = getU();
      svg.innerHTML = '';
      const g = el('g', {}, svg);
      // 主光轴
      el('line', { x1: 10, y1: cy, x2: 350, y2: cy, stroke: '#9ca3af', 'stroke-width': 1.5, 'stroke-dasharray': '4,4' }, g);
      // 透镜
      el('path', { d: `M${cx},${cy - 60} Q${cx + 12},${cy} ${cx},${cy + 60} Q${cx - 12},${cy} ${cx},${cy - 60} Z`, fill: '#bfdbfe', stroke: '#2563eb', 'stroke-width': 1.5 }, g);
      // 焦点 2F
      [[-1, 'F'], [1, "F′"], [-2, '2F'], [2, "2F′"]].forEach(([m, n]) => {
        el('circle', { cx: cx + m * f * k, cy, r: 2.5, fill: '#1f2430' }, g);
        txt(g, cx + m * f * k, cy + 14, n, { 'font-size': 12 });
      });
      txt(g, cx, cy + 72, '凸透镜', { 'font-size': 12, fill: '#2563eb' });
      const ox = cx - u * k, ot = cy - ho * k;
      // 物体
      el('line', { x1: ox, y1: cy, x2: ox, y2: ot, stroke: '#059669', 'stroke-width': 2.5 }, g);
      el('path', { d: `M${ox - 5},${ot + 8} L${ox},${ot} L${ox + 5},${ot + 8}`, fill: 'none', stroke: '#059669', 'stroke-width': 2.5 }, g);
      txt(g, ox, cy + 26, `物 u=${u}`, { 'font-size': 12, fill: '#059669' });
      const v = (f * u) / (u - f), hi = ho * Math.abs(v / u), ix = cx + v * k;
      const virtual = v < 0;
      const it = cy - (virtual ? -hi : hi) * k;
      // 光线 1：平行主轴 → 过 F′
      const ray = (x1, y1, x2, y2, extra) => {
        el('line', { x1, y1, x2, y2, stroke: '#dc2626', 'stroke-width': 1.5, ...extra }, g);
      };
      const slope1 = (ot - cy) / (f * k); // 从透镜到 F′ 的斜率（像素）
      ray(ox, ot, cx, ot); ray(cx, ot, 350, ot + slope1 * (350 - cx));
      if (virtual) ray(cx, ot, 10, ot - slope1 * (cx - 10), { 'stroke-dasharray': '5,4' });
      // 光线 2：过光心
      const slope2 = (cy - ot) / (cx - ox);
      ray(ox, ot, 350, cy + slope2 * (350 - cx));
      if (virtual) ray(ox, ot, 10, ot + slope2 * (ox - 10) * -1);
      // 像箭头（限高）
      const maxH = 70;
      const drawH = Math.min(Math.abs(it - cy), maxH) * (it < cy ? -1 : 1);
      const color = virtual ? '#9333ea' : '#dc2626';
      el('line', { x1: ix, y1: cy, x2: ix, y2: cy + drawH, stroke: color, 'stroke-width': 2.5, ...(virtual ? { 'stroke-dasharray': '5,4' } : {}) }, g);
      const tip = cy + drawH;
      el('path', { d: `M${ix - 5},${tip + (drawH < 0 ? 8 : -8)} L${ix},${tip} L${ix + 5},${tip + (drawH < 0 ? 8 : -8)}`, fill: 'none', stroke: color, 'stroke-width': 2.5 }, g);
      txt(g, Math.min(Math.max(ix, 12), 348), cy + 26 + (virtual ? 0 : 14), `像 v=${f1(v)}`, { 'font-size': 12, fill: color });
      // 像的性质
      let nature;
      if (u > 2 * f) nature = `u &gt; 2f：倒立、缩小的实像，f &lt; v &lt; 2f（照相机）`;
      else if (Math.abs(u - 2 * f) < 1e-9) nature = 'u = 2f：倒立、等大的实像，v = 2f（测焦距）';
      else if (u > f) nature = 'f &lt; u &lt; 2f：倒立、放大的实像，v &gt; 2f（投影仪）';
      else if (Math.abs(u - f) < 1e-9) nature = 'u = f：不成像，光线平行射出（探照灯）';
      else nature = 'u &lt; f：正立、放大的虚像，像与物同侧（放大镜）';
      read.innerHTML = `<span>焦距 f=${f} cm，\\(\\dfrac{1}{u}+\\dfrac{1}{v}=\\dfrac{1}{f}\\) ⇒ v = ${virtual ? '∞（虚像）' : f1(v) + ' cm'}；<br>${nature}</span>`;
      window.renderMathInElement && renderMathInElement(read, { delimiters: [{ left: '\\(', right: '\\)', display: false }], throwOnError: false });
    };
    document.querySelectorAll('#lens input').forEach((i) => i.addEventListener('input', draw));
    draw();
  }

  /* ---------- 4. 欧姆定律 ---------- */
  function ohm() {
    const svg = mkStage('#ohm .stage', '0 0 360 200');
    if (!svg) return;
    const getU = slider(document.querySelector('#ohm .ctrl'), 'oh-u', '电压 U (V)', 0, 12, 0.5, 6);
    const getR = slider(document.querySelector('#ohm .ctrl'), 'oh-r', '电阻 R (Ω)', 1, 20, 1, 10);
    const read = readOut('#ohm .read');
    const draw = () => {
      const U = getU(), R = getR(), I = U / R;
      svg.innerHTML = '';
      const g = el('g', { stroke: '#1f2430', 'stroke-width': 2, fill: 'none', 'stroke-linecap': 'round' }, svg);
      const x0 = 60, x1 = 300, y0 = 40, y1 = 160;
      el('rect', { x: x0, y: y0, width: x1 - x0, height: y1 - y0, rx: 6 }, g);
      // 电源（底部）
      el('rect', { x: x0 + 95, y: y1 - 14, width: 70, height: 28, fill: '#fff' }, g);
      el('line', { x1: x0 + 115, y1: y1 - 10, x2: x0 + 115, y2: y1 + 10, 'stroke-width': 4 }, g);
      el('line', { x1: x0 + 145, y1: y1 - 6, x2: x0 + 145, y2: y1 + 6 }, g);
      txt(g, x0 + 130, y1 + 24, `电源 U=${U} V`, { 'font-size': 13 });
      // 电阻（右侧）
      el('rect', { x: x1 - 12, y: 75, width: 24, height: 50, fill: '#fde68a' }, g);
      txt(g, x1 + 18, 100, `R=${R} Ω`, { 'font-size': 13 });
      // 电流表（顶部）
      el('circle', { cx: 180, cy: y0, r: 16, fill: '#fff' }, g);
      txt(g, 180, y0, 'A', { 'font-size': 14, 'font-weight': 700 });
      txt(g, 180, y0 - 26, `I = ${f1(I)} A`, { 'font-size': 14, fill: '#059669', 'font-weight': 700 });
      // 电流方向箭头
      const arrow = (x, y, dx, dy) => el('path', { d: `M${x - dx * 7 - dy * 5},${y - dy * 7 + dx * 5} L${x},${y} L${x - dx * 7 + dy * 5},${y - dy * 7 - dx * 5}`, fill: 'none' }, g);
      arrow(240, y0, 1, 0); arrow(60, 100, 0, -1);
      read.innerHTML = `\\(I=\\dfrac{U}{R}=\\dfrac{${U}\\ \\text{V}}{${R}\\ \\Omega}=\\ ${f1(I)}\\ \\text{A}\\)`;
      window.renderMathInElement && renderMathInElement(read, { delimiters: [{ left: '\\(', right: '\\)', display: false }], throwOnError: false });
    };
    document.querySelectorAll('#ohm input').forEach((i) => i.addEventListener('input', draw));
    draw();
  }

  /* ---------- 5. 杠杆平衡 ---------- */
  function lever() {
    const svg = mkStage('#lever .stage', '0 0 360 220');
    if (!svg) return;
    const getL2 = slider(document.querySelector('#lever .ctrl'), 'lv-l2', '阻力臂 L₂ (格)', 1, 8, 0.5, 4);
    const getF2 = slider(document.querySelector('#lever .ctrl'), 'lv-f2', '阻力 F₂ (N)', 0.5, 12, 0.5, 2);
    const read = readOut('#lever .read');
    const F1 = 2, L1 = 4, k = 17, cx = 180, cy = 70;
    const draw = () => {
      const L2 = getL2(), F2 = getF2();
      const m1 = F1 * L1, m2 = F2 * L2;
      const tilt = Math.max(-0.12, Math.min(0.12, (m2 - m1) * 0.012));
      svg.innerHTML = '';
      const g = el('g', {}, svg);
      // 支架
      el('path', { d: `M${cx - 26},${cy + 90} L${cx},${cy + 4} L${cx + 26},${cy + 90} Z`, fill: '#e7e5e4', stroke: '#78716c', 'stroke-width': 2 }, g);
      // 横梁（按力矩差微倾）
      const beam = el('g', { transform: `rotate(${(tilt * 180) / Math.PI} ${cx} ${cy})` }, g);
      el('line', { x1: cx - 9 * k, y1: cy, x2: cx + 9 * k, y2: cy, stroke: '#92400e', 'stroke-width': 6, 'stroke-linecap': 'round' }, beam);
      for (let i = -8; i <= 8; i++) el('line', { x1: cx + i * k, y1: cy - 5, x2: cx + i * k, y2: cy + 5, stroke: '#fff', 'stroke-width': 1 }, beam);
      el('circle', { cx, cy, r: 5, fill: '#1f2430' }, beam);
      // 动力侧（左）
      const down = (x, len, color, label) => {
        el('line', { x1: x, y1: cy + 2, x2: x, y2: cy + 2 + len, stroke: color, 'stroke-width': 2.5 }, beam);
        el('path', { d: `M${x - 5},${cy + len - 5} L${x},${cy + 2 + len} L${x + 5},${cy + len - 5}`, fill: 'none', stroke: color, 'stroke-width': 2.5 }, beam);
        txt(beam, x, cy + len + 18, label, { 'font-size': 12, fill: color, 'font-weight': 700 });
      };
      down(cx - L1 * k, 8 + F1 * 7, '#2563eb', `F₁=${F1}N`);
      down(cx + L2 * k, 8 + F2 * 5, '#dc2626', `F₂=${F2}N`);
      // 力臂标注
      el('line', { x1: cx - L1 * k, y1: cy - 22, x2: cx, y2: cy - 22, stroke: '#2563eb', 'stroke-width': 1.5 }, g);
      txt(g, cx - (L1 * k) / 2, cy - 30, `L₁=${L1}`, { 'font-size': 12, fill: '#2563eb' });
      el('line', { x1: cx, y1: cy - 22, x2: cx + L2 * k, y2: cy - 22, stroke: '#dc2626', 'stroke-width': 1.5 }, g);
      txt(g, cx + (L2 * k) / 2, cy - 30, `L₂=${f1(L2)}`, { 'font-size': 12, fill: '#dc2626' });
      const balanced = Math.abs(m1 - m2) < 1e-9;
      read.innerHTML = `\\(F_1L_1=${F1}\\times${L1}=${f1(m1)}\\)，\\(F_2L_2=${F2}\\times${f1(L2)}=${f1(m2)}\\) ⇒ ${balanced ? '<b style="color:#059669">杠杆平衡</b>' : m2 > m1 ? '右边力矩大，右端下沉' : '左边力矩大，左端下沉'}`;
      window.renderMathInElement && renderMathInElement(read, { delimiters: [{ left: '\\(', right: '\\)', display: false }], throwOnError: false });
    };
    document.querySelectorAll('#lever input').forEach((i) => i.addEventListener('input', draw));
    draw();
  }

  window.renderGeo = function () {
    renderStatic();
    pythagoras(); parabola(); lens(); ohm(); lever();
  };
})();
