/*!
 * markdown-geo v1.0.0
 * ------------------------------------------------------------------
 * 零依赖的 Markdown 几何画图插件。
 *   - 几何 DSL（声明式，自动求交点 / 垂足 / 内外接圆 / 角度 / 角弧 / 等长记号）
 *   - 直接输出 SVG（矢量，可缩放，可嵌入网页）
 *   - 三种用法：
 *       1) markdown-it 插件：md.use(require('markdown-geo'))
 *       2) 浏览器：<script src="markdown-geo.js"></script> 后调用 MarkdownGeo.renderMarkdown()
 *       3) 命令行：node markdown-geo.js in.md -o out.html
 *
 * 代码块用法：
 *     ```geometry
 *     point A 0 0
 *     point B 4 0
 *     segment A B
 *     ```
 */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory();
  else root.MarkdownGeo = factory();
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  /* ==================================================================
   * 1. 向量与基础几何
   * ================================================================== */
  const V = {
    add: (a, b) => ({ x: a.x + b.x, y: a.y + b.y }),
    sub: (a, b) => ({ x: a.x - b.x, y: a.y - b.y }),
    mul: (a, k) => ({ x: a.x * k, y: a.y * k }),
    dot: (a, b) => a.x * b.x + a.y * b.y,
    cross: (a, b) => a.x * b.y - a.y * b.x,
    len: (a) => Math.hypot(a.x, a.y),
    dist: (a, b) => Math.hypot(a.x - b.x, a.y - b.y),
    norm: (a) => { const l = Math.hypot(a.x, a.y); return l ? { x: a.x / l, y: a.y / l } : { x: 0, y: 0 }; },
    rot: (a, ang) => ({ x: a.x * Math.cos(ang) - a.y * Math.sin(ang), y: a.x * Math.sin(ang) + a.y * Math.cos(ang) }),
    perp: (a) => ({ x: -a.y, y: a.x }),
  };

  const DEG = 180 / Math.PI;
  const RAD = Math.PI / 180;

  /** 直线 AB 上点 P 的投影（垂足） */
  function project(P, A, B) {
    const d = V.sub(B, A);
    const t = V.dot(V.sub(P, A), d) / V.dot(d, d);
    return V.add(A, V.mul(d, t));
  }

  /** 直线 AB 与直线 CD 的交点；平行返回 null */
  function lineIntersect(A, B, C, D) {
    const r = V.sub(B, A), s = V.sub(D, C);
    const den = V.cross(r, s);
    if (Math.abs(den) < 1e-12) return null;
    const t = V.cross(V.sub(C, A), s) / den;
    return V.add(A, V.mul(r, t));
  }

  /** 三角形 ABC 的外心 */
  function circumcenter(A, B, C) {
    const d = 2 * (A.x * (B.y - C.y) + B.x * (C.y - A.y) + C.x * (A.y - B.y));
    const ux = (A.x * A.x + A.y * A.y) * (B.y - C.y) + (B.x * B.x + B.y * B.y) * (C.y - A.y) + (C.x * C.x + C.y * C.y) * (A.y - B.y);
    const uy = (A.x * A.x + A.y * A.y) * (C.x - B.x) + (B.x * B.x + B.y * B.y) * (A.x - C.x) + (C.x * C.x + C.y * C.y) * (B.x - A.x);
    return { x: ux / d, y: uy / d };
  }

  /** 三角形 ABC 的内心（按边长加权） */
  function incenter(A, B, C) {
    const a = V.dist(B, C), b = V.dist(C, A), c = V.dist(A, B);
    const p = a + b + c;
    return { x: (a * A.x + b * B.x + c * C.x) / p, y: (a * A.y + b * B.y + c * C.y) / p };
  }

  /** 三角形 ABC 的重心 */
  function centroid(A, B, C) {
    return { x: (A.x + B.x + C.x) / 3, y: (A.y + B.y + C.y) / 3 };
  }

  /** 三角形 ABC 的垂心（两条高线交点） */
  function orthocenter(A, B, C) {
    const dBC = V.sub(C, B);
    const altA = { x: A.x + V.perp(dBC).x, y: A.y + V.perp(dBC).y };
    const dAC = V.sub(C, A);
    const altB = { x: B.x + V.perp(dAC).x, y: B.y + V.perp(dAC).y };
    return lineIntersect(A, altA, B, altB);
  }

  /** 顶点 V 处射线到 P 的方向角（度，逆时针，0°=+x 轴） */
  function dirAngle(V0, P) {
    let a = Math.atan2(P.y - V0.y, P.x - V0.x) * DEG;
    if (a < 0) a += 360;
    return a;
  }

  /** ∠AVB 的度数（取 0~180 的小角） */
  function angleBetween(A, V0, B) {
    const a1 = dirAngle(V0, A), a2 = dirAngle(V0, B);
    let d = Math.abs(a1 - a2) % 360;
    if (d > 180) d = 360 - d;
    return d;
  }

  /* ==================================================================
   * 2. 词法分析
   * ================================================================== */
  function stripComment(line) {
    let inStr = false;
    for (let i = 0; i < line.length; i++) {
      const c = line[i];
      if (c === '"' && line[i - 1] !== '\\') inStr = !inStr;
      if (c === '#' && !inStr) return line.slice(0, i);
    }
    return line;
  }

  function tokenize(line) {
    const toks = [];
    let i = 0;
    while (i < line.length) {
      while (i < line.length && /\s/.test(line[i])) i++;
      if (i >= line.length) break;
      // 独立的双引号字符串
      if (line[i] === '"') {
        let j = i + 1, buf = '';
        while (j < line.length && line[j] !== '"') {
          if (line[j] === '\\' && j + 1 < line.length) { buf += line[++j]; j++; }
          else buf += line[j++];
        }
        toks.push({ type: 'str', value: buf });
        i = j + 1;
        continue;
      }
      // key（或普通词），遇到 = 或引号停下
      let j = i;
      while (j < line.length && !/\s/.test(line[j]) && line[j] !== '"' && line[j] !== '=') j++;
      const word = line.slice(i, j);
      if (j < line.length && line[j] === '=') {
        j++;                                   // 跳过 =
        while (j < line.length && /\s/.test(line[j])) j++;
        let val = '';
        if (j < line.length && line[j] === '"') {
          j++;
          while (j < line.length && line[j] !== '"') {
            if (line[j] === '\\' && j + 1 < line.length) { val += line[++j]; j++; }
            else val += line[j++];
          }
          j++;
        } else {
          while (j < line.length && !/\s/.test(line[j])) val += line[j++];
        }
        toks.push({ type: 'kv', key: word.toLowerCase(), value: val });
        i = j;
        continue;
      }
      toks.push({ type: 'word', value: word });
      i = j;
    }
    return toks;
  }

  /* ==================================================================
   * 3. 场景与命令解释器
   * ================================================================== */
  const DEFAULT_STYLES = {
    ink:  { color: '#14171E', width: 1.25, cap: 'round', join: 'round' },
    aux:  { color: '#C97B3F', width: 1.15, dash: '6 4', cap: 'round' },
    pkc:  { color: '#2F6F5E', width: 1.25, cap: 'round' },
    soft: { color: '#9A968C', width: 0.7, dash: '3 3' },
    red:  { color: '#C0392B', width: 1.2 },
    grid: { color: '#D9D4C8', width: 0.6 },
  };

  const NUM = (t) => {
    const v = parseFloat(t);
    return isNaN(v) ? null : v;
  };

  class Scene {
    constructor(opts) {
      this.points = new Map();
      this.items = [];
      this.styles = Object.assign({}, DEFAULT_STYLES);
      this.opts = Object.assign({
        scale: 46,        // 每单位最大像素
        margin: 16,      // 四周留白（像素）
        maxWidth: 620,   // 图形最大宽度（像素）
        maxHeight: 460,
        fontSize: 14.5,
        dotRadius: 2.0,
        showDots: true,
      }, opts || {});
      this._center = null;
    }
    point(name, x, y) {
      this.points.set(name, { x, y });
      return this.points.get(name);
    }
    get(name) {
      const p = this.points.get(name);
      if (!p) throw new Error(`未定义的点：${name}`);
      return p;
    }
    style(name) {
      return this.styles[name] || this.styles.ink;
    }
    center() {
      if (this._center) return this._center;
      const ps = [...this.points.values()];
      if (!ps.length) return { x: 0, y: 0 };
      let sx = 0, sy = 0;
      ps.forEach((p) => { sx += p.x; sy += p.y; });
      this._center = { x: sx / ps.length, y: sy / ps.length };
      return this._center;
    }
  }

  /** 从 token 列表里取 "of A B" / "on A B" 之类的几何三元组 */
  function takePoints(tokens, start, count) {
    const out = [];
    for (let i = start; i < tokens.length && out.length < count; i++) {
      const t = tokens[i];
      if (t.type === 'word' && !NUM(t.value) && /^[A-Za-z_][A-Za-z0-9_]*$/.test(t.value)) out.push(t.value);
      else break;
    }
    return out;
  }

  function optsFrom(tokens, allowed) {
    const o = {};
    tokens.forEach((t) => {
      if (t.type === 'kv' && (!allowed || allowed.indexOf(t.key) >= 0)) o[t.key] = t.value;
    });
    return o;
  }

  function addPoint(sc, name, x, y, kvs) {
    sc.point(name, x, y);
    sc.items.push({
      type: 'dot', p: sc.points.get(name),
      r: kvs && kvs.dot ? parseFloat(kvs.dot) : sc.opts.dotRadius,
      style: (kvs && kvs.style) || 'ink',
      show: kvs && kvs.dot === '0' ? false : undefined,
    });
  }

  function parseScene(src, opts) {
    const sc = new Scene(opts);
    const lines = String(src).split(/\r?\n/);

    lines.forEach((raw, ln) => {
      const line = stripComment(raw).trim();
      if (!line) return;
      const tk = tokenize(line);
      if (!tk.length) return;
      const cmd = tk[0].type === 'word' ? tk[0].value.toLowerCase() : '';
      const args = tk.slice(1);
      const words = args.filter((t) => t.type === 'word');
      const kvs = optsFrom(args);
      const styleOf = (t) => {
        // 允许 `segment A B aux` 或 `segment A B style=aux`
        if (kvs.style) return kvs.style;
        const last = words[words.length - 1];
        if (last && sc.styles[last.value] && words.length > 2) return last.value;
        return 'ink';
      };
      const at = (i) => (args[i] && args[i].type === 'word' ? args[i].value : null);
      const nAt = (i) => (args[i] ? NUM(args[i].value) : null);

      try {
        switch (cmd) {
          /* ---------- 全局设置 ---------- */
          case 'scale': sc.opts.scale = nAt(0) || sc.opts.scale; break;
          case 'margin': sc.opts.margin = nAt(0) ?? sc.opts.margin; break;
          case 'width': sc.opts.maxWidth = nAt(0) || sc.opts.maxWidth; break;
          case 'height': sc.opts.maxHeight = nAt(0) || sc.opts.maxHeight; break;
          case 'font': sc.opts.fontSize = nAt(0) || sc.opts.fontSize; break;
          case 'dots': sc.opts.showDots = (args[0] && args[0].value === 'off') ? false : true; break;
          case 'style': {
            // style aux color=#C97B3F width=1.2 dash=6,4
            const name = at(0);
            if (!name) break;
            const st = Object.assign({}, sc.styles[name] || {});
            if (kvs.color) st.color = kvs.color;
            if (kvs.width) st.width = parseFloat(kvs.width);
            if (kvs.dash) st.dash = kvs.dash.replace(/,/g, ' ');
            if (kvs.nodash) delete st.dash;
            sc.styles[name] = st;
            break;
          }

          /* ---------- 定义点 ---------- */
          case 'point': {
            const name = at(0);
            let x = nAt(1), y = nAt(2);
            // 支持 point A at 1 2 / point A 1 2
            if (at(1) === 'at') { x = nAt(2); y = nAt(3); }
            if (name === null || x === null || y === null) break;
            addPoint(sc, name, x, y, kvs);
            break;
          }
          case 'midpoint': {
            // midpoint M of A B
            const name = at(0);
            const i = args.findIndex((t) => t.type === 'word' && t.value.toLowerCase() === 'of');
            const [A, B] = takePoints(args, i + 1, 2);
            if (name && A && B) addPoint(sc, name, (sc.get(A).x + sc.get(B).x) / 2, (sc.get(A).y + sc.get(B).y) / 2, kvs);
            break;
          }
          case 'intersection': {
            // intersection P of A B and C D
            const name = at(0);
            const i = args.findIndex((t) => t.type === 'word' && t.value.toLowerCase() === 'of');
            const rest = args.slice(i + 1).filter((t) => !(t.type === 'word' && ['line', 'and'].indexOf(t.value.toLowerCase()) >= 0));
            const [A, B, C, D] = takePoints(rest, 0, 4);
            if (!name || !A || !B || !C || !D) break;
            const p = lineIntersect(sc.get(A), sc.get(B), sc.get(C), sc.get(D));
            if (!p) throw new Error(`直线 ${A}${B} 与 ${C}${D} 平行，没有交点`);
            addPoint(sc, name, p.x, p.y, kvs);
            break;
          }
          case 'foot': {
            // foot H from P on A B
            const name = at(0);
            const i = args.findIndex((t) => t.type === 'word' && t.value.toLowerCase() === 'from');
            const j = args.findIndex((t, idx) => idx > i && t.type === 'word' && t.value.toLowerCase() === 'on');
            const [P] = takePoints(args, i + 1, 1);
            const [A, B] = takePoints(args, j + 1, 2);
            if (name && P && A && B) { const f = project(sc.get(P), sc.get(A), sc.get(B)); addPoint(sc, name, f.x, f.y, kvs); }
            break;
          }
          case 'circumcenter': {
            const name = at(0);
            const i = args.findIndex((t) => t.type === 'word' && t.value.toLowerCase() === 'of');
            const [A, B, C] = takePoints(args, i + 1, 3);
            if (name && A && B && C) { const o = circumcenter(sc.get(A), sc.get(B), sc.get(C)); addPoint(sc, name, o.x, o.y, kvs); }
            break;
          }
          case 'incenter': {
            const name = at(0);
            const i = args.findIndex((t) => t.type === 'word' && t.value.toLowerCase() === 'of');
            const [A, B, C] = takePoints(args, i + 1, 3);
            if (name && A && B && C) { const p = incenter(sc.get(A), sc.get(B), sc.get(C)); addPoint(sc, name, p.x, p.y, kvs); }
            break;
          }
          case 'bisector': {
            // bisector D on A B of C   （∠ACB 的角平分线与 AB 的交点）
            const name = at(0);
            const i = args.findIndex((t) => t.type === 'word' && t.value.toLowerCase() === 'on');
            const j = args.findIndex((t, idx) => idx > i && t.type === 'word' && t.value.toLowerCase() === 'of');
            const [A, B] = takePoints(args, i + 1, 2);
            const [C] = takePoints(args, j + 1, 1);
            if (!name || !A || !B || !C) break;
            const p0 = sc.get(C), pa = sc.get(A), pb = sc.get(B);
            const u = V.norm(V.sub(pa, p0)), v = V.norm(V.sub(pb, p0));
            const dir = V.norm(V.add(u, v));
            const hit = lineIntersect(p0, V.add(p0, dir), pa, pb);
            if (hit) addPoint(sc, name, hit.x, hit.y, kvs);
            break;
          }
          case 'centroid': {
            const name = at(0);
            const i = args.findIndex((t) => t.type === 'word' && t.value.toLowerCase() === 'of');
            const [A, B, C] = takePoints(args, i + 1, 3);
            if (name && A && B && C) { const g = centroid(sc.get(A), sc.get(B), sc.get(C)); addPoint(sc, name, g.x, g.y, kvs); }
            break;
          }
          case 'orthocenter': {
            const name = at(0);
            const i = args.findIndex((t) => t.type === 'word' && t.value.toLowerCase() === 'of');
            const [A, B, C] = takePoints(args, i + 1, 3);
            if (name && A && B && C) { const h = orthocenter(sc.get(A), sc.get(B), sc.get(C)); if (h) addPoint(sc, name, h.x, h.y, kvs); }
            break;
          }
          case 'copy': {
            // copy X of A scale=1.5 shift=3.2,0   —— 相似图形批量复制
            const name = at(0);
            const i = args.findIndex((t) => t.type === 'word' && t.value.toLowerCase() === 'of');
            const [A] = takePoints(args, i + 1, 1);
            if (!name || !A) break;
            const k = kvs.scale ? parseFloat(kvs.scale) : 1;
            let dx = 0, dy = 0;
            if (kvs.shift) { const parts = kvs.shift.split(',').map(parseFloat); dx = parts[0] || 0; dy = parts[1] || 0; }
            const p0 = sc.get(A);
            addPoint(sc, name, p0.x * k + dx, p0.y * k + dy, kvs);
            break;
          }
          case 'perp-point': {
            // perp-point Q from P to A B ：过 P 作 AB 的垂线方向上的辅助点（PQ ⊥ AB）
            const name = at(0);
            const i = args.findIndex((t) => t.type === 'word' && t.value.toLowerCase() === 'from');
            const j = args.findIndex((t, idx) => idx > i && t.type === 'word' && t.value.toLowerCase() === 'to');
            const [P] = takePoints(args, i + 1, 1);
            const [A, B] = takePoints(args, j + 1, 2);
            if (!name || !P || !A || !B) break;
            const p0 = sc.get(P), a0 = sc.get(A), b0 = sc.get(B);
            const d = V.norm(V.sub(b0, a0));
            const n = V.perp(d);
            const len = V.len(V.sub(b0, a0));
            const q = V.add(p0, V.mul(n, len));
            addPoint(sc, name, q.x, q.y, Object.assign({ dot: '0' }, kvs, { dot: kvs.dot === undefined ? '0' : kvs.dot }));
            break;
          }
          case 'parallel-point': {
            // parallel-point Q from P to A B ：过 P 作 AB 的平行线方向上的辅助点（PQ ∥ AB）
            const name = at(0);
            const i = args.findIndex((t) => t.type === 'word' && t.value.toLowerCase() === 'from');
            const j = args.findIndex((t, idx) => idx > i && t.type === 'word' && t.value.toLowerCase() === 'to');
            const [P] = takePoints(args, i + 1, 1);
            const [A, B] = takePoints(args, j + 1, 2);
            if (!name || !P || !A || !B) break;
            const p0 = sc.get(P), a0 = sc.get(A), b0 = sc.get(B);
            const d = V.sub(b0, a0);
            const q = V.add(p0, V.mul(d, 0.6));
            addPoint(sc, name, q.x, q.y, Object.assign({ dot: '0' }, kvs, { dot: kvs.dot === undefined ? '0' : kvs.dot }));
            break;
          }
          case 'reflect': {
            // reflect P2 of P over A B
            const name = at(0);
            const i = args.findIndex((t) => t.type === 'word' && t.value.toLowerCase() === 'of');
            const j = args.findIndex((t, idx) => idx > i && t.type === 'word' && t.value.toLowerCase() === 'over');
            const [P] = takePoints(args, i + 1, 1);
            const [A, B] = takePoints(args, j + 1, 2);
            if (name && P && A && B) {
              const h = project(sc.get(P), sc.get(A), sc.get(B));
              const r = { x: 2 * h.x - sc.get(P).x, y: 2 * h.y - sc.get(P).y };
              addPoint(sc, name, r.x, r.y, kvs);
            }
            break;
          }
          case 'rotate': {
            // rotate P2 of P around O by 90
            const name = at(0);
            const i = args.findIndex((t) => t.type === 'word' && t.value.toLowerCase() === 'of');
            const j = args.findIndex((t, idx) => idx > i && t.type === 'word' && t.value.toLowerCase() === 'around');
            const k = args.findIndex((t, idx) => idx > j && t.type === 'word' && t.value.toLowerCase() === 'by');
            const [P] = takePoints(args, i + 1, 1);
            const [O] = takePoints(args, j + 1, 1);
            const deg = k >= 0 ? nAt(k + 1) : 90;
            if (name && P && O) {
              const p = sc.get(P), o = sc.get(O);
              const r = V.add(o, V.rot(V.sub(p, o), (deg || 0) * RAD));
              addPoint(sc, name, r.x, r.y, kvs);
            }
            break;
          }

          /* ---------- 画图 ---------- */
          case 'segment': case 'draw': case 'seg': {
            const [A, B] = takePoints(args, 0, 2);
            if (!A || !B) break;
            sc.items.push({ type: 'poly', pts: [sc.get(A), sc.get(B)], style: styleOf() });
            break;
          }
          case 'poly': case 'polygon': {
            const pts = [];
            for (let i = 0; i < args.length; i++) {
              const t = args[i];
              if (t.type === 'word' && sc.points.has(t.value)) pts.push(sc.get(t.value));
              else if (t.type === 'word' && sc.styles[t.value]) break;
              else if (t.type === 'word' && /^[A-Za-z_][A-Za-z0-9_]*$/.test(t.value) && !sc.points.has(t.value)) break;
            }
            if (kvs.close === '1' || kvs.closed === '1') pts.push(pts[0]);
            if (pts.length >= 2) sc.items.push({ type: 'poly', pts, style: styleOf() });
            break;
          }
          case 'line': {
            const [A, B] = takePoints(args, 0, 2);
            if (!A || !B) break;
            sc.items.push({ type: 'line', a: sc.get(A), b: sc.get(B), style: styleOf() });
            break;
          }
          case 'ray': {
            const [A, B] = takePoints(args, 0, 2);
            if (!A || !B) break;
            sc.items.push({ type: 'ray', a: sc.get(A), b: sc.get(B), style: styleOf() });
            break;
          }
          case 'circle': {
            // circle through A B C | circle center O radius r | circle center O through A
            let center = null, radius = null, through = null;
            const i = args.findIndex((t) => t.type === 'word' && t.value.toLowerCase() === 'through');
            const j = args.findIndex((t) => t.type === 'word' && t.value.toLowerCase() === 'center');
            const k = args.findIndex((t) => t.type === 'word' && t.value.toLowerCase() === 'radius');
            if (i >= 0) {
              const [A, B, C] = takePoints(args, i + 1, 3);
              if (!A || !B || !C) break;
              center = circumcenter(sc.get(A), sc.get(B), sc.get(C));
              radius = V.dist(center, sc.get(A));
            } else if (j >= 0) {
              const [O] = takePoints(args, j + 1, 1);
              if (!O) break;
              center = sc.get(O);
              if (k >= 0) radius = nAt(k + 1);
              else if (i >= 0) { const [A] = takePoints(args, i + 1, 1); radius = A ? V.dist(center, sc.get(A)) : null; }
            }
            if (!center || !radius) break;
            sc.items.push({ type: 'circle', c: center, r: radius, style: styleOf() });
            break;
          }
          case 'arc': {
            // arc A B C：以 AB、AC 为弦的圆弧（经过三点）
            const [A, B, C] = takePoints(args, 0, 3);
            if (!A || !B || !C) break;
            const c = circumcenter(sc.get(A), sc.get(B), sc.get(C));
            sc.items.push({ type: 'arc', c, r: V.dist(c, sc.get(A)), a: sc.get(A), b: sc.get(B), m: sc.get(C), style: styleOf() });
            break;
          }

          /* ---------- 标注 ---------- */
          case 'label': {
            const name = at(0);
            if (!name) break;
            let text = null;
            const sTok = args.find((t) => t.type === 'str');
            if (sTok) text = sTok.value;
            sc.items.push({
              type: 'label', p: sc.get(name), text: text !== null ? text : name,
              pos: kvs.pos || null, dx: kvs.dx !== undefined ? parseFloat(kvs.dx) : null,
              dy: kvs.dy !== undefined ? parseFloat(kvs.dy) : null,
              style: kvs.style || 'ink', size: kvs.size ? parseFloat(kvs.size) : null,
            });
            break;
          }
          case 'text': {
            const x = nAt(0), y = nAt(1);
            const sTok = args.find((t) => t.type === 'str');
            if (x === null || y === null || !sTok) break;
            sc.items.push({ type: 'text', p: { x, y }, text: sTok.value, style: kvs.style || 'ink', size: kvs.size ? parseFloat(kvs.size) : null, anchor: kvs.anchor || null });
            break;
          }
          case 'right-angle': case 'rightangle': {
            // right-angle at A of B C
            const i = args.findIndex((t) => t.type === 'word' && t.value.toLowerCase() === 'at');
            const j = args.findIndex((t) => t.type === 'word' && t.value.toLowerCase() === 'of');
            const [A] = takePoints(args, i + 1, 1);
            const [B, C] = takePoints(args, j + 1, 2);
            if (!A || !B || !C) break;
            sc.items.push({ type: 'rightangle', v: sc.get(A), a: sc.get(B), b: sc.get(C), size: kvs.size ? parseFloat(kvs.size) : 0.28, style: kvs.style || 'ink' });
            break;
          }
          case 'angle': {
            // angle at C of A B [label="α"] [value=1] [size=0.4] [reflex=1]
            const i = args.findIndex((t) => t.type === 'word' && t.value.toLowerCase() === 'at');
            const j = args.findIndex((t) => t.type === 'word' && t.value.toLowerCase() === 'of');
            const [V0] = takePoints(args, i + 1, 1);
            const [A, B] = takePoints(args, j + 1, 2);
            if (!V0 || !A || !B) break;
            sc.items.push({
              type: 'angle', v: sc.get(V0), a: sc.get(A), b: sc.get(B),
              label: kvs.label !== undefined ? kvs.label : null,
              value: kvs.value === '1' || kvs.value === 'true',
              size: kvs.size ? parseFloat(kvs.size) : 0.42,
              reflex: kvs.reflex === '1',
              style: kvs.style || 'aux',
            });
            break;
          }
          case 'equal': case 'tick': {
            // equal A B [count=2] [pos=0.5]
            const [A, B] = takePoints(args, 0, 2);
            if (!A || !B) break;
            sc.items.push({
              type: 'equal', a: sc.get(A), b: sc.get(B),
              count: kvs.count ? parseInt(kvs.count, 10) : 1,
              pos: kvs.pos !== undefined ? parseFloat(kvs.pos) : 0.5,
              style: kvs.style || 'ink',
            });
            break;
          }
          case 'parallel': case 'par': {
            const [A, B] = takePoints(args, 0, 2);
            if (!A || !B) break;
            sc.items.push({
              type: 'parallel', a: sc.get(A), b: sc.get(B),
              count: kvs.count ? parseInt(kvs.count, 10) : 2,
              pos: kvs.pos !== undefined ? parseFloat(kvs.pos) : 0.5,
              style: kvs.style || 'ink',
            });
            break;
          }
          case 'grid': {
            sc.items.push({ type: 'grid', step: kvs.step ? parseFloat(kvs.step) : 1, style: kvs.style || 'grid' });
            break;
          }
          case 'axes': {
            sc.items.push({ type: 'axes', style: kvs.style || 'soft', xlabel: kvs.xlabel || 'x', ylabel: kvs.ylabel || 'y' });
            break;
          }
          default:
            throw new Error(`未知命令：${cmd}`);
        }
      } catch (err) {
        throw new Error(`第 ${ln + 1} 行：${err.message}`);
      }
    });
    return sc;
  }

  /* ==================================================================
   * 4. SVG 渲染
   * ================================================================== */
  function esc(s) {
    return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
  }

  function num(v) { return Math.round(v * 100) / 100; }

  function renderSVG(src, opts) {
    const sc = parseScene(src, opts);
    const items = sc.items;
    const center = sc.center();

    /* ---------- 标注定位（包围盒计算与绘制共用，保证文字不被裁） ---------- */
    // 若点落在线段上，返回该线段的单位法向量（用于把标签挪到线的旁边）
    function normalAt(p) {
      for (const it of items) {
        if (it.type === 'line' || it.type === 'ray') {
          const d = V.sub(it.b, it.a), len = V.len(d);
          if (len < 1e-9) continue;
          const t = V.dot(V.sub(p, it.a), d) / (len * len);
          if (t < -0.05 || t > 1.05) continue;
          if (V.dist(V.add(it.a, V.mul(d, t)), p) < 0.09) return V.perp(V.mul(d, 1 / len));
          continue;
        }
        if (it.type !== 'poly') continue;
        for (let i = 0; i + 1 < it.pts.length; i++) {
          const a = it.pts[i], b = it.pts[i + 1];
          const d = V.sub(b, a), len = V.len(d);
          if (len < 1e-9) continue;
          const t = V.dot(V.sub(p, a), d) / (len * len);
          if (t < -0.02 || t > 1.02) continue;
          if (V.dist(V.add(a, V.mul(d, t)), p) < 0.07) return V.perp(V.mul(d, 1 / len));
        }
      }
      return null;
    }

    function placeLabel(it) {
      const size = it.size || sc.opts.fontSize;
      const pos = it.pos || null;      // 未指定 → 走智能自动定位
      const off = 0.34;
      let anchor = 'middle', bx = 0, by = 0;
      if (it.dx !== null && it.dy !== null) { bx = it.dx; by = it.dy; anchor = 'middle'; }
      else {
        switch (pos) {
          case 'above': by = off; break;
          case 'below': by = -off; break;
          case 'left': bx = -off; anchor = 'end'; break;
          case 'right': bx = off; anchor = 'start'; break;
          case 'aboveleft': bx = -off * 0.7; by = off * 0.7; anchor = 'end'; break;
          case 'aboveright': bx = off * 0.7; by = off * 0.7; anchor = 'start'; break;
          case 'belowleft': bx = -off * 0.7; by = -off * 0.7; anchor = 'end'; break;
          case 'belowright': bx = off * 0.7; by = -off * 0.7; anchor = 'start'; break;
          default: {
            const n = normalAt(it.p);
            if (n) {
              // 点在某个线段上：沿法线挪开，避免标签压在线上
              const away = V.dot(n, V.sub(it.p, center)) >= 0 ? 1 : -1;
              const nn = V.mul(n, away);
              bx = nn.x * off; by = nn.y * off;
              anchor = 'middle';
            } else {
              const dir = V.norm(V.sub(it.p, center));
              const m = V.len(V.sub(it.p, center)) < 1e-6 ? { x: 0.6, y: 0.6 } : dir;
              bx = m.x * off * 1.15; by = m.y * off * 1.15;
              if (m.x > 0.45) anchor = 'start';
              else if (m.x < -0.45) anchor = 'end';
              if (Math.abs(m.y) < 0.25) by += 0.08;
            }
          }
        }
      }
      return { p: { x: it.p.x + bx, y: it.p.y + by }, anchor, size };
    }

    function placeText(it) {
      const size = it.size || sc.opts.fontSize;
      return { p: it.p, anchor: it.anchor || 'start', size };
    }

    /* ---------- 包围盒 ---------- */
    function newBox() { return { minX: Infinity, minY: Infinity, maxX: -Infinity, maxY: -Infinity }; }
    function grow(box, x, y, m) {
      m = m || 0;
      box.minX = Math.min(box.minX, x - m); box.minY = Math.min(box.minY, y - m);
      box.maxX = Math.max(box.maxX, x + m); box.maxY = Math.max(box.maxY, y + m);
    }
    function geoBox() {
      const box = newBox();
      items.forEach((it) => {
        switch (it.type) {
          case 'poly': it.pts.forEach((p) => grow(box, p.x, p.y, 0)); break;
          case 'line': case 'ray': grow(box, it.a.x, it.a.y, 0); grow(box, it.b.x, it.b.y, 0); break;
          case 'circle': case 'arc':
            grow(box, it.c.x - it.r, it.c.y - it.r, 0); grow(box, it.c.x + it.r, it.c.y + it.r, 0); break;
          case 'dot': grow(box, it.p.x, it.p.y, 0); break;
          case 'rightangle': grow(box, it.v.x, it.v.y, it.size + 0.18); break;
          case 'angle': grow(box, it.v.x, it.v.y, it.size + 0.3); break;
          case 'equal': case 'parallel': grow(box, it.a.x, it.a.y, 0); grow(box, it.b.x, it.b.y, 0); break;
          case 'axes': grow(box, 0, 0, 0.3); break;
        }
      });
      return box;
    }
    // 把文字外框并入包围盒（像素 → 单位）
    function addText(box, s) {
      items.forEach((it) => {
        let L = null;
        if (it.type === 'label') L = placeLabel(it);
        else if (it.type === 'text') L = placeText(it);
        if (!L) return;
        const w = Math.max(1, it.text.length) * L.size * 0.62 / s;
        const h = L.size * 1.15 / s;
        let x0, x1;
        if (L.anchor === 'start') { x0 = L.p.x; x1 = L.p.x + w; }
        else if (L.anchor === 'end') { x0 = L.p.x - w; x1 = L.p.x; }
        else { x0 = L.p.x - w / 2; x1 = L.p.x + w / 2; }
        grow(box, x0, L.p.y - h / 2, 0);
        grow(box, x1, L.p.y + h / 2, 0);
      });
      return box;
    }
    function fit(box) {
      const wU = Math.max(box.maxX - box.minX, 1e-6), hU = Math.max(box.maxY - box.minY, 1e-6);
      return Math.min(sc.opts.scale, sc.opts.maxWidth / wU, sc.opts.maxHeight / hU);
    }

    // 两轮迭代：先按几何求尺度，再把文字外框并入后重算尺度
    let box = geoBox();
    let s = fit(box);
    for (let iter = 0; iter < 2; iter++) {
      box = geoBox();
      s = fit(box);
      addText(box, s);
    }
    s = fit(box);
    if (!isFinite(box.minX)) { box = { minX: 0, minY: 0, maxX: 1, maxY: 1 }; s = fit(box); }

    const minX = box.minX, minY = box.minY, maxX = box.maxX, maxY = box.maxY;
    const mg = sc.opts.margin;
    const W = (maxX - minX) * s + mg * 2, H = (maxY - minY) * s + mg * 2;
    const TX = (p) => mg + (p.x - minX) * s;
    const TY = (p) => mg + (maxY - p.y) * s;
    const U = (v) => v * s;

    const out = [];
    // 宽度自适应容器，但最多放大到原始尺寸的 1.45 倍（避免文字过大）
    const maxW = Math.round(W * 1.45);
    out.push(`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${num(W)} ${num(H)}" width="${num(W)}" height="${num(H)}" class="geo-svg" role="img" style="max-width:min(100%,${maxW}px)">`);

    const styleAttrs = (name) => {
      const st = sc.style(name);
      let a = `stroke="${st.color}" stroke-width="${st.width}" fill="none" stroke-linecap="${st.cap || 'round'}" stroke-linejoin="${st.join || 'round'}"`;
      if (st.dash) a += ` stroke-dasharray="${st.dash}"`;
      return a;
    };

    items.forEach((it) => {
      switch (it.type) {
        case 'grid': {
          const st = sc.style(it.style);
          const a = [];
          for (let x = Math.ceil(minX); x <= maxX; x += it.step) a.push(`M${num(TX({ x, y: minY }))} ${num(TY({ x, y: minY }))}L${num(TX({ x, y: maxY }))} ${num(TY({ x, y: maxY }))}`);
          for (let y = Math.ceil(minY); y <= maxY; y += it.step) a.push(`M${num(TX({ x: minX, y }))} ${num(TY({ x: minX, y }))}L${num(TX({ x: maxX, y }))} ${num(TY({ x: maxX, y }))}`);
          out.push(`<path d="${a.join('')}" stroke="${st.color}" stroke-width="${st.width}" fill="none"/>`);
          break;
        }
        case 'axes': {
          const st = sc.style(it.style);
          const y0 = TY({ x: 0, y: 0 });
          out.push(`<g stroke="${st.color}" stroke-width="${st.width}" fill="none" marker-end="url(#geo-arrow)">`);
          out.push(`<path d="M${num(TX({ x: minX, y: 0 }))} ${num(y0)}L${num(TX({ x: maxX, y: 0 }))} ${num(y0)}"/>`);
          out.push(`<path d="M${num(TX({ x: 0, y: minY }))} ${num(TY({ x: 0, y: minY }))}L${num(TX({ x: 0, y: maxY }))} ${num(TY({ x: 0, y: maxY }))}"/></g>`);
          out.push(`<text x="${num(TX({ x: maxX, y: 0 }))}" y="${num(y0 - 7)}" font-size="${sc.opts.fontSize}" fill="${st.color}" text-anchor="end" font-style="italic">${esc(it.xlabel)}</text>`);
          out.push(`<text x="${num(TX({ x: 0, y: maxY }) + 7)}" y="${num(TY({ x: 0, y: maxY })) + 4}" font-size="${sc.opts.fontSize}" fill="${st.color}" font-style="italic">${esc(it.ylabel)}</text>`);
          break;
        }
        case 'poly': {
          const d = it.pts.map((p, i) => `${i ? 'L' : 'M'}${num(TX(p))} ${num(TY(p))}`).join('');
          out.push(`<path d="${d}" ${styleAttrs(it.style)}/>`);
          break;
        }
        case 'line': {
          const d = V.sub(it.b, it.a);
          const ext = { a: V.add(it.a, V.mul(d, -1e4)), b: V.add(it.a, V.mul(d, 1e4)) };
          out.push(`<path d="M${num(TX(ext.a))} ${num(TY(ext.a))}L${num(TX(ext.b))} ${num(TY(ext.b))}" ${styleAttrs(it.style)} clip-path="url(#geo-clip)"/>`);
          break;
        }
        case 'ray': {
          const d = V.mul(V.norm(V.sub(it.b, it.a)), 1e4);
          const e = V.add(it.a, d);
          out.push(`<path d="M${num(TX(it.a))} ${num(TY(it.a))}L${num(TX(e))} ${num(TY(e))}" ${styleAttrs(it.style)} marker-end="url(#geo-arrow)" clip-path="url(#geo-clip)"/>`);
          break;
        }
        case 'circle': {
          out.push(`<circle cx="${num(TX(it.c))}" cy="${num(TY(it.c))}" r="${num(U(it.r))}" ${styleAttrs(it.style)}/>`);
          break;
        }
        case 'arc': {
          const c = it.c, r = it.r;
          const a1 = dirAngle(c, it.a) * RAD, a2 = dirAngle(c, it.b) * RAD;
          const am = dirAngle(c, it.m) * RAD;
          const norm = (x) => ((x % (2 * Math.PI)) + 2 * Math.PI) % (2 * Math.PI);
          const span = norm(a2 - a1);
          const off = norm(am - a1);
          const ccwArc = off <= span;
          out.push(`<path d="${arcPath(c, r, a1, a2, TX, TY, ccwArc, U)}" ${styleAttrs(it.style)}/>`);
          break;
        }
        case 'dot': {
          if (it.show === false) break;
          out.push(`<circle cx="${num(TX(it.p))}" cy="${num(TY(it.p))}" r="${it.r}" fill="${sc.style(it.style).color}"/>`);
          break;
        }
        case 'rightangle': {
          const u = V.norm(V.sub(it.a, it.v)), w = V.norm(V.sub(it.b, it.v));
          const p1 = V.add(it.v, V.mul(u, it.size));
          const p2 = V.add(p1, V.mul(w, it.size));
          const p3 = V.add(it.v, V.mul(w, it.size));
          out.push(`<path d="M${num(TX(p1))} ${num(TY(p1))}L${num(TX(p2))} ${num(TY(p2))}L${num(TX(p3))} ${num(TY(p3))}" ${styleAttrs(it.style)}/>`);
          break;
        }
        case 'angle': {
          const a1 = dirAngle(it.v, it.a), a2 = dirAngle(it.v, it.b);
          let from = a1, to = a2;
          let d = (a2 - a1 + 360) % 360;
          if (!it.reflex && d > 180) { from = a2; to = a1; d = 360 - d; }
          const ccw = true;
          const r = it.size;
          const st = sc.style(it.style);
          out.push(`<path d="${arcPath(it.v, r, from * RAD, to * RAD, TX, TY, ccw, U)}" stroke="${st.color}" stroke-width="${st.width}" fill="none" stroke-linecap="round"/>`);
          if (it.label !== null || it.value) {
            const mid = ((from + d / 2) % 360) * RAD;
            const lr = r * 1.3;
            const lp = { x: it.v.x + lr * Math.cos(mid), y: it.v.y + lr * Math.sin(mid) };
            const deg = angleBetween(it.a, it.v, it.b).toFixed(1) + '°';
            if (it.label !== null && it.value) {
              out.push(`<text x="${num(TX(lp))}" y="${num(TY(lp))}" font-size="${sc.opts.fontSize}" fill="${st.color}" text-anchor="middle" dominant-baseline="middle">${esc(it.label)}</text>`);
              out.push(`<text x="${num(TX(lp))}" y="${num(TY(lp) - sc.opts.fontSize - 3)}" font-size="${sc.opts.fontSize * 0.9}" fill="${st.color}" text-anchor="middle" dominant-baseline="middle">${esc(deg)}</text>`);
            } else {
              const txt = it.label !== null ? it.label : deg;
              out.push(`<text x="${num(TX(lp))}" y="${num(TY(lp))}" font-size="${sc.opts.fontSize}" fill="${st.color}" text-anchor="middle" dominant-baseline="middle">${esc(txt)}</text>`);
            }
          }
          break;
        }
        case 'equal': {
          const st = sc.style(it.style);
          const d = V.sub(it.b, it.a), len = V.len(d) || 1;
          const dir = V.mul(d, 1 / len), nrm = V.perp(dir);
          const mid = V.add(it.a, V.mul(d, it.pos));
          for (let k = 0; k < it.count; k++) {
            const off = it.count === 1 ? 0 : (k - (it.count - 1) / 2) * 0.16;
            const c = V.add(mid, V.mul(dir, off));
            const p1 = V.add(c, V.mul(nrm, -0.16)), p2 = V.add(c, V.mul(nrm, 0.16));
            out.push(`<path d="M${num(TX(p1))} ${num(TY(p1))}L${num(TX(p2))} ${num(TY(p2))}" stroke="${st.color}" stroke-width="${st.width}" fill="none" stroke-linecap="round"/>`);
          }
          break;
        }
        case 'parallel': {
          const st = sc.style(it.style);
          const d = V.sub(it.b, it.a), len = V.len(d) || 1;
          const dir = V.mul(d, 1 / len);
          const mid = V.add(it.a, V.mul(d, it.pos));
          const th = 60 * RAD;
          const nrm = V.perp(dir);
          for (let k = 0; k < it.count; k++) {
            const off = (k - (it.count - 1) / 2) * 0.18;
            const c = V.add(mid, V.mul(dir, off));
            const u = V.add(V.mul(dir, Math.cos(th)), V.mul(nrm, Math.sin(th)));
            const p1 = V.add(c, V.mul(u, -0.17)), p2 = V.add(c, V.mul(u, 0.17));
            out.push(`<path d="M${num(TX(p1))} ${num(TY(p1))}L${num(TX(p2))} ${num(TY(p2))}" stroke="${st.color}" stroke-width="${st.width}" fill="none" stroke-linecap="round"/>`);
          }
          break;
        }
        case 'label': {
          const L = placeLabel(it);
          const st = sc.style(it.style);
          out.push(`<text x="${num(TX(L.p))}" y="${num(TY(L.p))}" font-size="${L.size}" fill="${st.color}" text-anchor="${L.anchor}" dominant-baseline="middle">${esc(it.text)}</text>`);
          break;
        }
        case 'text': {
          const L = placeText(it);
          const st = sc.style(it.style);
          out.push(`<text x="${num(TX(L.p))}" y="${num(TY(L.p))}" font-size="${L.size}" fill="${st.color}" text-anchor="${L.anchor}" dominant-baseline="middle">${esc(it.text)}</text>`);
          break;
        }
      }
    });

    const defs = `<defs>
<marker id="geo-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#9A968C"/></marker>
<clipPath id="geo-clip"><rect x="0" y="0" width="${num(W)}" height="${num(H)}"/></clipPath>
</defs>`;
    out.splice(1, 0, defs);
    out.push('</svg>');
    return out.join('\n');
  }

  /**
   * 圆弧路径（数学坐标系，y 向上）
   * from/to 为弧度，ccw=true 表示逆时针方向
   */
  function arcPath(c, r, from, to, TX, TY, ccw, U) {
    const p1 = { x: c.x + r * Math.cos(from), y: c.y + r * Math.sin(from) };
    const p2 = { x: c.x + r * Math.cos(to), y: c.y + r * Math.sin(to) };
    // 变换到 SVG 坐标后重新计算扫过角
    const cS = { x: TX(c), y: TY(c) };
    const a1 = Math.atan2(TY(p1) - cS.y, TX(p1) - cS.x);
    const a2 = Math.atan2(TY(p2) - cS.y, TX(p2) - cS.x);
    const norm = (x) => ((x % (2 * Math.PI)) + 2 * Math.PI) % (2 * Math.PI);
    let delta = ccw ? norm(a1 - a2) : norm(a2 - a1);
    const large = delta > Math.PI ? 1 : 0;
    const sweep = ccw ? 0 : 1;
    return `M${num(TX(p1))} ${num(TY(p1))}A${num(U(r))} ${num(U(r))} 0 ${large} ${sweep} ${num(TX(p2))} ${num(TY(p2))}`;
  }


  /* ==================================================================
   * 5.5 几何 DSL 源码高亮
   * ================================================================== */
  const GEO_COMMANDS = new Set([
    'point', 'midpoint', 'intersection', 'foot', 'perp-point', 'parallel-point',
    'circumcenter', 'incenter', 'centroid', 'orthocenter', 'bisector', 'reflect', 'rotate', 'copy',
    'segment', 'draw', 'seg', 'poly', 'polygon', 'line', 'ray',
    'circle', 'arc', 'label', 'text', 'right-angle', 'rightangle', 'angle',
    'equal', 'tick', 'parallel', 'par', 'grid', 'axes',
    'scale', 'margin', 'width', 'height', 'font', 'dots', 'style',
  ]);
  const GEO_CONNECTORS = new Set([
    'of', 'from', 'on', 'to', 'at', 'by', 'and', 'over', 'around', 'through', 'center', 'radius', 'style',
  ]);

  /** 把几何 DSL 源码高亮成 HTML（用于教程里展示源码） */
  function hlGeo(src) {
    return String(src).split('\n').map((line) => {
      const hash = line.indexOf('#');
      const code = hash >= 0 ? line.slice(0, hash) : line;
      const comment = hash >= 0 ? line.slice(hash) : '';
      let out = '', first = true;
      const re = /("[^"]*")|(-?\d+(?:\.\d+)?)|([A-Za-z_][A-Za-z0-9_]*)(=)|([A-Za-z_][A-Za-z0-9_]*)|(\s+)|(.)/g;
      let m;
      while ((m = re.exec(code)) !== null) {
        const tok = m[0];
        if (m[1]) out += `<span class="c-str">${esc(m[1])}</span>`;
        else if (m[2]) out += `<span class="c-num">${esc(m[2])}</span>`;
        else if (m[3]) { out += `<span class="c-opt">${esc(m[3])}</span>=`; first = false; }
        else if (m[4]) {
          const w = m[4];
          if (first && GEO_COMMANDS.has(w.toLowerCase())) out += `<span class="c-cmd">${esc(w)}</span>`;
          else if (GEO_CONNECTORS.has(w.toLowerCase())) out += `<span class="c-cw">${esc(w)}</span>`;
          else out += `<span class="c-id">${esc(w)}</span>`;
          first = false;
        }
        else out += esc(tok);
      }
      if (comment) out += `<span class="c-cmt">${esc(comment)}</span>`;
      return out;
    }).join('\n');
  }

  /* ==================================================================
   * 5. Markdown 集成
   * ================================================================== */
  const GEO_LANGS = ['geometry', 'geo', 'geog', 'geojs', '几何', 'geometry-js'];
  const GEO_CODE_LANGS = ['geocode', 'geo-code', 'geo源码', '几何代码'];   // 只高亮源码，不出图

  /** markdown-it 插件 */
  function markdownIt(md, opts) {
    // 教学卡片：识别 <!--FIG 标题--> + geometry 代码块 + <!--NOTE ... --> 整块
    md.block.ruler.before('fence', 'geo_teach_block', function (state, startLine, endLine, silent) {
      const start = state.bMarks[startLine] + state.tShift[startLine];
      const max = state.eMarks[startLine];
      const line = state.src.slice(start, max);
      const m = line.match(/^<!--\s*FIG\s+(.*?)\s*-->\s*$/);
      if (!m) return false;
      if (silent) return true;

      let i = startLine + 1, code = [], inCode = false;
      while (i < endLine) {
        const s = state.bMarks[i] + state.tShift[i], e = state.eMarks[i];
        const l = state.src.slice(s, e);
        if (/^\s*```/.test(l)) {
          if (!inCode) { inCode = true; i++; continue; }
          i++; break;                  // 结束围栏（连同这一行一起消费）
        }
        if (inCode) code.push(state.src.slice(state.bMarks[i], state.eMarks[i]));
        i++;
      }
      const notes = [];
      if (i < endLine) {
        const s = state.bMarks[i] + state.tShift[i], e = state.eMarks[i];
        if (/^<!--\s*NOTE\s*$/.test(state.src.slice(s, e))) {
          i++;
          while (i < endLine) {
            const s2 = state.bMarks[i] + state.tShift[i], e2 = state.eMarks[i];
            if (/^\s*-->\s*$/.test(state.src.slice(s2, e2))) { i++; break; }
            notes.push(state.src.slice(state.bMarks[i], state.eMarks[i]));
            i++;
          }
        }
      }
      const token = state.push('html_block', '', 0);
      token.content = renderBlock({ title: m[1], code: code.join('\n'), notes }, opts) + '\n';
      state.line = i;
      return true;
    });

    const dflt = md.renderer.rules.fence || ((tokens, idx, o, env, self) => self.renderToken(tokens, idx, o));
    md.renderer.rules.fence = (tokens, idx, o, env, self) => {
      const token = tokens[idx];
      const info = String(token.info || '').trim();
      const lang = info.split(/\s+/)[0].toLowerCase();
      if (GEO_CODE_LANGS.indexOf(lang) >= 0) {
        return `<pre class="geo-src"><code>${hlGeo(token.content)}</code></pre>\n`;
      }
      if (GEO_LANGS.indexOf(lang) >= 0) {
        try {
          const svg = renderSVG(token.content, opts);
          if (opts && opts.editable) return editableFigure(token.content, svg) + '\n';
          return `<figure class="geo-figure">${svg}</figure>\n`;
        } catch (e) {
          return `<pre class="geo-error" title="${esc(e.message)}">${esc(token.content)}</pre>\n`;
        }
      }
      return dflt(tokens, idx, o, env, self);
    };
  }


  /* ---------- 教学卡片：渲染图 + 源码 + 语法解释 ---------- */
  const FIG_MARK = /^\s*<!--\s*FIG\s+(.*?)\s*-->\s*$/;
  const NOTE_OPEN = /^\s*<!--\s*NOTE\s*$/;
  const NOTE_CLOSE = /^\s*-->\s*$/;

  /** 从 Markdown 中抽出 <!--FIG ...--> + geometry 代码块 + <!--NOTE ... --> */
  function extractBlocks(md) {
    const lines = String(md).split(/\r?\n/);
    const kept = [], blocks = [];
    let i = 0;
    while (i < lines.length) {
      const m = lines[i].match(FIG_MARK);
      if (!m) { kept.push(lines[i++]); continue; }
      const title = m[1];
      i++;
      while (i < lines.length && !/^\s*```/.test(lines[i])) i++;
      const code = [];
      if (i < lines.length) {
        i++;
        while (i < lines.length && !/^\s*```+\s*$/.test(lines[i])) code.push(lines[i++]);
        i++;
      }
      const notes = [];
      if (i < lines.length && NOTE_OPEN.test(lines[i])) {
        i++;
        while (i < lines.length && !NOTE_CLOSE.test(lines[i])) notes.push(lines[i++]);
        i++;
      }
      blocks.push({ title, code: code.join('\n'), notes });
      kept.push(`%%GEOBLOCK${blocks.length - 1}%%`);
    }
    return { text: kept.join('\n'), blocks };
  }

  /* ---------- 可编辑源码块（配合 editable.js 使用） ---------- */

  /** 可编辑的源码块：保留语法高亮，内容通过 data-geo-orig 保留原文 */
  function editableSource(code) {
    return `<pre class="geo-src" contenteditable="true" spellcheck="false" autocapitalize="off" data-geo-orig="${encodeURIComponent(code)}"><code>${hlGeo(code)}</code></pre>`;
  }

  /** 「生效 / 重置」按钮组 */
  function editActions() {
    return `<span class="geo-edit-actions">
      <button class="geo-btn geo-btn-primary" type="button" data-geo-act="apply">生效</button>
      <button class="geo-btn" type="button" data-geo-act="reset">重置</button>
    </span>`;
  }

  /** 独立 geometry 块 + 可编辑源码（正文里没有教学卡片时用） */
  function editableFigure(code, svg) {
    return `<figure class="geo-figure geo-editable">
  <div class="geo-figure-box">${svg}</div>
  <div class="geo-edit-bar">
    <span class="geo-edit-status" data-geo-status>改代码 → 点「生效」→ 图形立刻更新</span>
    ${editActions()}
  </div>
  ${editableSource(code)}
</figure>`;
  }

  function renderBlock(block, opts) {
    let svg = '';
    try {
      svg = renderSVG(block.code, opts);
    } catch (e) {
      svg = `<pre class="geo-error">${esc(block.code)}</pre>`;
    }
    const notes = block.notes.filter((l) => l.trim()).map((l) =>
      `<li>${inlineMarkdown(l.replace(/^\s*[-*+]\s+/, ''))}</li>`).join('');
    const editable = !!(opts && opts.editable);
    const srcPane = editable
      ? `<div class="geo-pane"><p class="geo-pane-title geo-pane-head">源码${editActions()}</p>${editableSource(block.code)}<p class="geo-edit-status" data-geo-status>改代码 → 点「生效」→ 图形立刻更新</p></div>`
      : `<div class="geo-pane"><p class="geo-pane-title">源码</p><pre class="geo-src"><code>${hlGeo(block.code)}</code></pre></div>`;
    return `<section class="geo-example">
  <div class="geo-example-head">${esc(block.title)}</div>
  <div class="geo-example-body">
    <figure class="geo-figure">${editable ? `<div class="geo-figure-box">${svg}</div>` : svg}</figure>
    <div class="geo-side">
      ${srcPane}
      ${notes ? `<div class="geo-pane"><p class="geo-pane-title">语法解释</p><ul class="geo-notes">${notes}</ul></div>` : ''}
    </div>
  </div>
</section>`;
  }

  /* ---------- 迷你 Markdown 渲染器（零依赖兜底） ---------- */
  function inlineMarkdown(s) {
    let t = esc(s);
    // 行内代码优先
    const codes = [];
    t = t.replace(/`([^`]+)`/g, (m, c) => { codes.push(c); return `\uE000${codes.length - 1}\uE001`; });
    t = t.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
    t = t.replace(/(^|[^*])\*([^*\n]+)\*/g, '$1<em>$2</em>');
    t = t.replace(/\[([^\]]+)\]\(([^)]+)\)/g, '<a href="$2">$1</a>');
    t = t.replace(/\uE000(\d+)\uE001/g, (m, i) => `<code>${codes[+i]}</code>`);
    return t;
  }

  function renderMarkdown(md, opts) {
    const ex = extractBlocks(md);
    md = ex.text;
    const lines = String(md).split(/\r?\n/);
    const html = [];
    let i = 0;
    let inList = false, listType = null;

    const closeList = () => { if (inList) { html.push(listType === 'ul' ? '</ul>' : '</ol>'); inList = false; listType = null; } };

    while (i < lines.length) {
      const line = lines[i];

      // 代码块
      const fence = line.match(/^\s*```+\s*(\S*)/);
      if (fence) {
        closeList();
        const lang = (fence[1] || '').toLowerCase();
        const buf = [];
        i++;
        while (i < lines.length && !/^\s*```+\s*$/.test(lines[i])) buf.push(lines[i++]);
        i++;
        const code = buf.join('\n');
        if (GEO_CODE_LANGS.indexOf(lang) >= 0) {
          html.push(`<pre class="geo-src"><code>${hlGeo(code)}</code></pre>`);
        } else if (GEO_LANGS.indexOf(lang) >= 0) {
          try {
            const svg = renderSVG(code, opts);
            html.push(opts && opts.editable ? editableFigure(code, svg) : `<figure class="geo-figure">${svg}</figure>`);
          } catch (e) {
            html.push(`<pre class="geo-error" title="${esc(e.message)}">${esc(code)}</pre>`);
          }
        } else {
          html.push(`<pre class="md-code"><code>${esc(code)}</code></pre>`);
        }
        continue;
      }

      // 标题
      const h = line.match(/^(#{1,6})\s+(.*)$/);
      if (h) {
        closeList();
        const lv = h[1].length;
        const id = slug(h[2]);
        html.push(`<h${lv} id="${id}">${inlineMarkdown(h[2])}</h${lv}>`);
        i++;
        continue;
      }

      // 分隔线
      if (/^\s*([-*_])\1{2,}\s*$/.test(line)) { closeList(); html.push('<hr>'); i++; continue; }

      // 表格
      if (line.includes('|') && i + 1 < lines.length && /^\s*\|?[\s:|-]+\|[\s:|-]*$/.test(lines[i + 1])) {
        closeList();
        const head = splitRow(line);
        const align = splitRow(lines[i + 1]).map((c) => (/:-+:/.test(c) ? 'center' : /-+:/.test(c) ? 'right' : 'left'));
        i += 2;
        const rows = [];
        while (i < lines.length && lines[i].includes('|') && lines[i].trim()) { rows.push(splitRow(lines[i])); i++; }
        html.push('<div class="md-table-wrap"><table><thead><tr>' +
          head.map((c, k) => `<th style="text-align:${align[k] || 'left'}">${inlineMarkdown(c)}</th>`).join('') +
          '</tr></thead><tbody>' +
          rows.map((r) => '<tr>' + r.map((c, k) => `<td style="text-align:${align[k] || 'left'}">${inlineMarkdown(c)}</td>`).join('') + '</tr>').join('') +
          '</tbody></table></div>');
        continue;
      }

      // 引用
      if (/^\s*>\s?/.test(line)) {
        closeList();
        const buf = [];
        while (i < lines.length && /^\s*>\s?/.test(lines[i])) { buf.push(lines[i].replace(/^\s*>\s?/, '')); i++; }
        html.push(`<blockquote>${renderMarkdown(buf.join('\n'), opts)}</blockquote>`);
        continue;
      }

      // 列表
      const ul = line.match(/^\s*[-*+]\s+(.*)$/);
      const ol = line.match(/^\s*(\d+)[.)]\s+(.*)$/);
      if (ul || ol) {
        const type = ul ? 'ul' : 'ol';
        if (!inList || listType !== type) { closeList(); html.push(type === 'ul' ? '<ul>' : '<ol>'); inList = true; listType = type; }
        html.push(`<li>${inlineMarkdown((ul || ol)[ul ? 1 : 2])}</li>`);
        i++;
        continue;
      }

      // 空行
      if (!line.trim()) { closeList(); i++; continue; }

      // 段落
      closeList();
      const buf = [];
      while (i < lines.length && lines[i].trim() && !/^\s*```/.test(lines[i]) && !/^#{1,6}\s/.test(lines[i]) &&
        !/^\s*[-*+]\s/.test(lines[i]) && !/^\s*\d+[.)]\s/.test(lines[i]) && !/^\s*>\s?/.test(lines[i])) {
        buf.push(lines[i]); i++;
      }
      if (buf.length) html.push(`<p>${inlineMarkdown(buf.join(' '))}</p>`);
    }
    closeList();
    let out = html.join('\n');
    out = out.replace(/%%GEOBLOCK(\d+)%%/g, (m, i) => renderBlock(ex.blocks[+i], opts));
    return out;
  }

  function splitRow(line) {
    return line.replace(/^\s*\|/, '').replace(/\|\s*$/, '').split('|').map((s) => s.trim());
  }

  function slug(s) {
    return String(s).trim().toLowerCase().replace(/[^\w\u4e00-\u9fa5]+/g, '-').replace(/^-+|-+$/g, '') || 'h';
  }

  /* ==================================================================
   * 6. 导出
   * ================================================================== */
  const Geo = {
    version: '1.0.0',
    renderSVG,
    render: renderSVG,
    renderMarkdown,
    markdownIt,
    markdownit: markdownIt,
    parseScene,
    geometry: { V, project, lineIntersect, circumcenter, incenter, centroid, orthocenter, angleBetween, dirAngle },
    GEO_LANGS,
    GEO_CODE_LANGS,
    hlGeo,
    extractBlocks,
    renderBlock,
  };

  return Geo;
});
