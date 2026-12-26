/* 初中数理化总复习 · 页面脚本：KaTeX 渲染、掌握度勾选与进度、目录、回到顶部 */
(function () {
  'use strict';
  const KEY = 'zk-progress';
  const META = 'zk-meta';

  const read = (k) => { try { return JSON.parse(localStorage.getItem(k) || '{}') || {}; } catch (e) { return {}; } };
  const write = (k, o) => { try { localStorage.setItem(k, JSON.stringify(o)); } catch (e) { /* 隐私模式等忽略 */ } };

  /* ---------- KaTeX ---------- */
  function renderMath() {
    if (!window.renderMathInElement) return;
    renderMathInElement(document.body, {
      delimiters: [
        { left: '$$', right: '$$', display: true },
        { left: '\\(', right: '\\)', display: false },
      ],
      throwOnError: false,
      ignoredTags: ['script', 'noscript', 'style', 'textarea', 'pre', 'code', 'option'],
    });
  }

  /* ---------- 掌握度 ---------- */
  function setupProgress() {
    const subject = document.body.dataset.subject;
    if (!subject) return;
    const sections = Array.from(document.querySelectorAll('section.chapter'));
    const pad = (n) => String(n).padStart(2, '0');
    let total = 0;
    const chapters = [];

    sections.forEach((sec, ci) => {
      const kps = Array.from(sec.querySelectorAll('li.kp'));
      if (!kps.length) return;
      const chapId = `${subject}-${pad(ci + 1)}`;
      const title = (sec.querySelector('h2')?.textContent || '').replace(/\d+\/\d+\s*$/, '').trim();
      chapters.push({ id: sec.id || chapId, title, total: kps.length });
      total += kps.length;

      const badge = document.createElement('span');
      badge.className = 'chap-progress';
      sec.querySelector('h2')?.appendChild(badge);
      sec._badge = badge;

      kps.forEach((li, ki) => {
        const id = `${chapId}-${pad(ki + 1)}`;
        li.dataset.id = id;
        const cb = li.querySelector('input[type="checkbox"]');
        if (!cb) return;
        if (read(KEY)[id]) { cb.checked = true; li.classList.add('done'); }
        cb.addEventListener('change', () => {
          const p = read(KEY);
          if (cb.checked) p[id] = 1; else delete p[id];
          write(KEY, p);
          li.classList.toggle('done', cb.checked);
          update();
        });
      });
    });

    write(META, Object.assign(read(META), { [subject]: { chapters, total } }));

    function update() {
      let done = 0;
      sections.forEach((sec) => {
        if (!sec._badge) return;
        const kps = sec.querySelectorAll('li.kp');
        const d = sec.querySelectorAll('li.kp.done').length;
        done += d;
        sec._badge.textContent = `${d}/${kps.length}`;
      });
      const pct = total ? Math.round((done / total) * 100) : 0;
      const fill = document.querySelector('.progress-fill');
      const txt = document.querySelector('.progress-text .n');
      if (fill) fill.style.width = pct + '%';
      if (txt) txt.textContent = `已掌握 ${done}/${total} 个知识点 · ${pct}%`;
    }
    update();
    window.ZK_UPDATE = update;

    document.querySelectorAll('[data-reset]').forEach((b) => b.addEventListener('click', () => {
      if (!confirm('确定清除本学科的全部掌握记录吗？')) return;
      const p = read(KEY);
      Object.keys(p).forEach((k) => { if (k.startsWith(subject + '-')) delete p[k]; });
      write(KEY, p);
      document.querySelectorAll('li.kp').forEach((li) => { li.classList.remove('done'); const cb = li.querySelector('input'); if (cb) cb.checked = false; });
      update();
    }));
  }

  /* ---------- 首页汇总 ---------- */
  function setupIndex() {
    const meta = read(META), prog = read(KEY);
    const subjects = ['math', 'physics', 'chemistry'];
    let sumDone = 0, sumTotal = 0;
    const weak = [];
    subjects.forEach((s) => {
      const m = meta[s];
      const card = document.querySelector(`.subject-card.${s}`);
      if (!card) return;
      if (!m || !m.chapters) {
        card.querySelector('.ring')?.remove();
        const sub = card.querySelector('.sub');
        if (sub) sub.textContent = '尚未打开过，打开后开始记录进度';
        return;
      }
      let done = 0;
      m.chapters.forEach((ch) => {
        let d = 0;
        for (let i = 1; i <= ch.total; i++) if (prog[`${ch.id}-${String(i).padStart(2, '0')}`]) d++;
        done += d;
        weak.push({ id: ch.id, title: ch.title, d, total: ch.total });
      });
      sumDone += done; sumTotal += m.total;
      const pct = m.total ? Math.round((done / m.total) * 100) : 0;
      const sub = card.querySelector('.sub');
      if (sub) sub.textContent = `${m.chapters.length} 章 · ${m.total} 个知识点 · 已掌握 ${done}`;
      const pctEl = card.querySelector('.ring .pct');
      const ring = card.querySelector('.ring circle.bar');
      if (pctEl) pctEl.textContent = pct + '%';
      if (ring) { const C = 2 * Math.PI * 24; ring.style.strokeDasharray = `${(C * pct) / 100} ${C}`; }
    });
    const totalEl = document.querySelector('.overall');
    if (totalEl) totalEl.textContent = sumTotal ? `总进度：${sumDone}/${sumTotal}（${Math.round(sumDone / sumTotal * 100)}%）` : '打开任意学科页面后开始记录进度';

    const list = document.querySelector('.weak ol');
    const empty = document.querySelector('.weak .empty');
    if (list) {
      list.innerHTML = '';
      const undone = weak.filter((w) => w.d < w.total).sort((a, b) => (a.d / a.total) - (b.d / b.total) || b.total - a.total).slice(0, 10);
      if (!undone.length) { if (empty) empty.hidden = false; }
      else {
        if (empty) empty.hidden = true;
        undone.forEach((w) => {
          const li = document.createElement('li');
          li.innerHTML = `<a href="${w.id.split('-')[0]}.html#${w.id}">${w.title}</a><small>${w.d}/${w.total}</small>`;
          list.appendChild(li);
        });
      }
    }
  }

  /* ---------- 杂项 ---------- */
  function setupMisc() {
    // 知识点旁的「?」小图标：点击展开/收起详细解释
    document.querySelectorAll('.hint').forEach((h) => h.addEventListener('click', () => {
      // 解释框可以是紧跟图标之后的兄弟节点，也可以在同一列表项内的任意位置
      let box = h.nextElementSibling;
      if (!box || !box.classList.contains('hint-box')) box = h.closest('li')?.querySelector('.hint-box');
      if (box) box.hidden = !box.hidden;
    }));
    const btn = document.querySelector('.backtop');
    if (btn) {
      const toggle = () => btn.classList.toggle('show', window.scrollY > 400);
      window.addEventListener('scroll', toggle, { passive: true });
      toggle();
      btn.addEventListener('click', () => window.scrollTo({ top: 0, behavior: 'smooth' }));
    }
    // 锚点跳转时自动展开目标章节内的折叠例题（仅目录链接）
    document.querySelectorAll('.toc a').forEach((a) => a.addEventListener('click', () => {
      const t = document.getElementById(a.getAttribute('href').slice(1));
      if (t) setTimeout(() => t.scrollIntoView({ block: 'start' }), 0);
    }));
  }

  document.addEventListener('DOMContentLoaded', () => {
    if (window.MarkdownGeo && window.renderGeo) renderGeo();
    renderMath();
    setupProgress();
    setupIndex();
    setupMisc();
  });
})();
