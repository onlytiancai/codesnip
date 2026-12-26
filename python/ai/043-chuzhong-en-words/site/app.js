/* 初中英语单词听写 · 纯离线静态应用 */
(() => {
  'use strict';
  const BOOKS = window.VOCAB_DATA || [];
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));
  const LS = {
    get(k, d) { try { const v = localStorage.getItem('dict_' + k); return v ? JSON.parse(v) : d; } catch { return d; } },
    set(k, v) { try { localStorage.setItem('dict_' + k, JSON.stringify(v)); } catch {} }
  };

  const VERSION_ORDER = ['rjxmbb', 'wyb', 'njylb', 'hjnjb', 'rakpb', 'lkbwsz', 'jjb', 'bsdb', 'yjhwb'];
  const BOOK_ORDER = ['liushang', 'liuxia', 'qishang', 'qixia', 'bashang', 'baxia', 'jiushang', 'jiuxia', 'jiuquan'];
  const state = {
    view: 'setup',
    version: 'rjxmbb',
    book: 'qishang',
    selectedUnits: new Set(),
    picked: new Set(),          // 手动勾选的词 ID（若非空则优先于单元）
    pasteWords: [],             // 本次粘贴的临时词
    mode: 'en',                 // en: 听中文写英文; zh: 听英文写中文
    settings: Object.assign({
      autoPlay: true, shuffle: false, skipMastered: false, skipNames: true,
      showPh: true, autoNext: true, gap: 1.2, repeat: 2, paperMode: false, wordGap: 4
    }, LS.get('settings', {})),
    mastered: new Set(LS.get('mastered', [])),
    wrong: new Set(LS.get('wrong', [])),
    custom: LS.get('custom', []),
    queue: [], idx: 0, results: [], startTime: 0,
    playToken: 0, autoNextTimer: null, audioEl: null,
    paperMode: false, paperPaused: false, paperCountdownTimer: null, paperMarked: new Map(),
    paperRevealOn: false, quizTitle: ''
  };

  const wid = w => (w.custom ? 'C:' : '') + w.en.trim().toLowerCase() + '|' + w.cn.trim();
  const allWordsFlat = () => BOOKS.flatMap(b => b.units.flatMap(u => u.words));
  const WORD_MAP = new Map();
  for (const b of BOOKS) for (const u of b.units) for (const w of u.words) {
    w._path = u.title; w._book = b.label;
    WORD_MAP.set(wid(w), w);
  }
  const ALL_IDS = new Set(WORD_MAP.keys());
  const wordById = id => {
    if (id.startsWith('C:')) return state.custom.find(w => wid(w) === id) || null;
    return WORD_MAP.get(id) || null;
  };
  const currentBook = () => BOOKS.find(b => b.version === state.version && b.book === state.book) || BOOKS[0];
  const versions = () => [...new Map(BOOKS.map(b => [b.version, { version: b.version, name: b.versionName, note: b.versionNote }])).values()]
    .sort((a, b) => VERSION_ORDER.indexOf(a.version) - VERSION_ORDER.indexOf(b.version));
  const booksOf = v => BOOKS.filter(b => b.version === v).sort((a, b) => BOOK_ORDER.indexOf(a.book) - BOOK_ORDER.indexOf(b.book));
  const toast = msg => {
    const el = $('#toast'); el.textContent = msg; el.classList.add('show');
    clearTimeout(toast._t); toast._t = setTimeout(() => el.classList.remove('show'), 1800);
  };
  const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

  /* ---------- 音频 ---------- */
  function browserSpeak(text, lang) {
    if (!('speechSynthesis' in window)) { toast('当前设备不支持语音合成'); return; }
    window.speechSynthesis.cancel();
    const u = new SpeechSynthesisUtterance(text);
    u.lang = lang === 'en' ? 'en-US' : 'zh-CN';
    u.rate = lang === 'en' ? 0.82 : 0.88;
    window.speechSynthesis.speak(u);
  }
  function playWord(w, kind) {
    if (!w) return;
    const text = kind === 'en' ? w.en : (w.prompt || w.cn);
    const hash = kind === 'en' ? w.ae : w.az;
    if (w.custom || !hash) { browserSpeak(text, kind); return; }
    if (state.audioEl) { state.audioEl.pause(); state.audioEl = null; }
    if ('speechSynthesis' in window) window.speechSynthesis.cancel();
    const a = new Audio(`audio/${kind}/${hash}.mp3`);
    state.audioEl = a;
    a.play().catch(() => browserSpeak(text, kind));
  }
  function stopAudio() {
    state.playToken++;
    if (state.audioEl) { state.audioEl.pause(); state.audioEl = null; }
    if ('speechSynthesis' in window) window.speechSynthesis.cancel();
  }
  function sleep(ms) { return new Promise(r => setTimeout(r, ms)); }
  async function playQuestion(w) {
    const token = ++state.playToken;
    const kind = state.mode === 'en' ? 'zh' : 'en';
    const n = state.settings.repeat;
    for (let i = 0; i < n; i++) {
      if (token !== state.playToken) return false;
      playWord(w, kind);
      // wait for audio end or max 4s
      const a = state.audioEl;
      if (a) await Promise.race([new Promise(r => { a.onended = r; a.onerror = r; }), sleep(4000)]);
      else await sleep(1200);
      if (i < n - 1 && state.settings.gap > 0) await sleep(state.settings.gap * 500);
    }
    return token === state.playToken;
  }

  /* ---------- 判分 ---------- */
  const normEn = s => String(s).toLowerCase().replace(/[’‘`]/g, "'").replace(/[.,!?;:"“”()（）]/g, '').replace(/\s+/g, ' ').trim();
  const cnTerms = cn => {
    const s = String(cn).replace(/[（(][^）)]*[）)]/g, '');
    return s.split(/[；;，,、。/｜|]/).map(x => x.replace(/^(?:n|v|vt|vi|adj|adv|prep|pron|conj|num|art|int|aux|phrase|phr|det|excl|linking v|ordinal num)\s*\.\s*/i, '').trim())
      .filter(x => x.length >= 1 && !/^[a-z.\s&/]+$/i.test(x));
  };
  function judge(input, w) {
    const a = input.trim();
    if (!a) return false;
    if (state.mode === 'en') {
      const got = normEn(a), want = normEn(w.en).replace(/\.{3}|…/g, ' ').replace(/\s+/g, ' ').trim();
      return got === want || got === normEn(w.en);
    }
    const terms = cnTerms(w.cn);
    const g = a.replace(/\s+/g, '');
    return terms.some(t => {
      const x = t.replace(/\s+/g, '');
      return g === x || (g.length >= 2 && x.includes(g)) || (x.length >= 2 && g.includes(x));
    });
  }

  /* ---------- 视图切换 ---------- */
  function showView(v) {
    if (state.view === 'quiz' && v !== 'quiz') stopPaperLoop();
    state.view = v;
    $$('.tab').forEach(t => t.classList.toggle('active', t.dataset.view === v));
    $$('.view').forEach(s => s.classList.toggle('active', s.id === 'view-' + v));
    if (v === 'library') renderLibrary();
    if (v === 'wrong') renderWrong();
    if (v === 'print') renderPrint();
    if (v === 'more') renderMore();
    window.scrollTo({ top: 0 });
  }

  /* ---------- 设置页渲染 ---------- */
  function renderHero() {
    const total = allWordsFlat().length;
    const uTotal = BOOKS.reduce((s, b) => s + b.unitCount, 0);
    $('#heroStats').innerHTML = `<span><b>${versions().length}</b>套教材</span><span><b>${BOOKS.length}</b>册</span><span><b>${uTotal}</b>单元</span><span><b>${total}</b>词条</span>`;
    const mCnt = [...state.mastered].filter(id => ALL_IDS.has(id)).length;
    const pct = Math.round(mCnt / Math.max(ALL_IDS.size, 1) * 100);
    $('#masteredPct').textContent = pct + '%';
    $('#masteredRing').style.setProperty('--pct', pct + '%');
    $('#wrongCount').textContent = state.wrong.size;
    $('#customCount').textContent = state.custom.length;
  }
  function renderVersions() {
    $('#versionPills').innerHTML = versions().map(v =>
      `<button class="pill ${v.version === state.version ? 'active' : ''}" data-v="${v.version}" title="${esc(v.note)}">${esc(v.name)}</button>`).join('');
    $$('#versionPills .pill').forEach(b => b.onclick = () => {
      state.version = b.dataset.v;
      const bs = booksOf(state.version);
      state.book = bs[0]?.book || '';
      state.selectedUnits = new Set((currentBook()?.units || []).map(u => u.key));
      state.picked.clear();
      persistSelection(); renderSetup();
    });
  }
  function renderBooks() {
    const bs = booksOf(state.version);
    if (!bs.some(b => b.book === state.book)) state.book = bs[0]?.book || '';
    $('#bookLabel').textContent = currentBook()?.versionNote || '';
    $('#bookPills').innerHTML = bs.map(b =>
      `<button class="pill ${b.book === state.book ? 'active' : ''}" data-b="${b.book}">${esc(b.bookName)} <span style="opacity:.6">${b.wordCount}</span></button>`).join('');
    $$('#bookPills .pill').forEach(b => b.onclick = () => {
      state.book = b.dataset.b;
      state.selectedUnits = new Set((currentBook()?.units || []).map(u => u.key));
      state.picked.clear();
      persistSelection(); renderSetup();
    });
  }
  function renderUnits() {
    const book = currentBook();
    if (!book) return;
    $('#unitGrid').innerHTML = book.units.map(u => {
      const sel = state.selectedUnits.has(u.key);
      const done = u.words.filter(w => state.mastered.has(wid(w))).length;
      return `<button class="unit-item ${sel ? 'selected' : ''}" data-u="${esc(u.key)}" title="${esc(u.title)}">
        <span class="u-name">${esc(u.title)}</span>
        <span class="u-cnt">${done ? done + '/' : ''}${u.count}词</span></button>`;
    }).join('');
    $$('#unitGrid .unit-item').forEach(b => b.onclick = () => {
      const k = b.dataset.u;
      state.selectedUnits.has(k) ? state.selectedUnits.delete(k) : state.selectedUnits.add(k);
      persistSelection(); renderUnits(); renderPickList(); renderStartBar();
    });
    $('#unitSummary').textContent = `已选 ${state.selectedUnits.size} / ${book.units.length} 单元`;
  }
  function renderPickList() {
    const book = currentBook();
    const q = ($('#pickSearch').value || '').trim().toLowerCase();
    const units = book.units.filter(u => state.selectedUnits.has(u.key));
    const words = [];
    const seen = new Set();
    for (const u of units) for (const w of u.words) {
      const id = wid(w); if (seen.has(id)) continue; seen.add(id);
      if (q && !w.en.toLowerCase().includes(q) && !w.cn.includes(q)) continue;
      words.push(w);
    }
    $('#pickList').innerHTML = words.slice(0, 300).map(w => {
      const id = wid(w), ck = state.picked.has(id);
      return `<label class="pick-row"><input type="checkbox" data-pick="${esc(id)}" ${ck ? 'checked' : ''}>
        <span class="pick-en">${esc(w.en)}</span><span class="pick-cn">${esc(w.cn)}</span>
        <button type="button" class="pick-audio" data-playen="${esc(id)}">▶</button></label>`;
    }).join('') || '<div class="hint" style="padding:10px">没有匹配的单词</div>';
    $$('#pickList input[data-pick]').forEach(c => c.onchange = () => {
      c.checked ? state.picked.add(c.dataset.pick) : state.picked.delete(c.dataset.pick);
      persistSelection(); renderStartBar(); $('#pickSummary').textContent = `已手动勾选 ${state.picked.size} 个单词`;
    });
    $$('#pickList [data-playen]').forEach(b => b.onclick = () => {
      const w = wordById(b.dataset.playen); if (w) playWord(w, 'en');
    });
    $('#pickSummary').textContent = state.picked.size ? `已手动勾选 ${state.picked.size} 个单词（听写仅使用勾选词）` : '未手动勾选时，默认听写上方所选单元的全部单词';
  }
  function renderCustomList() {
    const box = $('#customListView');
    if (!state.custom.length) { box.innerHTML = '<div class="hint">还没有保存的自定义单词，可在「粘贴自定义词表」中保存。</div>'; return; }
    box.innerHTML = state.custom.map((w, i) => `<div class="lib-row">
      <span class="lib-en">${esc(w.en)}</span><span class="lib-cn">${esc(w.cn)}</span>
      <button class="mini-btn" data-cp="${i}">▶</button><button class="mini-btn danger" data-cd="${i}">删除</button></div>`).join('');
    $$('[data-cp]', box).forEach(b => b.onclick = () => playWord(state.custom[+b.dataset.cp], 'en'));
    $$('[data-cd]', box).forEach(b => b.onclick = () => {
      state.custom.splice(+b.dataset.cd, 1); LS.set('custom', state.custom);
      renderCustomList(); renderHero(); toast('已删除');
    });
  }
  function collectWords(opts = {}) {
    const book = currentBook();
    const ignoreMastered = opts.skipMastered ?? state.settings.skipMastered;
    let list = [];
    if (opts.customOnly) list = state.custom.map(w => ({ ...w, custom: true }));
    else if (opts.wrongOnly) list = [...state.wrong].map(wordById).filter(Boolean);
    else if (state.pasteWords.length && !opts.ignorePicked) list = state.pasteWords.map(w => ({ ...w, custom: true }));
    else if (state.picked.size && !opts.ignorePicked) list = [...state.picked].map(wordById).filter(Boolean);
    else {
      const seen = new Set();
      for (const u of book.units) if (state.selectedUnits.has(u.key))
        for (const w of u.words) { const id = wid(w); if (!seen.has(id)) { seen.add(id); list.push(w); } }
    }
    if (opts.unitKeys) {
      const set = new Set(opts.unitKeys);
      list = list.filter(w => w._unitKey && set.has(w._unitKey));
    }
    if (ignoreMastered) list = list.filter(w => !state.mastered.has(wid(w)));
    if ((opts.skipNames ?? state.settings.skipNames) && !opts.wrongOnly) list = list.filter(w => !w.name);
    if (state.settings.shuffle) {
      for (let i = list.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [list[i], list[j]] = [list[j], list[i]]; }
    }
    return list;
  }
  function renderStartBar() {
    const list = collectWords();
    $('#startCount').textContent = list.length;
    const u = currentBook();
    $('#startDesc').textContent = `${u?.label || ''} · 已选 ${state.selectedUnits.size} 个单元${state.picked.size ? ` · 手动勾选 ${state.picked.size} 词` : ''}${state.pasteWords.length ? ` · 临时自定义 ${state.pasteWords.length} 词` : ''}`;
  }
  function renderSetup() {
    renderHero(); renderVersions(); renderBooks(); renderUnits(); renderPickList(); renderCustomList(); renderStartBar();
    const s = state.settings;
    $('#optAutoPlay').checked = s.autoPlay; $('#optShuffle').checked = s.shuffle;
    $('#optSkipMastered').checked = s.skipMastered; $('#optSkipNames').checked = s.skipNames;
    $('#optShowPh').checked = s.showPh; $('#optAutoNext').checked = s.autoNext;
    $('#optGap').value = s.gap; $('#gapVal').textContent = s.gap + 's';
    $('#optRepeat').value = s.repeat; $('#repeatVal').textContent = s.repeat + ' 次';
    $('#optPaperMode').checked = s.paperMode;
    $('#optWordGap').value = s.wordGap; $('#wordGapVal').textContent = s.wordGap > 0 ? s.wordGap + 's' : '手动';
    $$('.mode-card').forEach(c => c.classList.toggle('active', c.dataset.mode === state.mode));
  }
  function persistSelection() {
    LS.set('selection', { version: state.version, book: state.book, units: [...state.selectedUnits], picked: [...state.picked] });
  }

  /* ---------- 听写流程 ---------- */
  function startQuiz(list, title = '') {
    if (!list.length) { toast('没有可听写的单词，请检查筛选条件'); return; }
    stopPaperLoop(); clearTimeout(state.autoNextTimer);
    state.queue = list; state.idx = 0; state.results = [];
    state.paperMarked = new Map(); state.paperPaused = false; state.paperRevealOn = false;
    state.startTime = Date.now(); state.quizTitle = title;
    state.paperMode = !!state.settings.paperMode;
    showView('quiz'); renderQuestion();
  }
  function renderQuestion() {
    const w = state.queue[state.idx];
    const total = state.queue.length;
    $('#quizIdx').textContent = `${state.idx + 1} / ${total}`;
    $('#quizProgressFill').style.width = (state.idx / total * 100) + '%';
    $('#quizModeChip').textContent = (state.paperMode ? '✍️ 纸笔听写 · ' : '') + (state.mode === 'en' ? '听中文 · 写英文' : '听英文 · 写中文');
    $('#quizUnitChip').textContent = state.quizTitle || (currentBook()?.label || '自定义');
    $('#quizHintChip').textContent = w.custom ? '自定义词' : '';
    $('#quizPrompt').textContent = state.mode === 'en' ? '🔊 听中文，写出英文' : '🔊 听英文，写出中文';
    $('#feedback').hidden = true;

    if (state.paperMode) {
      $('#quizScore').textContent = `单词间停顿 ${state.settings.wordGap > 0 ? state.settings.wordGap + 's' : '手动'}`;
      $('#quizSubhint').textContent = '在纸上写下答案，播完自动进入下一词';
      $('#typingArea').hidden = true;
      $('#quizActions').hidden = true;
      $('#paperControls').hidden = false;
      $('#btnPaperPause').textContent = '⏸ 暂停';
      $('#shortcutHint').textContent = '快捷键：空格 暂停/继续 · → 下一词 · Esc 返回';
      runPaperStep();
      return;
    }
    const ok = state.results.filter(r => r.correct).length, bad = state.results.filter(r => !r.correct && !r.skipped).length;
    $('#quizScore').textContent = `✓ ${ok} · ✗ ${bad}`;
    $('#quizSubhint').textContent = state.mode === 'en'
      ? `共 ${w.en.split(/\s+/).length} 个单词 · 首字母 ${w.en[0] || ''}`
      : `听英文发音，写出对应中文释义`;
    $('#answerInput').value = '';
    $('#answerInput').placeholder = state.mode === 'en' ? '输入英文单词…' : '输入中文释义…';
    $('#typingArea').hidden = false;
    $('#quizActions').hidden = false;
    $('#paperControls').hidden = true;
    $('#shortcutHint').textContent = '快捷键：空格 重播 · Enter 提交 · → 下一题';
    setTimeout(() => $('#answerInput').focus(), 60);
    if (state.settings.autoPlay) playQuestion(w);
  }

  /* ---------- 纸笔模式：只播放，不提交 ---------- */
  function clearPaperTimers() {
    clearInterval(state.paperCountdownTimer); state.paperCountdownTimer = null;
  }
  function stopPaperLoop() {
    clearPaperTimers(); stopAudio(); state.paperPaused = false;
  }
  function startPaperCountdown() {
    const gap = state.settings.wordGap;
    if (gap <= 0) { $('#paperCountdown').textContent = '本词播完 · 点「下一词」继续'; return; }
    let left = gap, step = 0.2;
    $('#paperCountdown').textContent = `${left.toFixed(1)}s 后播放下一词…`;
    state.paperCountdownTimer = setInterval(() => {
      left -= step;
      if (left <= 0) { clearPaperTimers(); paperNext(true); }
      else $('#paperCountdown').textContent = `${left.toFixed(1)}s 后播放下一词…`;
    }, step * 1000);
  }
  async function runPaperStep() {
    clearPaperTimers();
    const idx = state.idx, w = state.queue[idx];
    if (!w) return;
    $('#paperCountdown').textContent = '正在播放…';
    renderPaperReveal();
    const ok = await playQuestion(w);
    if (!ok || state.view !== 'quiz' || !state.paperMode || idx !== state.idx || state.paperPaused) return;
    startPaperCountdown();
  }
  function paperNext() {
    if (state.idx < state.queue.length - 1) {
      stopAudio(); clearPaperTimers(); state.idx++; renderQuestion();
    } else finishPaper();
  }
  function paperPrev() {
    if (state.idx > 0) { stopAudio(); clearPaperTimers(); state.idx--; renderQuestion(); }
    else toast('已经是第一词');
  }
  function togglePaperPause() {
    if (state.paperPaused) {
      state.paperPaused = false; $('#btnPaperPause').textContent = '⏸ 暂停'; runPaperStep();
    } else {
      state.paperPaused = true; clearPaperTimers(); stopAudio();
      $('#btnPaperPause').textContent = '▶ 继续'; $('#paperCountdown').textContent = '已暂停';
    }
  }
  function renderPaperReveal() {
    const w = state.queue[state.idx];
    const box = $('#paperReveal');
    if (!w) { box.hidden = true; return; }
    box.innerHTML = `<div class="pr-en">${esc(w.en)}${state.settings.showPh && w.ph ? `<span class="pr-ph">/${esc(w.ph)}/</span>` : ''}</div>
      <div class="pr-cn">${esc(w.cn)}</div>`;
    // 显示答案是一次性开关，切词后保持显示并自动更新为当前词
    box.hidden = !state.paperRevealOn;
    $('#btnPaperReveal').textContent = state.paperRevealOn ? '🙈 隐藏答案' : '👁 显示答案';
  }
  function revealPaperAnswer() {
    state.paperRevealOn = !state.paperRevealOn;
    renderPaperReveal();
  }
  function finishPaper() {
    stopPaperLoop();
    const list = state.queue;
    const secs = Math.max(1, Math.round((Date.now() - state.startTime) / 1000));
    const okCnt = [...state.paperMarked.values()].filter(Boolean).length;
    const badCnt = [...state.paperMarked.values()].filter(v => v === false).length;
    $('#resTotal').textContent = list.length; $('#resTotalLabel').textContent = '总词数';
    $('#resCorrect').textContent = okCnt; $('#resCorrectLabel').textContent = '已标会';
    $('#resRate').textContent = (okCnt + badCnt) ? Math.round(okCnt / (okCnt + badCnt) * 100) + '%' : '—';
    $('#resRateLabel').textContent = '核对正确率';
    $('#resTime').textContent = secs < 60 ? secs + 's' : Math.floor(secs / 60) + 'm' + (secs % 60) + 's';
    $('#resultEmoji').textContent = '📝';
    $('#resultTitle').textContent = '纸笔听写完成 · 逐词核对';
    $('#resultLists').innerHTML = `<div class="paper-review">
      <div class="pr-head"><b>逐词核对（点「✓ 会」或「✗ 错」自动更新已掌握与错词本）</b>
      <span class="hint" id="prStat">已标会 ${okCnt} · 已标错 ${badCnt}</span></div>
      ${list.map((w, i) => {
        const id = wid(w), m = state.paperMarked.get(id);
        return `<div class="pr-row" data-id="${esc(id)}">
          <span class="hint">${i + 1}.</span><span class="pr-w">${esc(w.en)}</span>
          ${state.settings.showPh && w.ph ? `<span class="hint">/${esc(w.ph)}/</span>` : ''}
          <span class="pr-m">${esc(w.cn)}</span>
          <button class="mini-btn" data-prplay="1">▶</button>
          <button class="mini-btn ${m === true ? 'ok' : ''}" data-prmark="1">✓ 会</button>
          <button class="mini-btn ${m === false ? 'bad' : ''}" data-prmark="0">✗ 错</button>
        </div>`;
      }).join('')}
    </div>`;
    $$('#resultLists [data-prplay]').forEach(b => b.onclick = () => playWord(wordById(b.closest('.pr-row').dataset.id), 'en'));
    $$('#resultLists .pr-row').forEach(row => $$('[data-prmark]', row).forEach(b => b.onclick = () => {
      const id = row.dataset.id, ok = b.dataset.prmark === '1';
      state.paperMarked.set(id, ok);
      if (ok) { state.mastered.add(id); state.wrong.delete(id); }
      else { state.wrong.add(id); state.mastered.delete(id); }
      LS.set('mastered', [...state.mastered]); LS.set('wrong', [...state.wrong]);
      const r = state.results.find(x => wid(x.w) === id); if (r) r.correct = ok;
      $$('[data-prmark]', row).forEach(x => x.className = 'mini-btn' + (x.dataset.prmark === (ok ? '1' : '0') ? (ok ? ' ok' : ' bad') : ''));
      const a = [...state.paperMarked.values()].filter(Boolean).length;
      const d = [...state.paperMarked.values()].filter(v => v === false).length;
      $('#resCorrect').textContent = a;
      $('#resRate').textContent = (a + d) ? Math.round(a / (a + d) * 100) + '%' : '—';
      $('#prStat').textContent = `已标会 ${a} · 已标错 ${d}`;
      renderHero();
    }));
    state.results = list.map(w => ({ w, correct: state.paperMarked.get(wid(w)) !== false, skipped: false }));
    const hist = LS.get('history', []); hist.unshift({ date: new Date().toISOString().slice(0, 16), total: list.length, ok: okCnt, rate: okCnt + badCnt ? Math.round(okCnt / (okCnt + badCnt) * 100) : 0, paper: true });
    LS.set('history', hist.slice(0, 30));
    showView('result');
  }
  function submitAnswer() {
    const w = state.queue[state.idx];
    if (!w || !$('#feedback').hidden) return;
    stopAudio(); clearTimeout(state.autoNextTimer);
    const val = $('#answerInput').value;
    const ok = judge(val, w);
    const id = wid(w);
    if (ok) state.wrong.delete(id);
    else state.wrong.add(id);
    LS.set('mastered', [...state.mastered]); LS.set('wrong', [...state.wrong]);
    const res = { w, correct: ok, skipped: false, input: val };
    state.results[state.idx] = res;
    const fb = $('#feedback');
    fb.hidden = false; fb.className = 'feedback ' + (ok ? 'ok' : 'bad');
    $('#fbBadge').textContent = ok ? '✓ 正确' : '✗ 不正确';
    $('#fbAnswer').textContent = state.mode === 'en' ? w.en : (w.prompt || w.cn);
    let detail = state.mode === 'en' ? w.cn : w.en;
    if (state.settings.showPh && w.ph) detail += '  /' + w.ph + '/';
    $('#fbDetail').textContent = detail;
    const starBtn = $('#btnFbMaster');
    starBtn.textContent = state.mastered.has(id) ? '★ 已标记已会' : '☆ 标记已会';
    starBtn.classList.toggle('on', state.mastered.has(id));
    if (state.settings.autoNext) state.autoNextTimer = setTimeout(nextQuestion, ok ? 1200 : 2200);
    renderHero();
  }
  function nextQuestion() {
    clearTimeout(state.autoNextTimer); stopAudio();
    if (state.idx < state.queue.length - 1) { state.idx++; renderQuestion(); }
    else finishQuiz();
  }
  function prevQuestion() {
    if (state.idx > 0) { clearTimeout(state.autoNextTimer); stopAudio(); state.idx--; renderQuestion(); }
    else toast('已经是第一题');
  }
  function finishQuiz() {
    if (state.paperMode) { finishPaper(); return; }
    stopAudio(); clearTimeout(state.autoNextTimer);
    const done = state.results.filter(Boolean);
    const ok = done.filter(r => r.correct).length;
    const bad = done.filter(r => !r.correct && !r.skipped);
    const secs = Math.max(1, Math.round((Date.now() - state.startTime) / 1000));
    const rate = done.length ? Math.round(ok / done.length * 100) : 0;
    $('#resTotalLabel').textContent = '总题数'; $('#resCorrectLabel').textContent = '答对'; $('#resRateLabel').textContent = '正确率';
    $('#resTotal').textContent = done.length; $('#resCorrect').textContent = ok;
    $('#resRate').textContent = rate + '%'; $('#resTime').textContent = secs < 60 ? secs + 's' : Math.floor(secs / 60) + 'm' + (secs % 60) + 's';
    $('#resultEmoji').textContent = rate >= 90 ? '🎉' : rate >= 60 ? '👍' : '💪';
    $('#resultTitle').textContent = rate >= 90 ? '太棒了，几乎全对！' : rate >= 60 ? '不错，继续巩固～' : '错词已收进错词本，再练一遍';
    $('#resultLists').innerHTML = `<div class="word-list-grid">
      <div class="word-list-box"><h3 style="color:var(--bad)">✗ 错题 (${bad.length})</h3>${bad.map(r => wordLine(r.w)).join('') || '<div class="hint">无</div>'}</div>
      <div class="word-list-box"><h3 style="color:var(--ok)">✓ 答对 (${ok})</h3>${done.filter(r => r.correct).map(r => wordLine(r.w)).join('') || '<div class="hint">无</div>'}</div>
    </div>`;
    $$('#resultLists [data-playen]').forEach(b => b.onclick = () => playWord(wordById(b.dataset.playen), 'en'));
    const hist = LS.get('history', []); hist.unshift({ date: new Date().toISOString().slice(0, 16), total: done.length, ok, rate });
    LS.set('history', hist.slice(0, 30));
    showView('result');
  }
  function wordLine(w) {
    return `<div class="wl-item"><span class="w">${esc(w.en)}</span><span class="m">${esc(w.cn)}</span>
      <button class="mini-btn" data-playen="${esc(wid(w))}">▶</button></div>`;
  }

  /* ---------- 词库管理 / 错词本 ---------- */
  function renderLibrary() {
    const vs = versions(), vSel = $('#libVersion');
    if (!vSel.options.length) vSel.innerHTML = vs.map(v => `<option value="${v.version}">${esc(v.name)}</option>`).join('');
    if (![...vSel.options].some(o => o.value === state.version)) vSel.value = state.version;
    const bs = booksOf(vSel.value || state.version);
    $('#libBook').innerHTML = bs.map(b => `<option value="${b.book}">${esc(b.bookName)}</option>`).join('');
    if ([...$('#libBook').options].some(o => o.value === state.book)) $('#libBook').value = state.book;
    const b = BOOKS.find(x => x.version === $('#libVersion').value && x.book === $('#libBook').value) || bs[0];
    const uSel = $('#libUnit');
    const prev = uSel.value;
    uSel.innerHTML = '<option value="">全部单元</option>' + (b?.units || []).map(u => `<option value="${esc(u.key)}">${esc(u.title)}</option>`).join('');
    if (prev && [...uSel.options].some(o => o.value === prev)) uSel.value = prev;
    const q = ($('#libSearch').value || '').trim().toLowerCase();
    const units = uSel.value ? (b?.units || []).filter(u => u.key === uSel.value) : (b?.units || []);
    let list = units.flatMap(u => u.words);
    if (q) list = list.filter(w => w.en.toLowerCase().includes(q) || w.cn.includes(q));
    $('#libInfo').textContent = `${b?.label || ''} · 共 ${list.length} 条${list.length > 200 ? '（仅显示前 200 条）' : ''}`;
    $('#libTable').innerHTML = list.slice(0, 200).map(w => libRow(w)).join('') || '<div class="hint" style="padding:14px">无匹配词条</div>';
    bindLibRows($('#libTable'));
  }
  function libRow(w, showPath = false) {
    const id = wid(w), m = state.mastered.has(id), bad = state.wrong.has(id);
    return `<div class="lib-row ${m ? 'mastered' : ''} ${bad ? 'wrong' : ''}">
      ${showPath ? `<span class="lib-path">${esc(w._path || '')}</span>` : ''}
      <span class="lib-en">${esc(w.en)}</span>
      <span class="lib-ph">${w.ph ? '/' + esc(w.ph) + '/' : ''}</span>
      <span class="lib-cn">${esc(w.cn)}</span>
      <button class="mini-btn" data-playen="${esc(id)}" title="英文发音">▶</button>
      ${w.az ? `<button class="mini-btn" data-playzh="${esc(id)}" title="中文发音">中</button>` : ''}
      <button class="mini-btn ${m ? 'active' : ''}" data-master="${esc(id)}" title="标记已会">${m ? '★' : '☆'}</button>
      <button class="mini-btn" data-wrong="${esc(id)}" title="加入/移出错词本">${bad ? '✗' : '+'}</button>
    </div>`;
  }
  function bindLibRows(box) {
    $$('[data-playen]', box).forEach(b => b.onclick = () => { const w = wordById(b.dataset.playen); if (w) playWord(w, 'en'); });
    $$('[data-playzh]', box).forEach(b => b.onclick = () => { const w = wordById(b.dataset.playzh); if (w) playWord(w, 'zh'); });
    $$('[data-master]', box).forEach(b => b.onclick = () => {
      const id = b.dataset.master;
      state.mastered.has(id) ? state.mastered.delete(id) : state.mastered.add(id);
      LS.set('mastered', [...state.mastered]); renderHero();
      b.closest('.view')?.id === 'view-wrong' ? renderWrong() : renderLibrary();
    });
    $$('[data-wrong]', box).forEach(b => b.onclick = () => {
      const id = b.dataset.wrong;
      state.wrong.has(id) ? state.wrong.delete(id) : state.wrong.add(id);
      LS.set('wrong', [...state.wrong]); renderHero();
      b.closest('.view')?.id === 'view-wrong' ? renderWrong() : renderLibrary();
    });
  }
  function renderWrong() {
    const q = ($('#wrongSearch').value || '').trim().toLowerCase();
    let list = [...state.wrong].map(wordById).filter(Boolean);
    if (q) list = list.filter(w => w.en.toLowerCase().includes(q) || w.cn.includes(q));
    $('#wrongTable').innerHTML = list.slice(0, 300).map(w => libRow(w, true)).join('') || '<div class="hint" style="padding:14px">错词本还是空的，去听写吧～</div>';
    bindLibRows($('#wrongTable'));
  }
  function csvOf(list) {
    const rows = [['英文', '音标', '中文', '教材单元']];
    for (const w of list) rows.push([w.en, w.ph || '', w.cn, w._path || '']);
    return '\uFEFF' + rows.map(r => r.map(x => '"' + String(x).replace(/"/g, '""') + '"').join(',')).join('\r\n');
  }
  function download(name, content, type = 'text/csv;charset=utf-8') {
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([content], { type }));
    a.download = name; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }

  /* ---------- 默写纸 ---------- */
  function renderPrint() {
    const list = collectWords({ skipMastered: $('#printExcludeMastered').checked, skipNames: false, ignorePicked: false });
    const mode = $('input[name=printMode]:checked').value;
    const ph = $('#printPh').checked, num = $('#printNum').checked;
    const perPage = 44, pages = Math.ceil(list.length / perPage) || 1;
    let html = '';
    for (let p = 0; p < pages; p++) {
      const part = list.slice(p * perPage, (p + 1) * perPage);
      const rows = part.map((w, i) => {
        const n = p * perPage + i + 1;
        const left = mode === 'en2zh'
          ? `<span class="pw">${num ? n + '.' : ''} ${esc(w.en)}</span>${ph && w.ph ? `<span class="pph">/${esc(w.ph)}/</span>` : ''}<span class="pline"></span>`
          : `<span class="pw" style="min-width:110px">${num ? n + '.' : ''} ${esc(w.prompt || w.cn)}</span><span class="pline"></span>`;
        return `<div class="print-row">${left}</div>`;
      }).join('');
      html += `<div class="sheet"><h2>${esc(currentBook()?.label || '')} · 单词默写纸</h2>
        <div class="sheet-sub">${mode === 'en2zh' ? '看英文写中文' : '看中文写英文'} · 姓名：____________ 日期：________ 得分：______ · 第 ${p + 1}/${pages} 页</div>
        <div class="print-cols">${rows}</div></div>`;
    }
    $('#printArea').innerHTML = html;
  }

  /* ---------- 更多 ---------- */
  function renderMore() {
    const total = allWordsFlat().length;
    const hist = LS.get('history', []);
    $('#moreStats').innerHTML = `<div><b>${total}</b><span>词库总词条</span></div>
      <div><b>${state.mastered.size}</b><span>已掌握标记</span></div>
      <div><b>${state.wrong.size}</b><span>错词本</span></div>
      <div><b>${state.custom.length}</b><span>自定义词</span></div>
      <div><b>${hist.length}</b><span>听写记录</span></div>
      <div><b>9</b><span>教材版本</span></div>`;
    $('#aboutText').innerHTML = `词库来源于公开教材词表站（2026 新版为主），按「版本 · 册次 · 单元」整理，共 ${versions().length} 套教材、${BOOKS.length} 册、${BOOKS.reduce((s, b) => s + b.unitCount, 0)} 个单元、${total} 条词条。<br>
      英文与中文提示音频由语音合成预生成并随页面打包，离线可直接播放；手动录入的自定义词使用设备自带语音朗读。<br>
      已掌握标记、错词本、自定义词单与设置均保存在本机浏览器，不会上传。不同版本/册次可能存在个别释义差异，可在「词库管理」中核对，并以学校纸质教材为准。`;
  }

  /* ---------- 事件绑定 ---------- */
  function bind() {
    $$('.tab').forEach(t => t.onclick = () => showView(t.dataset.view));
    $('#btnHome').onclick = () => showView('setup');
    $$('.mode-card').forEach(c => c.onclick = () => { state.mode = c.dataset.mode; renderSetup(); });
    ['optAutoPlay', 'optShuffle', 'optSkipMastered', 'optSkipNames', 'optShowPh', 'optAutoNext', 'optPaperMode'].forEach(id => {
      $('#' + id).onchange = e => {
        const key = id.slice(3).replace(/^./, m => m.toLowerCase());
        state.settings[key] = e.target.checked;
        LS.set('settings', state.settings); renderStartBar();
      };
    });
    $('#optWordGap').oninput = e => {
      state.settings.wordGap = +e.target.value;
      $('#wordGapVal').textContent = state.settings.wordGap > 0 ? state.settings.wordGap + 's' : '手动';
      LS.set('settings', state.settings);
    };
    $('#optGap').oninput = e => { state.settings.gap = +e.target.value; $('#gapVal').textContent = e.target.value + 's'; LS.set('settings', state.settings); };
    $('#optRepeat').oninput = e => { state.settings.repeat = +e.target.value; $('#repeatVal').textContent = e.target.value + ' 次'; LS.set('settings', state.settings); };
    $('#btnUnitAll').onclick = () => { state.selectedUnits = new Set(currentBook().units.map(u => u.key)); persistSelection(); renderUnits(); renderPickList(); renderStartBar(); };
    $('#btnUnitNone').onclick = () => { state.selectedUnits.clear(); persistSelection(); renderUnits(); renderPickList(); renderStartBar(); };
    $('#btnUnitMastered').onclick = () => {
      state.selectedUnits = new Set(currentBook().units.filter(u => u.words.some(w => !state.mastered.has(wid(w)))).map(u => u.key));
      persistSelection(); renderUnits(); renderPickList(); renderStartBar();
    };
    $('#pickSearch').oninput = renderPickList;
    $('#btnPickClear').onclick = () => { state.picked.clear(); state.pasteWords = []; persistSelection(); renderPickList(); renderStartBar(); };
    $$('.ctab').forEach(t => t.onclick = () => {
      $$('.ctab').forEach(x => x.classList.toggle('active', x === t));
      $$('.cpane').forEach(p => p.classList.toggle('active', p.id === 'cpane-' + t.dataset.ctab));
      if (t.dataset.ctab === 'list') renderCustomList();
    });
    const parsePaste = txt => txt.split(/\r?\n/).map(l => l.trim()).filter(Boolean).map(l => {
      let m = l.match(/^(.+?)\t+(.+)$/) || l.match(/^(.+?)\s*[,，]\s*(.+)$/) || l.match(/^(.+?)\s{2,}(.+)$/) || l.match(/^(\S+)\s+(.+)$/);
      if (!m) return null;
      const en = m[1].trim(), cn = m[2].trim();
      if (!/[A-Za-z]/.test(en) || !cn) return null;
      return { en, cn, prompt: cn.split(/[；;，,、]/)[0].slice(0, 14), ph: '', name: false, custom: true };
    }).filter(Boolean);
    $('#btnAddPaste').onclick = () => {
      state.pasteWords = parsePaste($('#pasteInput').value);
      state.picked.clear();
      $('#pasteMsg').textContent = `已加入 ${state.pasteWords.length} 个自定义词，点击「开始听写」即可（使用设备语音朗读）`;
      renderPickList(); renderStartBar(); toast(`已加入 ${state.pasteWords.length} 个自定义词`);
    };
    $('#btnSavePaste').onclick = () => {
      const ws = parsePaste($('#pasteInput').value);
      if (!ws.length) { toast('未识别到有效词条'); return; }
      const exist = new Set(state.custom.map(wid));
      let added = 0;
      for (const w of ws) if (!exist.has(wid(w))) { state.custom.push(w); exist.add(wid(w)); added++; }
      LS.set('custom', state.custom); renderCustomList(); renderHero(); toast(`已保存 ${added} 个词到自定义词单`);
    };
    $('#btnStart').onclick = () => startQuiz(collectWords());

    // quiz
    $('#btnQuit').onclick = () => { stopPaperLoop(); clearTimeout(state.autoNextTimer); showView('setup'); renderSetup(); };
    $('#btnQuizSettings').onclick = () => { stopPaperLoop(); clearTimeout(state.autoNextTimer); showView('setup'); toast('已返回设置，可调整参数后重新开始'); };
    $('#btnPlay').onclick = () => {
      clearTimeout(state.autoNextTimer);
      if (state.paperMode) { clearPaperTimers(); runPaperStep(); }
      else playQuestion(state.queue[state.idx]);
    };
    $('#answerForm').onsubmit = e => { e.preventDefault(); submitAnswer(); };
    $('#btnSubmit').onclick = submitAnswer;
    $('#btnPrev').onclick = prevQuestion;
    $('#btnNext').onclick = nextQuestion;
    $('#btnSkip').onclick = () => {
      clearTimeout(state.autoNextTimer); stopAudio();
      state.results[state.idx] = { w: state.queue[state.idx], correct: false, skipped: true, input: '' };
      nextQuestion();
    };
    $('#btnFbPlay').onclick = () => playWord(state.queue[state.idx], state.mode === 'en' ? 'en' : 'en');
    $('#btnFbMaster').onclick = () => {
      const id = wid(state.queue[state.idx]);
      state.mastered.has(id) ? state.mastered.delete(id) : state.mastered.add(id);
      LS.set('mastered', [...state.mastered]);
      const on = state.mastered.has(id);
      $('#btnFbMaster').textContent = on ? '★ 已标记已会' : '☆ 标记已会';
      $('#btnFbMaster').classList.toggle('on', on); renderHero();
    };
    // paper controls
    $('#btnPaperPause').onclick = togglePaperPause;
    $('#btnPaperReplay').onclick = () => { if (!state.paperPaused) runPaperStep(); else toast('已暂停，点「继续」后重播'); };
    $('#btnPaperReveal').onclick = revealPaperAnswer;
    $('#btnPaperPrev').onclick = paperPrev;
    $('#btnPaperNext').onclick = () => paperNext();
    $('#btnPaperFinish').onclick = finishPaper;

    document.addEventListener('keydown', e => {
      if (state.view !== 'quiz') return;
      if (state.paperMode) {
        if (e.key === 'ArrowRight') { e.preventDefault(); paperNext(); }
        if (e.key === 'ArrowLeft') { e.preventDefault(); paperPrev(); }
        if (e.code === 'Space') { e.preventDefault(); togglePaperPause(); }
        if (e.key === 'Escape') $('#btnQuit').click();
        return;
      }
      if (e.key === 'ArrowRight' && !$('#feedback').hidden) { e.preventDefault(); nextQuestion(); }
      if (e.code === 'Space' && document.activeElement !== $('#answerInput')) { e.preventDefault(); $('#btnPlay').click(); }
      if (e.key === 'Escape') $('#btnQuit').click();
    });

    // result
    $('#btnRetryWrong').onclick = () => {
      const bad = state.results.filter(r => r && !r.correct && !r.skipped).map(r => r.w);
      startQuiz(bad, '错词重听');
    };
    $('#btnRetryAll').onclick = () => startQuiz(state.queue, state.quizTitle);
    $('#btnBackSetup').onclick = () => { showView('setup'); renderSetup(); };

    // library
    $('#libVersion').onchange = () => { state.version = $('#libVersion').value; renderLibrary(); };
    $('#libBook').onchange = () => { state.book = $('#libBook').value; renderLibrary(); };
    $('#libUnit').onchange = renderLibrary;
    $('#libSearch').oninput = renderLibrary;
    $('#wrongSearch').oninput = renderWrong;
    $('#btnWrongQuiz').onclick = () => startQuiz([...state.wrong].map(wordById).filter(Boolean), '错词本');
    $('#btnWrongExport').onclick = () => {
      const list = [...state.wrong].map(wordById).filter(Boolean).map(w => ({ ...w, _path: (w._book || '') }));
      download('错词本.csv', csvOf(list));
    };
    $('#btnWrongClear').onclick = () => {
      if (confirm('确定清空错词本吗？')) { state.wrong.clear(); LS.set('wrong', []); renderWrong(); renderHero(); toast('已清空'); }
    };

    // print
    $$('input[name=printMode],#printPh,#printNum,#printExcludeMastered').forEach(el => el.onchange = renderPrint);
    $('#btnPrint').onclick = () => window.print();
    $('#btnExportCsv').onclick = () => download('单词表.csv', csvOf(collectWords({ skipNames: false })));

    // more
    $('#btnExportData').onclick = () => download('单词听写学习数据.json', JSON.stringify({
      mastered: [...state.mastered], wrong: [...state.wrong], custom: state.custom, settings: state.settings
    }, null, 2), 'application/json');
    $('#btnImportData').onclick = () => $('#fileImport').click();
    $('#fileImport').onchange = e => {
      const f = e.target.files[0]; if (!f) return;
      const fr = new FileReader();
      fr.onload = () => {
        try {
          const d = JSON.parse(fr.result);
          if (d.mastered) state.mastered = new Set(d.mastered);
          if (d.wrong) state.wrong = new Set(d.wrong);
          if (d.custom) state.custom = d.custom;
          if (d.settings) state.settings = Object.assign(state.settings, d.settings);
          LS.set('mastered', [...state.mastered]); LS.set('wrong', [...state.wrong]);
          LS.set('custom', state.custom); LS.set('settings', state.settings);
          renderSetup(); renderMore(); toast('导入成功');
        } catch { toast('文件格式不对'); }
      };
      fr.readAsText(f);
    };
    $('#btnResetMastered').onclick = () => {
      if (confirm('确定清空全部已掌握标记吗？')) { state.mastered.clear(); LS.set('mastered', []); renderSetup(); renderMore(); toast('已清空'); }
    };
  }

  /* ---------- 初始化 ---------- */
  function init() {
    const sel = LS.get('selection', {});
    if (sel.version && BOOKS.some(b => b.version === sel.version)) state.version = sel.version;
    if (sel.book && booksOf(state.version).some(b => b.book === sel.book)) state.book = sel.book;
    state.selectedUnits = new Set(sel.units && sel.units.length ? sel.units : (currentBook()?.units || []).map(u => u.key));
    state.picked = new Set(sel.picked || []);
    bind(); renderSetup();
  }
  init();
})();
