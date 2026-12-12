#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SPX 市场快照 —— 单文件、可本地独立运行、自动维护历史数据。

计算的内容（对应报告里的那段话）：
    SPX 收盘与涨跌、MA50/MA200 与偏离、RV5/10/21/42/63/126/252、
    VIX 收盘与 9D/3M/6M 期限结构、VIX 各窗口分位、CBOE iv30、
    RV21/VIX 及其全样本/条件分位、GEX（前月 / 前 45 天 / 全到期）与最重档位。

数据来源：
    1) CBOE 日线历史 CSV（SPX / VIX / VIX9D / VIX3M / VIX6M）
       https://cdn.cboe.com/api/global/us_indices/daily_prices/{SYM}_History.csv
    2) CBOE delayed quotes JSON（期权链：iv30 / gamma / OI）
       https://cdn.cboe.com/api/global/delayed_quotes/options/_SPX.json
       https://cdn.cboe.com/api/global/delayed_quotes/quotes/_VIX9D.json 等
       该接口有 Cloudflare 防护，直连失败时自动降级：
         a) 若本机装了 playwright -> 自动用真实浏览器取链；
         b) 否则提示你用 --chain 指定本地链文件（浏览器另存 JSON 即可）。

依赖：
    必需：无（只用 Python 标准库，Python 3.8+）
    可选：requests（更快/更稳）、playwright（取期权链时兜底）
        pip install requests
        pip install playwright && playwright install chromium

历史维护：
    每次运行都会
      · 把最新 CBOE 日线合并进本地 data/hist/*.csv（按日期去重、保留最新）
      · 把当天的快照写入 data/history/spx_snapshot.csv（按日期去重）
    所以第二天再跑，分位数 / 均线 / RV 会自动用上更长的样本。

用法：
    python3 spx_market_snapshot.py                 # 自动取数 + 计算 + 打印
    python3 spx_market_snapshot.py --json          # 额外输出 JSON
    python3 spx_market_snapshot.py --data-dir ./spxdata --chain ./spx_chain_fresh.json
    python3 spx_market_snapshot.py --no-fetch      # 只用本地历史重算（离线）
    python3 spx_market_snapshot.py --daily         # 加 cron：每个交易日收盘后跑
"""
import argparse
import asyncio
import csv
import datetime as dt
import json
import math
import os
import re
import statistics
import sys
import urllib.error
import urllib.request

UA = "Mozilla/5.0"
DAILY_BASE = "https://cdn.cboe.com/api/global/us_indices/daily_prices/%s_History.csv"
CHAIN_URLS = {
    "SPX": "https://cdn.cboe.com/api/global/delayed_quotes/options/_SPX.json",
    "VIX": "https://cdn.cboe.com/api/global/delayed_quotes/options/_VIX.json",
    "VIX9D": "https://cdn.cboe.com/api/global/delayed_quotes/quotes/_VIX9D.json",
    "VIX3M": "https://cdn.cboe.com/api/global/delayed_quotes/quotes/_VIX3M.json",
    "VIX6M": "https://cdn.cboe.com/api/global/delayed_quotes/quotes/_VIX6M.json",
}
CHAIN_SOURCE = {}   # url -> 来源标记（direct / playwright / file）
OPT_RE = re.compile(r"^(SPXW|SPXO|SPX)(\d{6})([CP])(\d{8})$")


# ----------------------------------------------------------------- 工具
def http_get(url, timeout=30, retries=2):
    """带重定向的 GET；失败返回 None（不抛异常）。"""
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers={
                "User-Agent": UA,
                "Accept": "*/*",
                "Accept-Language": "en-US,en;q=0.9",
            })
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as e:
            if attempt == retries:
                sys.stderr.write("  [warn] %s -> HTTP %s\n" % (url, e.code))
                return None
        except Exception as e:
            if attempt == retries:
                sys.stderr.write("  [warn] %s -> %s\n" % (url, e))
                return None
        dt_sleep = 1.5 * (attempt + 1)
        import time
        time.sleep(dt_sleep)
    return None


def parse_date(s):
    for fmt in ("%m/%d/%Y", "%Y-%m-%d"):
        try:
            return dt.datetime.strptime(s.strip(), fmt).date()
        except ValueError:
            continue
    return None


def read_csv_rows(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.reader(f))


def write_csv_rows(path, rows):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(rows)


# ----------------------------------------------------------------- 历史维护
def update_daily_hist(hist_dir, symbol):
    """下载 CBOE 日线并合并进本地历史（按日期去重，保留最新一次的值）。"""
    path = os.path.join(hist_dir, symbol + "_History.csv")
    local = read_csv_rows(path)
    head = local[0] if local else None
    body = {}
    for r in local[1:] if local else []:
        if len(r) >= 2:
            d = parse_date(r[0])
            if d:
                body[d] = r
    raw = http_get(DAILY_BASE % symbol)
    added = 0
    if raw:
        text = raw.decode("utf-8", "replace")
        rows = list(csv.reader(text.splitlines()))
        if rows:
            head = rows[0]
            for r in rows[1:]:
                if len(r) < 2:
                    continue
                d = parse_date(r[0])
                if not d:
                    continue
                if d not in body or body[d][1] != r[1]:
                    body[d] = r
                    added += 1
    if head is None:
        return {}
    out = [head] + [body[d] for d in sorted(body)]
    write_csv_rows(path, out)
    closes = {}
    for d, r in body.items():
        try:
            closes[d] = float(r[1]) if symbol == "SPX" else float(r[4])
        except (ValueError, IndexError):
            pass
    print("  [%s] 历史 %d 行（新增/更新 %d）" % (symbol, len(body), added))
    return closes


def load_local_daily(hist_dir, symbol):
    path = os.path.join(hist_dir, symbol + "_History.csv")
    closes = {}
    rows = read_csv_rows(path)
    for r in rows[1:] if rows else []:
        if len(r) < 2:
            continue
        d = parse_date(r[0])
        if not d:
            continue
        try:
            closes[d] = float(r[1]) if symbol == "SPX" else float(r[4])
        except (ValueError, IndexError):
            pass
    return closes


def append_snapshot(history_dir, row):
    path = os.path.join(history_dir, "spx_snapshot.csv")
    rows = read_csv_rows(path)
    if not rows:
        head = list(row.keys())
        rows = [head]
    else:
        head = rows[0]
        for k in row.keys():
            if k not in head:
                head.append(k)
    idx = {k: i for i, k in enumerate(head)}
    d = row.get("date")
    replaced = False
    # 旧文件的行可能比新列头短（新增过字段），统一补齐，避免下标越界
    for i in range(1, len(rows)):
        if len(rows[i]) < len(head):
            rows[i] = list(rows[i]) + [""] * (len(head) - len(rows[i]))
    for i, r in enumerate(rows[1:], start=1):
        if idx.get("date", -1) < len(r) and r[idx["date"]] == d:
            rows[i] = [str(row.get(k, r[idx[k]] if (k in idx and idx[k] < len(r)) else ""))
                       for k in head]
            replaced = True
            break
    if not replaced:
        rows.append([str(row.get(k, "")) for k in head])
    write_csv_rows(path, rows)
    print("  [history] 快照已%s %s -> %s" % ("更新" if replaced else "追加", d, path))


# ----------------------------------------------------------------- 浏览器兜底取链
# 直连 cdn.cboe.com 的 JSON 会被 Cloudflare 403，必须让 CBOE 页面自己发起 XHR，
# 再从响应里截获对应 JSON。
PAGE_TARGETS = {
    "options/_SPX.json": "https://www.cboe.com/delayed_quotes/spx/quote_table",
    "options/_VIX.json": "https://www.cboe.com/delayed_quotes/vix/quote_table",
    "quotes/_VIX9D.json": "https://www.cboe.com/us/indices/dashboard/vix9d/",
    "quotes/_VIX3M.json": "https://www.cboe.com/us/indices/dashboard/vix3m/",
    "quotes/_VIX6M.json": "https://www.cboe.com/us/indices/dashboard/vix6m/",
    "quotes/_VIX.json": "https://www.cboe.com/us/indices/dashboard/vix/",
}
BROWSER_UA = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
              "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36")


def playwright_fetch(url, timeout_ms=60000):
    """用真实浏览器打开 CBOE 报价页，拦截页面自身的 XHR 拿链 JSON。

    关键点：不能直接 goto 那个 JSON URL（会被 Cloudflare 拦），
    必须由 CBOE 页面自己发请求，我们在 response 事件里截获。
    """
    try:
        from playwright.async_api import async_playwright  # noqa
    except Exception:
        return None
    marker = None
    for m in PAGE_TARGETS:
        if m in url:
            marker = m
            break
    if marker is None:
        return None
    page_url = PAGE_TARGETS[marker]

    async def _run():
        async with async_playwright() as p:
            browser = await p.chromium.launch(
                args=["--disable-blink-features=AutomationControlled", "--no-sandbox"])
            ctx = await browser.new_context(
                user_agent=BROWSER_UA, viewport={"width": 1600, "height": 1200},
                locale="en-US")
            await ctx.add_init_script(
                "Object.defineProperty(navigator,'webdriver',{get:()=>undefined})")
            page = await ctx.new_page()
            hits = []

            async def on_resp(r):
                if marker in r.url and "json" in (r.headers or {}).get("content-type", ""):
                    try:
                        hits.append(await r.text())
                    except Exception:
                        pass

            page.on("response", on_resp)
            try:
                await page.goto(page_url, wait_until="domcontentloaded", timeout=timeout_ms)
            except Exception as e:
                sys.stderr.write("  [warn] playwright 导航失败: %s\n" % str(e)[:80])
            for _ in range(40):
                await page.wait_for_timeout(500)
                if hits:
                    break
            page.remove_listener("response", on_resp)
            await browser.close()
            return max(hits, key=len) if hits else None

    try:
        raw = asyncio.run(_run())
    except Exception as e:
        sys.stderr.write("  [warn] playwright 取链失败: %s\n" % str(e)[:120])
        return None
    if not raw:
        sys.stderr.write("  [warn] playwright 未捕获到 %s 的 XHR\n" % marker)
        return None
    try:
        return json.loads(raw)
    except Exception as e:
        sys.stderr.write("  [warn] playwright 取到的 JSON 解析失败: %s\n" % e)
        return None


# ----------------------------------------------------------------- 期权链
def fetch_chain(url, allow_browser=True):
    raw = http_get(url, timeout=30, retries=1)
    if raw:
        try:
            j = json.loads(raw.decode("utf-8", "replace"))
            CHAIN_SOURCE[url] = "direct"
            return j
        except Exception:
            pass
    # 降级 1：用 playwright 真实浏览器取（若已安装）
    if not allow_browser:
        return None
    j = playwright_fetch(url)
    CHAIN_SOURCE[url] = "playwright" if j else "fail"
    return j


def load_chain(path_or_url, allow_browser=True):
    if path_or_url and os.path.exists(path_or_url):
        CHAIN_SOURCE[path_or_url] = "file"
        return json.load(open(path_or_url, encoding="utf-8"))
    if path_or_url and path_or_url.startswith("http"):
        return fetch_chain(path_or_url, allow_browser=allow_browser)
    return None


# ----------------------------------------------------------------- 计算
def rolling_mean(xs, n):
    if len(xs) < n:
        return None
    return sum(xs[-n:]) / n


def rv_series(closes, n):
    """对数收益的样本标准差年化（与 pandas .std() 的 ddof=1 一致）。"""
    if len(closes) < n + 1:
        return None
    rets = [math.log(closes[i] / closes[i - 1]) for i in range(len(closes) - n, len(closes))]
    return statistics.stdev(rets) * math.sqrt(252) * 100


def pct_rank(series, value):
    if not series:
        return None
    return round(sum(1 for x in series if x <= value) / len(series) * 100, 1)


def gex_from_chain(chain):
    """按 skill 口径计算 GEX：net(strike) = k*(OI_call - OI_put)，k = 0.01*S^2*100*gamma，单位百万美元。"""
    d = chain.get("data", {})
    spot = float(d.get("close") or d.get("current_price") or 0)
    if not spot:
        return None
    trade = dt.date.fromisoformat(d["last_trade_time"][:10])
    per = {}   # (exp, prod, strike) -> [gamma_sum, n, oic, oip]
    for o in d.get("options", []):
        m = OPT_RE.match(o.get("option", ""))
        if not m:
            continue
        prod, ymd, cp, ks = m.groups()
        exp = dt.datetime.strptime(ymd, "%y%m%d").date()
        strike = int(ks) / 1000.0
        gam = o.get("gamma")
        if gam is None or gam <= 0:
            continue
        oi = o.get("open_interest") or 0
        key = (exp, prod, strike)
        slot = per.setdefault(key, [0.0, 0, 0, 0])
        slot[0] += float(gam)
        slot[1] += 1
        if cp == "C":
            slot[2] += oi
        else:
            slot[3] += oi
    gex = {}      # (exp, prod, strike) -> net (USD M)
    expiries = set()
    for (exp, prod, strike), (gsum, n, oic, oip) in per.items():
        gam = gsum / n
        k = 0.01 * spot ** 2 * 100 * gam
        gex[(exp, prod, strike)] = (k * oic - k * oip) / 1e6
        expiries.add(exp)
    # 前月：最近的 SPX 月度到期（dte >= 7）；全部到期：链里所有产品的到期日
    spx_exps = sorted({e for (e, pr) in {(k[0], k[1]) for k in gex} if pr == "SPX"
                       and (e - trade).days >= 7})
    all_exps = sorted(expiries)
    front = [e for e in all_exps if (e - trade).days <= 45]

    def walls(exps):
        # 与 skill 的 walls() 一致：只按到期日聚合，不区分产品（SPX/SPXW/SPXO 都计入）
        s = {}
        for (exp, prod, strike), net in gex.items():
            if exp in exps:
                s[strike] = s.get(strike, 0.0) + net
        return s

    def top_abs(s, n=5):
        items = sorted(s.items(), key=lambda kv: -abs(kv[1]))[:n]
        return [(int(k), round(v)) for k, v in items]

    w_dec = walls([spx_exps[0]]) if spx_exps else {}
    w_all = walls(all_exps)
    w_front = walls(front)
    return {
        "spot": round(spot, 2),
        "trade": str(trade),
        "iv30": d.get("iv30"),
        "gex_front_month_usd_M": round(sum(w_dec.values()), 0) if w_dec else None,
        "gex_front_weekly_usd_M": round(sum(w_front.values()), 0) if w_front else None,
        "gex_all_usd_M": round(sum(w_all.values()), 0) if w_all else None,
        "gex_all_top": top_abs(w_all, 5),
        "gex_front_month_top": top_abs(w_dec, 5),
        "expiries": [str(e) for e in spx_exps[:6]],
    }


def compute(spx_closes, vix_closes, chain_gex, term):
    """把所有指标算出来。spx_closes/vix_closes: {date: close}（已按日期升序）。"""
    days = sorted(d for d in spx_closes if d.weekday() < 5)
    spx = [spx_closes[d] for d in days]
    vix_map = vix_closes
    # 对齐 VIX
    vix_days = [d for d in days if d in vix_map]
    vix_vals = [vix_map[d] for d in vix_days]
    cur_spx = spx[-1]
    prev_spx = spx[-2] if len(spx) > 1 else None
    cur_vix = vix_vals[-1] if vix_vals else None

    rv = {}
    for n in (5, 10, 21, 42, 63, 126, 252):
        v = rv_series(spx, n)
        rv[n] = round(v, 2) if v is not None else None

    ma50 = rolling_mean(spx, 50)
    ma200 = rolling_mean(spx, 200)

    # RV21/VIX 全历史序列与分位
    ratios, ratios_cond = [], []
    for i in range(21, len(spx)):
        r = rv_series(spx[:i + 1], 21)
        d = days[i]
        v = vix_map.get(d)
        if r is None or v is None:
            continue
        ratio = r / v
        ratios.append(ratio)
        if r > 1.2 * v:
            ratios_cond.append(ratio)
    ratio_now = (rv[21] / cur_vix) if (rv[21] is not None and cur_vix) else None

    out = {
        "as_of": str(days[-1]),
        "spx_close": round(cur_spx, 2),
        "spx_chg_pts": round(cur_spx - prev_spx, 2) if prev_spx else None,
        "spx_chg_pct": round((cur_spx / prev_spx - 1) * 100, 2) if prev_spx else None,
        "ma50": round(ma50, 2) if ma50 else None,
        "ma50_pct": round((cur_spx / ma50 - 1) * 100, 2) if ma50 else None,
        "ma200": round(ma200, 2) if ma200 else None,
        "ma200_pct": round((cur_spx / ma200 - 1) * 100, 2) if ma200 else None,
        "realized_vol": {str(n): rv[n] for n in (5, 10, 21, 42, 63, 126, 252)},
        "vix_close": round(cur_vix, 2) if cur_vix else None,
        "vix_term": term,
        "vix_pct": {},
        "rv21_over_vix": round(ratio_now, 3) if ratio_now else None,
        "rv21_vix_pct_all": pct_rank(ratios, ratio_now) if ratio_now else None,
        "rv21_vix_pct_cond": pct_rank(ratios_cond, ratio_now) if ratio_now else None,
        "history_days": len(days),
    }
    for w in (21, 63, 252, 756, 1890):
        tail = vix_vals[-w:] if len(vix_vals) >= w else vix_vals
        out["vix_pct"]["pct_%dd" % w] = pct_rank(tail, cur_vix) if cur_vix else None
    if chain_gex:
        out.update({
            "iv30": chain_gex.get("iv30"),
            "gex_front_month_usd_M": chain_gex.get("gex_front_month_usd_M"),
            "gex_front_weekly_usd_M": chain_gex.get("gex_front_weekly_usd_M"),
            "gex_all_usd_M": chain_gex.get("gex_all_usd_M"),
            "gex_all_top": chain_gex.get("gex_all_top"),
            "chain_trade": chain_gex.get("trade"),
        })
    return out


# ----------------------------------------------------------------- 判断规则与建议
# 阈值全部可配：默认用内置值；若存在 spx_snapshot_rules.json 则读文件覆盖。
DEFAULT_THRESHOLDS = {
    "vix_abs_high": 20.0,
    "vix_abs_low": 15.0,
    "vix_pct252_high": 80.0,
    "vix_pct252_extreme": 90.0,
    "vix_pct252_low": 30.0,
    "rv21_vix_pct_high": 80.0,
    "rv21_vix_pct_low": 30.0,
    "term_slope_min": 0.5,
    "gex_negative_usd_M": -5000.0,
    "ma200_dev_down_pct": -2.0,
    "ma200_dev_up_pct": 2.0,
    "rv_short_long_ratio": 1.3,
}


def load_rules(data_dir, script_dir, explicit=None):
    """读取阈值配置：显式路径 > 数据目录 > 脚本同目录 > 内置默认值。"""
    cands = []
    if explicit:
        cands.append(explicit)
    cands.append(os.path.join(data_dir, "spx_snapshot_rules.json"))
    cands.append(os.path.join(script_dir, "spx_snapshot_rules.json"))
    th = dict(DEFAULT_THRESHOLDS)
    src = "内置默认值"
    disabled = []
    for c in cands:
        if c and os.path.exists(c):
            try:
                with open(c, encoding="utf-8") as f:
                    cfg = json.load(f)
            except Exception as e:
                sys.stderr.write("  [warn] 读配置 %s 失败: %s\n" % (c, e))
                continue
            for k, v in (cfg.get("thresholds") or {}).items():
                if k in th:
                    try:
                        th[k] = float(v)
                    except Exception:
                        pass
                else:
                    sys.stderr.write("  [warn] 未知阈值键: %s\n" % k)
            disabled = list(cfg.get("disabled_rules") or [])
            src = os.path.basename(c)
            break
    return th, disabled, src


def _fmt(x, nd=2):
    try:
        return ("%." + str(nd) + "f") % x
    except Exception:
        return "n/a"


def _label(score):
    if score >= 4:
        return "偏有利"
    if score >= 1:
        return "中性偏有利"
    if score > -1:
        return "中性"
    if score > -4:
        return "谨慎"
    return "明显不利"

def build_advice(m, th, disabled=None):
    """把指标翻译成「卖方 / 买方」的倾向判断。返回逐条理由 + 综合结论。"""
    disabled = set(disabled or [])
    t = m.get("vix_term") or {}
    vix = m.get("vix_close")
    p252 = (m.get("vix_pct") or {}).get("pct_252d")
    rv_ratio_pct = m.get("rv21_vix_pct_all")
    rv_ratio = m.get("rv21_over_vix")
    gex = m.get("gex_all_usd_M")
    v9, v3 = t.get("vix9d"), t.get("vix3m")
    rv = m.get("realized_vol") or {}
    rv21, rv252 = rv.get("21"), rv.get("252")
    ma200_pct = m.get("ma200_pct")

    slope = (v3 - v9) if (v3 is not None and v9 is not None) else None
    backwardation = (slope is not None and slope < 0)
    contango = (slope is not None and slope >= th["term_slope_min"])
    neg_gex = (gex is not None and gex <= th["gex_negative_usd_M"])

    out = {"seller": [], "buyer": [], "data_gaps": []}

    def add(side, mark, weight, title, detail):
        out[side].append({"mark": mark, "weight": weight, "title": title, "detail": detail})

    def on(rid):
        return rid not in disabled

    # ---------- 卖方（收权利金 / 卖波动率）
    if gex is None:
        out["data_gaps"].append("GEX（需要期权链）")
    elif on("S_gex") and neg_gex:
        add("seller", "利多", 2, "净负 gamma",
            "全到期 GEX %sB（≤ %sB 判为负 gamma）：做市商处于短 gamma 状态，"
            "标的跌得越急他们越要卖，波动被放大，波动率上行的空间大于下行。"
            % (_fmt(gex / 1000.0, 1), _fmt(th["gex_negative_usd_M"] / 1000.0, 1)))

    if rv_ratio_pct is None:
        out["data_gaps"].append("RV21/VIX 分位")
    elif on("S_rvpremium") and rv_ratio_pct >= th["rv21_vix_pct_high"]:
        add("seller", "利多", 2, "隐含波动相对已实现贵",
            "RV21/VIX %s（%s 分位 ≥ %s）：市场为波动率付的溢价显著高于实际发生的波动，"
            "收权利金的性价比高。"
            % (_fmt(rv_ratio, 3), _fmt(rv_ratio_pct, 1), _fmt(th["rv21_vix_pct_high"], 0)))
    elif on("S_rvpremium") and rv_ratio_pct <= th["rv21_vix_pct_low"]:
        add("seller", "利空", 2, "隐含波动相对已实现便宜",
            "RV21/VIX %s（%s 分位 ≤ %s）：收的权利金不足以覆盖真实波动，卖方赔率偏差。"
            % (_fmt(rv_ratio, 3), _fmt(rv_ratio_pct, 1), _fmt(th["rv21_vix_pct_low"], 0)))

    if p252 is not None and on("S_vixlevel") and p252 >= th["vix_pct252_high"]:
        add("seller", "利多", 1, "波动率水平偏高",
            "VIX 一年分位 %s%%（≥ %s%%）：权利金更厚，但已接近历史上偏贵的区间。"
            % (_fmt(p252, 1), _fmt(th["vix_pct252_high"], 0)))
    if p252 is not None and on("S_vixextreme") and p252 >= th["vix_pct252_extreme"]:
        add("seller", "风险", -1, "波动率分位极高，均值回归风险",
            "VIX 一年分位 %s%%（≥ %s%%）：价格随时可能快速回落，"
            "此时卖方头寸会先被波动率下跌所伤（vega 风险）。"
            % (_fmt(p252, 1), _fmt(th["vix_pct252_extreme"], 0)))

    if vix is not None and on("S_vixabs") and vix <= th["vix_abs_low"]:
        add("seller", "利空", 2, "波动率绝对水平低",
            "VIX %s（≤ %s）：收的权利金很薄，卖方性价比差。"
            % (_fmt(vix), _fmt(th["vix_abs_low"])))

    if backwardation and on("S_term"):
        add("seller", "利空", 2, "期限结构 backwardation",
            "9D %s 高于 3M %s：近月隐含波动高于远月，等于在恐慌定价最贵的时候卖近月，"
            "且近月最容易发生行权。" % (_fmt(v9), _fmt(v3)))
    elif contango and on("S_term"):
        add("seller", "利多", 1, "期限结构 contango 且有陡度",
            "3M %s 比 9D %s 高 %s 点（≥ %s）：卖近月还能赚到期限价差，这是卖方最舒服的结构。"
            % (_fmt(v3), _fmt(v9), _fmt(slope), _fmt(th["term_slope_min"])))

    if ma200_pct is not None and on("S_trend") and ma200_pct <= th["ma200_dev_down_pct"]:
        add("seller", "利多", 1, "指数在长期均线下方",
            "相对 MA200 偏离 %s%%（≤ %s%%）：下行趋势里 put 需求更旺，卖方有位置优势。"
            % (_fmt(ma200_pct), _fmt(th["ma200_dev_down_pct"])))

    if rv21 and rv252 and on("S_rvshort") and rv21 / rv252 >= th["rv_short_long_ratio"]:
        add("seller", "利多", 1, "短期实现波动远高于年度常态",
            "RV21 %s vs RV252 %s（比值 %s ≥ %s）：当前波动相对年内常态明显偏高，"
            "隐含波动有向现实收敛的空间。"
            % (_fmt(rv21), _fmt(rv252), _fmt(rv21 / rv252), _fmt(th["rv_short_long_ratio"])))

    if neg_gex and backwardation and on("X_gex_backwardation"):
        add("seller", "警示", -2, "负 GEX + backwardation 组合",
            "负 gamma 放大单边下跌，backwardation 说明市场已在为近期下跌付高价。"
            "两者叠加时下行为自我强化（做市商被迫追卖，同时近月 IV 抬升），"
            "卖 put 的风险被放大：建议缩小信用宽度、缩短到期日或直接不做。")

    # ---------- 买方（付权利金 / 买波动率）
    if rv_ratio_pct is not None and on("B_rvpremium"):
        if rv_ratio_pct <= th["rv21_vix_pct_low"]:
            add("buyer", "利多", 2, "隐含波动相对已实现便宜",
                "RV21/VIX %s（%s 分位 ≤ %s）：买方付的溢价低，赔率结构好。"
                % (_fmt(rv_ratio, 3), _fmt(rv_ratio_pct, 1), _fmt(th["rv21_vix_pct_low"], 0)))
        elif rv_ratio_pct >= th["rv21_vix_pct_high"]:
            add("buyer", "利空", -2, "隐含波动相对已实现贵",
                "RV21/VIX %s（%s 分位 ≥ %s）：买方付的钱里很大一部分注定被时间价值损耗吃掉，"
                "方向看对也未必赚钱。"
                % (_fmt(rv_ratio, 3), _fmt(rv_ratio_pct, 1), _fmt(th["rv21_vix_pct_high"], 0)))

    if p252 is not None and on("B_vixlevel"):
        if p252 <= th["vix_pct252_low"]:
            add("buyer", "利多", 2, "波动率处于一年低位",
                "VIX 一年分位 %s%%（≤ %s%%）：买方绝对成本便宜，是建仓窗口。"
                % (_fmt(p252, 1), _fmt(th["vix_pct252_low"], 0)))
        elif p252 >= th["vix_pct252_high"]:
            add("buyer", "利空", -2, "波动率处于一年高位",
                "VIX 一年分位 %s%%（≥ %s%%）：买方在贵的位置接货。"
                % (_fmt(p252, 1), _fmt(th["vix_pct252_high"], 0)))

    if vix is not None and on("B_vixabs") and vix >= th["vix_abs_high"]:
        add("buyer", "利空", -2, "波动率绝对水平高",
            "VIX %s（≥ %s）：期权贵，买方成本高。"
            % (_fmt(vix), _fmt(th["vix_abs_high"])))

    if backwardation and on("B_term"):
        add("buyer", "利空", -1, "期限结构 backwardation",
            "9D %s 高于 3M %s：近月比远月贵，买方买近月要多付溢价。"
            % (_fmt(v9), _fmt(v3)))
    elif contango and on("B_term"):
        add("buyer", "中性", 0, "期限结构 contango",
            "9D %s 低于 3M %s：近月相对便宜但期限短、theta 消耗快，是否值得买取决于催化时点，"
            "本身不构成偏向。"
            % (_fmt(v9), _fmt(v3)))

    if (ma200_pct is not None and vix is not None and on("B_trend")
            and ma200_pct <= th["ma200_dev_down_pct"] and vix >= th["vix_abs_high"]):
        add("buyer", "风险", -1, "下跌趋势叠加高波动：容易买在恐慌高点",
            "相对 MA200 偏离 %s%% 且 VIX %s：这类组合下 IV 通常随后回落，"
            "买方方向判断可能正确、时间价值却亏损。"
            % (_fmt(ma200_pct), _fmt(vix)))

    if neg_gex and backwardation and on("X_gex_backwardation"):
        add("buyer", "风险", -1, "负 GEX + backwardation 组合",
            "下行自我强化意味着波动率会跳涨，买方要在最贵的位置补仓，"
            "且跳空行情里拿不到理想成交价；这类组合更适合观望而不是新建买方头寸。")

    for side in ("seller", "buyer"):
        score = sum(x["weight"] for x in out[side])
        out[side + "_score"] = score
        out[side + "_label"] = _label(score)
    return out


def print_advice(a, th, src):
    print("\n== 交易倾向判断（阈值来源：%s）==" % src)
    for side, name in (("seller", "卖方（收权利金 / 卖波动率）"),
                       ("buyer", "买方（付权利金 / 买波动率）")):
        items = a[side]
        print("\n%s：%s（净评分 %+d）" % (name, a[side + "_label"], a[side + "_score"]))
        if not items:
            print("  - 没有触发任何规则（处于中性区间或数据不足）")
        for it in items:
            mark = {"利多": "[+]", "利空": "[-]", "风险": "[!]", "警示": "[!]",
                    "中性": "[=]"}.get(it["mark"], "[ ]")
            print("  %s %s %s：%s" % (mark, it["mark"], it["title"], it["detail"]))
    if a.get("data_gaps"):
        print("\n数据缺失，相关规则未参与判断：%s" % "、".join(a["data_gaps"]))
    print("\n提示：以上是规则化提示（阈值可在 spx_snapshot_rules.json 中改），不构成投资建议；")
    print("      实际建仓还需看具体行权价、到期日、流动性与价差结构。")

# ----------------------------------------------------------------- 输出
def paragraph(m):
    L = []
    v = m["vix_close"]
    t = m.get("vix_term") or {}
    L.append("SPX %.2f（%+.2f / %+.2f%%）" % (m["spx_close"], m["spx_chg_pts"], m["spx_chg_pct"]))
    if m.get("ma50"):
        L.append("MA50 %.2f（%+.2f%%）、MA200 %.2f（%+.2f%%）" % (
            m["ma50"], m["ma50_pct"], m["ma200"], m["ma200_pct"]))
    if v:
        L.append("VIX %.2f（21日分位 %.1f%%、252日 %.1f%%）" % (
            v, (m["vix_pct"].get("pct_21d") or 0), (m["vix_pct"].get("pct_252d") or 0)))
    if t.get("vix9d"):
        L.append("VIX 期限 9D %.2f / 3M %.2f / 6M %.2f" % (t["vix9d"], t.get("vix3m") or 0, t.get("vix6m") or 0))
    if m.get("iv30"):
        L.append("iv30 %.3f" % m["iv30"])
    if m.get("rv21_over_vix"):
        L.append("RV21/VIX %.3f（%.1f 分位）" % (m["rv21_over_vix"], m["rv21_vix_pct_all"] or 0))
    if m.get("gex_all_usd_M") is not None:
        L.append("GEX 前月 $%.1fB、前周 $%.1fB、全到期 $%.1fB" % (
            (m.get("gex_front_month_usd_M") or 0) / 1000,
            (m.get("gex_front_weekly_usd_M") or 0) / 1000,
            m["gex_all_usd_M"] / 1000))
    return "；".join(L) + "。"


def fetch_daily(hist_dir):
    """下载并合并 CBOE 日线历史。"""
    print("下载 CBOE 日线…")
    for sym in ("SPX", "VIX", "VIX9D", "VIX3M", "VIX6M"):
        update_daily_hist(hist_dir, sym)


def cmd_fetch(argv=None):
    """子命令 fetch：拉取并缓存数据（日线 + 期权链）。当天已取过则跳过。"""
    ap = argparse.ArgumentParser(prog="spx_market_snapshot.py fetch",
                                 description="拉取并缓存 CBOE 日线与期权链")
    ap.add_argument("--data-dir", default="./spx_data", help="本地数据目录（默认 ./spx_data）")
    ap.add_argument("--force", action="store_true", help="已有缓存也强制重取")
    ap.add_argument("--keep", type=int, default=10, help="链缓存保留最近 N 份（默认 10）")
    ap.add_argument("--min-hours", type=float, default=6.0,
                    help="最新链快照不足该小时数则不重复获取（默认 6）")
    ap.add_argument("--no-browser", action="store_true", help="禁用 playwright 兜底（只用直连）")
    ap.add_argument("--no-daily", action="store_true", help="只取期权链，不更新日线")
    ap.add_argument("--json", action="store_true", help="额外打印 JSON")
    args = ap.parse_args(argv)

    data_dir = os.path.abspath(args.data_dir)
    hist_dir = os.path.join(data_dir, "hist")
    os.makedirs(hist_dir, exist_ok=True)
    cd = chain_dir(data_dir)

    if not args.no_daily:
        fetch_daily(hist_dir)

    files = cached_chain_files(data_dir)
    today = dt.date.today().isoformat()
    if files and not args.force:
        ts = (files[-1][2].get("timestamp") or "")
        age_h = None
        try:
            t_utc = dt.datetime.strptime(ts, "%Y-%m-%d %H:%M:%S")
            age_h = (dt.datetime.utcnow() - t_utc).total_seconds() / 3600.0
        except Exception:
            age_h = None
        if age_h is not None and age_h < args.min_hours:
            print("  [skip] 最新链快照（%s）只有 %.1f 小时新（< %.1f 小时），不重复获取；"
                  "需要重取请加 --force" % (ts, age_h, args.min_hours))
            print("  [chain] 缓存目录：%s（当前保留 %d 份）" % (cd, len(files)))
            return 0
    if files and files[-1][0] == today and not args.force:
        print("  [skip] %s 的链已缓存，今天不再获取；需要重取请加 --force" % today)
        print("  [chain] 缓存目录：%s（当前保留 %d 份）" % (cd, len(files)))
        return 0

    print("下载 CBOE 期权链（%s）…" % CHAIN_URLS["SPX"])
    chain = fetch_chain(CHAIN_URLS["SPX"], allow_browser=not args.no_browser)
    if not chain:
        print("[error] 取链失败。可尝试：装 playwright；或用浏览器打开 %s 另存为 JSON，再用 --chain 传入。"
              % CHAIN_URLS["SPX"], file=sys.stderr)
        return 2

    date = chain.get("data", {}).get("last_trade_time", "")[:10]
    path = os.path.join(cd, "_SPX_%s.json" % date)
    if os.path.exists(path) and not args.force:
        print("  [skip] %s 的链已缓存，保留首次捕获，不覆盖；需要覆盖请加 --force" % date)
        print("  [chain] 缓存目录：%s" % cd)
        return 0

    with open(path, "w", encoding="utf-8") as f:
        json.dump(chain, f, ensure_ascii=False)
    n_opt = len(chain.get("data", {}).get("options") or [])
    size = os.path.getsize(path) / 1e6
    print("  [ok] 已保存 %s（%d 个合约，%.1f MB）-> %s" % (date, n_opt, size, path))

    idx = load_chain_index(data_dir)
    idx.setdefault("chains", {})[date] = {
        "file": os.path.basename(path),
        "timestamp": chain.get("timestamp"),
        "last_trade_time": chain.get("data", {}).get("last_trade_time"),
        "spot": chain.get("data", {}).get("close"),
        "iv30": chain.get("data", {}).get("iv30"),
        "n_options": n_opt,
        "bytes": os.path.getsize(path),
    }
    save_chain_index(data_dir, idx)
    removed = prune_chains(data_dir, args.keep)
    if removed:
        print("  [prune] 超出保留上限 %d 份，已删除：%s" % (args.keep, ", ".join(removed)))
    print("  [chain] 缓存目录：%s（当前保留 %d 份）"
          % (cd, len(cached_chain_files(data_dir))))
    if args.json:
        print(json.dumps(idx["chains"][date], ensure_ascii=False, indent=1))
    return 0


def cmd_analyze(argv=None):
    """子命令 analyze：只算市场状态指标与倾向判断（用本地日线 + 已缓存的链，不联网）。"""
    ap = argparse.ArgumentParser(prog="spx_market_snapshot.py analyze",
                                 description="分析市场状态并给出卖方/买方倾向（离线）")
    ap.add_argument("--data-dir", default="./spx_data", help="本地数据目录（默认 ./spx_data）")
    ap.add_argument("--chain", default=None, help="指定期权链文件（默认用缓存里最新一份）")
    ap.add_argument("--refresh-chain", action="store_true", help="用最新链覆盖缓存后再分析")
    ap.add_argument("--rules", default=None, help="判断规则阈值配置 JSON")
    ap.add_argument("--json", action="store_true", help="额外打印完整 JSON")
    ap.add_argument("--quiet", action="store_true", help="不打印过程日志")
    args = ap.parse_args(argv)

    if args.quiet:
        sys.stdout = open(os.devnull, "w")
        sys.stderr = open(os.devnull, "w")

    data_dir = os.path.abspath(args.data_dir)
    hist_dir = os.path.join(data_dir, "hist")
    hist_snap_dir = os.path.join(data_dir, "history")
    os.makedirs(hist_dir, exist_ok=True)
    os.makedirs(hist_snap_dir, exist_ok=True)

    spx_closes = load_local_daily(hist_dir, "SPX")
    vix_closes = load_local_daily(hist_dir, "VIX")
    if not spx_closes:
        print("[error] 本地没有 SPX 日线数据。先运行：python3 spx_market_snapshot.py fetch",
              file=sys.stderr)
        return 2

    chain = None
    chain_src = "-"
    if args.chain:
        chain = load_chain(args.chain)
        chain_src = args.chain
    else:
        files = cached_chain_files(data_dir)
        if files:
            chain = files[-1][2]
            chain_src = files[-1][1]
        elif args.refresh_chain:
            print("缓存里没有链，尝试重新获取…")
            chain = fetch_chain(CHAIN_URLS["SPX"])
            chain_src = "refresh"
    chain_gex = gex_from_chain(chain) if chain else None
    if chain_gex:
        print("  [chain] 链来源：%s；链快照时间 %s；合约数 %d"
              % (chain_src, chain_gex["trade"],
                 len((chain.get("data", {}).get("options") or []))))

    # 期限结构：来自日线（VIX9D/VIX3M/VIX6M 的公开历史）
    term = {}
    for sym, key in (("VIX9D", "vix9d"), ("VIX3M", "vix3m"), ("VIX6M", "vix6m")):
        closes = load_local_daily(hist_dir, sym)
        if closes:
            term[key] = round(closes[max(closes)], 2)

    # 链的最新收盘回填进日线序列（CBOE 日线常滞后一天）
    if chain_gex:
        td = dt.date.fromisoformat(chain_gex["trade"])
        spx_closes[td] = chain_gex["spot"]

    m = compute(spx_closes, vix_closes, chain_gex, term)
    print("\n== SPX 市场快照 %s ==" % m["as_of"])
    print(paragraph(m))
    print("\nRV:", json.dumps(m["realized_vol"], ensure_ascii=False))
    if m.get("gex_all_top"):
        print("GEX 最重档位（全到期）:", m["gex_all_top"])
    if not chain_gex:
        print("\n[提示] 没有可用期权链 -> iv30 / GEX 缺失。可运行 fetch 抓取并缓存一条链。")

    script_dir = os.path.dirname(os.path.abspath(__file__))
    th, disabled, cfg_src = load_rules(data_dir, script_dir, args.rules)
    advice = build_advice(m, th, disabled)
    m["advice"] = advice
    m["advice_thresholds"] = th
    print_advice(advice, th, cfg_src)

    row = {
        "date": m["as_of"], "spx": m["spx_close"], "spx_chg": m["spx_chg_pts"],
        "spx_chg_pct": m["spx_chg_pct"], "vix": m["vix_close"],
        "vix9d": (m.get("vix_term") or {}).get("vix9d"),
        "vix3m": (m.get("vix_term") or {}).get("vix3m"),
        "vix6m": (m.get("vix_term") or {}).get("vix6m"),
        "iv30": m.get("iv30"),
        "rv5": m["realized_vol"]["5"], "rv10": m["realized_vol"]["10"],
        "rv21": m["realized_vol"]["21"], "rv42": m["realized_vol"]["42"],
        "rv63": m["realized_vol"]["63"], "rv126": m["realized_vol"]["126"],
        "rv252": m["realized_vol"]["252"],
        "ma50": m.get("ma50"), "ma50_pct": m.get("ma50_pct"),
        "ma200": m.get("ma200"), "ma200_pct": m.get("ma200_pct"),
        "rv21_over_vix": m.get("rv21_over_vix"),
        "rv21_vix_pct_all": m.get("rv21_vix_pct_all"),
        "rv21_vix_pct_cond": m.get("rv21_vix_pct_cond"),
        "vix_pct_21d": m["vix_pct"].get("pct_21d"),
        "vix_pct_252d": m["vix_pct"].get("pct_252d"),
        "gex_front_month_usd_M": m.get("gex_front_month_usd_M"),
        "gex_front_weekly_usd_M": m.get("gex_front_weekly_usd_M"),
        "gex_all_usd_M": m.get("gex_all_usd_M"),
        "gex_all_top": json.dumps(m.get("gex_all_top") or []),
        "history_days": m["history_days"],
        "seller_label": advice.get("seller_label"),
        "seller_score": advice.get("seller_score"),
        "buyer_label": advice.get("buyer_label"),
        "buyer_score": advice.get("buyer_score"),
        "rules_source": cfg_src,
    }
    append_snapshot(hist_snap_dir, row)

    if args.json:
        print(json.dumps(m, ensure_ascii=False, indent=1))
    return 0


# ----------------------------------------------------------------- 期权链缓存
# CBOE 只提供「当前快照」，没有历史接口；每天存一份是唯一能回放链的办法。
# 目录: <data-dir>/chains/_SPX_YYYY-MM-DD.json  + index.json
CHAIN_DIR_NAME = "chains"


def chain_dir(data_dir):
    d = os.path.join(data_dir, CHAIN_DIR_NAME)
    os.makedirs(d, exist_ok=True)
    return d


def chain_index_path(data_dir):
    return os.path.join(chain_dir(data_dir), "index.json")


def load_chain_index(data_dir):
    p = chain_index_path(data_dir)
    if os.path.exists(p):
        try:
            with open(p, encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {"chains": {}}


def save_chain_index(data_dir, idx):
    with open(chain_index_path(data_dir), "w", encoding="utf-8") as f:
        json.dump(idx, f, ensure_ascii=False, indent=1)


def cached_chain_files(data_dir):
    d = chain_dir(data_dir)
    out = []
    for fn in sorted(os.listdir(d)):
        if not (fn.startswith("_SPX_") and fn.endswith(".json")):
            continue
        p = os.path.join(d, fn)
        try:
            with open(p, encoding="utf-8") as f:
                j = json.load(f)
            date = j.get("data", {}).get("last_trade_time", "")[:10]
        except Exception:
            continue
        if date:
            out.append((date, p, j))
    out.sort(key=lambda x: x[0])
    return out


def prune_chains(data_dir, keep):
    """只保留最近 keep 份（按交易日），其余删除。"""
    files = cached_chain_files(data_dir)
    if keep <= 0 or len(files) <= keep:
        return []
    removed = []
    for date, p, _ in files[:-keep]:
        try:
            os.remove(p)
            removed.append(date)
        except Exception:
            pass
    return removed


    with open(path, "w", encoding="utf-8") as f:
        json.dump(chain, f, ensure_ascii=False)
    n_opt = len(chain.get("data", {}).get("options") or [])
    size = os.path.getsize(path) / 1e6
    print("  [ok] 已保存 %s（%d 个合约，%.1f MB）-> %s"
          % (date, n_opt, size, path))

    idx = load_chain_index(data_dir)
    idx.setdefault("chains", {})[date] = {
        "file": os.path.basename(path),
        "timestamp": chain.get("timestamp"),
        "last_trade_time": chain.get("data", {}).get("last_trade_time"),
        "spot": chain.get("data", {}).get("close"),
        "iv30": chain.get("data", {}).get("iv30"),
        "n_options": n_opt,
        "bytes": os.path.getsize(path),
    }
    save_chain_index(data_dir, idx)
    removed = prune_chains(data_dir, args.keep)
    if removed:
        print("  [prune] 超出保留上限 %d 份，已删除：%s" % (args.keep, ", ".join(removed)))
    print("  [chain] 缓存目录：%s（当前保留 %d 份）"
          % (cd, len(cached_chain_files(data_dir))))
    if args.json:
        print(json.dumps(idx["chains"][date], ensure_ascii=False, indent=1))
    return 0



# ----------------------------------------------------------------- 结构级扫描引擎
# 说明：这一段需要 numpy / pandas；快照模式(snapshot)不依赖它们，
#       只有 scan 子命令才会 import。
np = None
pd = None
SIG_GRID = [0.12, 0.14, 0.15, 0.16, 0.17, 0.18, 0.19, 0.20, 0.22, 0.25, 0.28, 0.30, 0.35, 0.40]
RATE = 0.0510        # 无风险利率假设(年化)
DIVY = 0.0130        # 股息率假设(年化)
NAME_RE = __import__("re").compile(r"(买|卖)(\d*)×?([CP])(\d+)")


def _ensure_np():
    global np, pd
    if np is None:
        try:
            import numpy as _np
            import pandas as _pd
        except Exception as e:
            print("[error] scan 子命令需要 numpy 与 pandas：pip install numpy pandas（%s）" % e,
                  file=sys.stderr)
            raise SystemExit(2)
        np, pd = _np, _pd
    return np, pd


def _trapz(y, x):
    _np, _ = _ensure_np()
    f = getattr(_np, "trapezoid", None) or np.trapz
    return f(y, x)


def _N(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def bs(S, K, T, r, q, vol, call=True):
    if S <= 0:
        return 0.0 if call else float(K)
    if T <= 0 or vol <= 0:
        return max(0.0, (S - K) if call else (K - S))
    d1 = (math.log(S / K) + (r - q + vol * vol / 2) * T) / (vol * math.sqrt(T))
    d2 = d1 - vol * math.sqrt(T)
    if call:
        return S * math.exp(-q * T) * _N(d1) - K * math.exp(-r * T) * _N(d2)
    return K * math.exp(-r * T) * _N(-d2) - S * math.exp(-q * T) * _N(-d1)


def phys_dist(F, sigma, T):
    """物理测度下的对数正态终点分布（用于 EV 网格，非风险中性）。"""
    _np, _ = _ensure_np()
    K = np.linspace(F * 0.02, F * 8.0, 20000)
    z = (np.log(K / F) + 0.5 * sigma * sigma * T) / (sigma * math.sqrt(T))
    f = np.exp(-0.5 * z * z) / (K * sigma * math.sqrt(2 * math.pi * T))
    return dict(K=K, f=f / _trapz(f, K))


def make_name(label, exp_label, legs):
    """由 legs 自动拼装结构名，保证名称与腿逐条一致。"""
    parts = []
    for s, q, rt, K, e, p in legs:
        side = "买" if s > 0 else "卖"
        mult = "" if abs(q) == 1 else str(abs(q)) + "×"
        parts.append(side + mult + rt + str(int(K)))
    return label + " " + exp_label + " " + " ".join(parts)


def be_sigma(evs, near_iv=None):
    """EV 过零的 sigma 及该处斜率。斜率>0 => 需 sigma 高于此值（买方友好）。"""
    sig = sorted(float(k) for k in evs)
    vals = [evs["%g" % s] for s in sig]
    crosses = []
    for i in range(len(sig) - 1):
        a, b = vals[i], vals[i + 1]
        if a * b < 0:
            t = a / (a - b)
            crosses.append((sig[i] + t * (sig[i + 1] - sig[i]), (b - a) / (sig[i + 1] - sig[i])))
    if not crosses:
        return None, None
    c = min(crosses, key=lambda x: abs(x[0] - near_iv)) if near_iv is not None else crosses[0]
    return round(c[0], 4), round(c[1], 3)



class ChainEngine:
    """从一条链快照推导 SPOT / 交易日 / 合约表 / 隐含密度 / 结构定价。"""

    def __init__(self, chain):
        _np, _pd = _ensure_np()
        self.ch = chain
        d = chain["data"]
        self.data = d
        self.trade = dt.datetime.strptime(d["last_trade_time"][:10], "%Y-%m-%d").date()
        self.spot = float(d["close"])
        self.WIDE = np.linspace(0.0, self.spot * 5.0, 20001)
        rows = []
        for o in d["options"]:
            m = OPT_RE.match(o["option"])
            if not m:
                continue
            prod, ymd, cp, ks = m.groups()
            bid, ask = o.get("bid"), o.get("ask")
            mid = (bid + ask) / 2.0 if (bid and ask and bid > 0 and ask > 0) else np.nan
            iv = o.get("iv")
            rows.append(dict(prod=prod, exp=dt.datetime.strptime(ymd, "%y%m%d").date(), right=cp,
                             strike=int(ks) / 1000.0, bid=bid, ask=ask, mid=mid,
                             iv=(iv * 100 if iv is not None else np.nan),
                             oi=o.get("open_interest") or 0, vol=o.get("volume") or 0,
                             delta=o.get("delta"), gamma=o.get("gamma"), vega=o.get("vega"),
                             theta=o.get("theta"), theo=o.get("theo")))
        self.df = pd.DataFrame(rows).drop_duplicates(subset=["prod", "exp", "right", "strike"])
        self.df["dte"] = (pd.to_datetime(self.df["exp"]) - pd.Timestamp(self.trade)).dt.days
        self._dens = {}
        self._cal = {}

    # ---------------- 行权价定位 ----------------
    def sub(self, exp, prod="SPX"):
        return self.df[(self.df["exp"] == exp) & (self.df["prod"] == prod)]

    def delta_strike(self, exp, right, target, prod="SPX"):
        r = self.sub(exp, prod)
        r = r[r["right"] == right]
        r = r[r["delta"].notna() & (r["delta"].abs() > 0.02) & (r["delta"].abs() < 0.9)]
        if r.empty:
            return None
        r = r.copy()
        r["dist"] = (r["delta"].abs() - target).abs()
        r = r.sort_values(["dist", "strike"])
        row = r.iloc[0]
        return dict(K=float(row["strike"]), delta=float(row["delta"]),
                    iv=(float(row["iv"]) if row["iv"] == row["iv"] else None))

    def delta_map(self, exp, prod="SPX", targets=(0.25, 0.20, 0.16, 0.10, 0.05)):
        out = {}
        for t in targets:
            k = int(round(t * 100))
            out[k] = {"P": self.delta_strike(exp, "P", t, prod),
                      "C": self.delta_strike(exp, "C", t, prod)}
        return out

    def snap(self, exp, right, K, prod="SPX", max_dist=30.0):
        """把目标行权价吸附到链上真实存在的最近档位。"""
        r = self.sub(exp, prod)
        r = r[r["right"] == right].dropna(subset=["mid"])
        if r.empty:
            return None
        ks = r["strike"].values.astype(float)
        i = int(np.argmin(np.abs(ks - K)))
        if abs(ks[i] - K) > max_dist:
            return None
        return float(ks[i])

    def atm_iv(self, exp, prod="SPX"):
        r = self.sub(exp, prod)
        c = r[r["right"] == "C"].dropna(subset=["mid"])
        if c.empty:
            return None
        c = c.copy()
        c["ad"] = (c["strike"] - self.spot).abs()
        row = c.sort_values("ad").iloc[0]
        return float(row["iv"]) if row["iv"] == row["iv"] else None

    def leg_quote(self, exp, K, right, prod="SPX"):
        r = self.sub(exp, prod)
        r = r[(r["strike"] == K) & (r["right"] == right)]
        if r.empty:
            return None
        r = r.iloc[0]
        if not (r["mid"] == r["mid"]):
            return None
        return dict(mid=float(r["mid"]), bid=r["bid"], ask=r["ask"],
                    iv=(float(r["iv"]) if r["iv"] == r["iv"] else None),
                    delta=(float(r["delta"]) if r["delta"] is not None else None),
                    oi=int(r["oi"]), theo=r["theo"])

    def expiries(self, prod=None):
        s = self.df
        if prod:
            s = s[s["prod"] == prod]
        g = s.groupby("exp")["dte"].min().sort_index()
        return [(e, int(v)) for e, v in g.items()]

    # ---------------- 密度引擎 ----------------
    def parity_fit(self, exp, prod="SPX"):
        g = self.sub(exp, prod).dropna(subset=["mid"])
        c = g[g.right == "C"].groupby("strike")["mid"].mean()
        p = g[g.right == "P"].groupby("strike")["mid"].mean()
        common = [K for K in sorted(set(c.index) & set(p.index)) if c[K] == c[K] and p[K] == p[K]]
        if len(common) < 8:
            return None
        K = np.array(common, float)
        y = np.array([c[k] - p[k] for k in common], float)
        midK = np.median(K)
        sel0 = np.abs(K - midK) < 0.12 * midK
        if sel0.sum() < 6:
            sel0 = np.ones(len(K), bool)
        sl0, ic0 = np.polyfit(K[sel0], y[sel0], 1)
        Katm = -ic0 / sl0
        sel = np.abs(K - Katm) < 0.06 * Katm
        if sel.sum() < 6:
            sel = sel0
        sl, ic = np.polyfit(K[sel], y[sel], 1)
        return float(ic), float(-sl)

    def _build(self, exp, prod, win, use_pf, band=0.30):
        g = self.sub(exp, prod)
        T = (exp - self.trade).days / 365.0
        if use_pf:
            pf = self.parity_fit(exp, prod)
            if pf is None:
                return None
            A, B = pf
            F = A / B
            dfc = math.exp(-RATE * T)
        else:
            F = self.spot * math.exp((RATE - DIVY) * T)
            dfc = math.exp(-RATE * T)
        cs = g[g.right == "C"].groupby("strike")["mid"].mean()
        ps = g[g.right == "P"].groupby("strike")["mid"].mean()
        ks = sorted(set(cs.index) | set(ps.index))
        C = {}
        for K in ks:
            est = []
            if K in cs.index and cs[K] == cs[K]:
                est.append(cs[K])
            if K in ps.index and ps[K] == ps[K]:
                est.append(ps[K] + dfc * (F - K))
            if est:
                C[K] = float(np.mean(est))
        C = {k: v for k, v in C.items() if (1 - band) * F < k < (1 + band) * F and v == v}
        if len(C) < 20:
            return None
        S = pd.Series(C).sort_index()
        K = S.index.values.astype(float)
        vals = S.values.astype(float)
        n = len(K)
        f = np.zeros(n)
        for i in range(n):
            lo, hi = max(0, i - win), min(n, i + win + 1)
            if hi - lo < 8:
                continue
            c2 = np.polyfit(K[lo:hi], vals[lo:hi], 2)
            f[i] = 2 * c2[0] / dfc
        f = np.clip(f, 0, None)
        a = _trapz(f, K)
        if a <= 0:
            return None
        return K, f / a, T, F

    def _err(self, K, f, exp, prod):
        g = self.sub(exp, prod).dropna(subset=["mid"])
        errs = []
        for rt in ("C", "P"):
            s = g[g.right == rt]
            s = s[(s["strike"] > 0.85 * self.spot) & (s["strike"] < 1.12 * self.spot)]
            for _, r in s.iterrows():
                Kk = r["strike"]
                if Kk < K.min() or Kk > K.max():
                    continue
                pay = np.maximum(K - Kk, 0) if rt == "C" else np.maximum(Kk - K, 0)
                errs.append(abs(float(_trapz(pay * f, K)) - r["mid"]))
        if not errs:
            return float("inf")
        return float(np.median(errs))

    def density(self, exp, prod="SPX"):
        key = (str(exp), prod)
        if key in self._dens:
            return self._dens[key]
        best = None
        for win in (6, 8, 10, 12, 14, 16, 20, 24, 30, 36):
            for upf in (False, True):
                b = self._build(exp, prod, win, upf)
                if b is None:
                    continue
                e = self._err(b[0], b[1], exp, prod)
                if best is None or e < best[0]:
                    best = (e, b, win, upf)
        if best is None:
            raise RuntimeError("density build failed " + str(exp) + " " + prod)
        err, (K, f, T, F), win, upf = best
        self._dens[key] = (K, f, T)
        self._cal[key] = dict(median_err=err, win=win, parity_fit=upf, fwd=F)
        return K, f, T

    def calib(self, exp, prod="SPX"):
        self.density(exp, prod)
        return self._cal[(str(exp), prod)]


    @staticmethod
    def quantile(K, f, q):
        _np, _ = _ensure_np()
        c = np.concatenate([[0], np.cumsum((f[1:] + f[:-1]) / 2 * np.diff(K))])
        c = c / c[-1]
        return float(np.interp(q, c, K))

    def density_quantiles(self, exp, prod="SPX"):
        K, f, T = self.density(exp, prod)
        return dict(median=round(self.quantile(K, f, .5)), p16=round(self.quantile(K, f, .16)),
                    p84=round(self.quantile(K, f, .84)), p05=round(self.quantile(K, f, .05)),
                    p95=round(self.quantile(K, f, .95)),
                    fit_err=round(self.calib(exp, prod)["median_err"], 2))

    # ---------------- 结构定价 ----------------
    def price(self, label, exp, prod, legs, near=None, cat="LONG_VOL", note="", exp_label=None):
        """legs: [(side, qty, right, strike, expiry, product), ...]  side=+1 买 / -1 卖"""
        _np, _ = _ensure_np()
        got = []
        for s, q, rt, K, e, p in legs:
            lq = self.leg_quote(e, K, rt, p)
            if lq is None:
                return None
            got.append((s, q, rt, K, e, p, lq))
        cash = sum(-s * q * lq["mid"] for s, q, rt, K, e, p, lq in got)
        W = self.WIDE
        pay = np.zeros_like(W)
        for s, q, rt, Kk, e, p, lq in got:
            if near is not None and e != near:
                Trem = (e - near).days / 365.0
                iv = (lq["iv"] or 20.0) / 100.0
                pay += s * q * np.array([bs(x, Kk, Trem, RATE, DIVY, iv, rt == "C") for x in W])
            else:
                pay += s * q * (np.maximum(W - Kk, 0) if rt == "C" else np.maximum(Kk - W, 0))
        total = cash + pay
        maxp = float(total.max())
        maxl = float(total.min())
        n = 500
        low_slope = (total[n] - total[0]) / (W[n] - W[0])
        hi_slope = (total[-1] - total[-n]) / (W[-1] - W[-n])
        unb = []
        if hi_slope < -1e-9:
            unb.append("up")
        down_bounded = bool(low_slope > 1e-9)

        def pnl(S):
            t = cash
            for s, q, rt, Kk, e, p, lq in got:
                if near is not None and e != near:
                    Trem = (e - near).days / 365.0
                    iv = (lq["iv"] or 20.0) / 100.0
                    t += s * q * bs(S, Kk, Trem, RATE, DIVY, iv, rt == "C")
                else:
                    t += s * q * (max(S - Kk, 0) if rt == "C" else max(Kk - S, 0))
            return t

        scen = {}
        for s in (0.20, 0.30, 0.50):
            scen["S-" + str(int(s * 100))] = round(pnl(self.spot * (1 - s)), 2)
        for s in (0.10, 0.20):
            scen["S+" + str(int(s * 100))] = round(pnl(self.spot * (1 + s)), 2)
        nrex = near if near is not None else exp
        Kd, fd, T = self.density(nrex, prod)
        F = self.spot * math.exp((RATE - DIVY) * T)
        evs = {}
        for sg in SIG_GRID:
            pdst = phys_dist(F, sg, T)
            evs["%g" % sg] = float(_trapz((cash + np.interp(pdst["K"], W, pay)) * pdst["f"], pdst["K"]))
        tot = cash + np.interp(Kd, W, pay)
        ev_rn = float(_trapz(tot * fd, Kd))
        pop = float(_trapz((tot > 0).astype(float) * fd, Kd))
        be, slope = be_sigma(evs)
        exp_label = exp_label or str(exp)
        name = make_name(label, exp_label, legs)
        return dict(name=name, cat=cat, exp=str(exp), near=(str(near) if near else str(exp)),
                    prod=prod, dte=(exp - self.trade).days, cash=cash, net_cash=abs(cash),
                    cash_dir=("credit" if cash > 0 else "debit"), maxp=maxp, maxl=maxl,
                    unbounded=unb, down_bounded=down_bounded, scenario_pnl=scen, pop=pop, ev=evs,
                    ev_rn=ev_rn, be_sigma=be, be_slope=slope, note=note,
                    dens_err=round(self.calib(nrex, prod)["median_err"], 2),
                    legs=[(s, q, rt, Kk, str(e), p, round(lq["mid"], 2), lq["iv"], lq["oi"])
                          for s, q, rt, Kk, e, p, lq in got])


def audit_names(structs):
    """结构名与 legs 逐条一致性审计，返回不匹配列表。"""
    bad = []
    for s in structs:
        toks = NAME_RE.findall(s["name"])
        decl = [(1 if side == "买" else -1, rt, int(K)) for side, mult, rt, K in toks]
        legs = [(L[0], L[2], L[3]) for L in s["legs"]]
        if not decl:
            bad.append((s["name"], "名称无法解析"))
            continue
        if len(decl) != len(legs):
            bad.append((s["name"], "腿数 %d vs %d" % (len(decl), len(legs))))
            continue
        for i, (a, b) in enumerate(zip(decl, legs)):
            if a[0] != b[0] or a[1] != b[1] or abs(a[2] - b[2]) > 0.5:
                bad.append((s["name"], "第%d腿 %s vs %s" % (i + 1, a, b)))
    return bad



def build_templates(eng):
    """由链自动推导行权价并生成结构模板库（与既有扫描口径一致）。"""
    _np, _ = _ensure_np()
    out = []
    monthly = [(e, d) for e, d in eng.expiries("SPX") if d >= 7]
    weekly = [(e, d) for e, d in eng.expiries("SPXW") if 2 <= d <= 35]
    if not monthly:
        return out
    front_m = monthly[0][0]
    next_m = monthly[1][0] if len(monthly) > 1 else None
    near_w = weekly[0][0] if weekly else None

    def K_for(exp, prod, right, target, dm):
        e = dm.get(target, {}).get(right)
        if not e:
            return None
        return eng.snap(exp, right, e["K"], prod)

    def L(side, qty, right, target, exp, prod, dm):
        K = K_for(exp, prod, right, target, dm)
        if K is None:
            return None
        return (side, qty, right, K, exp, prod)

    for exp, dte in monthly[:3]:
        dm = eng.delta_map(exp, "SPX")
        iv = eng.atm_iv(exp, "SPX")
        refsig = min(SIG_GRID, key=lambda s: abs(s - (iv or 18.0) / 100.0))

        def add(label, legs, cat, note="", _exp=exp, _iv=iv, _rs=refsig):
            legs = [x for x in legs if x]
            if not legs:
                return
            s = eng.price(label, _exp, "SPX", legs, cat=cat, note=note)
            if s:
                s["ref_sigma"] = _rs
                s["atm_iv"] = _iv
                s["ev_ref"] = s["ev"]["%g" % _rs]
                out.append(s)

        add("宽跨式", [L(1, 1, "P", 25, exp, "SPX", dm), L(-1, 1, "P", 16, exp, "SPX", dm),
                       L(1, 1, "C", 16, exp, "SPX", dm), L(-1, 1, "C", 10, exp, "SPX", dm)],
            "LONG_VOL", "双向尾部 25Δ/16Δ/10Δ")
        add("双向尾部", [L(1, 1, "P", 16, exp, "SPX", dm), L(-1, 1, "P", 10, exp, "SPX", dm),
                        L(1, 1, "C", 16, exp, "SPX", dm), L(-1, 1, "C", 10, exp, "SPX", dm)],
            "LONG_VOL", "卖腿收租的尾部组合")
        add("牛市看跌借记", [L(1, 1, "P", 25, exp, "SPX", dm), L(-1, 1, "P", 16, exp, "SPX", dm)],
            "LONG_VOL", "下行尾部 25Δ/16Δ")
        add("牛市看跌借记", [L(1, 1, "P", 25, exp, "SPX", dm), L(-1, 1, "P", 10, exp, "SPX", dm)],
            "LONG_VOL", "更宽下行尾部 25Δ/10Δ")
        add("牛市看涨借记", [L(1, 1, "C", 25, exp, "SPX", dm), L(-1, 1, "C", 16, exp, "SPX", dm)],
            "LONG_VOL", "上行尾部 25Δ/16Δ")
        add("牛市看涨借记", [L(1, 1, "C", 25, exp, "SPX", dm), L(-1, 1, "C", 10, exp, "SPX", dm)],
            "LONG_VOL", "更宽上行尾部 25Δ/10Δ")
        add("封顶看涨比例", [L(1, 1, "C", 25, exp, "SPX", dm), L(-1, 2, "C", 16, exp, "SPX", dm),
                            L(1, 1, "C", 10, exp, "SPX", dm)], "LONG_VOL", "上行封顶, 下行不封底")
        add("真封底看跌比例", [L(1, 1, "P", 25, exp, "SPX", dm), L(-1, 2, "P", 16, exp, "SPX", dm),
                              L(1, 2, "P", 10, exp, "SPX", dm)], "LONG_VOL", "下行封底, 上行不封顶")

        add("熊市看跌信用", [L(-1, 1, "P", 25, exp, "SPX", dm), L(1, 1, "P", 16, exp, "SPX", dm)],
            "SHORT_VOL", "卖高行权 put / 买低行权 put")
        add("熊市看跌信用", [L(-1, 1, "P", 25, exp, "SPX", dm), L(1, 1, "P", 10, exp, "SPX", dm)],
            "SHORT_VOL", "更宽尾部信用")
        add("熊市看涨信用", [L(-1, 1, "C", 20, exp, "SPX", dm), L(1, 1, "C", 16, exp, "SPX", dm)],
            "SHORT_VOL", "卖低行权 call / 买高行权 call")
        add("熊市看涨信用", [L(-1, 1, "C", 25, exp, "SPX", dm), L(1, 1, "C", 16, exp, "SPX", dm)],
            "SHORT_VOL", "更宽尾部信用")
        add("铁鹰", [L(-1, 1, "P", 16, exp, "SPX", dm), L(1, 1, "P", 10, exp, "SPX", dm),
                     L(-1, 1, "C", 16, exp, "SPX", dm), L(1, 1, "C", 10, exp, "SPX", dm)],
            "SHORT_VOL", "16Δ/10Δ")
        add("铁鹰", [L(-1, 1, "P", 20, exp, "SPX", dm), L(1, 1, "P", 16, exp, "SPX", dm),
                     L(-1, 1, "C", 20, exp, "SPX", dm), L(1, 1, "C", 16, exp, "SPX", dm)],
            "SHORT_VOL", "20Δ/16Δ")

        add("【焦土】裸卖", [L(-1, 1, "P", 16, exp, "SPX", dm)], "JUDTU", "无保护裸卖, 下行无下限")
        add("【焦土】裸卖", [L(-1, 1, "C", 16, exp, "SPX", dm)], "JUDTU", "无保护裸卖, 上行无上限")
        add("【焦土】裸卖双向", [L(-1, 1, "P", 16, exp, "SPX", dm), L(-1, 1, "C", 16, exp, "SPX", dm)],
            "JUDTU", "双向裸卖")
        add("【焦土】无封顶看涨比例", [L(1, 1, "C", 25, exp, "SPX", dm), L(-1, 2, "C", 16, exp, "SPX", dm)],
            "JUDTU", "上行无上限")
        add("【焦土】看跌比例2:1", [L(1, 1, "P", 25, exp, "SPX", dm), L(-1, 2, "P", 16, exp, "SPX", dm)],
            "JUDTU", "卖 2 份裸卖 put 只用 1 份保护; 名义敞口大")

    # 日历价差（每腿按各自到期与产品取价，远端腿在近端到期日以 BS 残值计价）
    cal_pairs = []
    if next_m:
        cal_pairs.append((front_m, "SPX", next_m, "SPX"))
    if near_w and near_w != front_m:
        cal_pairs.append((near_w, "SPXW", front_m, "SPX"))
    if near_w and next_m:
        cal_pairs.append((near_w, "SPXW", next_m, "SPX"))
    for near_e, near_p, far_e, far_p in cal_pairs:
        dmn = eng.delta_map(near_e, near_p)
        dmf = eng.delta_map(far_e, far_p)

        def addcal(legs, note, _ne=near_e, _np_=near_p, _fe=far_e, _fp=far_p):
            legs = [x for x in legs if x]
            if not legs:
                return
            s = eng.price("日历", _ne, _np_, legs, near=_ne, cat="CAL", note=note,
                          exp_label=str(_ne) + "→" + str(_fe))
            if s:
                rs = min(SIG_GRID, key=lambda x: abs(x - (eng.atm_iv(_ne, _np_) or 18) / 100))
                s["ref_sigma"] = rs
                s["atm_iv"] = eng.atm_iv(_ne, _np_)
                s["ev_ref"] = s["ev"]["%g" % rs]
                out.append(s)

        addcal([L(-1, 1, "P", 16, far_e, far_p, dmf), L(1, 1, "P", 16, near_e, near_p, dmn)],
               "卖远月 P / 买近月 P")
        addcal([L(-1, 1, "C", 16, far_e, far_p, dmf), L(1, 1, "C", 16, near_e, near_p, dmn)],
               "卖远月 C / 买近月 C")
        addcal([L(-1, 1, "P", 10, far_e, far_p, dmf), L(1, 1, "P", 16, near_e, near_p, dmn)],
               "远月 10Δ P / 近月 16Δ P")
        addcal([L(-1, 1, "C", 10, far_e, far_p, dmf), L(1, 1, "C", 16, near_e, near_p, dmn)],
               "远月 10Δ C / 近月 16Δ C")

    # 周度收租结构
    for exp, dte in weekly[:3]:
        dm = eng.delta_map(exp, "SPXW")
        iv = eng.atm_iv(exp, "SPXW")
        refsig = min(SIG_GRID, key=lambda s: abs(s - (iv or 18) / 100))

        def addw(label, legs, cat, note="", _exp=exp, _iv=iv, _rs=refsig):
            legs = [x for x in legs if x]
            if not legs:
                return
            s = eng.price(label, _exp, "SPXW", legs, cat=cat, note=note)
            if s:
                s["ref_sigma"] = _rs
                s["atm_iv"] = _iv
                s["ev_ref"] = s["ev"]["%g" % _rs]
                out.append(s)

        addw("熊市看跌信用", [L(-1, 1, "P", 25, exp, "SPXW", dm), L(1, 1, "P", 16, exp, "SPXW", dm)],
             "SHORT_VOL", "周度档位稀疏")
        addw("熊市看涨信用", [L(-1, 1, "C", 20, exp, "SPXW", dm), L(1, 1, "C", 16, exp, "SPXW", dm)],
             "SHORT_VOL", "周度档位稀疏")
        addw("铁鹰", [L(-1, 1, "P", 16, exp, "SPXW", dm), L(1, 1, "P", 10, exp, "SPXW", dm),
                      L(-1, 1, "C", 16, exp, "SPXW", dm), L(1, 1, "C", 10, exp, "SPXW", dm)],
             "SHORT_VOL", "周度档位稀疏")

    seen = set()
    uniq = []
    for s in out:
        if s["name"] in seen:
            continue
        seen.add(s["name"])
        uniq.append(s)
    return uniq



GRADING_DEFAULT = {"ev_a": 1.5, "dens_err_a": 5.0, "dens_err_max": 10.0}


def load_grading(data_dir, script_dir):
    for c in (os.path.join(data_dir, "spx_snapshot_rules.json"),
              os.path.join(script_dir, "spx_snapshot_rules.json")):
        if os.path.exists(c):
            try:
                with open(c, encoding="utf-8") as f:
                    cfg = json.load(f)
                g = dict(GRADING_DEFAULT)
                for k, v in (cfg.get("grading") or {}).items():
                    if k in g:
                        g[k] = float(v)
                return g, os.path.basename(c)
            except Exception:
                pass
    return dict(GRADING_DEFAULT), "内置默认值"


def _label_of(name):
    """从结构名里取出策略类型标签（名称格式：<标签> <到期标签> <腿...>）。"""
    lab = []
    for tok in name.split(" "):
        if "→" in tok or ("-" in tok and any(ch.isdigit() for ch in tok)):
            break
        lab.append(tok)
    return " ".join(lab) if lab else name.split(" ")[0]


def _direction_of(s):
    rights = set(lg[2] for lg in s["legs"])
    if "P" in rights and "C" in rights:
        d = "双向"
    elif "P" in rights:
        d = "偏空"
    else:
        d = "偏多"
    return d + ("·收权利金" if s["cash_dir"] == "credit" else "·付权利金")


def classify(s, g):
    """分级：A / B / CAL / POS / C，并给出是否可执行与理由。"""
    ev = s.get("ev_ref", 0.0) or 0.0
    err = s.get("dens_err", 999.0)
    notes = []
    if s["cat"] == "JUDTU":
        level = "POS"
        notes.append("焦土类：默认不启用，需四项启用条件（尾部定价明确、流动性足够、风险预算上限、事件窗口明确）逐一确认")
    elif s["cat"] == "CAL":
        level = "CAL"
        notes.append("日历价差单列，不与方向性结构混排")
    else:
        bounded = (not s.get("unbounded")) or s["cash_dir"] == "debit"
        if ev >= g["ev_a"] and err <= g["dens_err_a"] and bounded:
            level = "A"
        elif ev > 0:
            level = "B"
        else:
            level = "C"
            notes.append("EV ≤ 0：无正向期望")
        if err > g["dens_err_a"] and level in ("A", "B"):
            notes.append("密度残差 %.2f > %.1f：隐含分布拟合不稳，降级参考" % (err, g["dens_err_a"]))
    executable = True
    if err > g["dens_err_max"] and level in ("A", "B", "CAL"):
        executable = False
        notes.append("密度残差 %.2f > %.1f：本版不可执行" % (err, g["dens_err_max"]))
    if level == "POS":
        executable = False
    return level, executable, notes



def scan_chain(chain, date, g):
    """扫描一条链，返回 (meta, 机会列表)。"""
    eng = ChainEngine(chain)
    structs = build_templates(eng)
    bad = audit_names(structs)
    rows = []
    seq = {}
    order = sorted(structs, key=lambda x: -(x.get("ev_ref") or -9e9))
    for s in order:
        level, executable, notes = classify(s, g)
        seq[level] = seq.get(level, 0) + 1
        oid = "%s%s%d" % (date.replace("-", ""), level, seq[level])
        rows.append({
            "id": oid,
            "date": date,
            "level": level,
            "strategy_type": _label_of(s["name"]),
            "direction": _direction_of(s),
            "cat": s["cat"],
            "name": s["name"],
            "expiry": s["exp"],
            "near_expiry": s["near"],
            "dte": s["dte"],
            "product": s["prod"],
            "cash_dir": s["cash_dir"],
            "net_cash": round(s["net_cash"], 2),
            "max_profit": round(s["maxp"], 2),
            "max_loss": round(s["maxl"], 2),
            "pop": round(s["pop"] * 100, 2),
            "ev_ref": round(s.get("ev_ref") or 0.0, 3),
            "ref_sigma": s.get("ref_sigma"),
            "ev_grid": {k: round(v, 3) for k, v in (s.get("ev") or {}).items()},
            "ev_rn": round(s.get("ev_rn") or 0.0, 3),
            "be_sigma": s.get("be_sigma"),
            "be_slope": s.get("be_slope"),
            "atm_iv": s.get("atm_iv"),
            "dens_err": s.get("dens_err"),
            "unbounded": s.get("unbounded"),
            "down_bounded": s.get("down_bounded"),
            "scenario_pnl": s.get("scenario_pnl"),
            "executable": executable,
            "notes": [x for x in (notes + [s.get("note") or ""]) if x],
            "legs": [{"side": ("买" if lg[0] > 0 else "卖"), "qty": lg[1], "right": lg[2],
                      "strike": lg[3], "expiry": lg[4], "product": lg[5],
                      "mid": lg[6], "iv": lg[7], "oi": lg[8]} for lg in s["legs"]],
        })
    meta = dict(source="CBOE delayed quotes", chain_ts=chain.get("timestamp"),
                chain_last_trade=chain.get("data", {}).get("last_trade_time"),
                trade_date=date, spot=eng.spot, r=RATE, q=DIVY, sigma_grid=SIG_GRID,
                n_structures=len(structs), name_audit=("ALL PASS" if not bad else bad),
                grading=g,
                note="cash>0 净收权利金, cash<0 净付权利金; 单位为指数点/张; "
                     "EV 为物理测度下的期望值(点/张); POP 为风险中性密度下的盈利概率; "
                     "be_sigma 为 EV 过零的波动率, be_slope>0 需 sigma 高于该值(买方友好); "
                     "dens_err 为隐含分布拟合残差(中位绝对误差)")
    return meta, rows


def cmd_scan(argv=None):
    """子命令 scan：扫描已缓存的链，输出机会 JSON。"""
    ap = argparse.ArgumentParser(prog="spx_market_snapshot.py scan",
                                 description="扫描已缓存的期权链，输出交易机会 JSON")
    ap.add_argument("--data-dir", default="./spx_data", help="本地数据目录（默认 ./spx_data）")
    ap.add_argument("--date", default=None, help="只扫指定交易日（YYYY-MM-DD），默认扫全部")
    ap.add_argument("--out-dir", default=None, help="输出目录（默认 <data-dir>/opportunities）")
    ap.add_argument("--top", type=int, default=8, help="每期打印前 N 条（默认 8）")
    ap.add_argument("--json", action="store_true", help="额外打印汇总 JSON")
    args = ap.parse_args(argv)

    _ensure_np()
    data_dir = os.path.abspath(args.data_dir)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.abspath(args.out_dir) if args.out_dir else os.path.join(data_dir, "opportunities")
    os.makedirs(out_dir, exist_ok=True)

    files = cached_chain_files(data_dir)
    if args.date:
        files = [f for f in files if f[0] == args.date]
        if not files:
            print("[error] 缓存里没有 %s 的链。" % args.date, file=sys.stderr)
            return 2
    if not files:
        print("[error] 没有可扫描的链缓存。先运行：python3 spx_market_snapshot.py fetch-chain",
              file=sys.stderr)
        return 2

    g, gsrc = load_grading(data_dir, script_dir)
    print("扫描 %d 份链（分级口径：%s）-> %s" % (len(files), gsrc, out_dir))
    index = {"dates": {}, "latest": None, "grading": g, "grading_source": gsrc}
    all_rows = []
    for date, path, chain in files:
        print("  [scan] %s …" % date, end=" ", flush=True)
        meta, rows = scan_chain(chain, date, g)
        fp = os.path.join(out_dir, "opportunities_%s.json" % date)
        with open(fp, "w", encoding="utf-8") as f:
            json.dump({"meta": meta, "opportunities": rows}, f, ensure_ascii=False, indent=1)
        counts = {}
        for r in rows:
            counts[r["level"]] = counts.get(r["level"], 0) + 1
        index["dates"][date] = {"file": os.path.basename(fp), "spot": meta["spot"],
                               "chain_ts": meta["chain_ts"], "counts": counts,
                               "n": len(rows), "name_audit": meta["name_audit"]}
        index["latest"] = date
        all_rows.extend(rows)
        print("结构 %d 条 %s" % (len(rows), counts))
        top = [r for r in rows if r["level"] in ("A", "B")][:args.top]
        for r in top:
            print("     %-14s %-4s %-22s EV%+7.2f POP%6.1f%% 残差%5.2f %s"
                  % (r["id"], r["level"], r["strategy_type"][:22], r["ev_ref"],
                     r["pop"], r["dens_err"], r["direction"]))

    with open(os.path.join(out_dir, "opportunities_index.json"), "w", encoding="utf-8") as f:
        json.dump(index, f, ensure_ascii=False, indent=1)
    with open(os.path.join(out_dir, "opportunities_all.json"), "w", encoding="utf-8") as f:
        json.dump({"meta": {"dates": sorted(index["dates"]), "grading": g},
                   "opportunities": all_rows}, f, ensure_ascii=False, indent=1)
    if index["latest"]:
        with open(os.path.join(out_dir, "opportunities_latest.json"), "w", encoding="utf-8") as f:
            json.dump({"meta": meta, "opportunities":
                       [r for r in all_rows if r["date"] == index["latest"]]},
                      f, ensure_ascii=False, indent=1)
    print("\n输出：%s" % out_dir)
    for fn in ("opportunities_index.json", "opportunities_all.json", "opportunities_latest.json"):
        print("  - %s" % fn)
    if args.json:
        print(json.dumps(index, ensure_ascii=False, indent=1))
    return 0



FETCH_FLAGS = {"--data-dir", "--keep", "--min-hours"}
ANALYZE_FLAGS = {"--data-dir", "--chain", "--rules"}


def _split_args(argv):
    """把参数分给 fetch / analyze（带值参数成对拆开）。"""
    fa, aa = [], []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a in FETCH_FLAGS and i + 1 < len(argv):
            fa += [a, argv[i + 1]]
            aa += [a, argv[i + 1]]
            i += 2
            continue
        if a in ANALYZE_FLAGS and i + 1 < len(argv):
            aa += [a, argv[i + 1]]
            i += 2
            continue
        if a in ("--force", "--min-hours-keep", "--no-browser", "--no-daily"):
            fa.append(a)
            i += 1
            continue
        if a in ("--refresh-chain", "--quiet"):
            aa.append(a)
            i += 1
            continue
        if a == "--json":
            fa.append(a)
            aa.append(a)
            i += 1
            continue
        i += 1
    return fa, aa


if __name__ == "__main__":
    # 子命令：fetch（拉数据）/ analyze（分析基本信息）/ scan（扫描期权链机会）
    # 不带子命令（或只给参数）时 = fetch + analyze，等价于老用法
    _mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if _mode in ("fetch", "fetch-chain"):
        sys.exit(cmd_fetch(sys.argv[2:]))
    elif _mode in ("analyze", "snapshot"):
        sys.exit(cmd_analyze(sys.argv[2:]))
    elif _mode == "scan":
        sys.exit(cmd_scan(sys.argv[2:]))
    elif _mode == "all" or _mode.startswith("-"):
        _fa, _aa = _split_args(sys.argv[1:])
        _rc = cmd_fetch(_fa)
        _rc = cmd_analyze(_aa) or _rc
        sys.exit(_rc)
    else:
        print("用法：python3 spx_market_snapshot.py [fetch|analyze|scan] [参数]")
        print("  fetch    拉取并缓存日线与期权链（当天已取过则跳过）")
        print("  analyze  分析市场状态与卖方/买方倾向（离线，用本地数据）")
        print("  scan     扫描缓存的期权链，输出交易机会 JSON")
        print("不带子命令直接运行 = fetch + analyze")
        sys.exit(2)
