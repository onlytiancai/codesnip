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
    for i, r in enumerate(rows[1:], start=1):
        if len(r) > idx.get("date", -1) and r[idx["date"]] == d:
            rows[i] = [str(row.get(k, r[idx[k]] if k in idx else "")) for k in head]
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


def main():
    ap = argparse.ArgumentParser(description="SPX 市场快照（自动维护历史）")
    ap.add_argument("--data-dir", default="./spx_data", help="本地数据目录（默认 ./spx_data）")
    ap.add_argument("--no-fetch", action="store_true", help="不联网，只用本地历史重算")
    ap.add_argument("--chain", default=None, help="本地 SPX 期权链 JSON 路径（浏览器另存即可）")
    ap.add_argument("--vix-chain", default=None, help="本地 VIX 链 JSON 路径（可选，用于回填当日 VIX 收盘）")
    ap.add_argument("--json", action="store_true", help="额外打印完整 JSON")
    ap.add_argument("--quiet", action="store_true", help="不打印过程日志")
    args = ap.parse_args()

    if args.quiet:
        sys.stdout = open(os.devnull, "w")
        sys.stderr = open(os.devnull, "w")

    data_dir = os.path.abspath(args.data_dir)
    hist_dir = os.path.join(data_dir, "hist")
    hist_snap_dir = os.path.join(data_dir, "history")
    os.makedirs(hist_dir, exist_ok=True)
    os.makedirs(hist_snap_dir, exist_ok=True)

    if not args.no_fetch:
        print("下载 CBOE 日线…")
        for sym in ("SPX", "VIX", "VIX9D", "VIX3M", "VIX6M"):
            update_daily_hist(hist_dir, sym)

    spx_closes = load_local_daily(hist_dir, "SPX")
    vix_closes = load_local_daily(hist_dir, "VIX")

    chain = None
    if args.chain:
        chain = load_chain(args.chain)
    elif not args.no_fetch:
        print("下载 CBOE 期权链（iv30 / gamma / OI）…")
        chain = load_chain(CHAIN_URLS["SPX"])
    chain_gex = gex_from_chain(chain) if chain else None
    if chain_gex:
        src = CHAIN_SOURCE.get(args.chain or CHAIN_URLS["SPX"], "?")
        print("  [chain] SPX 链来源：%s；链快照时间 %s；合约数 %d"
              % (src, chain_gex["trade"],
                 len((chain.get("data", {}).get("options") or []))))

    vix_chain = None
    if args.vix_chain:
        vix_chain = load_chain(args.vix_chain)
    elif not args.no_fetch and chain is not None:
        vix_chain = load_chain(CHAIN_URLS["VIX"])
    vix_chain_gex = None
    if vix_chain:
        vd = vix_chain.get("data", {})
        vix_chain_gex = {"spot": float(vd.get("close") or vd.get("current_price") or 0),
                         "trade": vd.get("last_trade_time", "")[:10]}

    # 期限结构：优先链，其次日线
    term = {}
    for sym, key in (("VIX9D", "vix9d"), ("VIX3M", "vix3m"), ("VIX6M", "vix6m")):
        closes = load_local_daily(hist_dir, sym)
        if closes:
            term[key] = round(closes[max(closes)], 2)
    if not args.no_fetch:
        for sym, key in (("VIX9D", "vix9d"), ("VIX3M", "vix3m"), ("VIX6M", "vix6m")):
            j = load_chain(CHAIN_URLS[sym], allow_browser=False)
            if j and j.get("data", {}).get("close") is not None:
                term[key] = round(float(j["data"]["close"]), 2)

    # 链的最新收盘回填（与 skill 的 drop_nontrading + 链快照补入一致）
    if chain_gex:
        td = dt.date.fromisoformat(chain_gex["trade"])
        spx_closes[td] = chain_gex["spot"]
        if vix_chain_gex:
            vix_closes[td] = vix_chain_gex["spot"]

    if not spx_closes:
        print("[error] 本地没有 SPX 日线数据，无法计算。先联网跑一次（去掉 --no-fetch），"
              "或检查 data-dir 下的 hist/SPX_History.csv。", file=sys.stderr)
        return 2

    m = compute(spx_closes, vix_closes, chain_gex, term)
    print("\n== SPX 市场快照 %s ==" % m["as_of"])
    print(paragraph(m))
    print("\nRV:", json.dumps(m["realized_vol"], ensure_ascii=False))
    if m.get("gex_all_top"):
        print("GEX 最重档位（全到期）:", m["gex_all_top"])
    if not chain_gex:
        print("\n[提示] 没拿到期权链 -> iv30 / GEX 缺失。Cloudflare 防护时可："
              "\n  1) pip install playwright && playwright install chromium（脚本会自动用浏览器兜底）"
              "\n  2) 或在浏览器打开 %s 另存为 JSON，用 --chain 传入" % CHAIN_URLS["SPX"])

    # 写入每日快照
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
    }
    append_snapshot(hist_snap_dir, row)

    if args.json:
        print(json.dumps(m, ensure_ascii=False, indent=1))
    return m


if __name__ == "__main__":
    main()
