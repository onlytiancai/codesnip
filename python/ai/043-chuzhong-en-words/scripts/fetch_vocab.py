#!/usr/bin/env python3
"""从公开词表站抓取各版本初中英语分单元单词表。"""
import concurrent.futures
import json
import re
from pathlib import Path

import requests
from bs4 import BeautifulSoup

BASE = "https://yyld.51jiaoxi.com"
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "raw_vocab.json"

VERSIONS = {
    "rjxmbb": ("人教版", "新目标 / 2024新教材"),
    "wyb": ("外研版", "新标准 / 新教材"),
    "njylb": ("译林版", "牛津译林"),
    "hjnjb": ("沪教牛津版", "上海教育 / 牛津"),
    "rakpb": ("仁爱版", "仁爱科普"),
    "jjb": ("冀教版", "河北教育"),
    "lkbwsz": ("鲁教版（五四制）", "山东教育 / 五四制 · 2024新课标新版"),
    "bsdb": ("北师大版", "北京师范大学"),
    "yjhwb": ("粤教沪外版", "粤教沪外 / 广州地区"),
}

BOOKS = {
    "liushang": "六年级上册",
    "liuxia": "六年级下册",
    "qishang": "七年级上册",
    "qixia": "七年级下册",
    "bashang": "八年级上册",
    "baxia": "八年级下册",
    "jiushang": "九年级上册",
    "jiuxia": "九年级下册",
    "jiuquan": "九年级全一册",
}

UNIT_RE = re.compile(r"(?:Starter\s*)?(?:Unit|Module|Lesson|Review)\s*[0-9A-Za-z]+", re.I)


def clean(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip()


def parse_unit_title(raw: str, book_code: str, ver_code: str) -> str:
    t = clean(raw)
    # strip trailing descriptors
    for tail in ["单词表音频与中文翻译", "单元单词表与音标释义", "单词表与音标释义", "单元单词表"]:
        t = t.replace(tail, "")
    # strip leading "<版本><册次>英语"
    prefix = VERSIONS[ver_code][0] + BOOKS[book_code] + "英语"
    if t.startswith(prefix):
        t = t[len(prefix):]
    t = re.sub(r"^\d{4}", "", t).strip()  # 2026
    for vname, _ in VERSIONS.values():
        if t.startswith(vname):
            t = t[len(vname):].strip()
    for bname in BOOKS.values():
        if t.startswith(bname):
            t = t[len(bname):].strip()
    t = re.sub(r"^英语", "", t).strip()
    return t or "Unit"


def fetch_one(pair):
    book_code, ver_code = pair
    url = f"{BASE}/{book_code}/{ver_code}_danci.html"
    r = requests.get(url, timeout=30)
    r.encoding = "utf-8"
    r.raise_for_status()
    soup = BeautifulSoup(r.text, "lxml")

    # Traverse document order: heading -> immediately following word list
    units = []
    pending_title = None
    for el in soup.find_all(["h2", "h3", "ul"]):
        if el.name in ("h2", "h3"):
            title = clean(el.get_text(" ", strip=True))
            if "单词表" in title or "词汇" in title:
                pending_title = title
            else:
                pending_title = None
        elif pending_title is not None:
            lis = el.find_all("li", recursive=False)
            if not lis or len(lis) > 200:
                continue
            en_items = [li.select_one("p.en") for li in lis]
            if sum(1 for x in en_items if x is not None) < len(lis) * 0.6:
                continue
            words = []
            for li in lis:
                en_el = li.select_one("p.en")
                cn_el = li.select_one("p.cn")
                ph_el = li.select_one("div.phonetic p.text")
                if not en_el or not cn_el:
                    continue
                en = clean(en_el.get_text(" ", strip=True))
                cn = clean(cn_el.get_text(" ", strip=True))
                ph = clean(ph_el.get_text(" ", strip=True)) if ph_el else ""
                if not en or not cn:
                    continue
                if not re.search(r"[A-Za-z]", en):
                    continue
                # strip leading pos marker from cn e.g. "n. 苹果" -> keep as-is
                words.append({"en": en, "cn": cn, "ph": ph.strip("/ ").strip()})
            if words:
                units.append({
                    "title": parse_unit_title(pending_title, book_code, ver_code),
                    "words": words,
                })
            pending_title = None

    return {
        "version": ver_code,
        "versionName": VERSIONS[ver_code][0],
        "versionNote": VERSIONS[ver_code][1],
        "book": book_code,
        "bookName": BOOKS[book_code],
        "sourceUrl": url,
        "units": units,
    }


def main():
    pairs = set()
    for grade in ["liunianji", "qinianji", "banianji", "jiunianji"]:
        r = requests.get(f"{BASE}/cz/{grade}/", timeout=25)
        r.encoding = "utf-8"
        pairs |= set(re.findall(r"/(liushang|liuxia|qishang|qixia|bashang|baxia|jiushang|jiuxia|jiuquan)/([a-z0-9]+)/", r.text))
    # 六年级页含大量小学六年级教材，仅鲁教版五四制属于五四制初中六年级
    pairs = {p for p in pairs if not p[0].startswith("liu") or p[1] == "lkbwsz"}
    pairs = sorted(pairs)
    print(f"Found {len(pairs)} book-version pairs", flush=True)
    with concurrent.futures.ThreadPoolExecutor(8) as ex:
        results = list(ex.map(fetch_one, pairs))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    total_units = sum(len(x["units"]) for x in results)
    total_words = sum(len(u["words"]) for x in results for u in x["units"])
    print(f"Saved {OUT}: {len(results)} books, {total_units} units, {total_words} words")
    for x in results[:3]:
        print(" ", x["versionName"], x["bookName"], "units:", [u["title"] for u in x["units"]])


if __name__ == "__main__":
    main()
