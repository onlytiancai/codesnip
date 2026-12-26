#!/usr/bin/env python3
"""清洗原始词表：合并同单元板块、规范化中文提示、去重。"""
import json
import re
from collections import OrderedDict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw_vocab.json"
OUT = ROOT / "data" / "vocab.json"

POS = r"(?:ordinal\s+num|combining\s+form|linking\s+v|phrase|phr\.?v|phr|det|excl|perp|prefix|erj|vt|vi|adj|adv|prep|pron|conj|num|art|int|aux|modal|pl|abbr|n|v)"
POS_PREFIX = re.compile(r"^\s*(?:" + POS + r"[\.\s&/、]*)+\s*", re.I)
POS_ANY = re.compile(r"(?:" + POS + r")\.", re.I)
CN_SPLIT = re.compile(r"[；;，,、。/｜|]")
CN_PAREN = re.compile(r"[（(][^）)]*[）)]")


def strip_pos(s: str) -> str:
    prev = None
    while prev != s:
        prev = s
        s = POS_PREFIX.sub("", s).strip()
    return s


def cn_prompt(cn: str) -> str:
    """提取用于「听中文写英文」的简短中文提示（首个核心义项）。"""
    s = strip_pos(cn.strip())
    # 优先整体去掉括号注释，再按义项切分，避免顿号把括号拆断
    clean = strip_pos(CN_PAREN.sub("", s))
    for p in CN_SPLIT.split(clean):
        p = strip_pos(p).strip(" 　:：!！?？·-—…\"'")
        if p and not re.fullmatch(r"[\W_]+", p):
            return p[:14]
    # 回退：若全部内容都在括号里，取括号内文字
    for m in CN_PAREN.finditer(s):
        inner = m.group(0).strip("（）() ")
        if inner and not re.fullmatch(r"[\W_]+", inner):
            return inner[:14]
    fallback = POS_ANY.sub("", CN_PAREN.sub("", cn)).strip(" 　:：!！?？·-—…")
    return fallback[:14] or cn[:14]


def unit_key(title: str, idx: int):
    m = re.search(r"(Starter\s*Unit|Unit|Module|Lesson|Review)\s*([0-9A-Za-z]+)", title, re.I)
    if m:
        kind = m.group(1).lower().replace(" ", "")
        return f"{kind}{m.group(2).lower()}"
    return f"u{idx+1}"


def is_proper_noun(en: str, cn: str) -> bool:
    if re.search(r"[（(][^）)]*(人名|地名|姓氏|女名|男名|国家|城市|语言|星期|月份)", cn):
        return True
    if re.search(r"(人名|姓氏|女名|男名)", cn) and len(en.split()) <= 2:
        return True
    return False


def main():
    raw = json.loads(RAW.read_text(encoding="utf-8"))
    out = []
    stats = {"books": 0, "units": 0, "words": 0, "names": 0, "dups": 0}
    for b in raw:
        grouped = OrderedDict()
        for u in b["units"]:
            key = unit_key(u["title"], len(grouped))
            if key not in grouped:
                grouped[key] = {
                    "key": key,
                    "title": u["title"],
                    "seen": set(),
                    "words": [],
                }
            g = grouped[key]
            # prefer the most descriptive title (first with a long name)
            if len(u["title"]) > len(g["title"]) and not re.search(r"(Developing|Wrapping Up|Preparing|from primary school)", u["title"]):
                g["title"] = u["title"]
            for w in u["words"]:
                en = w["en"].strip()
                cn = w["cn"].strip()
                if len(en) > 60 or len(cn) > 160 or not re.search(r"[A-Za-z]", en):
                    continue
                sig = (en.lower(), cn)
                if sig in g["seen"]:
                    stats["dups"] += 1
                    continue
                g["seen"].add(sig)
                name = is_proper_noun(en, cn)
                if name:
                    stats["names"] += 1
                g["words"].append({
                    "en": en,
                    "cn": cn,
                    "prompt": cn_prompt(cn),
                    "ph": w.get("ph", ""),
                    "name": name,
                })
        units = []
        for g in grouped.values():
            if not g["words"]:
                continue
            units.append({
                "key": g["key"],
                "title": g["title"],
                "words": g["words"],
                "count": len(g["words"]),
            })
        book = {
            "version": b["version"],
            "versionName": b["versionName"],
            "versionNote": b["versionNote"],
            "book": b["book"],
            "bookName": b["bookName"],
            "label": f"{b['versionName']} · {b['bookName']}",
            "sourceUrl": b["sourceUrl"],
            "unitCount": len(units),
            "wordCount": sum(u["count"] for u in units),
            "units": units,
        }
        out.append(book)
        stats["books"] += 1
        stats["units"] += len(units)
        stats["words"] += book["wordCount"]
    OUT.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(stats)
    print("size:", round(OUT.stat().st_size / 1024 / 1024, 2), "MB")
    # sample prompts
    sample = [w for b in out[:3] for u in b["units"][:2] for w in u["words"][:15]]
    for w in sample[:15]:
        print(f"  {w['en']:20s} -> {w['prompt']:15s} | {w['cn'][:50]}")


if __name__ == "__main__":
    main()
