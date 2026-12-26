#!/usr/bin/env python3
"""为词库批量预生成英文读音与中文释义 MP3（edge-tts，支持断点续传）。"""
import asyncio
import hashlib
import json
import sys
import time
from pathlib import Path

import edge_tts

ROOT = Path(__file__).resolve().parent.parent
VOCAB_IN = ROOT / "data" / "vocab.json"
VOCAB_OUT = ROOT / "site" / "data" / "vocab.json"
EN_DIR = ROOT / "site" / "audio" / "en"
ZH_DIR = ROOT / "site" / "audio" / "zh"

EN_VOICE = "en-US-AriaNeural"
ZH_VOICE = "zh-CN-XiaoxiaoNeural"
CONCURRENCY = 12


def h(text: str) -> str:
    return hashlib.sha1(text.strip().lower().encode("utf-8")).hexdigest()[:14]


def clean_en(text: str) -> str:
    return text.replace("...", " ").replace("…", " ").replace("  ", " ").strip()


def clean_zh(text: str) -> str:
    return text.replace("……", " ").replace("...", " ").strip()


async def synth(sem, text, voice, path, rate="-8%"):
    if path.exists() and path.stat().st_size > 200:
        return True
    async with sem:
        for attempt in range(4):
            try:
                await edge_tts.Communicate(text, voice, rate=rate).save(str(path))
                if path.stat().st_size > 200:
                    return True
            except Exception as e:
                if attempt == 3:
                    print(f"FAIL {text[:40]}: {e}", flush=True)
                await asyncio.sleep(1.5 * (attempt + 1))
    return False


async def main(limit=0):
    EN_DIR.mkdir(parents=True, exist_ok=True)
    ZH_DIR.mkdir(parents=True, exist_ok=True)
    VOCAB_OUT.parent.mkdir(parents=True, exist_ok=True)
    books = json.loads(VOCAB_IN.read_text(encoding="utf-8"))

    en_texts = sorted({w["en"] for b in books for u in b["units"] for w in u["words"]})
    zh_texts = sorted({w["prompt"] for b in books for u in b["units"] for w in u["words"]})
    if limit:
        en_texts = en_texts[:limit]
        zh_texts = zh_texts[:limit]
    print(f"EN unique: {len(en_texts)}, ZH unique: {len(zh_texts)}", flush=True)

    sem = asyncio.Semaphore(CONCURRENCY)
    t0 = time.time()
    tasks = []
    for t in en_texts:
        tasks.append(synth(sem, clean_en(t), EN_VOICE, EN_DIR / f"{h(t)}.mp3", "-10%"))
    for t in zh_texts:
        tasks.append(synth(sem, clean_zh(t), ZH_VOICE, ZH_DIR / f"{h(t)}.mp3", "-5%"))

    done = 0
    failed = 0
    for coro in asyncio.as_completed(tasks):
        ok = await coro
        done += 1
        if not ok:
            failed += 1
        if done % 500 == 0 or done == len(tasks):
            el = time.time() - t0
            print(f"  {done}/{len(tasks)}  failed={failed}  {el:.0f}s  ({done/max(el,1):.1f}/s)", flush=True)

    # Annotate vocab with audio hashes
    for b in books:
        for u in b["units"]:
            for w in u["words"]:
                w["ae"] = h(w["en"])
                w["az"] = h(w["prompt"])
    VOCAB_OUT.write_text(json.dumps(books, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    size_en = sum(p.stat().st_size for p in EN_DIR.glob("*.mp3")) / 1024 / 1024
    size_zh = sum(p.stat().st_size for p in ZH_DIR.glob("*.mp3")) / 1024 / 1024
    print(f"DONE in {time.time()-t0:.0f}s, failed={failed}, EN {size_en:.1f}MB, ZH {size_zh:.1f}MB")
    print(f"Wrote {VOCAB_OUT}")


if __name__ == "__main__":
    lim = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    asyncio.run(main(lim))
