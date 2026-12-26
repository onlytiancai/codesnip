#!/usr/bin/env python3
"""把带音频映射的 vocab.json 打包成可被 file:// 直接加载的 vocab.js。"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "site" / "data" / "vocab.json"
DST = ROOT / "site" / "data" / "vocab.js"

data = json.loads(SRC.read_text(encoding="utf-8"))
DST.write_text("window.VOCAB_DATA=" + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + ";\n", encoding="utf-8")
print(f"Wrote {DST} ({DST.stat().st_size/1024/1024:.2f} MB), {len(data)} books")
