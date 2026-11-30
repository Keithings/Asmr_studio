"""Check the actual spoken words in the stability and breath samples."""
import json
import re
from pathlib import Path

import whisper
from zhconv import convert

root = Path(__file__).resolve().parents[1] / "audio/stability_breath"
files = sorted((root / "raw").rglob("*.wav"))
assert len(files) == 36
model = whisper.load_model("large-v3")


def lexical(text):
    return re.sub(r"[^\u4e00-\u9fff0-9a-z]", "", convert(text, "zh-cn").lower())


rows = {}
for path in files:
    rec = json.loads(path.with_suffix(".json").read_text(encoding="utf8"))
    result = model.transcribe(str(path), language="zh", temperature=0, verbose=None, condition_on_previous_text=False)
    heard = result["text"].strip()
    rows[rec["sha256"]] = dict(transcript=heard, matches=lexical(heard) == lexical(rec["text"]))
    print(path.stem, heard, flush=True)
(root / "asr.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf8")
