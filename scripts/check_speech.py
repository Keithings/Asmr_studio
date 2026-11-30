"""Optional independent ASR screen for spoken text and accidental tag readout."""
import argparse
import hashlib
import json
from pathlib import Path

import whisper


ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument("models", nargs="+", choices=["vox", "nvv", "fish"])
parser.add_argument("--checkpoint", default="large-v3")
parser.add_argument("--whisper-followup", action="store_true")
args = parser.parse_args()
model = whisper.load_model(args.checkpoint)
base = ROOT / ("audio/whisper_followup" if args.whisper_followup else "audio/dry")
paths = [base / "reference_phrase.wav"] if args.whisper_followup else [ROOT / "audio/reference/synthetic.wav"]
for name in args.models:
    paths.extend(sorted((base / name).glob("*/*.wav")))
report = ROOT / "results" / ("whisper-ab-asr.json" if args.whisper_followup else "asr.json")
report.parent.mkdir(parents=True, exist_ok=True)
rows = json.loads(report.read_text(encoding="utf-8")) if report.exists() else {}
for wav in paths:
    key = wav.relative_to(ROOT).as_posix()
    sha = hashlib.sha256(wav.read_bytes()).hexdigest()
    previous = rows.get(key, {})
    if previous.get("sha256") == sha and previous.get("checkpoint") == args.checkpoint:
        continue
    result = model.transcribe(str(wav), language="zh", task="transcribe", temperature=0,
                              condition_on_previous_text=False, verbose=None)
    rows[key] = {"checkpoint": args.checkpoint, "sha256": sha, "transcript": result["text"].strip(),
                 "segments": [{k: s[k] for k in ("start", "end", "avg_logprob", "no_speech_prob")}
                              for s in result["segments"]]}
    tmp = report.with_suffix(".tmp")
    tmp.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(report)
    print(key, result["text"], flush=True)
