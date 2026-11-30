"""Summarize matched Mandarin utterances and ASR flags, without inferring event accuracy."""
import csv
import json
from pathlib import Path

import numpy as np
import parselmouth
import soundfile as sf


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
names = {"vox": "VoxCPM2", "nvv": "NVVSpeech", "fish": "Fish S2-Pro"}
asr = json.loads((RESULTS / "asr.json").read_text(encoding="utf-8"))
with (RESULTS / "manifest.csv").open(encoding="utf-8-sig") as f:
    records = list(csv.DictReader(f))
if not all(asr[row["file"]]["sha256"] == row["sha256"] for row in records):
    raise ValueError("Refresh the ASR screen for the current audio before reporting.")
lines = ["# 首轮声学检查", "", "同一个合成参考音、同一句文字、每种条件一个随机种子。以下数字用于挑选值得回听的差异。", "",
         "| 模型 | 请求 | 时长（秒） | RMS（dBFS） | 检出基频的分析帧 | 自动转写 |",
         "|---|---|---:|---:|---:|---|"]
for rec in records:
    if rec["case"][:2] not in {"01", "02", "03"}:
        continue
    wave, rate = sf.read(ROOT / rec["file"])
    pitch = parselmouth.Sound(wave, sampling_frequency=rate).to_pitch_ac(
        time_step=0.01, pitch_floor=70, pitch_ceiling=500)
    voiced = np.mean(pitch.selected_array["frequency"] > 0)
    rms_db = 20 * np.log10(float(rec["rms"]))
    transcript = asr[rec["file"]]["transcript"]
    lines.append(f"| {names[rec['key']]} | {rec['requested_effect']} | {float(rec['seconds']):.2f} | {rms_db:.1f} | {voiced:.0%} | {transcript or '∅'} |")
lines += ["", "RMS 按整段浮点波形计算。基频使用 Praat 自相关法，范围 70–500 Hz、步长 10 ms，分母包含停顿帧。普通与耳语时间差异也会影响比例。ASR 使用本机 Whisper large-v3，指定中文、温度 0。", "",
          "## 无正文请求", "", "表格显示自动转写。空输出和单字感叹词都需要回听。识别器可能给纯气流或点击声补出文字，也可能漏掉很轻的语音。", "",
          "| 目标 | VoxCPM2 | NVVSpeech | Fish S2-Pro |", "|---|---|---|---|"]
for case in ("08_breath_only","09_long_exhale","10_two_clicks","11_lipsmack_only"):
    group = [r for r in records if r["case"] == case]
    cells = []
    for rec in group:
        transcript = asr[rec["file"]]["transcript"] or "∅"
        cells.append(f"[{float(rec['seconds']):.2f} 秒](../{rec['file']}) · {transcript}")
    lines.append("| " + " | ".join([group[0]["requested_effect"], *cells]) + " |")
lines += ["", "## 优先回听", "",
          "1. 比较每个模型的普通、轻声和耳语。响度下降和基频减少分别记录，再判断气息、齿音与音色是否自然。",
          "2. 依次播放未指定呼吸、句首呼吸、句中呼吸。标出实际听到动作的文字位置。同样的转写可以对应三种不同的表演。",
          "3. 听只有咂嘴或舌击的样本，独立记录动作个数、能否分清唇与舌、有没有多余音节。和有正文版本比较。", "",
          "完整输入和波形校验见 [清单](manifest.csv)，所有转写见 [ASR 记录](asr.json)。"]
(RESULTS / "声学检查.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
