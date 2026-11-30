"""Build level-matched clips and summarize repeated whisper prompt experiments."""
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
import pyloudnorm
import soundfile as sf
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "audio/whisper_followup"
RATE = 48000
meter = pyloudnorm.Meter(RATE)
reports = json.loads((ROOT / "results/whisper-ab-asr.json").read_text(encoding="utf8"))


def matched(path):
    wave, sr = sf.read(path)
    d = math.gcd(sr, RATE)
    wave = resample_poly(wave, RATE // d, sr // d)
    db = meter.integrated_loudness(np.pad(wave, (0, max(0, RATE // 2 - len(wave)))))
    if not np.isfinite(db):
        raise ValueError(f"No measurable loudness: {path}")
    return wave * 10 ** ((-25 - db) / 20)


def reel(name, paths):
    clips = []
    for path in paths:
        if clips:
            clips.append(np.zeros(round(RATE * .6)))
        clips.append(matched(path))
    wave = np.concatenate(clips)
    wave /= max(1, np.max(np.abs(wave)) / .98)
    dest = OUT / name
    sf.write(dest, wave, RATE, subtype="PCM_24")
    assert sf.info(dest).frames == len(wave)


def expected(s):
    return re.sub(r'[^\u4e00-\u9fff]', '', s).translate(str.maketrans("過麼樣", "过么样")) == "今天过得怎么样"


lines = ["# 耳语提示与参考录音对照", "",
         "目标句为“今天过得怎么样？”。随机种子为 2026、2027、2028。表中数字为 Praat 检出基频的分析帧占比，按种子顺序列出；停顿也计入分母。较低的数值表明周期性减少，听感和发音清晰度需另行判断。", "",
         "普通参考取自上轮合成人声。真人耳语取自 DeepASMR-DB 中文训练集第 0 条开头 5.92 秒，参考文字为“希望今天的你可以睡个好觉”。这两段参考时长相同，说话人、文字和录音条件均有变化。该对照用于选择可用输入。单独判断耳语发声方式的因果影响，需要同一说话人录制同一句普通声和耳语。[语料来源](https://huggingface.co/datasets/Leying/DeepASMR-dataset) · [真人参考节选](../audio/whisper_followup/reference_phrase.wav)", "",
         "| 模型 | 参考录音 | 提示 | 三次基频检出率 | ASR 正文一致 | 种子 2026 干声 |",
         "|---|---|---|---|---:|---|"]
for key in ("fish", "vox", "nvv"):
    for ref in ("normal", "whisper"):
        styles = ("original", "alternative", "descriptive") if key == "fish" else ("original", "alternative")
        for style in styles:
            cell = f"{ref}_{style}"
            records = [json.loads((OUT / key / str(seed) / f"{cell}.json").read_text(encoding="utf8")) for seed in (2026,2027,2028)]
            rates, hits = [], 0
            for row in records:
                path = OUT / key / str(row["seed"]) / f"{cell}.wav"
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                asr = reports[path.relative_to(ROOT).as_posix()]
                assert digest == asr["sha256"] == row["sha256"]
                rates.append(f"{100*row['detected_pitch_fraction']:.0f}%")
                hits += int(expected(asr["transcript"]))
            link = f"../audio/whisper_followup/{key}/2026/{cell}.wav"
            phrase = records[0]["prompt"].replace("<|speaker:0|>", "").removesuffix("今天过得怎么样？")
            lines.append(f"| {key} | {'普通' if ref == 'normal' else '真人耳语'} | {phrase} | {' / '.join(rates)} | {hits}/3 | [播放]({link}) |")
lines += ["", "## 等响度试听", "", "固定使用种子 2026，每段以 ITU-R BS.1770 综合响度对齐，间隔 0.6 秒，全组共用防削波增益。原始输出在上表。", ""]
for key in ("fish","vox","nvv"):
    directory = OUT / key / "2026"
    paths = [directory / f"{ref}_{style}.wav" for ref in ("normal","whisper") for style in ("original","alternative")]
    reel(f"{key}_ab.wav", paths)
    lines.append(f"- [{key} 四段](../audio/whisper_followup/{key}_ab.wav)：普通参考＋原提示、普通参考＋改写、真人耳语参考＋原提示、真人耳语参考＋改写。")
reel("fish_prompt_only.wav", [OUT/"fish/2026"/f"normal_{s}.wav" for s in ("original","alternative","descriptive")])
lines.append("- [Fish 只改提示](../audio/whisper_followup/fish_prompt_only.wav)：普通参考固定，依次为原标签、官方扩展标签、详细描述。")
reel("fish_reference_only.wav", [OUT/"fish/2026"/f"{r}_original.wav" for r in ("normal","whisper")])
lines.append("- [Fish 只换参考](../audio/whisper_followup/fish_reference_only.wav)：固定原标签，先普通参考，后真人耳语参考。")
lines += ["", "## 本轮判断", "",
          "Fish 使用普通参考时，三种提示在三个种子下的基频检出率都在 74% 到 79% 之间。保留原提示只换为耳语参考，三个种子降到 22% 到 38%。在该耳语参考上，详细气声描述进一步降到 9% 到 26%。这说明改词的作用取决于参考音。", "",
          "Vox 原提示在普通参考上的三次结果分别约为 60%、49%、6%，说明一次采样不足以刻画模型的耳语能力。保留 Vox 作为耳语主对照，Fish 用真实耳语参考作为条件对照，NVV 继续评估句中呼吸和咂嘴。发声自然度以等响度试听为准。", "",
          "复现时依次运行 `scripts/whisper_ab.py fish`、`scripts/whisper_ab.py vox` 和 `scripts/whisper_ab.py nvv`，使用项目 .venv。随后在 Whisper 环境用 `scripts/check_speech.py fish vox nvv --whisper-followup` 检查正文，再用项目 .venv 运行 `scripts/whisper_listen.py`。"]
(ROOT / "results/耳语提示复测.md").write_text("\n".join(lines)+"\n", encoding="utf8")
