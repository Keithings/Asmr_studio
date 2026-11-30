"""Create blinded listening copies, response sheets, and a separate reference key."""
import csv
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import parselmouth
import pyloudnorm as pyln
import soundfile as sf

OUT = Path(__file__).resolve().parents[1] / "audio/stability_breath"
BLIND = OUT / "blind"
BLIND.mkdir(exist_ok=True)
asr = json.loads((OUT / "asr.json").read_text(encoding="utf8"))
records = []
for path in sorted((OUT / "raw").rglob("*.wav")):
    r = json.loads(path.with_suffix(".json").read_text(encoding="utf8"))
    assert r["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    wave, rate = sf.read(path)
    assert rate == 48000 and np.isfinite(wave).all() and len(wave) == r["frames"]
    p = parselmouth.Sound(wave, sampling_frequency=rate).to_pitch_ac(time_step=.01, pitch_floor=70, pitch_ceiling=500)
    r.update(path=path, f0_percent=round(100*np.mean(p.selected_array["frequency"]>0),1), **asr[r["sha256"]])
    records.append(r)
assert len({r["sha256"] for r in records}) == 36
rng = random.Random(287014)
intro = ["# 中文耳语盲听", "", "每段音频只调整整段增益以匹配响度。用同一副耳机和固定播放音量。", ""]
tablets = []
key_rows = []
for task, prefix in [("stability","A"),("breath","B")]:
    group = [r for r in records if r["task"] == task]
    assert len(group) == 18
    rng.shuffle(group)
    if task == "stability":
        intro += ["## A 组 · 耳语稳定性", "", "每条判断三项：像耳语、字清楚、愿意继续听。各填“是 / 否 / 拿不准”。", ""]
    else:
        intro += ["", "## B 组 · 吸气落点", "", "听到吸气时标“句首 / 闭上眼睛之后 / 其他位置 / 多处”。也可填“没听到 / 拿不准”。只出现停顿时请记为没听到吸气。再记接回耳语是否自然。", ""]
    playlist = ["#EXTM3U"]
    for i, r in enumerate(group,1):
        label = f"{prefix}{i:02d}"
        wav, sr = sf.read(r["path"])
        loudness = pyln.Meter(sr).integrated_loudness(wav)
        assert np.isfinite(loudness)
        gain = min(10**((-25-loudness)/20),.98/np.max(abs(wav)))
        name = label + ".wav"
        sf.write(BLIND / name, wav*gain, sr, subtype="PCM_24")
        check, _ = sf.read(BLIND / name)
        assert np.max(abs(check-wav*gain)) < 2e-7
        intro.append(f"- [{label}]({name})" + (f"　{r['text']}" if task == "stability" else ""))
        playlist.extend([f"#EXTINF:-1,{label}",name])
        tablets.append([label,"","","","","",""])
        key_rows.append([label,r["model"],r["case"],r["seed"],r["text"],r["seconds"],r["f0_percent"],r["transcript"],r["matches"],r["path"].relative_to(OUT).as_posix()])
    (BLIND/f"{prefix}.m3u8").write_text("\n".join(playlist)+"\n",encoding="utf8")
intro.extend(["","可在 [评分表](评分.csv) 填写判断，或直接在聊天里说出编号和听感。"])
intro.extend(["", "## 三条一组的快速试听", "", "按所列编号播放，每段之间间隔一秒。"])
for task, prefix in [("stability", "A"), ("breath", "B")]:
    if task == "stability":
        selected = [row[0] for row in key_rows if row[2] == "text3"]
    else:
        selected = [row[0] for row in key_rows if row[0].startswith("B") and row[1] == "vox" and row[3] == 2028]
    assert len(selected) == 3
    parts = [sf.read(BLIND / (code + ".wav"))[0] for code in selected]
    gap = np.zeros(48000)
    combined = np.concatenate([parts[0],gap,parts[1],gap,parts[2]])
    filename = prefix + "_quick.wav"
    sf.write(BLIND / filename, combined, 48000, subtype="PCM_24")
    assert sf.info(BLIND / filename).frames == len(combined)
    intro.append(f"- [{prefix} 组快速试听]({filename})　" + " → ".join(selected))
    print(prefix, selected)
(BLIND/"试听.md").write_text("\n".join(intro)+"\n",encoding="utf8")
for path, header, rows in [(BLIND/"评分.csv",["编号","像耳语","字清楚","愿意继续听","吸气位置","衔接自然","备注"],tablets),
                          (OUT/"揭盲与自动检查.csv",["编号","模型","条件","种子","正文","秒","基频检出帧百分比","ASR","正文一致","干声路径"],key_rows)]:
    if path == BLIND/"评分.csv" and path.exists():
        continue
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
for task in ("stability","breath"):
    subset=[r for r in records if r["task"]==task]
    print(task,sum(r["matches"] for r in subset),"/",len(subset))
    for r in subset:
        if not r["matches"]:
            print(r["model"],r["case"],r["seed"],r["text"],"=>",r["transcript"])
