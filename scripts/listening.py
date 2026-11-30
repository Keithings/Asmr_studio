"""Create headphone demos and listening index from verified dry runs."""
import csv
import hashlib
import json
import math
from pathlib import Path

import h5py
import numpy as np
import soundfile as sf
from scipy.signal import fftconvolve, resample_poly


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
HRTF = ROOT / "assets/hrtf/mit_kemar_normal_pinna.sofa"
MODELS = {"vox": "VoxCPM2 原版", "nvv": "NVVSpeech 专项", "fish": "Fish S2-Pro"}


def stereo_motion(source, rate):
    """Crossfade measured horizontal HRIRs with continuous angular weights."""
    with h5py.File(HRTF, "r") as data:
        sr = int(data["Data.SamplingRate"][0])
        pos = data["SourcePosition"][:]
        irs = data["Data.IR"][:]
        assert np.allclose(data["Data.Delay"][:], 0)
    divisor = math.gcd(rate, sr)
    x = resample_poly(source, sr // divisor, rate // divisor)
    angles = (pos[:, 0] + 180) % 360 - 180
    chosen = np.where(np.isclose(pos[:, 1], 0) & (abs(angles) <= 60.01))[0]
    chosen = chosen[np.argsort(angles[chosen])]
    grid = angles[chosen]
    az = 60 * np.cos(np.linspace(0, np.pi, len(x)))  # SOFA +azimuth is left
    output = np.zeros((len(x) + irs.shape[-1] - 1, 2))
    for i, index in enumerate(chosen):
        basis = np.zeros(len(grid))
        basis[i] = 1
        weighted = x * np.interp(az, grid, basis)
        for ear in range(2):
            output[:, ear] += fftconvolve(weighted, irs[index, ear])
    peak = np.abs(output).max()
    if peak > 0.95:
        output *= 0.95 / peak
    return output, sr


def main():
    RESULTS.mkdir(exist_ok=True)
    by_case, rows = {}, []
    for key in MODELS:
        folder = ROOT / "audio/dry" / key / "2026"
        for meta in sorted(folder.glob("*.json")):
            rec = json.loads(meta.read_text(encoding="utf-8"))
            path = meta.with_suffix(".wav")
            wave, sr = sf.read(path)
            assert sr == rec["sample_rate"] and len(wave) == rec["frames"]
            assert hashlib.sha256(path.read_bytes()).hexdigest() == rec["sha256"]
            assert wave.ndim == 1 and np.isfinite(wave).all() and np.max(abs(wave)) > 0
            by_case.setdefault((rec["case"], rec["requested_effect"]), {})[key] = path
            rows.append({"key": key, "file": path.relative_to(ROOT).as_posix(), **rec})
    if len(rows) != 33 or len({r["sha256"] for r in rows}) != 33 or any(len(v) != 3 for v in by_case.values()):
        raise ValueError("Expected 11 distinct outputs for each of 3 models")
    if len({r["reference_sha256"] for r in rows}) != 1:
        raise ValueError("Voice reference differs across runs")
    with (RESULTS / "manifest.csv").open("w", encoding="utf-8-sig", newline="") as f:
        fields = ["key","case","requested_effect","file","prompt","model","revision","seed","seconds",
                  "sample_rate","frames","rms","peak","sha256","reference_sha256"]
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    lines = ["# ASMR 模型试听", "", "建议戴耳机，从较低音量开始。每行是同一个目标。链接打开本地 WAV，文件名表示请求的效果。原始幅度保存在干声里。", "",
             "| 目标 | VoxCPM2 原版 | NVVSpeech 专项 | Fish S2-Pro |", "|---|---|---|---|"]
    playlist = ["#EXTM3U"]
    for (case, label), files in sorted(by_case.items()):
        links = []
        for key, path in files.items():
            relative = "../" + path.relative_to(ROOT).as_posix()
            links.append(f"[播放]({relative})")
            playlist.extend([f"#EXTINF:-1,{case} {MODELS[key]} {label}", relative])
        lines.append("| " + " | ".join([label, *links]) + " |")
    (RESULTS / "compare.m3u8").write_text("\n".join(playlist) + "\n", encoding="utf-8")
    lines += ["", "## 耳机空间演示", "", "使用每个模型的同一条耳语干声，从左 60° 经正前方移到右 60°。采用 MIT KEMAR 实测脉冲响应，固定测量距离 1.4 m。", ""]
    for key, name in MODELS.items():
        dry = ROOT / f"audio/dry/{key}/2026/03_whisper.wav"
        x, rate = sf.read(dry)
        out, sr = stereo_motion(x, rate)
        path = ROOT / f"audio/spatial/{key}_whisper_left_to_right.wav"
        path.parent.mkdir(exist_ok=True)
        sf.write(path, out, sr, subtype="PCM_24")
        decoded, read_sr = sf.read(path)
        assert read_sr == sr and decoded.shape == out.shape and not np.array_equal(decoded[:,0], decoded[:,1])
        lines.append(f"- {name} · [干声](../{dry.relative_to(ROOT).as_posix()}) · [左右移动](../{path.relative_to(ROOT).as_posix()})")
    lines += ["", "## 三款模型连续试听", "", "每条都依次播放 VoxCPM2、NVVSpeech、Fish S2-Pro，模型间留 0.75 秒静音。转为 48 kHz，保留各模型之间的原始响度差异。", ""]
    for case in ("03_whisper", "05_breath_middle", "11_lipsmack_only"):
        (case_id, label), files = next((k, v) for k, v in by_case.items() if k[0] == case)
        clips = []
        for path in files.values():
            wave, sr = sf.read(path)
            divisor = math.gcd(sr, 48000)
            clips.append(resample_poly(wave, 48000 // divisor, sr // divisor))
        gap = np.zeros(36000)
        joined = np.concatenate([clips[0], gap, clips[1], gap, clips[2]])
        peak = np.max(abs(joined))
        if peak > 0.99:
            joined *= 0.99 / peak
        dest = ROOT / "audio/comparison" / f"{case_id}.wav"
        dest.parent.mkdir(exist_ok=True)
        sf.write(dest, joined, 48000, subtype="PCM_24")
        assert sf.info(dest).frames == len(joined)
        lines.append(f"- [{label}](../{dest.relative_to(ROOT).as_posix()})")
    (RESULTS / "试听索引.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
