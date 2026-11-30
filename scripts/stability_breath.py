"""Generate six Mandarin texts and paired no-cue, initial and medial breath cases."""
import argparse
import hashlib
import json

import soundfile as sf
import torch

from generate import ROOT, WHISPER, make_vox, save_wav, seed_all

OUT = ROOT / "audio/stability_breath"
REF = ROOT / "audio/whisper_followup/denoised/strong_phrase.wav"
SEEDS = (2026, 2027, 2028)
TEXTS = [
    "灯已经关了。",
    "你听见了吗？",
    "把手放松，肩膀也慢慢放下来。",
    "等一下，听，风吹过树叶了。",
    "我把书翻到下一页，你可以听着纸张的声音，慢慢闭上眼睛。",
    "如果你还没有睡着，就陪我数一数，屋檐上的雨滴落了几下。",
]
FIRST = "闭上眼睛，"
SECOND = "听一听窗外的雨声。"


def conditions(model):
    if model == "vox":
        for i, text in enumerate(TEXTS, 1):
            yield "stability", f"text{i}", text, WHISPER + text
    text = FIRST + SECOND
    yield "breath", "none", text, WHISPER + text
    if model == "nvv":
        before, middle = WHISPER + "[呼吸]" + text, WHISPER + FIRST + "[呼吸]" + SECOND
    else:
        before = "(全程用轻柔的耳语，只有气声，贴近麦克风。开口前轻轻吸一口气)" + text
        middle = "(全程用轻柔的耳语，只有气声，贴近麦克风。说完闭上眼睛后轻轻吸一口气，再继续说)" + text
    yield "breath", "initial", text, before
    yield "breath", "medial", text, middle


def run(key):
    model_dir = ROOT / "models" / key
    generate, rate, options = make_vox(model_dir, False)
    source = json.loads((model_dir / "source.json").read_text())
    ref_hash = hashlib.sha256(REF.read_bytes()).hexdigest()
    for task, case, text, prompt in conditions(key):
        for seed in SEEDS:
            path = OUT / "raw" / task / key / f"{case}_{seed}.wav"
            meta = dict(model=key, revision=source["revision"], seed=seed, task=task, case=case,
                        text=text, prompt=prompt, parameters=options, reference=REF.relative_to(ROOT).as_posix(),
                        reference_sha256=ref_hash)
            if case == "none" and seed == 2028:
                previous = REF.parent / "rain" / f"{key}_2028.wav"
                record = json.loads(previous.with_suffix(".json").read_text(encoding="utf8"))
                assert all(record[k] == meta[k] for k in ("revision","seed","prompt","reference_sha256","parameters"))
                assert hashlib.sha256(previous.read_bytes()).hexdigest() == record["sha256"]
                audio, actual_rate = sf.read(previous, dtype="float32")
                assert actual_rate == rate
                meta["reused_from"] = previous.relative_to(ROOT).as_posix()
            else:
                seed_all(seed)
                with torch.inference_mode():
                    audio = generate(prompt, reference=REF)
            meta.update(save_wav(path, audio, rate))
            path.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf8")
            print(key, case, seed, meta["seconds"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=["vox","nvv"])
    run(p.parse_args().model)
