"""Paired test of the prompt wording and the recording used for conditioning."""
import argparse
import json
from pathlib import Path

import parselmouth
import soundfile as sf
import torch

from generate import ROOT, REF, REF_TEXT, TEXT, WHISPER, make_fish, make_vox, save_wav, seed_all


OUT = ROOT / "audio/whisper_followup"
HUMAN = OUT / "reference_phrase.wav"
HUMAN_TEXT = "希望今天的你可以睡个好觉。"
DIRECT = "(用私语说整句，每个元音都随呼气发出，保持清晰的唇齿音)"
SEEDS = (2026, 2027, 2028)


def prepare_reference():
    if not HUMAN.exists():
        wave, rate = sf.read(OUT / "reference_human.wav", dtype="float32")
        seconds = sf.info(REF).duration
        save_wav(HUMAN, wave[:round(rate * seconds)], rate)


def run(key):
    prepare_reference()
    folder = ROOT / "models" / key
    generate, rate, options = make_fish(folder) if key == "fish" else make_vox(folder, False)
    revision = json.loads((folder / "source.json").read_text())["revision"]
    prompts = [("original", WHISPER), ("alternative", DIRECT)]
    if key == "fish":
        prompts = [("original", "[whisper]"), ("alternative", "[whisper in small voice]"),
                   ("descriptive", "[unvoiced ASMR whisper, close to the microphone, all words carried on a soft exhale]")]
    for seed in SEEDS:
        for ref_name, ref, transcript in [("normal", REF, REF_TEXT), ("whisper", HUMAN, HUMAN_TEXT)]:
            for style, prefix in prompts:
                stem = OUT / key / str(seed) / f"{ref_name}_{style}"
                path = stem.with_suffix(".wav")
                prompt = ("<|speaker:0|>" if key == "fish" else "") + prefix + TEXT
                original = ref_name == "normal" and style == "original" and seed == 2026
                if original:
                    # Identical first-round cell: use the actual waveform heard by the listener.
                    audio, sr = sf.read(ROOT / "audio/dry" / key / str(seed) / "03_whisper.wav", dtype="float32")
                    assert sr == rate
                else:
                    seed_all(seed)
                    with torch.inference_mode():
                        if key == "fish":
                            audio = generate(prompt, reference=ref, reference_text=transcript)
                        else:
                            audio = generate(prompt, reference=ref)
                stats = save_wav(path, audio, rate)
                pitch = parselmouth.Sound(audio, sampling_frequency=rate).to_pitch_ac(
                    time_step=0.01, pitch_floor=70, pitch_ceiling=500)
                f0 = float((pitch.selected_array["frequency"] > 0).mean())
                meta = dict(model=key, revision=revision, seed=seed, reference=ref.relative_to(ROOT).as_posix(),
                            ref_name=ref_name, style=style, prompt=prompt, reused_baseline=original,
                            parameters=options, detected_pitch_fraction=f0, **stats)
                stem.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf8")
                print(key, seed, ref_name, style, f"{100*f0:.0f}%", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=("vox", "fish", "nvv"))
    run(parser.parse_args().model)
