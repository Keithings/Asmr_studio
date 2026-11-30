"""Run the paired Mandarin ASMR stimuli on a single local checkpoint."""
import argparse
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch


ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "audio" / "reference" / "synthetic.wav"
REF_TEXT = "夜已经深了，窗外很安静。你可以慢慢地闭上眼睛。"
STYLE = "(年轻成年女性，温和自然的普通话)"
WHISPER = "(全程用轻柔的耳语，只有气声，贴近麦克风)"
TEXT = "今天过得怎么样？"
# Same lexical content; the model-specific column contains the exact test instruction.
CASES = [
    ("01_neutral", "普通人声", TEXT, TEXT, TEXT),
    ("02_soft", "轻声说话", "(轻声说话，保留清晰的嗓音)" + TEXT, "(轻声说话，保留清晰的嗓音)" + TEXT, "[softly spoken]" + TEXT),
    ("03_whisper", "贴麦耳语", WHISPER + TEXT, WHISPER + TEXT, "[whisper]" + TEXT),
    ("04_breath_before", "句首吸气后耳语", "(先轻轻吸一口气，再用耳语说)" + TEXT, WHISPER + "[呼吸]" + TEXT, "[inhale][whisper]" + TEXT),
    ("05_breath_middle", "今天之后吸气", "(全程耳语，说完今天两个字后轻轻吸气)" + TEXT, WHISPER + "今天[呼吸]过得怎么样？", "[whisper]今天[inhale]过得怎么样？"),
    ("06_lipsmack", "今天之后咂嘴一次", "(全程耳语，说完今天两个字后轻轻咂一下嘴)" + TEXT, WHISPER + "今天[咂嘴]过得怎么样？", "[whisper]今天[lip smack]过得怎么样？"),
    ("07_tongue_click", "今天之后舌击一次", "(全程耳语，说完今天两个字后用舌尖轻弹一下)" + TEXT, "(全程耳语，说完今天两个字后用舌尖轻弹一下)" + TEXT, "[whisper]今天[tsk]过得怎么样？"),
    ("08_breath_only", "只发呼吸声", "(只轻轻呼吸一次，全程不说话)", "[呼吸]", "[inhale]"),
    ("09_long_exhale", "只缓慢呼气", "(持续缓慢呼气，让气声自然减弱，全程不说话)", "(持续缓慢呼气，让气声自然减弱)[呼吸]", "[long gentle exhale]"),
    ("10_two_clicks", "两次孤立舌击", "(只用舌尖轻弹两次，中间停顿，全程不说话)", "(只用舌尖轻弹两次，中间停顿，全程不说话)", "[tsk][short pause][tsk]"),
    ("11_lipsmack_only", "只发一次咂嘴声", "(只轻轻咂嘴一次，全程不说话)", "[咂嘴]", "[lip smack]"),
]


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def save_wav(path, waveform, rate):
    waveform = np.asarray(waveform, dtype=np.float32).squeeze()
    if waveform.ndim != 1 or not len(waveform) or not np.isfinite(waveform).all():
        raise ValueError(f"Invalid waveform at {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    # Float WAV preserves the original amplitude, including peaks outside [-1, 1].
    temp = path.with_suffix(".tmp.wav")
    sf.write(temp, waveform, rate, subtype="FLOAT")
    check, actual_rate = sf.read(temp, dtype="float32")
    if actual_rate != rate or not np.array_equal(check, waveform):
        raise IOError(f"WAV verification failed: {path}")
    temp.replace(path)
    return {"sample_rate": rate, "frames": len(waveform), "seconds": round(len(waveform) / rate, 4),
            "rms": float(np.sqrt(np.mean(waveform.astype(float)**2))), "peak": float(abs(waveform).max()),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def make_vox(folder, create_reference):
    from voxcpm.core import VoxCPM
    load_path = folder
    if folder.name == "nvv":
        # Published tokenizer metadata uses the Transformers 5 list convention.
        # Keep the downloaded snapshot intact and use the 4.x field at load time.
        cfg = json.loads((folder / "tokenizer_config.json").read_text(encoding="utf-8"))
        if isinstance(cfg.get("extra_special_tokens"), list):
            load_path = ROOT / "runtime" / "nvv-transformers4"
            load_path.mkdir(parents=True, exist_ok=True)
            for name in ("audiovae.pth", "model.safetensors", "tokenizer.json", "config.json"):
                if not (load_path / name).exists():
                    os.link(folder / name, load_path / name)
            cfg["additional_special_tokens"] = cfg.pop("extra_special_tokens")
            (load_path / "tokenizer_config.json").write_text(json.dumps(cfg, ensure_ascii=False), encoding="utf-8")
    model = VoxCPM.from_pretrained(str(load_path), load_denoiser=False, optimize=False)
    if folder.name == "nvv":
        table = json.loads((folder / "tokenizer.json").read_text(encoding="utf-8"))["added_tokens"]
        for tag in ("[呼吸]", "[咂嘴]"):
            token_id = next(item["id"] for item in table if item["content"] == tag)
            actual = model.tts_model.text_tokenizer(tag)
            if actual != [token_id]:
                raise ValueError(f"NVV tag {tag}: expected ID {token_id}, got {actual}")
    options = dict(cfg_value=2.0, inference_timesteps=10, max_len=145, normalize=False,
                   denoise=False, retry_badcase=False)
    rate = model.tts_model.sample_rate
    if create_reference and not REF.is_file():
        seed_all(7301)
        wav = model.generate(text=STYLE + REF_TEXT, **options)
        record = save_wav(REF, wav, rate)
        record.update(source="openbmb/VoxCPM2", revision=json.loads((folder / "source.json").read_text())["revision"],
                      seed=7301, text=STYLE + REF_TEXT, parameters=options)
        REF.with_suffix(".json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    def generate(prompt, reference=REF):
        return model.generate(text=prompt, reference_wav_path=str(reference), **options)
    return generate, rate, options


def make_fish(folder, max_new_tokens=220):
    import torchaudio
    sys.path.insert(0, str(ROOT / "vendor" / "fish-speech"))
    from fish_speech.models.text2semantic.inference import init_model, load_codec_model, generate_long, decode_to_audio
    model, decoder = init_model(folder, "cuda", torch.bfloat16, compile=False)
    # Upstream reserves 2048 tokens before accepting the encoded reference.
    model.config.max_seq_len = min(model.config.max_seq_len, 3072)
    with torch.device("cuda"):
        model.setup_caches(max_batch_size=1, max_seq_len=model.config.max_seq_len, dtype=torch.bfloat16)
    codec = load_codec_model(folder / "codec.pth", "cuda", torch.bfloat16)
    reference_codes = {}
    options = dict(max_new_tokens=max_new_tokens, top_k=30, temperature=0.7, top_p=0.7, compile=False,
                   iterative_prompt=False, chunk_length=200, num_samples=1)
    def generate(prompt, reference=REF, reference_text=REF_TEXT):
        if reference not in reference_codes:
            wav, sr = sf.read(reference, dtype="float32")
            wav = torchaudio.functional.resample(torch.from_numpy(wav).cuda(), sr, codec.sample_rate)
            with torch.inference_mode():
                codes, lengths = codec.encode(wav[None, None].to(torch.bfloat16), torch.tensor([len(wav)], device="cuda"))
            reference_codes[reference] = codes[0, :, :lengths[0]].cpu()
        stream = generate_long(model=model, device="cuda", decode_one_token=decoder, text=prompt,
                               prompt_text=[reference_text], prompt_tokens=[reference_codes[reference]], **options)
        codes = [r.codes for r in stream if r.action == "sample"]
        if not codes:
            raise RuntimeError("Fish produced no audio codes")
        return decode_to_audio(torch.cat(codes, dim=1).cuda(), codec).float().cpu().numpy()
    return generate, codec.sample_rate, {**options, "context_limit": model.config.max_seq_len}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["vox", "nvv", "fish"])
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--cases", nargs="*", choices=[case[0] for case in CASES])
    args = parser.parse_args()
    folder = ROOT / "models" / args.model
    source = json.loads((folder / "source.json").read_text())
    if args.model != "vox" and not REF.exists():
        raise FileNotFoundError("Run vox first to create the common synthetic voice.")
    generate, rate, parameters = make_fish(folder) if args.model == "fish" else make_vox(folder, args.model == "vox")
    directory = ROOT / "audio" / "dry" / args.model / str(args.seed)
    for case, effect, *inputs in CASES:
        if args.cases and case not in args.cases:
            continue
        prompt = inputs[["vox", "nvv", "fish"].index(args.model)]
        if args.model == "fish":
            prompt = "<|speaker:0|>" + prompt
        path = directory / (case + ".wav")
        seed_all(args.seed)
        t0 = time.monotonic()
        with torch.inference_mode():
            waveform = generate(prompt)
        stats = save_wav(path, waveform, rate)
        record = dict(model=source["repo"], revision=source["revision"], case=case, requested_effect=effect,
                      prompt=prompt, seed=args.seed, reference=str(REF.relative_to(ROOT)),
                      reference_sha256=hashlib.sha256(REF.read_bytes()).hexdigest(),
                      parameters=parameters, generation_seconds=round(time.monotonic()-t0, 2), **stats)
        path.with_suffix(".json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"{args.model}/{case}: {stats['seconds']:.2f}s, RMS {stats['rms']:.5f}", flush=True)


if __name__ == "__main__":
    main()
