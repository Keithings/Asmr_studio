"""One local model invocation. The parent selects the engine-specific interpreter."""
import contextlib
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
HIDDEN = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def read_clip(req):
    import soundfile as sf
    with sf.SoundFile(req["source"]) as f:
        sr = f.samplerate
        first = round(req["start"] * sr)
        last = f.frames if req["end"] is None else min(f.frames, round(req["end"] * sr))
        f.seek(first)
        return f.read(last - first, dtype="float32", always_2d=True), sr


def transcript_text(text, language):
    text = text.strip()
    if language == "zh":
        from zhconv import convert
        return convert(text, "zh-hans")
    return text


def run_audio(job, req, check_cancel=None, drama_server=None):
    import numpy as np
    import soundfile as sf
    x, sr = read_clip(req)
    action = req["action"]
    if action == "split":
        for channel, filename in enumerate(("left.wav", "right.wav")):
            sf.write(job / filename, x[:, channel], sr, subtype="PCM_24")
        return {"audio": ["left.wav", "right.wav"]}
    if action == "transcribe":
        import whisper
        from scipy.signal import resample_poly
        from math import gcd
        model = whisper.load_model(str(Path.home() / ".cache/whisper/large-v3.pt"))
        channels = ["left", "right"] if req["channel"] == "both" else [req["channel"]]
        segments = []
        for ch in channels:
            mono = x.mean(axis=1) if ch == "mix" else x[:, int(ch == "right")]
            g = gcd(sr, 16000)
            samples = resample_poly(mono, 16000 // g, sr // g)
            result = model.transcribe(samples, task="transcribe", temperature=0,
                                      language=None if req["language"] == "auto" else req["language"])
            language = result.get("language") if req["language"] == "auto" else req["language"]
            for s in result["segments"]:
                if s["text"].strip():
                    begin, finish = min(s["start"], len(x)/sr), min(s["end"], len(x)/sr)
                    if finish <= begin:
                        continue
                    segments.append(dict(start=round(req["start"] + begin, 3),
                                         end=round(req["start"] + finish, 3),
                                         channel=ch, text=transcript_text(s["text"], language)))
        return {"segments": sorted(segments, key=lambda s: (s["start"], s["channel"]))}

    reference = job / "reference.wav"
    ch = req.get("channel", "mix") if action == "drama" else "mix"
    mono = x[:, int(ch == "right")] if ch in ("left", "right") else x.mean(axis=1)
    sf.write(reference, mono, sr, subtype="PCM_16")
    if action == "drama":
        from drama_runtime import BIN, MODEL_ARGS
        prompt = job / "prompt.txt"
        text = req["text"].strip()
        text = text if text.startswith("<|speaker:") else "<|speaker:0|>" + text
        prompt.write_text(text, encoding="utf8")
        transcript = "<|speaker:0|>" + req["reference_text"].strip()
        if drama_server is not None:
            drama_server.synthesize(text, reference, transcript, req["seed"], job/"generated.wav", check_cancel)
            return {"audio": ["generated.wav"]}
        args = [str(BIN/"llama-tts.exe"), *MODEL_ARGS, "-f", str(prompt), "--tts-speaker-file", str(reference),
                "--tts-speaker-text", transcript, "-n", "1800", "--seed", str(req["seed"]), "--output", str(job/"generated.wav")]
        with (job / "drama.log").open("wb") as log:
            proc = subprocess.Popen(args, cwd=job, stdout=log, stderr=subprocess.STDOUT, creationflags=HIDDEN)
            try:
                while proc.poll() is None:
                    if check_cancel:
                        check_cancel()
                    time.sleep(.2)
                if proc.returncode:
                    log.flush()
                    raise RuntimeError((job / "drama.log").read_bytes()[-1200:].decode("utf8", "replace"))
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait()
        return {"audio": ["generated.wav"]}

    sys.path[:0] = [str(ROOT/"runtime/auk-pkgs"), str(ROOT/"vendor/AuK/src")]
    import torch
    from auk.infer.infer_auk import AukInfer
    engine = AukInfer(str(ROOT/"models/AuK/config.yaml"), str(ROOT/"models/AuK/auk_base.safetensors"),
                      qwen_path=str(ROOT/"models/Qwen2.5-Omni-3B"), device="cuda", cpu_offload=True)
    messages = [{"role":"user","content":[{"type":"text","text":req["instruction"]},
                                          {"type":"audio","audio":str(reference)}]}]
    with torch.inference_mode():
        y, rate = engine.generate(messages, audio=(torch.from_numpy(mono), sr),
                                  gen_seconds=req["seconds"] or len(x)/sr, nfe=32, cfg_strength=2.0, seed=req["seed"])
    y = y.detach().float().cpu().numpy().reshape(-1)
    if not len(y) or not np.isfinite(y).all():
        raise RuntimeError("AuK 输出无效")
    sf.write(job/"edited.wav", y, rate, subtype="FLOAT")
    return {"audio": ["edited.wav"]}


@contextlib.contextmanager
def qwen_server(job):
    comfy = Path("D:/BaiduNetdiskDownload/comfyui2/ComfyUI")
    model = Path(os.environ.get("ASMR_QWEN_MODEL", str(comfy/"models/LLM/Qwen3.8/Qwen3.8-27B-Uncensored-Q3_K_M.gguf")))
    node = comfy/"custom_nodes/ComfyUI_Qwen_H3_Prompt"
    if os.environ.get("ASMR_QWEN_SERVER"):
        exe = Path(os.environ["ASMR_QWEN_SERVER"])
    else:
        exe = node/json.loads((node/"runtime_config.json").read_text(encoding="utf8"))["executable"]
    if not model.is_file() or not exe.is_file():
        raise RuntimeError(f"找不到 Qwen 模型或运行器：{model} / {exe}")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    args = [str(exe), "-m", str(model), "--host", "127.0.0.1", "--port", str(port), "-c", "8192",
            "-ngl", "99", "--parallel", "1", "--jinja", "--no-webui", "--alias", "voice-qwen"]
    with (job/"qwen.log").open("wb") as log:
        proc = subprocess.Popen(args, cwd=exe.parent, stdout=log, stderr=subprocess.STDOUT, creationflags=HIDDEN)
        try:
            deadline = time.monotonic()+240
            while time.monotonic()<deadline:
                if proc.poll() is not None:
                    raise RuntimeError((job/"qwen.log").read_bytes()[-1500:].decode("utf8","replace"))
                try:
                    with opener.open(url+"/health", timeout=2) as response:
                        if response.status == 200:
                            break
                except OSError:
                    pass
                time.sleep(.5)
            else:
                raise RuntimeError("Qwen 未能在四分钟内加载")
            yield url, opener
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def ask(server, system, user):
    url, opener = server
    payload = dict(model="voice-qwen", messages=[dict(role="system", content=system),
                   dict(role="user", content=json.dumps(user, ensure_ascii=False))],
                   temperature=.2, max_tokens=4096, chat_template_kwargs={"enable_thinking":False})
    request = urllib.request.Request(url+"/v1/chat/completions", json.dumps(payload).encode(),
                                     headers={"Content-Type":"application/json"})
    with opener.open(request, timeout=480) as response:
        reply = json.load(response)["choices"][0]
    if reply.get("finish_reason") == "length":
        raise RuntimeError("输出达到上下文长度限制，请缩短输入")
    text = reply["message"]["content"].strip()
    if not text:
        raise RuntimeError("Qwen 返回空文本")
    return text


def run_text(job, req):
    with qwen_server(job) as server:
        if req["action"] == "enhance":
            if req["target"] == "auk":
                return {"target": "auk", "text": ask(server, "给人声编辑模型 AuK 写一条简明确切的中文编辑指令。保留用户指定的台词和音色约束，只返回指令。", req["instruction"])}
            # Qwen specifies insertions; the original line is assembled locally and never rewritten.
            src = req["text"]
            reply = ask(server, '给 Drama 3 添加用户明确要求的局部表演标记。普通说话和标点不加标记，未要求放慢就不加 slow。示例：要求“只在轻轻牵着转为耳语”时只输出 [{"quote":"轻轻牵着","tag":"whisper"}]。输出 JSON 数组，每项含 quote（台词原文中的连续片段），并含 tag（whisper、soft、slow、fast、emphasis、stress、forceful 之一）或 cue（简短英文表演要求）。按原文顺序，片段不能重叠，可返回空数组。', {"台词":src,"要求":req["instruction"]})
            edits = json.loads(re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", reply))
            if not isinstance(edits, list):
                raise ValueError("增强结果格式无效")
            parts, pos = [], 0
            for e in edits:
                quote = e["quote"]
                at = src.find(quote, pos)
                if not quote or at < 0:
                    raise ValueError("增强标记未能对应原台词，请调整要求重试")
                parts.append(src[pos:at])
                if e.get("tag") in ("whisper","soft","slow","fast","emphasis","stress","forceful"):
                    parts.append(f"<{e['tag']}>{quote}</{e['tag']}>")
                elif re.fullmatch(r"[\w ,.'-]{1,100}", e.get("cue","")):
                    parts.append(f"[{e['cue']}]{quote}")
                else:
                    raise ValueError("增强标记无效，请调整要求重试")
                pos = at+len(quote)
            return {"target": "drama", "text": "".join(parts)+src[pos:]}
        rows = req["segments"]
        if not rows:
            return {"text": ask(server, "把用户输入翻译成自然、适合朗读的简体中文。忠于原意，只输出译文。",req["text"])}
        # Stable indices preserve simultaneous left/right cues and original timing.
        result = []
        for start in range(0,len(rows),12):
            block = rows[start:start+12]
            prompt = {str(i):row["text"] for i,row in enumerate(block)}
            reply = ask(server, "把每行日语或其他外语译成自然、忠实且适合朗读的简体中文。只返回 JSON 对象，完整保留全部编号作为键，每个值为一行译文。",prompt)
            translated = json.loads(re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", reply))
            if set(translated) != set(prompt) or any(not isinstance(v,str) or not v.strip() for v in translated.values()):
                raise ValueError("译文与字幕行无法一一对应，请重试")
            result.extend(dict(row, translation=translated[str(i)]) for i,row in enumerate(block))
        return {"segments":result}


if __name__ == "__main__":
    directory = Path(sys.argv[1]).resolve()
    request = json.loads((directory/"request.json").read_text(encoding="utf8"))
    result = (run_text if request["action"] in ("translate","enhance") else run_audio)(directory, request)
    (directory/"result.json").write_text(json.dumps(result, ensure_ascii=False), encoding="utf8")

