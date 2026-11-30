"""Local model jobs and audio assets for the longform voice workbench."""
import json
import os
import re
import subprocess
import sys
import time
import uuid
import math
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import soundfile as sf
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from typing import Literal

from longform_api import (_lf_root, _load_materials, _mat_dir, _mat_add_from_audio, resolve_ref, _audio_props,
                          _LOCK, _ACTIVE, _safe_sid, _load_script, _save_script, _script_dir,
                          _line_sig, _gen_snapshot, _read_json, _write_json)
from drama_runtime import resident

STUDIO = Path(__file__).resolve().parent
ROOT = STUDIO.parents[1]
WORKER = STUDIO / "voice_lab_worker.py"
LABELS = {"split": "拆分声道", "transcribe": "Whisper 转录", "translate": "Qwen 翻译",
          "enhance": "Qwen 提示词增强", "drama": "Drama 3", "auk": "AuK"}


class Segment(BaseModel):
    start: float = Field(ge=0, allow_inf_nan=False)
    end: float = Field(ge=0, allow_inf_nan=False)
    channel: Literal["mix", "left", "right"] = "mix"
    text: str = Field(min_length=1)


class Request(BaseModel):
    action: Literal["split", "transcribe", "translate", "enhance", "drama", "auk"]
    media: str = ""
    start: float = Field(default=0, ge=0, allow_inf_nan=False)
    end: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    channel: Literal["mix", "left", "right", "both"] = "mix"
    language: Literal["auto", "ja", "zh", "en"] = "ja"
    text: str = ""
    reference_text: str = ""
    instruction: str = ""
    target: Literal["drama", "auk"] = "drama"
    segments: list[Segment] = Field(default_factory=list)
    seconds: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    seed: int = Field(default=2032, ge=0, le=2147483647)


def jobs_dir():
    path = Path(_lf_root()) / "voice_jobs"
    path.mkdir(exist_ok=True)
    return path


def save_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def drama_mode():
    return _read_json(Path(_lf_root()) / "drama_loading.json", "resident")


def run_drama(directory, spec, check_cancel=None):
    from voice_lab_worker import run_audio
    server = resident if drama_mode() == "resident" else None
    if server is None:
        resident.stop()
    return run_audio(directory, spec, check_cancel, drama_server=server)


def media_item(mid):
    for item in _load_materials()["items"]:
        if item["id"] == mid:
            return item, Path(_mat_dir()) / Path(item["file"]).name
    raise HTTPException(404, "请先选择导入台中存在的音频素材")


def drama_reference(fields):
    if not isinstance(fields, dict):
        raise HTTPException(400, "参考参数无效")
    if fields.get("library"):
        path = resolve_ref(fields["library"])
        if not path:
            raise HTTPException(400, "音色已移除，请重新选择")
    elif fields.get("media"):
        _, path = media_item(fields.get("media"))
    else:
        raise HTTPException(400, "请在工作台的生成面板选择 Drama 3 参考音色并填写参考原文")
    props = _audio_props(path)
    try:
        start = float(fields.get("start") or 0)
        end = props["dur"] if fields.get("end") in (None, "") else float(fields["end"])
        seed = int(fields.get("seed", 2032))
    except (ValueError, TypeError, OverflowError):
        raise HTTPException(400, "参考时间或种子无效")
    if not math.isfinite(start + end) or not 0 <= start < end <= props["dur"] + .005 or end-start > 30.005:
        raise HTTPException(400, "请选择录音范围内不超过 30 秒的参考片段")
    channel = fields.get("channel", "mix")
    transcript = str(fields.get("reference_text") or "").strip()
    if not transcript or channel not in ("mix", "left", "right") or (channel == "right" and props["channels"] < 2) or not 0 <= seed <= 2147483647:
        raise HTTPException(400, "请检查参考原文、参考声道和种子")
    return dict(action="drama", source=str(path), start=start, end=end, seed=seed,
                reference_text=transcript, channel=channel)


def script_line(sid, uid):
    script = _load_script(_safe_sid(sid))
    line = next((l for l in script["lines"] if l["uid"] == uid and l.get("kind") != "tag"), None)
    if not line or not line.get("out"):
        raise HTTPException(404, "台词还没有生成音频")
    path = Path(_script_dir(sid)) / "audio" / Path(line["out"]).name
    token = f"line:{sid}:{uid}:{_line_sig(line, script)}:{path.stat().st_mtime_ns}"
    return script, line, path, token


def register_voice_lab(app, infer_lock, tts):
    router = APIRouter(prefix="/api/v1/lf/voice")
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="voice-lab")
    @router.get("/engines")
    def engines():
        return {"render": ["drama", "index"], "default": "drama"}

    @router.get("/drama-runtime")
    def drama_status():
        return {"mode": drama_mode(), "state": resident.status()}

    @router.post("/drama-runtime/{action}")
    def change_drama_runtime(action: Literal["resident", "on_demand", "load", "unload"]):
        if not infer_lock.acquire(blocking=False):
            raise HTTPException(409, "请等当前模型任务完成后再切换加载模式")
        try:
            if action in ("resident", "on_demand"):
                _write_json(Path(_lf_root()) / "drama_loading.json", action)
            if action in ("on_demand", "unload"):
                resident.stop()
            elif action == "load":
                if drama_mode() != "resident":
                    raise HTTPException(409, "请先选择常驻模式")
                if tts.loaded:
                    tts.unload()
                resident.load()
            return drama_status()
        finally:
            infer_lock.release()

    @router.post("/scripts/{sid}/lines/{uid}/edit-source")
    def edit_source(sid: str, uid: str):
        with _LOCK:
            if _ACTIVE.get("sid") == sid:
                raise HTTPException(409, "请等本轮生成完成后再编辑台词音频")
            script, line, path, token = script_line(sid, uid)
            data, sr = sf.read(path, dtype="float32", always_2d=True)
            return _mat_add_from_audio(data, sr, line["text"][:25], script["title"],
                                       op="台词原声", parent=token, folder="台词编辑")
    for path in jobs_dir().glob("*/state.json"):
        state = read_json(path)
        if state["status"] in ("running", "queued"):
            save_json(path, dict(state, status="failed", error="服务已重启，请重新提交此任务。"))

    def process(directory, spec, state):
        statefile = directory / "state.json"
        def run_worker():
            exe = sys.executable
            if spec["action"] == "transcribe":
                exe = os.environ.get("ASMR_WHISPER_PYTHON", str(Path.home() / ".conda/envs/whisper/python.exe"))
            env = dict(os.environ, PYTHONUTF8="1", HF_HUB_OFFLINE="1")
            env.pop("PYTHONPATH", None)  # Each engine has its own transformers and torch versions.
            with (directory / "engine.log").open("wb") as log:
                run = subprocess.run([exe, "-u", str(WORKER), str(directory)], cwd=ROOT,
                                     env=env, stdout=log, stderr=subprocess.STDOUT,
                                     creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            if run.returncode:
                tail = (directory / "engine.log").read_bytes()[-1800:].decode("utf8", "replace")
                raise RuntimeError(tail.strip() or f"模型进程退出 ({run.returncode})")
            return read_json(directory / "result.json")

        def execute():
            state["status"] = "running"
            save_json(statefile, state)
            if spec["action"] == "drama":
                result = run_drama(directory, spec)
                save_json(directory / "result.json", result)
            else:
                result = run_worker()
            state["result"] = result
            result["materials"] = []
            for name in result.pop("audio", []):
                path = directory / name
                data, sr = sf.read(path, dtype="float32", always_2d=True)
                label = {"left.wav": "左声道", "right.wav": "右声道"}.get(name, LABELS[spec["action"]])
                item = _mat_add_from_audio(data, sr, f"{state['name']} · {label}", state["name"],
                                           op=label, parent=spec["media"], folder="台词编辑")
                result["materials"].append({"id": item["id"], "name": item["name"], "file": name})
        try:
            if spec["action"] == "split":
                execute()
            else:
                with infer_lock:
                    if spec["action"] != "drama":
                        resident.stop()
                    if tts.loaded:
                        tts.unload()
                    execute()
            state["status"] = "done"
        except Exception as exc:
            state.update(status="failed", error=str(exc))
        finally:
            save_json(statefile, state)

    @router.post("/jobs", status_code=202)
    def submit(req: Request):
        spec = req.model_dump()
        name = LABELS[req.action]
        if req.action in ("split", "transcribe", "drama", "auk"):
            item, path = media_item(req.media)
            info = sf.info(path)
            end = info.duration if req.end is None else req.end
            if end <= req.start or end > info.duration + .02:
                raise HTTPException(400, "片段结束时间必须晚于开始时间，且在音频范围内")
            if (req.action == "split" or req.channel in ("right", "both")) and info.channels < 2:
                raise HTTPException(400, "所选素材是单声道，请选立体声素材或使用原声转录")
            if req.action == "drama" and end - req.start > 30.01:
                raise HTTPException(400, "Drama 3 最多读取 30 秒参考，请选择一段并填写这段对应的原文")
            spec["source"] = str(path)
            name = item["name"]
        if req.action == "drama" and (not req.text.strip() or not req.reference_text.strip()):
            raise HTTPException(400, "请填写参考台词原文和要生成的新台词")
        if req.action in ("enhance", "auk") and not req.instruction.strip():
            raise HTTPException(400, "请填写表演要求或编辑指令")
        if req.action == "enhance" and req.target == "drama" and not req.text.strip():
            raise HTTPException(400, "请填写需要保留的台词")
        if req.action == "translate" and not (req.segments or req.text.strip()):
            raise HTTPException(400, "请先转录或输入待译原文")
        if any(row.end < row.start for row in req.segments):
            raise HTTPException(400, "字幕时间范围无效")
        if req.action == "drama":
            name = re.sub(r"<[^>]+>|\[[^\]]+\]", "", req.text).strip()[:28] or "Drama 3"
        ident = uuid.uuid4().hex
        directory = jobs_dir() / ident
        directory.mkdir()
        state = dict(id=ident, action=req.action, target=req.target, media=req.media, name=name, status="queued", created=time.time())
        if (req.action == "auk" and req.start == 0 and abs(end - info.duration) <= .005
                and str(item.get("parent", "")).startswith("line:")):
            state["line_origin"] = item["parent"]
        save_json(directory / "request.json", spec)
        save_json(directory / "state.json", state)
        executor.submit(process, directory, spec, state.copy())
        return state

    @router.get("/jobs")
    def history():
        paths = sorted(jobs_dir().glob("*/state.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        return [{k: v for k, v in read_json(p).items() if k not in ("result", "error")} for p in paths[:60]]

    def directory_for(ident):
        if not re.fullmatch("[0-9a-f]{32}", ident):
            raise HTTPException(404)
        path = jobs_dir() / ident
        if not (path / "state.json").exists():
            raise HTTPException(404)
        return path

    @router.get("/jobs/{ident}")
    def get_job(ident: str):
        return read_json(directory_for(ident) / "state.json")

    @router.post("/jobs/{ident}/apply")
    def apply_edit(ident: str):
        directory = directory_for(ident)
        job = read_json(directory / "state.json")
        if job["status"] != "done" or job["action"] != "auk" or not job.get("line_origin"):
            raise HTTPException(400, "此结果没有关联的台词")
        _, sid, uid, _, _ = job["line_origin"].split(":")
        with _LOCK:
            if _ACTIVE.get("sid") == sid:
                raise HTTPException(409, "请等待本轮生成完成")
            script, line, path, token = script_line(sid, uid)
            if token != job["line_origin"]:
                raise HTTPException(409, "原句或音频已经更新，请从最新台词重新发起编辑")
            audio = directory / "edited.wav"
            dur = sf.info(audio).duration
            staging = path.with_suffix(".auk.tmp")
            shutil.copyfile(audio, staging)
            os.replace(staging, path)
            line.update(dur=dur, sig=_line_sig(line, script), gen=_gen_snapshot(line, script),
                        status="done", capped=False, err=None)
            _save_script(script)
        return {"sid": sid, "uid": uid, "dur": dur}

    @router.get("/jobs/{ident}/files/{name}")
    def download(ident: str, name: str):
        path = directory_for(ident) / name
        if name not in ("generated.wav", "edited.wav", "left.wav", "right.wav") or not path.is_file():
            raise HTTPException(404)
        return FileResponse(path, media_type="audio/wav", filename=name)

    @app.get("/voice-lab", include_in_schema=False)
    def page():
        return FileResponse(STUDIO / "web/voice-lab.html", headers={"Cache-Control": "no-store"})

    @app.get("/voice-lab-assets/{name}", include_in_schema=False)
    def asset(name: str):
        if name not in ("voice-lab.js", "voice-lab.css"):
            raise HTTPException(404)
        return FileResponse(STUDIO / "web" / name, headers={"Cache-Control": "no-store"})

    app.include_router(router)

