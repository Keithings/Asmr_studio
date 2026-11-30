"""One loopback llama.cpp TTS server, shared by workbench renders under infer_lock."""
import atexit
import base64
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import secrets
import socket
import subprocess
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.request import build_opener, ProxyHandler, Request

ROOT = Path(__file__).resolve().parents[2]
BIN = ROOT / "runtime/llama-drama3-b12843-vulkan"
WEIGHTS = ROOT / "models/Drama-3-4bpw"
MODEL_ARGS = ["-m", str(WEIGHTS / "drama3-4bpw-k256.gguf"), "-mm", str(WEIGHTS / "mmproj-drama3-q8_0.gguf"),
              "-ngl", "99", "-c", "4096", "-b", "256", "-ub", "128"]


class DramaServer:
    def __init__(self):
        self.proc = None
        self.log = None
        self.phase = "unloaded"
        self.http = build_opener(ProxyHandler({}))

    def status(self):
        proc = self.proc
        return self.phase if proc is not None and proc.poll() is None else "unloaded"

    def stop(self):
        proc = self.proc
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        self.proc = None
        self.phase = "unloaded"
        if self.log:
            self.log.close()
            self.log = None

    def request(self, route, body=None, timeout=2):
        req = Request(self.url + route, data=None if body is None else json.dumps(body).encode(),
                      headers={"Content-Type": "application/json", "Authorization": "Bearer " + self.key})
        with self.http.open(req, timeout=timeout) as response:
            return response.read()

    def load(self, check_cancel=None):
        if self.status() == "ready":
            return
        self.stop()
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        self.url = f"http://127.0.0.1:{port}"
        self.key = secrets.token_hex(24)
        args = [str(BIN / "llama-server.exe"), *MODEL_ARGS, "--host", "127.0.0.1", "--port", str(port),
                "--parallel", "1", "--api-key", self.key, "--no-webui", "--sleep-idle-seconds", "-1"]
        try:
            self.log = tempfile.TemporaryFile()
            self.proc = subprocess.Popen(args, cwd=BIN, stdout=self.log, stderr=subprocess.STDOUT,
                                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            self.phase = "loading"
            deadline = time.monotonic() + 240
            while self.proc.poll() is None:
                if check_cancel:
                    check_cancel()
                try:
                    self.request("/health")
                    self.phase = "ready"
                    return
                except (URLError, TimeoutError, ConnectionError):
                    if time.monotonic() > deadline:
                        raise RuntimeError("Drama 3 加载超时")
                    time.sleep(.25)
            self.log.seek(0)
            tail = self.log.read()[-1800:].decode("utf8", "replace")
            raise RuntimeError("Drama 3 服务启动失败：" + tail)
        except BaseException:
            self.stop()
            raise

    def synthesize(self, prompt, reference, transcript, seed, output, check_cancel=None):
        self.load(check_cancel)
        payload = {"input": prompt, "speaker_ref_b64": base64.b64encode(reference.read_bytes()).decode(),
                   "speaker_ref_text": transcript, "seed": seed, "n_predict": 1800,
                   "top_k": 40, "top_p": .95, "repeat_penalty": 1.0}
        self.phase = "generating"
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(self.request, "/tts", payload, 600)
            try:
                while not future.done():
                    if check_cancel:
                        check_cancel()
                    time.sleep(.15)
                wav = future.result()
                if len(wav) <= 44 or wav[:4] != b"RIFF" or wav[8:12] != b"WAVE":
                    raise RuntimeError("Drama 3 返回的音频无效")
                output.write_bytes(wav)
                self.phase = "ready"
            except HTTPError as exc:
                detail = exc.read().decode("utf8", "replace")[-1200:]
                self.stop()
                raise RuntimeError(f"Drama 3 生成失败 ({exc.code})：{detail}") from exc
            except BaseException:
                self.stop()
                raise


resident = DramaServer()
atexit.register(resident.stop)
