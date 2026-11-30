"""Compact acoustic evidence for auditioning time-coded lines of a stereo recording."""
import math
from functools import lru_cache

import numpy as np
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfilt


@lru_cache(maxsize=8)
def analyze_stereo(path, mtime_ns, size):
    # File revision is part of the key in case an existing asset is replaced.
    rate, frame = 8000, 800  # 100 ms bins, indexed from the beginning of the recording
    band = butter(3, [180, 3400], btype="bandpass", fs=rate, output="sos")
    chunks, directions = [], []
    with sf.SoundFile(path) as src:
        if src.channels != 2:
            return {"channels": src.channels}
        divisor = math.gcd(rate, src.samplerate)
        for block in src.blocks(blocksize=8 * src.samplerate, dtype="float32", always_2d=True):
            audio = resample_poly(block, rate // divisor, src.samplerate // divisor, axis=0)
            audio = sosfilt(band, audio, axis=0)
            audio = np.pad(audio, ((0, -len(audio) % frame), (0, 0))).reshape(-1, frame, 2)
            left, right = audio[:, :, 0], audio[:, :, 1]
            power = np.mean(audio ** 2, axis=1)
            db = 10 * np.log10(np.maximum(power, 1e-14))
            balance = db[:, 0] - db[:, 1]
            audible = np.max(db, axis=1) > -62
            side = np.full(len(audio), ".", dtype="U1")
            side[audible] = "C"
            side[audible & (balance >= 3)] = "L"
            side[audible & (balance <= -3)] = "R"
            directions.append("".join(side))
            # Allow a small interaural delay and polarity reversal before calling two signals different.
            pad = 16
            center = left[:, pad:-pad]
            energy = np.sum(center ** 2, axis=1)
            similarity = np.zeros(len(audio))
            for offset in range(2 * pad + 1):
                shifted = right[:, offset:offset + center.shape[1]]
                norm = np.sqrt(energy * np.sum(shifted ** 2, axis=1))
                corr = np.abs(np.sum(center * shifted, axis=1)) / np.maximum(norm, 1e-12)
                similarity = np.maximum(similarity, corr)
            flags = np.full(len(audio), ".", dtype="U1")
            flags[audible & (balance > 5)] = "L"
            flags[audible & (balance < -5)] = "R"
            different = (np.min(db, axis=1) > -62) & (np.abs(balance) < 14) & (similarity < .55)
            flags[different] = "D"
            chunks.append("".join(flags))
        return {"channels": 2, "step": frame / rate, "duration": len(src) / src.samplerate,
                "activity": "".join(chunks), "direction": "".join(directions)}
