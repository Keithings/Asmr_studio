"""Reduce the stationary floor in the DeepASMR reference and export matched A/B audio."""
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import ndimage, signal


BASE = Path(__file__).resolve().parents[1] / "audio/whisper_followup"
OUT = BASE / "denoised"
OUT.mkdir(exist_ok=True)
original, sr = sf.read(BASE / "reference_human.wav")
length = sf.info(BASE / "reference_phrase.wav").frames
assert np.array_equal(original[:length], sf.read(BASE / "reference_phrase.wav")[0])
filtered = signal.sosfiltfilt(signal.butter(3, 55, "highpass", fs=sr, output="sos"), original)
params = dict(fs=sr, nperseg=1024, noverlap=768)
freq, t, spectrum = signal.stft(filtered, **params)
power = abs(spectrum)**2
profile_mask = ((t > 1.03) & (t < 1.34)) | ((t > 6.04) & (t < 6.35))
noise = np.median(power[:, profile_mask], axis=1, keepdims=True) / np.log(2)
smooth = ndimage.gaussian_filter(power, sigma=(1.2, 1.6))
noise = ndimage.gaussian_filter1d(noise, 1.2, axis=0)
ratio = smooth / np.maximum(noise, 1e-18)
clips = [original[:length]]


def db(x):
    return 10*np.log10(np.mean(x**2) + 1e-18)


def interval(x, start, end):
    return x[round(sr*start):round(sr*end)]


def write(name, x):
    assert np.isfinite(x).all() and np.max(abs(x)) < 1
    dest = OUT / name
    sf.write(dest, x, sr, subtype="PCM_24")
    y, read_sr = sf.read(dest)
    assert read_sr == sr and y.shape == x.shape and np.max(abs(y-x)) < 2e-7


for name, max_db, threshold in [("gentle", 9, 1.7), ("strong", 16, 2.5)]:
    floor = 10**(-max_db/20)
    gain = floor + (1-floor) * np.maximum(ratio-1, 0) / (np.maximum(ratio-1, 0) + threshold)
    gain = ndimage.gaussian_filter(gain, sigma=(.7, 1))
    _, cleaned = signal.istft(spectrum*gain, **params)
    cleaned = cleaned[:len(original)]
    write(name + "_full.wav", cleaned)
    write(name + "_phrase.wav", cleaned[:length])
    print(name, "pause RMS change dB", round(db(interval(cleaned, 2.68, 2.96))-db(interval(original, 2.68, 2.96)), 1))
    # Match the active syllables' 300 Hz–8 kHz level for the listening reel.
    band = signal.butter(3, [300,8000], btype="bandpass", fs=sr, output="sos")
    active_original = interval(signal.sosfiltfilt(band, original), 3.8,5.36)
    active_cleaned = interval(signal.sosfiltfilt(band, cleaned), 3.8,5.36)
    delta = db(active_cleaned)-db(active_original)
    print(name, "active speech-band change dB", round(delta,1))
    clips.append(cleaned[:length]*10**(-delta/20))
gap = np.zeros(round(.6*sr))
reel = np.concatenate([clips[0], gap, clips[1], gap, clips[2]])
write("comparison.wav", reel / max(1, abs(reel).max()/.98))
