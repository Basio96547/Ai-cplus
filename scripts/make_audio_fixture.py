#!/opt/aic_ref/bin/python
"""Writes the ground-truth fixtures of tests/test_audio.cpp into tests/data/audio/.

Needs the reference venv (real librosa, scipy, soundfile, torch, transformers):
    /opt/aic_ref/bin/python scripts/make_audio_fixture.py

Everything is random-init / synthetic: there are no pretrained weights anywhere, the point is that the C++ code
reproduces what the reference libraries compute for the same inputs. Output files are small float32 little-endian
.f32 arrays plus manifest.json; the C++ test needs no Python.

Signals are defined by closed formulas (a 64-bit LCG for noise, math.sin for tones) that tests/test_audio.cpp
repeats, so long inputs (7 s, 30 s) need not be stored. Keep the two definitions in sync.
"""
import io
import json
import math
import os
import sys

import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests", "data", "audio")
os.makedirs(OUT, exist_ok=True)
MANIFEST = {}
MASK = (1 << 64) - 1


def save(name, arr, dtype=np.float32):
    a = np.ascontiguousarray(arr, dtype=dtype)
    a.astype("<f4" if dtype == np.float32 else dtype).tofile(os.path.join(OUT, name))
    return a


# ----------------------------------------------------------------------------------------------------------------
# deterministic signals (same formulas in tests/test_audio.cpp)
# ----------------------------------------------------------------------------------------------------------------
def lcg_uniform(seed, n):
    """u in [0,1) with 24 random bits, exactly reproducible in C++ (64-bit LCG, Knuth MMIX constants)."""
    x = seed & MASK
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        x = (x * 6364136223846793005 + 1442695040888963407) & MASK
        out[i] = (x >> 40) / 16777216.0
    return out


def q16(x):
    """round to the int16 grid, return float32 in [-1, 1): what a 16-bit WAV of the signal decodes to."""
    q = np.floor(np.asarray(x, dtype=np.float64) * 32768.0 + 0.5)
    q = np.clip(q, -32768, 32767)
    return (q / 32768.0).astype(np.float32)


def sig_silence(n, sr):
    return np.zeros(n, dtype=np.float32)


def sig_noise(n, sr, seed=7):
    return q16((lcg_uniform(seed, n) - 0.5) * 0.5)


def sig_chirp(n, sr):
    f0, f1 = 100.0, 0.45 * sr
    T = n / sr
    k = (f1 - f0) / T
    out = np.empty(n)
    for i in range(n):
        t = i / sr
        out[i] = 0.5 * math.sin(2.0 * math.pi * (f0 * t + 0.5 * k * t * t))
    return q16(out)


def sig_speech(n, sr, seed=11):
    """Voiced-speech-like: gliding f0 with 10 harmonics, syllable envelope, a little noise."""
    u = lcg_uniform(seed, n)
    out = np.empty(n)
    w = 2.0 * math.pi
    for i in range(n):
        t = i / sr
        ph = w * (120.0 * t + 60.0 / (w * 0.7) * (1.0 - math.cos(w * 0.7 * t)))
        s = 0.0
        for h in range(1, 11):
            s += math.sin(h * ph) / h
        e = math.sin(w * 3.0 * t)
        e = e * e * (0.6 + 0.4 * math.sin(w * 0.4 * t + 1.0))
        out[i] = 0.25 * e * s + 0.01 * (u[i] - 0.5)
    return q16(out)


# ----------------------------------------------------------------------------------------------------------------
# 1. WAV decoding vs soundfile / libsndfile
# ----------------------------------------------------------------------------------------------------------------
def wav_fixtures():
    import soundfile as sf
    n = 240
    t = np.arange(n) / 8000.0
    base = (0.55 * np.sin(2 * np.pi * 440 * t) + 0.3 * np.sin(2 * np.pi * 1330 * t + 0.4)).astype(np.float32)
    base[::40] = 1.0  # exercise the positive peak (clipped by the integer encoders)
    base[20::40] = -1.0
    cases = [
        ("pcm_u8", "WAV", "PCM_U8", 1),
        ("pcm16", "WAV", "PCM_16", 1),
        ("pcm24", "WAV", "PCM_24", 1),
        ("pcm32", "WAV", "PCM_32", 1),
        ("float32", "WAV", "FLOAT", 1),
        ("float64", "WAV", "DOUBLE", 1),
        ("ulaw", "WAV", "ULAW", 1),
        ("alaw", "WAV", "ALAW", 1),
        ("stereo16", "WAV", "PCM_16", 2),
        ("wavex_pcm24_6ch", "WAVEX", "PCM_24", 6),
        ("wavex_float_2ch", "WAVEX", "FLOAT", 2),
        ("rf64_pcm16", "RF64", "PCM_16", 1),
    ]
    entries = []
    for name, fmt, sub, ch in cases:
        x = np.stack([base * (0.9 - 0.1 * c) for c in range(ch)], 1) if ch > 1 else base
        path = os.path.join(OUT, name + ".wav")
        sf.write(path, x, 8000, format=fmt, subtype=sub)
        data, sr = sf.read(path, dtype="float32", always_2d=True)
        assert sr == 8000 and data.shape == (n, ch), (name, data.shape)
        save(name + ".f32", data.reshape(-1))
        entries.append({"name": name, "sample_rate": 8000, "channels": ch, "frames": n,
                        "bytes": os.path.getsize(path)})
    MANIFEST["wav"] = entries


# ----------------------------------------------------------------------------------------------------------------
# 2. resampling vs scipy.signal.resample_poly
# ----------------------------------------------------------------------------------------------------------------
def resample_fixtures():
    import scipy.signal as ss
    rng = np.random.default_rng(1234)

    def band_noise(n, sr, hi):
        X = np.fft.rfft(rng.standard_normal(n))
        X[np.fft.rfftfreq(n, 1.0 / sr) > hi] = 0.0
        x = np.fft.irfft(X, n)
        return (x / np.abs(x).max() * 0.5).astype(np.float32)

    entries = []
    for sr_in, sr_out in [(44100, 16000), (48000, 16000), (22050, 16000), (8000, 16000), (11025, 16000)]:
        n = int(0.4 * sr_in)
        # noise limited to 40 % of the lower Nyquist-limited band: inside the pass band of the anti-alias filter
        x = band_noise(n, sr_in, 0.4 * min(sr_in, sr_out))
        g = math.gcd(sr_in, sr_out)
        y = ss.resample_poly(x.astype(np.float64), sr_out // g, sr_in // g)
        name = f"resample_{sr_in}_{sr_out}"
        save(name + "_in.f32", x)
        save(name + "_out.f32", y.astype(np.float32))
        entries.append({"name": name, "sr_in": sr_in, "sr_out": sr_out, "n_in": n, "n_out": len(y)})
    MANIFEST["resample"] = entries


# ----------------------------------------------------------------------------------------------------------------
# 3. FFT vs numpy.fft.rfft
# ----------------------------------------------------------------------------------------------------------------
def fft_fixtures():
    entries = []
    for n in [7, 400, 441, 640, 1009, 1024, 2000]:
        x = ((lcg_uniform(100 + n, n) - 0.5) * 2.0).astype(np.float32)  # exact in float32
        ref = np.fft.rfft(x.astype(np.float64))
        save(f"fft_{n}_in.f32", x)
        save(f"fft_{n}_out.f32", np.stack([ref.real, ref.imag], 1).reshape(-1))
        entries.append({"n": n, "seed": 100 + n})
    MANIFEST["fft"] = entries


# ----------------------------------------------------------------------------------------------------------------
# 4. mel filter banks vs librosa (and transformers' mel_filter_bank for Whisper)
# ----------------------------------------------------------------------------------------------------------------
def filter_fixtures():
    import librosa
    from transformers.audio_utils import mel_filter_bank
    cfgs = [
        ("whisper80", 16000, 400, 80, 0.0, 8000.0, False, True),
        ("whisper128", 16000, 400, 128, 0.0, 8000.0, False, True),
        ("kws40", 16000, 640, 40, 0.0, 8000.0, False, True),
        ("panns64", 32000, 1024, 64, 50.0, 14000.0, False, True),
        ("htk_nonorm", 8000, 256, 20, 100.0, 3800.0, True, False),
        ("odd_nfft", 16000, 401, 40, 20.0, 7600.0, False, True),
    ]
    entries = []
    for name, sr, nfft, nm, fmin, fmax, htk, norm in cfgs:
        w = librosa.filters.mel(sr=sr, n_fft=nfft, n_mels=nm, fmin=fmin, fmax=fmax, htk=htk,
                                norm="slaney" if norm else None)
        assert w.dtype == np.float32 and w.shape == (nm, nfft // 2 + 1)
        # whisper128's file is skipped to keep the fixtures small (the filters are checked inside the 128-mel features
        # and by this assertion); the others are stored
        if name != "whisper128":
            save(f"filters_{name}.f32", w)
        entries.append({"name": name, "sr": sr, "n_fft": nfft, "n_mels": nm, "f_min": fmin, "f_max": fmax,
                        "htk": htk, "norm": norm, "stored": name != "whisper128"})
        if name.startswith("whisper"):
            hf = mel_filter_bank(num_frequency_bins=1 + nfft // 2, num_mel_filters=nm, min_frequency=fmin,
                                 max_frequency=fmax, sampling_rate=sr, norm="slaney", mel_scale="slaney")
            d = np.abs(hf.T - w).max()
            print(f"  transformers.mel_filter_bank vs librosa ({name}): max abs diff {d:.2e}")
            assert d < 1e-6
    MANIFEST["filters"] = entries


# ----------------------------------------------------------------------------------------------------------------
# 5. Whisper features vs WhisperFeatureExtractor
# ----------------------------------------------------------------------------------------------------------------
def whisper_fixtures():
    from transformers import WhisperFeatureExtractor
    fe80 = WhisperFeatureExtractor(feature_size=80)
    fe128 = WhisperFeatureExtractor(feature_size=128)
    sr = 16000

    torch_vs_np = [0.0]

    def feats(fe, x, pad):
        """Expected features = WhisperFeatureExtractor's float64 numpy implementation (exact math). The default call
        goes through torch.stft in float32, which carries ~4e-5 of its own rounding noise on log10 of tiny powers; it is
        run too and must stay within 1e-4 of the float64 result (the acceptance bound)."""
        xp = np.zeros(480000, dtype=np.float32) if pad else x.astype(np.float32)
        if pad:
            xp[:len(x)] = x
        exact = fe._np_extract_fbank_features(xp[None].astype(np.float32), "cpu")[0]
        r = fe(x, sampling_rate=sr, return_tensors="np", padding="max_length" if pad else False)["input_features"][0]
        assert r.shape == exact.shape, (r.shape, exact.shape)
        d = float(np.abs(r - exact).max())
        torch_vs_np[0] = max(torch_vs_np[0], d)
        assert d < 1e-4, d
        return exact.astype(np.float32)

    # chirp stored as a real wav file: the C++ side reads it with read_wav, which also pins the generator parity
    chirp = sig_chirp(2 * sr, sr)
    import soundfile as sf
    sf.write(os.path.join(OUT, "chirp_2s_16k.wav"), chirp, sr, subtype="PCM_16")
    chirp_rt, _ = sf.read(os.path.join(OUT, "chirp_2s_16k.wav"), dtype="float32")
    assert np.array_equal(chirp_rt, chirp)

    entries = []
    for name, x in [("silence_2s", sig_silence(2 * sr, sr)), ("noise_2s", sig_noise(2 * sr, sr)), ("chirp_2s", chirp)]:
        f = feats(fe80, x, False)
        assert f.shape == (80, 200), f.shape
        save(f"whisper80_{name}.f32", f)
        entries.append({"name": name, "preset": "whisper80", "samples": len(x), "rows": 80, "frames": 200, "pad": False})
    f128 = feats(fe128, chirp, False)
    assert f128.shape == (128, 200)
    save("whisper128_chirp_2s.f32", f128)
    entries.append({"name": "chirp_2s", "preset": "whisper128", "samples": len(chirp), "rows": 128, "frames": 200, "pad": False})

    # 30 s of speech-like signal: full 80 x 3000 matrix
    x30 = sig_speech(30 * sr, sr, seed=11)
    f30 = feats(fe80, x30, True)
    assert f30.shape == (80, 3000)
    save("whisper80_speech_30s.f32", f30)
    entries.append({"name": "speech_30s", "preset": "whisper80", "samples": len(x30), "rows": 80, "frames": 3000, "pad": True})

    # 7 s that has to be padded to 30 s: only the first 800 frames are stored; everything behind the signal is one
    # constant (the clamp max-8 rule), asserted here and stored as `tail`
    x7 = sig_speech(7 * sr, sr, seed=12)
    f7 = feats(fe80, x7, True)
    assert f7.shape == (80, 3000)
    head = 800
    tail = f7[:, head:]
    assert tail.min() == tail.max(), (tail.min(), tail.max())
    save("whisper80_speech_7s_padded_head.f32", f7[:, :head])
    entries.append({"name": "speech_7s_padded", "preset": "whisper80", "samples": len(x7), "rows": 80, "frames": 3000,
                    "pad": True, "stored_frames": head, "tail": float(tail.min())})
    MANIFEST["whisper"] = entries
    MANIFEST["whisper_torch_f32_vs_numpy_f64_max_diff"] = torch_vs_np[0]
    print(f"  WhisperFeatureExtractor default (torch float32) vs its float64 numpy path: max diff {torch_vs_np[0]:.2e}")
    print(f"  whisper 30 s: log-spec range [{f30.min():.3f}, {f30.max():.3f}]; 7 s tail value {float(tail.min()):.6f}")


# ----------------------------------------------------------------------------------------------------------------
# 6. MFCC / power-to-dB / deltas vs librosa
# ----------------------------------------------------------------------------------------------------------------
def librosa_fixtures():
    import librosa
    sr = 16000
    x = sig_speech(sr, sr, seed=21)  # 1 s
    x64 = x.astype(np.float64)
    kw = dict(sr=sr, n_fft=640, hop_length=320, win_length=640, n_mels=40, window="hann", center=True, pad_mode="constant")
    S = librosa.feature.melspectrogram(y=x64, power=2.0, **kw)
    db = librosa.power_to_db(S, ref=1.0, amin=1e-10, top_db=80.0)
    mfcc = librosa.feature.mfcc(y=x64, n_mfcc=40, **kw)
    # librosa.feature.mfcc is power_to_db + DCT: check that our reading of it is right
    assert np.abs(mfcc - __import__("scipy.fft", fromlist=["dct"]).dct(db, axis=-2, type=2, norm="ortho")[:40]).max() < 1e-9
    save("kws40_logmel_db.f32", db)
    save("kws40_mfcc.f32", mfcc)
    d1 = librosa.feature.delta(mfcc, width=9, order=1, mode="interp")
    d2 = librosa.feature.delta(mfcc, width=9, order=2, mode="interp")
    d1w5 = librosa.feature.delta(mfcc, width=5, order=1, mode="interp")
    save("kws40_mfcc_delta1_savgol9.f32", d1)
    save("kws40_mfcc_delta2_savgol9.f32", d2)
    save("kws40_mfcc_delta1_savgol5.f32", d1w5)

    # HTK / Kaldi regression deltas (no library ships them; direct formula, edges replicated)
    def htk_delta(c, N=2):
        T = c.shape[1]
        den = 2.0 * sum(k * k for k in range(1, N + 1))
        idx = np.arange(T)
        out = np.zeros_like(c, dtype=np.float64)
        for k in range(1, N + 1):
            out += k * (c[:, np.minimum(idx + k, T - 1)] - c[:, np.maximum(idx - k, 0)])
        return out / den
    h1 = htk_delta(mfcc.astype(np.float64))
    h2 = htk_delta(h1)
    save("kws40_mfcc_delta1_htk2.f32", h1)
    save("kws40_mfcc_delta2_htk2.f32", h2)
    lifter = librosa.feature.mfcc(y=x64, n_mfcc=20, lifter=22, **kw)
    save("kws40_mfcc20_lifter22.f32", lifter)

    # PANNs front end (reflect padding, 32 kHz): power_to_db without top_db and with top_db=40 (which really clips)
    sr2 = 32000
    x2 = sig_speech(2 * sr2, sr2, seed=31)
    S2 = librosa.feature.melspectrogram(y=x2.astype(np.float64), sr=sr2, n_fft=1024, hop_length=320, win_length=1024,
                                        window="hann", center=True, pad_mode="reflect", power=2.0, n_mels=64,
                                        fmin=50, fmax=14000)
    p_none = librosa.power_to_db(S2, ref=1.0, amin=1e-10, top_db=None)
    p_40 = librosa.power_to_db(S2, ref=1.0, amin=1e-10, top_db=40.0)
    save("panns64_db_nodb.f32", p_none)
    save("panns64_db_top40.f32", p_40)
    print(f"  panns dB range [{p_none.min():.1f}, {p_none.max():.1f}] (top_db=40 clips {int((p_40 != p_none).sum())} values)")

    MANIFEST["librosa"] = {"kws40": {"samples": sr, "seed": 21, "rows": 40, "frames": int(mfcc.shape[1])},
                           "panns64": {"samples": 2 * sr2, "seed": 31, "rows": 64, "frames": int(S2.shape[1])}}


# ----------------------------------------------------------------------------------------------------------------
# 7. wav2vec2 normalisation vs transformers
# ----------------------------------------------------------------------------------------------------------------
def w2v_fixture():
    from transformers import Wav2Vec2FeatureExtractor
    fe = Wav2Vec2FeatureExtractor(feature_size=1, sampling_rate=16000, padding_value=0.0, do_normalize=True,
                                  return_attention_mask=False)
    x = sig_noise(4000, 16000, seed=5) * 3.0 + 0.1  # off-centre, not unit variance
    x = x.astype(np.float32)
    y = fe(x, sampling_rate=16000, return_tensors="np")["input_values"][0]
    save("w2v_in.f32", x)
    save("w2v_out.f32", y)
    MANIFEST["w2v"] = {"samples": 4000, "seed": 5}


def main():
    print("fixtures ->", os.path.normpath(OUT))
    wav_fixtures()
    resample_fixtures()
    fft_fixtures()
    filter_fixtures()
    whisper_fixtures()
    librosa_fixtures()
    w2v_fixture()
    with open(os.path.join(OUT, "manifest.json"), "w") as f:
        json.dump(MANIFEST, f, indent=1)
    total = sum(os.path.getsize(os.path.join(OUT, p)) for p in os.listdir(OUT))
    print(f"done: {len(os.listdir(OUT))} files, {total / 1e6:.2f} MB")
    if total > 3_000_000:
        sys.exit("fixtures exceed the 3 MB budget")


if __name__ == "__main__":
    main()
