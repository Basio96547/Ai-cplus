# Audio test fixtures

Ground truth for `tests/test_audio.cpp` (the front end in `io/audio.h`). Everything here is synthetic or random-init;
there are no pretrained weights and no recordings. Regenerate with the reference venv:

    /opt/aic_ref/bin/python scripts/make_audio_fixture.py

| files | produced by | checked against |
| --- | --- | --- |
| `<encoding>.wav` + `<encoding>.f32` (pcm_u8, pcm16, pcm24, pcm32, float32, float64, ulaw, alaw, stereo16, wavex_*, rf64_*) | soundfile / libsndfile (written and decoded) | `read_wav` (exact) |
| `resample_<in>_<out>_{in,out}.f32` | `scipy.signal.resample_poly` on band-limited noise | `resample` (SNR) |
| `fft_<n>_{in,out}.f32` | `numpy.fft.rfft` in double, stored as interleaved re/im float32 | `rfft` |
| `filters_*.f32` | `librosa.filters.mel` (transformers' `mel_filter_bank` asserted equal for Whisper) | `mel_filter_bank` |
| `whisper80_*.f32`, `whisper128_chirp_2s.f32`, `chirp_2s_16k.wav` | `WhisperFeatureExtractor` (float64 numpy path; the default torch float32 path is asserted within 1e-4 of it) | `MelConfig::whisper80/128` |
| `kws40_*.f32` | `librosa.feature.mfcc`, `power_to_db`, `librosa.feature.delta`, HTK delta formula | `MelConfig::kws40`, `delta` |
| `panns64_*.f32` | `librosa.feature.melspectrogram` + `power_to_db` (top_db None / 40) | `MelConfig::panns64` |
| `w2v_*.f32` | `Wav2Vec2FeatureExtractor(do_normalize=True)` | `normalize_zero_mean_unit_var` |
| `manifest.json` | sizes, rates, the constant tail of the padded 7 s case | the test |

Long inputs are not stored: the 7 s and 30 s speech-like signals, the noise and the chirp are closed formulas
(64-bit LCG for noise, `sin` for tones, rounded to the 16-bit grid) that exist twice, in the generator and in the
test, and must stay identical. `chirp_2s_16k.wav` is stored so that parity is itself checked. Of the 7 s case only
the first 800 of 3000 frames are stored; the rest is one constant (the "max - 8" clamp of Whisper), asserted by the
generator and kept in `manifest.json` as `tail`. The whisper128 filter bank is not stored separately; it is
exercised through the 128-mel features.
