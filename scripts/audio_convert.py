#!/usr/bin/env python3
"""Converts a PyTorch checkpoint of an audio network to safetensors, the format nn/audionets loads (tensor names are kept).

  python scripts/audio_convert.py IN OUT.safetensors            convert
  python scripts/audio_convert.py IN --list                     print the tensor names and shapes only

IN can be
  * a plain state dict or a dict that wraps one under "state_dict" / "model" / "model_state_dict" (PANNs *.pth, SpeechBrain
    embedding_model.ckpt, PyTorch Lightning *.ckpt)
  * a NeMo *.nemo archive (a tar file; the weights are its model_weights.ckpt)

Safety: checkpoints are pickles. They are loaded with torch.load(weights_only=True), which refuses to run code; a file that does
not load that way is rejected unless you pass --trust (only for files from a source you would run code from).
What is written: every floating-point tensor as float32 (num_batches_tracked counters and the PANNs spectrogram / mel extractor
buffers are dropped, --keep-all keeps them). The C++ loader also strips one leading "model.", "module.", "embedding_model." or
"net." from all names, so the names need no editing:
  MatchboxNet   encoder.encoder.N.mconv.M.conv.weight ... decoder.decoder_layers.0.weight   (NeMo ConvASREncoder / Decoder names)
  ECAPA-TDNN    blocks.N.conv.conv.weight, blocks.N.norm.norm.* ..., asp.*, asp_bn.norm.*, fc.conv.*  (SpeechBrain ECAPA_TDNN names)
  PANNs         bn0.*, conv_block1.conv1.weight ..., fc1.*, fc_audioset.*  (Cnn6) / features.N.* (MobileNetV1)
NOT verified against real pretrained files (none were available when this was written): the mechanics are tested on round-trips
(see tests / the repository notes); whether a given hub checkpoint loads is reported by the C++ side tensor by tensor
("aic_lora embed-audio --weights OUT.safetensors --arch ..." names the first missing or mismatching tensor).
"""
import argparse
import io
import sys
import tarfile

DROP_PREFIXES = ("spectrogram_extractor.", "logmel_extractor.")


def load_state(path, trust):
    import torch

    def torch_load(src):
        try:
            return torch.load(src, map_location="cpu", weights_only=True)
        except Exception as e:  # pickle that needs more than tensors / containers
            if not trust:
                raise SystemExit(f"{path}: cannot be loaded safely ({type(e).__name__}: {e}).\n"
                                 "Use --trust only if you would run code from this file's source.")
            if hasattr(src, "seek"):
                src.seek(0)
            return torch.load(src, map_location="cpu", weights_only=False)

    if tarfile.is_tarfile(path):
        with tarfile.open(path) as tar:
            names = [m for m in tar.getmembers() if m.isfile() and m.name.split("/")[-1].endswith(".ckpt")]
            pick = [m for m in names if m.name.split("/")[-1] == "model_weights.ckpt"] or names
            if not pick:
                raise SystemExit(f"{path}: a tar archive without a model_weights.ckpt")
            data = tar.extractfile(pick[0]).read()  # read into memory: nothing is extracted to disk
        obj = torch_load(io.BytesIO(data))
    else:
        obj = torch_load(path)
    for key in ("state_dict", "model_state_dict", "model"):
        if isinstance(obj, dict) and key in obj and isinstance(obj[key], dict):
            obj = obj[key]
            break
    if not isinstance(obj, dict):
        raise SystemExit(f"{path}: does not contain a state dict (got {type(obj).__name__})")
    return obj


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input")
    ap.add_argument("output", nargs="?")
    ap.add_argument("--list", action="store_true", help="print tensor names and shapes, write nothing")
    ap.add_argument("--keep-all", action="store_true", help="also keep spectrogram / mel extractor buffers and counters")
    ap.add_argument("--trust", action="store_true", help="allow full unpickling (arbitrary code!) when the safe loader refuses")
    a = ap.parse_args()
    if not a.list and not a.output:
        ap.error("an output file is needed (or --list)")
    import torch

    state = load_state(a.input, a.trust)
    out, dropped, skipped = {}, [], []
    for name, t in state.items():
        if not isinstance(name, str) or not torch.is_tensor(t):
            skipped.append(str(name))
            continue
        if not a.keep_all and (name.endswith("num_batches_tracked") or name.startswith(DROP_PREFIXES) or ".num_batches_tracked" in name):
            dropped.append(name)
            continue
        if not t.is_floating_point():
            skipped.append(name)
            continue
        out[name] = t.detach().to(torch.float32).contiguous().clone()
    if not out:
        raise SystemExit(f"{a.input}: no floating-point tensors found")
    total = sum(t.numel() for t in out.values())
    if a.list:
        for n, t in out.items():
            print(f"{n}  {tuple(t.shape)}")
    else:
        from safetensors.torch import save_file
        save_file(out, a.output, metadata={"format": "pt", "source": "audio_convert.py"})
    print(f"{len(out)} tensors, {total} values; dropped {len(dropped)} buffers / counters, skipped {len(skipped)} non-tensor or integer entries"
          + ("" if a.list else f" -> {a.output}"), file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
