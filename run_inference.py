import argparse
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from tqdm import tqdm
from enhancer import load_model

TARGET_SR = 16000


def main():
    p = argparse.ArgumentParser(description="Hybrid TF-Locoformer + MP-SENet Offline Speech Enhancement")
    p.add_argument("--input_dir", type=str, default="input")
    p.add_argument("--output_dir", type=str, default="output")
    args = p.parse_args()

    in_dir, out_dir = Path(args.input_dir), Path(args.output_dir)
    files = sorted(f for f in in_dir.rglob("*") if f.is_file() and f.suffix.lower() == ".wav")
    if not files:
        raise FileNotFoundError(f"No .wav files found in {in_dir}")

    model = load_model()
    for f in tqdm(files, desc="Enhancing WAVs"):
        dst = out_dir / f.relative_to(in_dir)
        dst.parent.mkdir(parents=True, exist_ok=True)
        audio, sr = sf.read(str(f), dtype="float32", always_2d=False)
        if audio.ndim == 2:
            audio = np.mean(audio, axis=1)
        if sr != TARGET_SR:
            audio = resample_poly(audio, TARGET_SR, sr).astype(np.float32)
        enh = model.enhance(audio)
        assert len(enh) == len(audio), f"Length mismatch: {f.name}"
        if not np.isfinite(enh).all():
            raise ValueError(f"Non-finite output: {f.name}")
        sf.write(str(dst), enh, TARGET_SR, subtype="PCM_16")

    print(f"Done: {len(files)} files saved to {out_dir}")


if __name__ == "__main__":
    main()
