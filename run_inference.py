import argparse
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from tqdm import tqdm
from enhancer import SubbandEnsembleEnhancer


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input_dir", type=str, default="input")
    p.add_argument("--output_dir", type=str, default="output")
    args = p.parse_args()

    in_dir, out_dir = Path(args.input_dir), Path(args.output_dir)
    files = sorted(f for f in in_dir.rglob("*") if f.is_file() and f.suffix.lower() == ".wav")
    if not files:
        raise FileNotFoundError(f"No .wav files found in {in_dir}")

    names = [f.name.casefold() for f in files]
    if len(set(names)) != len(names):
        raise ValueError("Duplicate input WAV basenames; cannot flatten output safely")
    if out_dir.exists() and any(f.is_file() and f.suffix.lower() == ".wav" for f in out_dir.rglob("*")):
        raise ValueError("Output directory already contains WAV files; use an empty output directory")
    enhancer = SubbandEnsembleEnhancer()
    for f in tqdm(files, desc="Enhancing WAVs"):
        dst = out_dir / f.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        audio, sr = sf.read(str(f), dtype="float32", always_2d=False)
        if audio.ndim == 2:
            audio = np.mean(audio, axis=1)
        if sr != 16000:
            audio = resample_poly(audio, 16000, sr).astype(np.float32)
        enh = enhancer.enhance(audio)
        if len(enh) != len(audio) or not np.isfinite(enh).all():
            raise ValueError(f"Invalid output: {f}")
        sf.write(str(dst), enh, 16000, subtype="PCM_16")
    print(f"Done: {len(files)} files saved to {out_dir}")


if __name__ == "__main__":
    main()
