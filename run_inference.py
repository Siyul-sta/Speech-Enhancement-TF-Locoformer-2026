import argparse
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from tqdm import tqdm
from enhancer import TFLocoformerEnhancer

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input_dir", type=str, default="input")
    p.add_argument("--output_dir", type=str, default="output")
    p.add_argument("--ckpt_path", type=str, default=None)
    args = p.parse_args()
    in_dir, out_dir = Path(args.input_dir), Path(args.output_dir)
    files = sorted(f for f in in_dir.rglob("*") if f.is_file() and f.suffix.lower() == ".wav")
    if not files: raise FileNotFoundError(f"No .wav files in {in_dir}")
    if len({f.name.casefold() for f in files}) != len(files):
        raise ValueError("Duplicate input basenames; flat output would overwrite files")
    out_dir.mkdir(parents=True, exist_ok=True)
    if any(out_dir.iterdir()):
        raise ValueError("Output directory must be empty")
    enhancer = TFLocoformerEnhancer(ckpt_path=args.ckpt_path)
    for f in tqdm(files, desc="Enhancing WAVs"):
        dst = out_dir / f.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        audio, sr = sf.read(str(f), dtype="float32", always_2d=False)
        if audio.ndim == 2: audio = np.mean(audio, axis=1)
        if sr != 16000: audio = resample_poly(audio, 16000, sr).astype(np.float32)
        enh = enhancer.enhance(audio)
        assert len(enh) == len(audio)
        sf.write(str(dst), enh, 16000, subtype="PCM_16")
    print(f"Done: {len(files)} files saved to {out_dir}")

if __name__ == "__main__":
    main()
