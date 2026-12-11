# 2026 신호 및 시스템 2차 챌린지 — Optimized Subband Ensemble

팀명: 항정살


## Final Model

TF-Locoformer Weight Soup + MP-SENet
+ Frequency-Band Fusion
+ Multi-Resolution Subband Refiner

## Validation Results (164 samples)

| Model | PESQ-WB | SNR |
|---|---:|---:|
| Baseline V4 | 3.460585 | 6.7783 |
| Optimized Model | 3.473848 | 7.2529 |

## Final Configuration

- Adaptive fusion: -0.15
- Phase mixing: 0.5
- Refiner strength: 1.0
- Mid-band weight: 0.55
- High-band weight: 0.65
- RMS normalization cap: 2.0

## Inference

pip install -r requirements.txt

python run_inference.py --input_dir input --output_dir output

All model checkpoints are included locally.
No additional training is required.
CMGAN and the experimental V7 training model
are not used in the final inference pipeline.

## Baseline Architecture and Attribution

# Two-Stage Frequency-Band Crossover & Multi-Resolution Sub-band Speech Enhancement

## Usage
```bash
pip install -r requirements.txt
python run_inference.py --input_dir input --output_dir output
```

```python
from enhancer import load_model
model = load_model()
clean_wav = model.enhance(noisy_wav)  # (48000,) float32 -> (48000,) float32
```

## Architecture & Benchmark Results (16 kHz Mono)
- **Stage 1 (Frequency-Band Crossover Fusion):** Raised-cosine sub-band fusion of TF-Locoformer Weight Soup (`60% FT + 40% DNS-2020`, RMS cap=3.0) and MP-SENet (`DEMAND FT`) with band weights `Low (0-1 kHz): 0.85/0.15`, `Mid (1-4 kHz): 0.70/0.30`, `High (4-8 kHz): 0.80/0.20`.
- **Stage 2 (Multi-Resolution Sub-band Residual Refiner, 24.8K params):** Parallel complex spectral residual refinement with physically matched STFT resolutions — Low-band (`0-1 kHz`, `n_fft=1024`), Mid-band (`1-4 kHz`, `n_fft=512`), High-band (`4-8 kHz`, `n_fft=256`).
- **Official Validation Set (164 pairs):** PESQ-WB **3.4606**
- **Unseen Noise Benchmark (DEMAND, 164 pairs):** PESQ-WB **3.2264**

## References, Licenses & Data Attribution
1. **TF-Locoformer:** K. Saijo et al., *Proc. IWAENC 2024* — https://github.com/merlresearch/tf-locoformer (`egs2/dns_ins20/enh1`, Apache-2.0 License)
2. **MP-SENet:** Y.-X. Lu et al., *Proc. Interspeech 2023* / *Neural Networks 2025* — https://github.com/yxlu-0102/MP-SENet (`best_ckpt/g_best_dns`, MIT License)
3. **Training Data:** Challenge training set (1,296 pairs) + dynamic noise mixing with training residual noise and DEMAND noise corpus (https://zenodo.org/records/1227121, CC BY-SA 3.0)


## Submission notes
- The reported PESQ-WB 3.473848 and SNR 7.2529 are the original ZIP's recorded validation results (164 pairs); not hidden-test scores or independently remeasured results.
- The DEMAND unseen-noise benchmark 3.2264 pertains to baseline V4, not the final tuned configuration.
- The three checkpoint binaries, model source and tuning configuration are unchanged. Packaging adds missing dependencies and license references, case-insensitive WAV discovery, duplicate-name/output checks and flat output paths. The enhancement network and numerical processing are unchanged.
- Input: challenge-format 16 kHz mono WAV. Output: same basename and sample count for challenge-format inputs, PCM_16, directly in an empty output directory. Non-16 kHz inputs are resampled to 16 kHz; multichannel inputs are downmixed.
- Inference uses noisy audio only. No checkpoint download is needed once dependencies are installed. Training dataset and clean audio are not included.
- Checkpoint SHA-256 digests: `checkpoints/SHA256SUMS.txt`. Source attribution: `LICENSE-TF-Locoformer`, `mp_senet_pkg/LICENSE`, references above. Weight redistribution rights must be confirmed separately from code licenses before public distribution.
- Packaging checked archive integrity, Python syntax and binary preservation; end-to-end inference and PESQ/SNR reproduction have not been tested in this packaging environment.
