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
