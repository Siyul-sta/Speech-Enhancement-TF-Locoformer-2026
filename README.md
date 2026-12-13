# Hybrid Speech Enhancement (TF-Locoformer + MP-SENet)

## Run
```bash
pip install -r requirements.txt
python run_inference.py --input_dir input --output_dir output
```
- Validation (164 pairs): PESQ-WB 3.4648 | Unseen DEMAND PESQ-WB 3.2444 | Unseen ESC-50 PESQ-WB 3.2175
- Base Models & Pretrained Weights:
  - TF-Locoformer: https://github.com/merlresearch/tf-locoformer (egs2/dns_ins20/enh1, Apache-2.0 License)
  - MP-SENet: https://github.com/yxlu-0102/MP-SENet (best_ckpt/g_best_dns, MIT License)
- External Noise Data (Training Dynamic Mixing Only):
  - DEMAND (https://zenodo.org/records/1227121, CC BY-SA 3.0)
  - ESC-50 (https://github.com/karolpiczak/ESC-50, CC BY-NC 3.0)
- Post-processing: Subband Magnitude-Phase Decoupled Fusion + Perceptual Contrast Stretching (Chao et al., Interspeech 2022)
