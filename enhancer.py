from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from tflocoformer_separator import TFLocoformerSeparator

class TFLocoformerEnhancer:
    def __init__(self, ckpt_path=None, device=None, max_peak=0.99):
        root = Path(__file__).resolve().parent
        self.ckpt_path = Path(ckpt_path) if ckpt_path else (root / "checkpoints" / "tflocoformer_ft_best.pt")
        self.device = torch.device(device) if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.max_peak = float(max_peak)
        payload = torch.load(str(self.ckpt_path), map_location="cpu", weights_only=False)
        stft = payload.get("stft_conf", {"n_fft": 256, "hop_length": 128, "win_length": 256})
        self.n_fft, self.hop_length, self.win_length = int(stft["n_fft"]), int(stft["hop_length"]), int(stft["win_length"])
        self.model = TFLocoformerSeparator(**payload["sep_conf"])
        self.model.load_state_dict(payload["model"], strict=True)
        self.model = self.model.to(self.device).eval()

    @torch.inference_mode()
    def enhance(self, noisy_waveform):
        is_tensor = isinstance(noisy_waveform, torch.Tensor)
        wav = noisy_waveform.detach().to(device=self.device, dtype=torch.float32) if is_tensor else torch.from_numpy(np.asarray(noisy_waveform, dtype=np.float32)).to(self.device)
        squeezed = wav.ndim == 2 and wav.shape[0] == 1
        if squeezed: wav = wav.squeeze(0)
        if wav.ndim != 1: raise ValueError(f"1D mono required: {tuple(wav.shape)}")
        orig_len = wav.numel()
        if orig_len == 0: return noisy_waveform
        pad = (self.hop_length - (orig_len % self.hop_length)) % self.hop_length
        wav_pad = F.pad(wav, (0, pad)) if pad > 0 else wav
        energy = torch.sum(wav_pad ** 2.0)
        norm = torch.sqrt(wav_pad.numel() / energy) if energy.item() > 0.0 else torch.tensor(1.0, device=self.device)
        win = torch.hann_window(self.win_length, device=self.device)
        spec = torch.stft((wav_pad * norm).unsqueeze(0), n_fft=self.n_fft, hop_length=self.hop_length, win_length=self.win_length, window=win, center=True, return_complex=True).permute(0, 2, 1).contiguous()
        est_spec = self.model(spec)[:, 0].permute(0, 2, 1).contiguous()
        out = (torch.istft(est_spec, n_fft=self.n_fft, hop_length=self.hop_length, win_length=self.win_length, window=win, center=True, length=wav_pad.numel()).squeeze(0) / norm)[:orig_len]
        if out.numel() < orig_len: out = F.pad(out, (0, orig_len - out.numel()))
        if out.abs().max() > self.max_peak: out = out * (self.max_peak / out.abs().max())
        out = torch.clamp(out, -1.0, 1.0)
        if squeezed: out = out.unsqueeze(0)
        return out.cpu() if is_tensor else out.cpu().numpy().astype(np.float32)

def load_model(ckpt_path=None, device=None):
    return TFLocoformerEnhancer(ckpt_path=ckpt_path, device=device)
