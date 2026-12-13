import importlib.util, json
from pathlib import Path
import numpy as np
import torch

from env import AttrDict
from models.model import MPNet

REPO_DIR = Path(__file__).resolve().parent
spec_tfl = importlib.util.spec_from_file_location("tflocoformer_separator", str(REPO_DIR / "tflocoformer_separator.py"))
mod_tfl = importlib.util.module_from_spec(spec_tfl)
spec_tfl.loader.exec_module(mod_tfl)
TFLocoformerSeparator = mod_tfl.TFLocoformerSeparator

PCS_ALPHA = 0.15


def mag_pha_stft(y, n_fft, hop_size, win_size, compress_factor=1.0, center=True):
    win = torch.hann_window(win_size, device=y.device)
    spec = torch.stft(
        y, n_fft, hop_length=hop_size, win_length=win_size,
        window=win, center=center, pad_mode="reflect",
        normalized=False, return_complex=True,
    )
    spec = torch.view_as_real(spec)
    mag = torch.pow(torch.sqrt(spec.pow(2).sum(-1) + 1e-9), compress_factor)
    pha = torch.atan2(spec[..., 1] + 1e-10, spec[..., 0] + 1e-5)
    com = torch.stack((mag * torch.cos(pha), mag * torch.sin(pha)), dim=-1)
    return mag, pha, com


def mag_pha_istft(mag, pha, n_fft, hop_size, win_size, compress_factor=1.0, center=True):
    mag = torch.pow(mag, 1.0 / compress_factor)
    com = torch.complex(mag * torch.cos(pha), mag * torch.sin(pha))
    win = torch.hann_window(win_size, device=com.device)
    return torch.istft(
        com, n_fft, hop_length=hop_size, win_length=win_size,
        window=win, center=center,
    )


class HybridSpeechEnhancer:
    def __init__(self, device=None):
        self.device = torch.device(device) if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt_dir = REPO_DIR / "checkpoints"

        tfl_ck = torch.load(ckpt_dir / "tflocoformer_unseen_best.pt", map_location="cpu", weights_only=False)
        self.tfl_stft = tfl_ck["stft_conf"]
        self.tfl_cap = float(tfl_ck.get("norm_cap", 3.0))
        self.tfl = TFLocoformerSeparator(**tfl_ck["sep_conf"]).to(self.device)
        self.tfl.load_state_dict(tfl_ck["model"], strict=True)
        self.tfl.eval()

        with open(ckpt_dir / "config.json", "r", encoding="utf-8") as f:
            self.h_mp = AttrDict(json.loads(f.read()))
        mp_ck = torch.load(ckpt_dir / "mp_senet_ft_demand_best.pt", map_location="cpu", weights_only=False)
        self.mp = MPNet(self.h_mp).to(self.device)
        self.mp.load_state_dict(mp_ck["generator"], strict=True)
        self.mp.eval()

        freqs = torch.linspace(0, 8000.0, 257, device=self.device)
        m_low = torch.where(freqs <= 900.0, 1.0, torch.where(freqs < 1100.0, 0.5 * (1.0 + torch.cos(np.pi * (freqs - 900.0) / 200.0)), 0.0))
        m_high = torch.where(freqs >= 4200.0, 1.0, torch.where(freqs > 3800.0, 0.5 * (1.0 - torch.cos(np.pi * (freqs - 3800.0) / 400.0)), 0.0))
        m_mid = torch.clamp(1.0 - m_low - m_high, min=0.0)
        self.w_tfl = (0.85 * m_low + 0.70 * m_mid + 0.80 * m_high).view(1, -1, 1)
        self.w_mp = 1.0 - self.w_tfl
        self.win_512 = torch.hann_window(512, device=self.device)

        bif = torch.ones_like(freqs)
        mid_b = (freqs >= 250.0) & (freqs <= 4200.0)
        bif = torch.where(mid_b, 1.0 + PCS_ALPHA * torch.sin(np.pi * (freqs - 250.0) / (4200.0 - 250.0)), bif)
        bif = torch.where(freqs < 150.0, 1.0 - 0.5 * PCS_ALPHA * (1.0 - freqs / 150.0), bif)
        self.pcs_w = bif.view(1, -1, 1)

    @torch.inference_mode()
    def enhance(self, noisy_waveform):
        is_tensor = isinstance(noisy_waveform, torch.Tensor)
        wav_np = noisy_waveform.detach().cpu().numpy() if is_tensor else np.asarray(noisy_waveform, dtype=np.float32)
        orig_shape = wav_np.shape
        wav_1d = wav_np.reshape(-1).astype(np.float32)
        L = len(wav_1d)
        if L == 0:
            return noisy_waveform

        nb = torch.from_numpy(wav_1d).unsqueeze(0).to(self.device)
        e = torch.sum(nb ** 2, dim=1, keepdim=True)

        norm_tfl = torch.where(e > 0, torch.clamp(torch.sqrt(L / (e + 1e-12)), max=self.tfl_cap), torch.ones_like(e))
        n_fft, hop, win_len = int(self.tfl_stft["n_fft"]), int(self.tfl_stft["hop_length"]), int(self.tfl_stft["win_length"])
        win = torch.hann_window(win_len, device=self.device)
        spec_t = torch.stft(nb * norm_tfl, n_fft, hop, win_len, window=win, center=True, return_complex=True).permute(0, 2, 1).contiguous()
        out_t = torch.istft(self.tfl(spec_t)[:, 0].permute(0, 2, 1).contiguous(), n_fft, hop, win_len, window=win, center=True, length=L) / norm_tfl
        pk_t = out_t.abs().amax(dim=1, keepdim=True)
        out_t = torch.clamp(torch.where(pk_t > 0.99, out_t * (0.99 / (pk_t + 1e-12)), out_t), -1.0, 1.0)

        norm_mp = torch.where(e > 0, torch.sqrt(L / (e + 1e-12)), torch.ones_like(e))
        n_amp, n_pha, _ = mag_pha_stft(nb * norm_mp, self.h_mp.n_fft, self.h_mp.hop_size, self.h_mp.win_size, self.h_mp.compress_factor)
        amp_g, pha_g, _ = self.mp(n_amp, n_pha)
        out_m = mag_pha_istft(amp_g, pha_g, self.h_mp.n_fft, self.h_mp.hop_size, self.h_mp.win_size, self.h_mp.compress_factor)[:, :L] / norm_mp
        pk_m = out_m.abs().amax(dim=1, keepdim=True)
        out_m = torch.clamp(torch.where(pk_m > 0.99, out_m * (0.99 / (pk_m + 1e-12)), out_m), -1.0, 1.0)

        St = torch.stft(out_t, 512, 128, 512, window=self.win_512, center=True, return_complex=True)
        Sm = torch.stft(out_m, 512, 128, 512, window=self.win_512, center=True, return_complex=True)

        mag_t, mag_m = St.abs(), Sm.abs()
        mag_hyb = self.w_tfl * mag_t + self.w_mp * mag_m
        mag_hyb = torch.expm1(torch.clamp(torch.log1p(mag_hyb) * self.pcs_w, max=12.0))
        u_hyb = self.w_tfl * (St / (mag_t + 1e-8)) + self.w_mp * (Sm / (mag_m + 1e-8))
        pha_hyb = u_hyb / (u_hyb.abs() + 1e-8)

        est = torch.istft(mag_hyb * pha_hyb, 512, 128, 512, window=self.win_512, center=True, length=L)
        pk = est.abs().amax(dim=1, keepdim=True)
        est = torch.clamp(torch.where(pk > 0.99, est * (0.99 / (pk + 1e-12)), est), -1.0, 1.0)

        out_np = est.squeeze(0).cpu().numpy().astype(np.float32).reshape(orig_shape)
        return torch.from_numpy(out_np).to(noisy_waveform.device) if is_tensor else out_np


def load_model(device=None):
    return HybridSpeechEnhancer(device=device)
