import json
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tflocoformer_separator import TFLocoformerSeparator

_MP_PKG = Path(__file__).resolve().parent / "mp_senet_pkg"
if str(_MP_PKG) not in sys.path:
    sys.path.insert(0, str(_MP_PKG))

from env import AttrDict
from models.model import MPNet


def _mag_pha_stft(y, n_fft, hop_size, win_size, compress_factor=0.3, center=True):
    win = torch.hann_window(win_size, device=y.device)
    spec = torch.stft(
        y, n_fft, hop_length=hop_size, win_length=win_size,
        window=win, center=center, pad_mode="reflect",
        normalized=False, return_complex=True,
    )
    spec_ri = torch.view_as_real(spec)
    mag = torch.sqrt(spec_ri.pow(2).sum(-1) + 1e-9)
    pha = torch.atan2(spec_ri[:, :, :, 1] + 1e-10, spec_ri[:, :, :, 0] + 1e-5)
    mag = torch.pow(mag, compress_factor)
    com = torch.stack((mag * torch.cos(pha), mag * torch.sin(pha)), dim=-1)
    return mag, pha, com


def _mag_pha_istft(mag, pha, n_fft, hop_size, win_size, compress_factor=0.3, center=True):
    mag = torch.pow(mag, 1.0 / compress_factor)
    com = torch.complex(mag * torch.cos(pha), mag * torch.sin(pha))
    win = torch.hann_window(win_size, device=com.device)
    return torch.istft(com, n_fft, hop_length=hop_size, win_length=win_size, window=win, center=center)


class TFResidualBlock(nn.Module):
    def __init__(self, channels, dilation_t=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=(3, 3), padding=(1, dilation_t), dilation=(1, dilation_t), groups=channels),
            nn.GroupNorm(4, channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, kernel_size=1),
            nn.GroupNorm(4, channels),
            nn.SiLU(),
        )
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d((None, 1)),
            nn.Conv2d(channels, max(8, channels // 4), kernel_size=1),
            nn.SiLU(),
            nn.Conv2d(max(8, channels // 4), channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        h = self.net(x)
        return x + h * self.se(h)


class SubbandBranch(nn.Module):
    def __init__(self, n_fft, hop_length, f_low_hz, f_high_hz, trans_low_hz, trans_high_hz, channels=32, fs=16000):
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_bins = n_fft // 2 + 1

        freqs = torch.linspace(0, fs / 2, self.n_bins)
        mask = torch.ones_like(freqs)
        if f_low_hz > 0.0 and trans_low_hz > 0.0:
            lo0, lo1 = f_low_hz - trans_low_hz / 2.0, f_low_hz + trans_low_hz / 2.0
            mask = torch.where(freqs <= lo0, 0.0, torch.where(freqs < lo1, 0.5 * (1.0 - torch.cos(np.pi * (freqs - lo0) / trans_low_hz)), mask))
        if f_high_hz < fs / 2 and trans_high_hz > 0.0:
            hi0, hi1 = f_high_hz - trans_high_hz / 2.0, f_high_hz + trans_high_hz / 2.0
            mask = torch.where(freqs >= hi1, 0.0, torch.where(freqs > hi0, 0.5 * (1.0 + torch.cos(np.pi * (freqs - hi0) / trans_high_hz)), mask))

        active = torch.nonzero(mask > 1e-5, as_tuple=False).squeeze(-1)
        self.bin_start = int(active[0].item())
        self.bin_end = int(active[-1].item()) + 1

        self.register_buffer("window", torch.hann_window(n_fft))
        self.register_buffer("band_taper", mask[self.bin_start : self.bin_end].view(1, -1, 1))

        self.in_proj = nn.Sequential(
            nn.Conv2d(5, channels, kernel_size=(3, 3), padding=1),
            nn.GroupNorm(4, channels),
            nn.SiLU(),
        )
        self.blocks = nn.Sequential(
            TFResidualBlock(channels, dilation_t=1),
            TFResidualBlock(channels, dilation_t=2),
            TFResidualBlock(channels, dilation_t=4),
        )
        self.out_proj = nn.Conv2d(channels, 2, kernel_size=(3, 3), padding=1)

    def forward(self, wav_1st, wav_noisy):
        B, L = wav_1st.shape
        S1 = torch.stft(wav_1st, self.n_fft, self.hop_length, self.n_fft, window=self.window, center=True, return_complex=True)
        Sn = torch.stft(wav_noisy, self.n_fft, self.hop_length, self.n_fft, window=self.window, center=True, return_complex=True)

        S1_sub = S1[:, self.bin_start : self.bin_end, :]
        Sn_sub = Sn[:, self.bin_start : self.bin_end, :]

        mag1 = S1_sub.abs() + 1e-6
        magn = Sn_sub.abs() + 1e-6
        c1 = S1_sub / (mag1.pow(0.7))
        cn = Sn_sub / (magn.pow(0.7))
        gain_diff = torch.clamp(torch.log(mag1) - torch.log(magn), -5.0, 5.0)

        feat = torch.stack([c1.real, c1.imag, cn.real, cn.imag, gain_diff], dim=1)
        h = self.blocks(self.in_proj(feat))
        delta_ri = 0.25 * torch.tanh(self.out_proj(h))

        scale_back = mag1.pow(0.7) * self.band_taper
        delta_sub = torch.complex(delta_ri[:, 0] * scale_back, delta_ri[:, 1] * scale_back)

        delta_full = torch.zeros_like(S1)
        delta_full[:, self.bin_start : self.bin_end, :] = delta_sub
        return torch.istft(delta_full, self.n_fft, self.hop_length, self.n_fft, window=self.window, center=True, length=L)


class MultiResSubbandRefiner(nn.Module):
    def __init__(self, channels=32):
        super().__init__()
        self.low_branch = SubbandBranch(1024, 256, 0.0, 1000.0, 0.0, 200.0, channels=channels)
        self.mid_branch = SubbandBranch(512, 128, 1000.0, 4000.0, 200.0, 400.0, channels=channels)
        self.high_branch = SubbandBranch(256, 64, 4000.0, 8000.0, 400.0, 0.0, channels=channels)

    def forward(self, wav_1st, wav_noisy):
        rms = torch.sqrt(torch.mean(wav_1st ** 2, dim=1, keepdim=True) + 1e-8)
        w1 = wav_1st / rms
        wn = wav_noisy / rms
        d_low = self.low_branch(w1, wn)
        d_mid = self.mid_branch(w1, wn)
        d_high = self.high_branch(w1, wn)
        out = wav_1st + (d_low + d_mid + d_high) * rms
        return torch.clamp(out, -1.0, 1.0)


class SubbandEnsembleEnhancer:
    def __init__(self, device=None, max_peak=0.99):
        root = Path(__file__).resolve().parent
        ckpt_dir = root / "checkpoints"
        self.device = torch.device(device) if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.max_peak = float(max_peak)
        cfg_path = root / "tuning.json"
        self.tuning = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}

        # 1. TF-Locoformer Soup
        tfl_payload = torch.load(str(ckpt_dir / "tflocoformer_unseen_best.pt"), map_location="cpu", weights_only=False)
        stft = tfl_payload.get("stft_conf", {"n_fft": 256, "hop_length": 128, "win_length": 256})
        self.tfl_n_fft = int(stft["n_fft"])
        self.tfl_hop = int(stft["hop_length"])
        self.tfl_win = int(stft["win_length"])
        self.tfl_cap = float(tfl_payload.get("norm_cap", 3.0))
        self.tfl_cap = float(self.tuning.get("cap", self.tfl_cap))
        self.tfl_model = TFLocoformerSeparator(**tfl_payload["sep_conf"])
        self.tfl_model.load_state_dict(tfl_payload["model"], strict=True)
        self.tfl_model = self.tfl_model.to(self.device).eval()

        # 2. MP-SENet DEMAND
        mp_payload = torch.load(str(ckpt_dir / "mp_senet_ft_demand_best.pt"), map_location="cpu", weights_only=False)
        self.h_mp = AttrDict(mp_payload["config"])
        self.mp_model = MPNet(self.h_mp)
        self.mp_model.load_state_dict(mp_payload["generator"], strict=True)
        self.mp_model = self.mp_model.to(self.device).eval()

        # 3. Multi-Resolution Sub-band Refiner & Band Crossover Masks
        ref_payload = torch.load(str(ckpt_dir / "multires_subband_refiner_best.pt"), map_location="cpu", weights_only=False)
        bw = ref_payload.get("band_weights", {"w_low": 0.85, "w_mid": 0.70, "w_high": 0.80})
        self.w_low = float(self.tuning.get("low", bw["w_low"]))
        self.w_mid = float(self.tuning.get("mid", bw["w_mid"]))
        self.w_high = float(self.tuning.get("high", bw["w_high"]))

        self.refiner = MultiResSubbandRefiner(channels=int(ref_payload.get("channels", 32)))
        self.refiner.load_state_dict(ref_payload["refiner"], strict=True)
        self.refiner = self.refiner.to(self.device).eval()

        freqs = torch.linspace(0, 8000.0, 257, device=self.device)
        m_low = torch.where(freqs <= 900.0, 1.0, torch.where(freqs < 1100.0, 0.5 * (1.0 + torch.cos(np.pi * (freqs - 900.0) / 200.0)), 0.0))
        m_high = torch.where(freqs >= 4200.0, 1.0, torch.where(freqs > 3800.0, 0.5 * (1.0 - torch.cos(np.pi * (freqs - 3800.0) / 400.0)), 0.0))
        m_mid = torch.clamp(1.0 - m_low - m_high, min=0.0)
        self.w_tfl_512 = (self.w_low * m_low + self.w_mid * m_mid + self.w_high * m_high).view(1, -1, 1)
        self.w_mp_512 = 1.0 - self.w_tfl_512
        self.win_512 = torch.hann_window(512, device=self.device)

    @torch.inference_mode()
    def enhance(self, noisy_waveform, return_experts=False):
        is_tensor = isinstance(noisy_waveform, torch.Tensor)
        wav = (
            noisy_waveform.detach().to(device=self.device, dtype=torch.float32)
            if is_tensor
            else torch.from_numpy(np.asarray(noisy_waveform, dtype=np.float32)).to(self.device)
        )
        squeezed = wav.ndim == 2 and wav.shape[0] == 1
        if squeezed:
            wav = wav.squeeze(0)
        if wav.ndim != 1:
            raise ValueError(f"1D mono waveform required, got {tuple(wav.shape)}")

        orig_len = wav.numel()
        if orig_len == 0:
            return noisy_waveform

        noisy_b = wav.unsqueeze(0)
        e = torch.sum(noisy_b ** 2.0, dim=1, keepdim=True)

        # Stage 1A: TF-Locoformer Soup
        norm_tfl = torch.where(e > 0, torch.clamp(torch.sqrt(orig_len / (e + 1e-12)), max=self.tfl_cap), torch.ones_like(e))
        win_tfl = torch.hann_window(self.tfl_win, device=self.device)
        spec_tfl = torch.stft(
            noisy_b * norm_tfl, n_fft=self.tfl_n_fft, hop_length=self.tfl_hop, win_length=self.tfl_win,
            window=win_tfl, center=True, return_complex=True,
        ).permute(0, 2, 1).contiguous()
        est_spec_tfl = self.tfl_model(spec_tfl)[:, 0].permute(0, 2, 1).contiguous()
        out_tfl = torch.istft(
            est_spec_tfl, n_fft=self.tfl_n_fft, hop_length=self.tfl_hop, win_length=self.tfl_win,
            window=win_tfl, center=True, length=orig_len,
        ) / norm_tfl
        pk_tfl = out_tfl.abs().amax(dim=1, keepdim=True)
        out_tfl = torch.where(pk_tfl > self.max_peak, out_tfl * (self.max_peak / (pk_tfl + 1e-12)), out_tfl)
        out_tfl = torch.clamp(out_tfl, -1.0, 1.0)

        # Stage 1B: MP-SENet DEMAND
        norm_mp = torch.where(e > 0, torch.sqrt(orig_len / (e + 1e-12)), torch.ones_like(e))
        n_amp, n_pha, _ = _mag_pha_stft(
            noisy_b * norm_mp, self.h_mp.n_fft, self.h_mp.hop_size, self.h_mp.win_size, self.h_mp.compress_factor
        )
        amp_g, pha_g, _ = self.mp_model(n_amp, n_pha)
        out_mp = _mag_pha_istft(
            amp_g, pha_g, self.h_mp.n_fft, self.h_mp.hop_size, self.h_mp.win_size, self.h_mp.compress_factor
        )
        if out_mp.shape[1] < orig_len:
            out_mp = F.pad(out_mp, (0, orig_len - out_mp.shape[1]))
        out_mp = out_mp[:, :orig_len] / norm_mp
        pk_mp = out_mp.abs().amax(dim=1, keepdim=True)
        out_mp = torch.where(pk_mp > self.max_peak, out_mp * (self.max_peak / (pk_mp + 1e-12)), out_mp)
        out_mp = torch.clamp(out_mp, -1.0, 1.0)

        if return_experts:
            return out_tfl.squeeze(0).cpu().numpy(), out_mp.squeeze(0).cpu().numpy()

        # Stage 1 Fusion: Frequency-Band Crossover (Low 0.85 / Mid 0.70 / High 0.80)
        S_t = torch.stft(out_tfl, 512, 128, 512, window=self.win_512, center=True, return_complex=True)
        S_m = torch.stft(out_mp, 512, 128, 512, window=self.win_512, center=True, return_complex=True)
        weight = self.w_tfl_512
        strength = float(self.tuning.get("adaptive", 0.0))
        disagreement = (S_t-S_m).abs() / (S_t.abs()+S_m.abs()+1e-6)
        weight = (weight + strength * F.avg_pool2d(disagreement.unsqueeze(1), 5, stride=1, padding=2).squeeze(1)).clamp(0,1)
        fused = weight*S_t+(1-weight)*S_m
        phase_mix = float(self.tuning.get("phase", 0.0))
        mag = weight*S_t.abs()+(1-weight)*S_m.abs()
        fused = (1-phase_mix)*fused+phase_mix*torch.polar(mag, torch.angle(fused))
        est_1st = torch.clamp(
            torch.istft(fused, 512, 128, 512, window=self.win_512, center=True, length=orig_len),
            -1.0, 1.0,
        )

        # Stage 2: Multi-Resolution Sub-band Residual Refiner (n_fft = 1024 / 512 / 256)
        refined = self.refiner(est_1st, noisy_b)
        out = (est_1st + float(self.tuning.get("refiner", 1.0))*(refined-est_1st)).squeeze(0)
        if out.abs().max() > self.max_peak:
            out = out * (self.max_peak / out.abs().max())
        out = torch.clamp(out, -1.0, 1.0)

        if squeezed:
            out = out.unsqueeze(0)
        return out.cpu() if is_tensor else out.cpu().numpy().astype(np.float32)


def load_model(device=None):
    return SubbandEnsembleEnhancer(device=device)
