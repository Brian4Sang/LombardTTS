# Copyright (c) 2024
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
"""Frozen BEATs environment/noise encoder.

Wraps the vendored microsoft/unilm BEATs model. Given a noise/environment
audio segment, produces a single pooled 768-d embedding that conditions the
CosyVoice3 LLM for Lombard-style synthesis.

The model is frozen (no gradient); only the downstream adapter is trained.
"""
import torch
import torch.nn as nn
import torchaudio

from .BEATs import BEATs, BEATsConfig


class BeatsNoiseEncoder(nn.Module):
    def __init__(self, ckpt_path: str, target_sample_rate: int = 16000, pool: str = 'mean'):
        super().__init__()
        assert pool in ('mean',), f'unsupported pool={pool} (attention/multi TBD)'
        self.pool = pool
        self.target_sample_rate = target_sample_rate
        ckpt = torch.load(ckpt_path, map_location='cpu')
        cfg = BEATsConfig(ckpt['cfg'])
        self.embed_dim = cfg.encoder_embed_dim  # 768
        model = BEATs(cfg)
        model.load_state_dict(ckpt['model'])
        model.eval()
        for p in model.parameters():
            p.requires_grad = False
        self.beats = model
        self._resamplers = {}

    def _to_16k_mono(self, wav: torch.Tensor, sample_rate: int) -> torch.Tensor:
        # wav: (T,) or (C, T) -> (1, T) mono at target_sample_rate, float in [-1, 1]-ish
        if wav.dim() == 1:
            wav = wav.unsqueeze(0)
        if wav.size(0) > 1:
            wav = wav.mean(dim=0, keepdim=True)
        if sample_rate != self.target_sample_rate:
            if sample_rate not in self._resamplers:
                self._resamplers[sample_rate] = torchaudio.transforms.Resample(
                    orig_freq=sample_rate, new_freq=self.target_sample_rate)
            wav = self._resamplers[sample_rate](wav)
        return wav

    @torch.no_grad()
    def extract(self, wav: torch.Tensor, sample_rate: int = 16000) -> torch.Tensor:
        """Return a single pooled (768,) embedding for one noise segment.

        wav: float waveform (T,) or (C, T). `sample_rate` is the rate of `wav`.
        """
        device = next(self.beats.parameters()).device
        wav = self._to_16k_mono(wav, sample_rate).to(device)  # (1, T)
        # BEATs.extract_features expects (B, T); the pretrained (no-predictor)
        # model returns (feats (B, T', 768), padding_mask)
        feats, _ = self.beats.extract_features(wav)
        emb = feats.mean(dim=1).squeeze(0)  # (768,)
        return emb.detach().cpu()
