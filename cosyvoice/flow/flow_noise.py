# Copyright (c) 2024
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
"""CosyVoice3 flow with a frozen-BEATs environment/noise conditioning vector.

Additive: subclasses CausalMaskedDiffWithDiT without modifying any upstream
file. A 768-d BEATs noise vector is projected by `noise_adapter` (MLP with a
ZERO-INITIALIZED output layer) to the 80-d global conditioning space and ADDED
to the projected speaker embedding, so it rides the existing `spks` channel
that the DiT/CFM estimator consumes at every denoising step and frame — the
same pathway that realizes timbre/F0/energy.

Zero-init means training starts exactly at base-flow behavior and the model
only learns the Lombard residual on top of the speaker style; with no noise
input (or after noise_dropout) the module is byte-identical to the base flow.
"""
import random
from typing import Dict, Optional

import torch
from torch import nn
import torch.nn.functional as F

from cosyvoice.flow.flow import CausalMaskedDiffWithDiT
from cosyvoice.utils.mask import make_pad_mask


class CausalMaskedDiffWithDiTNoise(CausalMaskedDiffWithDiT):
    def __init__(self,
                 noise_embed_dim: int = 768,
                 noise_dropout: float = 0.1,
                 noise_adapter_hidden: int = 256,
                 freeze_base: bool = True,
                 **kwargs):
        super().__init__(**kwargs)
        self.noise_dropout = noise_dropout
        self.noise_adapter = nn.Sequential(
            nn.Linear(noise_embed_dim, noise_adapter_hidden),
            nn.SiLU(),
            nn.Linear(noise_adapter_hidden, self.output_size))
        # zero-init the output layer: at step 0 (and for 'none' condition)
        # this module behaves exactly like the pretrained base flow
        nn.init.zeros_(self.noise_adapter[2].weight)
        nn.init.zeros_(self.noise_adapter[2].bias)
        if freeze_base:
            for name, p in self.named_parameters():
                if not name.startswith('noise_adapter'):
                    p.requires_grad = False

    def _noise_vec(self, noise_embedding, device):
        """(B, 768) BEATs vector -> (B, output_size) residual on the spks
        conditioning; None when no noise input is provided."""
        if noise_embedding is None or noise_embedding.numel() == 0:
            return None
        v = self.noise_adapter(F.normalize(noise_embedding.to(device), dim=1))
        if self.training and self.noise_dropout > 0:
            keep = (torch.rand(v.size(0), 1, device=v.device) >= self.noise_dropout).to(v.dtype)
            v = v * keep
        return v

    # forward mirrors the parent, with the noise residual added to the spks
    # conditioning right after the xvec projection.
    def forward(self, batch: dict, device: torch.device) -> Dict[str, Optional[torch.Tensor]]:
        if 'speech_token' not in batch:
            token, token_len = self.speech_token_extractor.inference(
                batch['whisper_feat'], batch['whisper_feat_len'], device)
        else:
            token = batch['speech_token'].to(device)
            token_len = batch['speech_token_len'].to(device)
        feat = batch['speech_feat'].to(device)
        feat_len = batch['speech_feat_len'].to(device)
        embedding = batch['embedding'].to(device)

        streaming = True if random.random() < 0.5 else False

        # xvec projection + NOTE noise conditioning residual
        embedding = F.normalize(embedding, dim=1)
        embedding = self.spk_embed_affine_layer(embedding)
        nvec = self._noise_vec(batch.get('noise_embedding'), device)
        if nvec is not None:
            embedding = embedding + nvec

        mask = (~make_pad_mask(token_len)).float().unsqueeze(-1).to(device)
        token = self.input_embedding(torch.clamp(token, min=0)) * mask

        h = self.pre_lookahead_layer(token)
        h = h.repeat_interleave(self.token_mel_ratio, dim=1)
        mask = mask.repeat_interleave(self.token_mel_ratio, dim=1).squeeze(dim=-1)

        conds = torch.zeros(feat.shape, device=token.device)
        for i, j in enumerate(feat_len):
            if random.random() < 0.5:
                continue
            index = random.randint(0, int(0.3 * j))
            conds[i, :index] = feat[i, :index]
        conds = conds.transpose(1, 2)

        loss, _ = self.decoder.compute_loss(
            feat.transpose(1, 2).contiguous(),
            mask.unsqueeze(1),
            h.transpose(1, 2).contiguous(),
            embedding,
            cond=conds,
            streaming=streaming,
        )
        return {'loss': loss}

    @torch.inference_mode()
    def inference(self, token, token_len, prompt_token, prompt_token_len,
                  prompt_feat, prompt_feat_len, embedding, streaming, finalize,
                  noise_embedding=None):
        assert token.shape[0] == 1
        # xvec projection + NOTE noise conditioning residual
        embedding = F.normalize(embedding, dim=1)
        embedding = self.spk_embed_affine_layer(embedding)
        nvec = self._noise_vec(noise_embedding, embedding.device)
        if nvec is not None:
            embedding = embedding + nvec.to(embedding.dtype)

        token, token_len = torch.concat([prompt_token, token], dim=1), prompt_token_len + token_len
        mask = (~make_pad_mask(token_len)).unsqueeze(-1).to(embedding)
        token = self.input_embedding(torch.clamp(token, min=0)) * mask

        if finalize is True:
            h = self.pre_lookahead_layer(token)
        else:
            h = self.pre_lookahead_layer(token[:, :-self.pre_lookahead_len],
                                         context=token[:, -self.pre_lookahead_len:])
        h = h.repeat_interleave(self.token_mel_ratio, dim=1)
        mel_len1, mel_len2 = prompt_feat.shape[1], h.shape[1] - prompt_feat.shape[1]

        conds = torch.zeros([1, mel_len1 + mel_len2, self.output_size],
                            device=token.device).to(h.dtype)
        conds[:, :mel_len1] = prompt_feat
        conds = conds.transpose(1, 2)

        mask = (~make_pad_mask(torch.tensor([mel_len1 + mel_len2]))).to(h)
        feat, _ = self.decoder(
            mu=h.transpose(1, 2).contiguous(),
            mask=mask.unsqueeze(1),
            spks=embedding,
            cond=conds,
            n_timesteps=10,
            streaming=streaming
        )
        feat = feat[:, :, mel_len1:]
        assert feat.shape[2] == mel_len2
        return feat.float(), None
