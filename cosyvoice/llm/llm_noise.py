# Copyright (c) 2024
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
"""CosyVoice3 LLM with a frozen-BEATs environment/noise conditioning prefix.

Additive: subclasses CosyVoice3LM without modifying any upstream file. A 768-d
BEATs noise vector is projected by `noise_adapter` to K prefix tokens
(noise_prefix_tokens, default 1) and inserted right after <sos> (before the
instruct/text tokens). They are masked with IGNORE_ID in the target exactly
like instruct tokens, so they only condition generation and never become
prediction targets. noise_adapter_hidden > 0 turns the adapter into a one-
hidden-layer MLP; the default (0, K=1) is byte-compatible with old ckpts.

Trick: instead of re-implementing prepare_lm_input_target, we fold the noise
prefix in as the *first instruct token* (prepend to instruct_token_emb and bump
instruct_token_len by 1). The parent's sequence/target construction then yields
`[sos][noise][instruct][text][task_id][speech]` with correct IGNORE_ID masking.
"""
import logging
from typing import Callable, Dict, Generator, List, Optional

import torch
from torch import nn
import torch.nn.functional as F

from cosyvoice.llm.llm import CosyVoice3LM
from cosyvoice.utils.common import IGNORE_ID, th_accuracy


class CosyVoice3NoiseLM(CosyVoice3LM):
    def __init__(
            self,
            llm_input_size: int,
            llm_output_size: int,
            speech_token_size: int,
            llm: torch.nn.Module,
            sampling: Callable,
            length_normalized_loss: bool = True,
            lsm_weight: float = 0.0,
            mix_ratio: List[int] = [5, 15],
            # NOTE BEATs noise conditioning
            noise_embed_dim: int = 768,
            noise_dropout: float = 0.1,
            use_level_embedding: bool = False,
            num_noise_levels: int = 3,
            noise_prefix_tokens: int = 1,
            noise_adapter_hidden: int = 0,
            freeze_llm: bool = True,
            # NOTE LoRA fine-tuning of the Qwen2 backbone (mutually exclusive with full FT)
            lora: bool = False,
            lora_r: int = 16,
            lora_alpha: int = 32,
            lora_dropout: float = 0.05,
            lora_target_modules: List[str] = ['q_proj', 'k_proj', 'v_proj', 'o_proj',
                                              'gate_proj', 'up_proj', 'down_proj'],
    ):
        super().__init__(llm_input_size, llm_output_size, speech_token_size, llm, sampling,
                         length_normalized_loss, lsm_weight, mix_ratio)
        self.noise_dropout = noise_dropout
        self.use_level_embedding = use_level_embedding
        self.lora = lora
        self.noise_prefix_tokens = noise_prefix_tokens
        if noise_adapter_hidden > 0:
            self.noise_adapter = nn.Sequential(
                nn.Linear(noise_embed_dim, noise_adapter_hidden),
                nn.SiLU(),
                nn.Linear(noise_adapter_hidden, noise_prefix_tokens * llm_input_size))
        else:
            self.noise_adapter = nn.Linear(noise_embed_dim, noise_prefix_tokens * llm_input_size)
        if use_level_embedding:
            # +1 index reserved for the "no-condition" level (-1)
            self.level_embedding = nn.Embedding(num_noise_levels + 1, llm_input_size)

        # Training mode for the LLM backbone:
        #   lora=True       -> LoRA adapters on Qwen2 (base frozen) + noise_adapter
        #   freeze_llm=True -> adapter-only (whole Qwen2 frozen)
        #   neither         -> full fine-tune (everything trainable)
        if lora:
            from peft import LoraConfig, get_peft_model
            lconf = LoraConfig(task_type='CAUSAL_LM', r=lora_r, lora_alpha=lora_alpha,
                               lora_dropout=lora_dropout, bias='none',
                               target_modules=list(lora_target_modules))
            # peft freezes the Qwen2 base and marks only LoRA params trainable
            self.llm.model = get_peft_model(self.llm.model, lconf)
            # freeze the extra heads so only LoRA + noise_adapter train
            for module in (self.speech_embedding, self.llm_decoder):
                for p in module.parameters():
                    p.requires_grad = False
        elif freeze_llm:
            for module in (self.llm, self.speech_embedding, self.llm_decoder):
                for p in module.parameters():
                    p.requires_grad = False

    def _embed_tokens(self, token):
        """Qwen2 token embedding, robust to peft (LoRA) wrapping."""
        m = self.llm.model
        if hasattr(m, 'get_base_model'):  # PeftModel -> unwrap to Qwen2ForCausalLM
            m = m.get_base_model()
        return m.model.embed_tokens(token)

    def _compute_noise_prefix(self, noise_embedding, noise_level=None, device=None):
        """(B, noise_embed_dim) BEATs vector -> (B, K, llm_input_size) prefix.
        Returns None when no noise input is provided."""
        if noise_embedding is None or noise_embedding.numel() == 0:
            return None
        noise_embedding = noise_embedding.to(device)
        prefix = self.noise_adapter(F.normalize(noise_embedding, dim=1))  # (B, K*D)
        prefix = prefix.view(prefix.size(0), self.noise_prefix_tokens, -1)  # (B, K, D)
        if self.use_level_embedding and noise_level is not None:
            idx = noise_level.to(device).clone()
            idx[idx < 0] = self.level_embedding.num_embeddings - 1
            prefix = prefix + self.level_embedding(idx).unsqueeze(1)
        return prefix

    def forward(self, batch: dict, device: torch.device) -> Dict[str, Optional[torch.Tensor]]:
        # 1. text
        text_token = batch['text_token'].to(device)
        text_token_len = batch['text_token_len'].to(device)
        text_token_emb = self._embed_tokens(text_token)

        # 2. speech token (offline or online)
        if 'speech_token' not in batch:
            speech_token, speech_token_len = self.speech_token_extractor.inference(
                batch['whisper_feat'], batch['whisper_feat_len'], device)
        else:
            speech_token = batch['speech_token'].to(device)
            speech_token_len = batch['speech_token_len'].to(device)
        speech_token_emb = self.speech_embedding(speech_token)

        # 3. sos / task_id (CosyVoice3 uses speech_embedding table)
        sos_emb = self.speech_embedding.weight[self.sos].reshape(1, 1, -1)
        task_id_emb = self.speech_embedding.weight[self.task_id].reshape(1, 1, -1)

        # 4. instruct + folded noise prefix
        instruct_token = batch['instruct_token'].to(device)
        instruct_token_len = batch['instruct_token_len'].to(device)
        instruct_token_emb = self._embed_tokens(instruct_token)

        noise_prefix = self._compute_noise_prefix(batch.get('noise_embedding'), batch.get('noise_level'), device)
        if noise_prefix is not None:
            if self.training and self.noise_dropout > 0:
                # (B,1,1) mask broadcasts over K: the whole prefix group drops together
                keep = (torch.rand(noise_prefix.size(0), 1, 1, device=device) >= self.noise_dropout).to(noise_prefix.dtype)
                noise_prefix = noise_prefix * keep
            # prepend as the first K instruct tokens (dummy ids + noise emb), bump len by K
            k = noise_prefix.size(1)
            dummy_id = torch.zeros(instruct_token.size(0), k, dtype=instruct_token.dtype, device=device)
            instruct_token = torch.cat([dummy_id, instruct_token], dim=1)
            instruct_token_emb = torch.cat([noise_prefix, instruct_token_emb], dim=1)
            instruct_token_len = instruct_token_len + k

        lm_target, lm_input, lm_input_len = self.prepare_lm_input_target(
            sos_emb, text_token, text_token_emb, text_token_len, task_id_emb,
            speech_token, speech_token_emb, speech_token_len,
            instruct_token, instruct_token_emb, instruct_token_len)
        lm_target = lm_target.to(device)

        lm_output, lm_output_mask = self.llm(lm_input, lm_input_len.to(device))
        logits = self.llm_decoder(lm_output)
        loss = self.criterion_ce(logits, lm_target.to(device))
        acc = th_accuracy(logits.view(-1, self.llm_decoder.out_features), lm_target, ignore_label=IGNORE_ID)
        return {'loss': loss, 'acc': acc}

    # ------------------------------------------------------------------
    # Inference. We must override these because the parent dispatches on
    # self.__class__.__name__ == 'CosyVoice3LM' (fails for this subclass).
    # We use the CosyVoice3 behaviour (sos/task_id from speech_embedding) and
    # inject the noise prefix right after <sos>, mirroring training.
    # ------------------------------------------------------------------
    @torch.inference_mode()
    def inference(self, text, text_len, prompt_text, prompt_text_len,
                  prompt_speech_token, prompt_speech_token_len, embedding,
                  sampling=25, max_token_text_ratio=20, min_token_text_ratio=2, uuid='',
                  noise_embedding=None, noise_level=None):
        device = text.device
        text = torch.concat([prompt_text, text], dim=1)
        text_len = text_len + prompt_text_len
        text_emb = self._embed_tokens(text)
        assert 151646 in text, '<|endofprompt|> not detected in CosyVoice3 text or prompt_text, check your input!'
        sos_emb = self.speech_embedding.weight[self.sos].reshape(1, 1, -1)
        task_id_emb = self.speech_embedding.weight[self.task_id].reshape(1, 1, -1)
        if prompt_speech_token_len != 0:
            prompt_speech_token_emb = self.speech_embedding(prompt_speech_token)
        else:
            prompt_speech_token_emb = torch.zeros(1, 0, self.llm_input_size, dtype=text_emb.dtype).to(device)
        noise_prefix = self._compute_noise_prefix(noise_embedding, noise_level, device)
        parts = [sos_emb] + ([noise_prefix] if noise_prefix is not None else []) + [text_emb, task_id_emb, prompt_speech_token_emb]
        lm_input = torch.concat(parts, dim=1)

        min_len = int((text_len - prompt_text_len) * min_token_text_ratio)
        max_len = int((text_len - prompt_text_len) * max_token_text_ratio)
        for token in self.inference_wrapper(lm_input, sampling, min_len, max_len, uuid):
            yield token

    @torch.inference_mode()
    def inference_bistream(self, text, prompt_text, prompt_text_len,
                           prompt_speech_token, prompt_speech_token_len, embedding,
                           sampling=25, max_token_text_ratio=20, min_token_text_ratio=2,
                           noise_embedding=None, noise_level=None):
        device = prompt_text.device
        sos_emb = self.speech_embedding.weight[self.sos].reshape(1, 1, -1)
        task_id_emb = self.speech_embedding.weight[self.task_id].reshape(1, 1, -1)
        if prompt_speech_token_len != 0:
            prompt_speech_token_emb = self.speech_embedding(prompt_speech_token)
        else:
            prompt_speech_token_emb = torch.zeros(1, 0, self.llm_input_size, dtype=prompt_text.dtype).to(device)
        # noise prefix right after sos (mirrors training)
        noise_prefix = self._compute_noise_prefix(noise_embedding, noise_level, device)
        if noise_prefix is not None:
            lm_input = torch.concat([sos_emb, noise_prefix], dim=1)
        else:
            lm_input = torch.concat([sos_emb], dim=1)

        out_tokens = []
        cache = None
        assert 151646 in prompt_text, '<|endofprompt|> not detected in CosyVoice3 prompt_text, check your input!'
        eop_index = prompt_text.flatten().tolist().index(151646)
        lm_input = torch.concat([lm_input, self._embed_tokens(prompt_text[:, :eop_index + 1])], dim=1)
        prompt_text = prompt_text[:, eop_index + 1:]
        text_cache = self._embed_tokens(prompt_text)
        next_fill_index = (int(prompt_speech_token.shape[1] / self.mix_ratio[1]) + 1) * self.mix_ratio[1] - prompt_speech_token.shape[1]
        for this_text in text:
            text_cache = torch.concat([text_cache, self._embed_tokens(this_text)], dim=1)
            while prompt_speech_token_emb.size(1) != 0:
                if text_cache.size(1) >= self.mix_ratio[0]:
                    lm_input_text, lm_input_speech = text_cache[:, :self.mix_ratio[0]], prompt_speech_token_emb[:, :self.mix_ratio[1]]
                    lm_input = torch.concat([lm_input, lm_input_text, lm_input_speech], dim=1)
                    text_cache, prompt_speech_token_emb = text_cache[:, self.mix_ratio[0]:], prompt_speech_token_emb[:, self.mix_ratio[1]:]
                else:
                    break
            if prompt_speech_token_emb.size(1) == 0:
                if (len(out_tokens) != 0 and out_tokens[-1] == self.fill_token) or (len(out_tokens) == 0 and lm_input.size(1) == 1):
                    if text_cache.size(1) >= self.mix_ratio[0]:
                        lm_input_text = text_cache[:, :self.mix_ratio[0]]
                        if len(out_tokens) != 0 and out_tokens[-1] == self.fill_token:
                            lm_input = lm_input_text
                        else:
                            lm_input = torch.concat([lm_input, lm_input_text], dim=1)
                        text_cache = text_cache[:, self.mix_ratio[0]:]
                    else:
                        continue
                while True:
                    seq_len = lm_input.shape[1] if cache is None else lm_input.shape[1] + cache[0][0].size(2)
                    y_pred, cache = self.llm.forward_one_step(lm_input,
                                                              masks=torch.tril(torch.ones((1, seq_len, seq_len), device=lm_input.device)).to(torch.bool),
                                                              cache=cache)
                    logp = self.llm_decoder(y_pred[:, -1]).log_softmax(dim=-1)
                    if next_fill_index != -1 and len(out_tokens) == next_fill_index:
                        top_ids = self.fill_token
                        next_fill_index += (self.mix_ratio[1] + 1)
                    else:
                        top_ids = self.sampling_ids(logp.squeeze(dim=0), out_tokens, sampling, ignore_eos=True)
                    if top_ids == self.fill_token:
                        next_fill_index = len(out_tokens) + self.mix_ratio[1] + 1
                    out_tokens.append(top_ids)
                    if top_ids >= self.speech_token_size:
                        if top_ids == self.fill_token:
                            break
                        else:
                            raise ValueError('should not get token {}'.format(top_ids))
                    yield top_ids
                    lm_input = self.speech_embedding.weight[top_ids].reshape(1, 1, -1)

        lm_input = torch.concat([lm_input, text_cache, task_id_emb], dim=1)
        while True:
            seq_len = lm_input.shape[1] if cache is None else lm_input.shape[1] + cache[0][0].size(2)
            y_pred, cache = self.llm.forward_one_step(lm_input,
                                                      masks=torch.tril(torch.ones((1, seq_len, seq_len), device=lm_input.device)).to(torch.bool),
                                                      cache=cache)
            logp = self.llm_decoder(y_pred[:, -1]).log_softmax(dim=-1)
            top_ids = self.sampling_ids(logp.squeeze(dim=0), out_tokens, sampling, ignore_eos=False)
            out_tokens.append(top_ids)
            if top_ids >= self.speech_token_size:
                if top_ids == self.eos_token:
                    break
                else:
                    raise ValueError('should not get token {}'.format(top_ids))
            yield top_ids
            lm_input = self.speech_embedding.weight[top_ids].reshape(1, 1, -1)
