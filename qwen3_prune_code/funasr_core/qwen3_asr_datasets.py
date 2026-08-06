# Copyright 2026 Plaud-AI.
"""Dataset + collator for Qwen3-ASR finetuning under funasr.

JSONL schema (one JSON per line; mirrors the upstream
``finetuning/qwen3_asr_sft.py`` format):

    {"audio": "/abs/path/utt0001.wav",
     "text":  "language English<asr_text>This is the transcript.",
     "prompt": "..."}            # optional system prompt

- ``audio``  — path to a 16 kHz wav (mono); arbitrary samplerate is fine, we
                resample to 16 kHz with librosa.
- ``text``   — full target including the upstream language-prefix convention.
                Use ``language None<asr_text>...`` to skip language teaching.
- ``prompt`` — optional. Becomes the chat-template ``system`` content. Omit
                to use an empty system prompt (matches upstream default).

Collator returns a batch dict shaped exactly like
``DataCollatorForQwen3ASRFinetuning`` from upstream::

    input_ids:               (B, L_text)        int64
    attention_mask:          (B, L_text)        int32
    input_features:          (B, n_mels, L_aud) float (bf16/fp16/fp32)
    feature_attention_mask:  (B, L_aud)         int32
    labels:                  (B, L_text)        int64  (-100 on prefix/pad)

These names align with ``Qwen3Asr.forward`` kwargs and with the inner
``thinker.forward`` signature in
``funasr/models/qwen3_asr/transformers_backend/modeling_qwen3_asr.py``.
"""
import json
import logging
import os
import traceback
from typing import Any, Dict, List, Optional

import librosa
import numpy as np
import torch

from funasr.register import tables


def _load_audio(path: str, sr: int = 16000, start: float = None, end: float = None) -> np.ndarray:
    """加载音频;jsonl 行带 start/end(秒)时只读该段(长音频免切片,librosa 原生 seek)。"""
    kwargs = {}
    if start is not None:
        kwargs["offset"] = float(start)
        if end is not None:
            kwargs["duration"] = float(end) - float(start)
    wav, _ = librosa.load(path, sr=sr, mono=True, **kwargs)
    return wav.astype(np.float32)


@tables.register("dataset_classes", "Qwen3AsrAudioDataset")
class Qwen3AsrAudioDataset(torch.utils.data.Dataset):
    """Map-style dataset for Qwen3-ASR SFT/LoRA/Adapter-only training."""

    def __init__(
        self,
        path: str,
        frontend=None,             # ignored — Qwen3-ASR has its own frontend
        tokenizer=None,            # ignored — processor owns the tokenizer
        is_training: bool = True,
        processor_path: Optional[str] = None,
        sampling_rate: int = 16000,
        max_audio_seconds: float = 30.0,
        max_text_length: int = 1024,
        retry: int = 100,
        **kwargs,
    ):
        super().__init__()
        if processor_path is None:
            raise ValueError(
                "Qwen3AsrAudioDataset requires `processor_path` (the local Qwen3-ASR "
                "checkpoint dir) in dataset_conf — same dir as model_conf.model_path."
            )

        # Trigger Auto* registration before from_pretrained.
        from funasr.models.qwen3_asr.processor import Qwen3ASRProcessor  # noqa: F401
        from transformers import AutoProcessor

        self.processor = AutoProcessor.from_pretrained(processor_path)
        # 训练必须左 padding:Qwen3-ASR thinker.forward 的 MRoPE delta 修正
        # (delta0 = 左侧 pad 数)按左 padding 语义实现,与 generate 一致。
        # 右 padding 会让非等长 batch 的位置编码整体错位 —— 实测 teacher 在
        # batch=4 右 padding 下 CE=13.1,batch=1(无 padding)CE=2.5。
        self.processor.tokenizer.padding_side = "left"
        self.sampling_rate = sampling_rate
        self.max_audio_samples = int(max_audio_seconds * sampling_rate)
        self.max_text_length = max_text_length
        self.retry = retry
        self.is_training = is_training
        # Lazy filesize cache for ``get_source_len`` (only used when the
        # JSONL row lacks an explicit ``dur_ms`` field). Each index gets
        # one stat call total across the dataset's lifetime.
        self._size_cache: Dict[int, int] = {}

        # ``path`` may be:
        #   - a single jsonl path
        #   - a list of paths (Hydra YAML list)
        #   - a comma- or whitespace-separated string of paths (Hydra ++override)
        # We concatenate all lines from every input into ``self.items``; the
        # batch sampler then sees a flat list. Effective per-source weight is
        # proportional to that source's row count — for mixed-language SFT
        # this means en/zh ratio is governed by the row counts in each jsonl.
        if isinstance(path, (list, tuple)):
            paths = list(path)
        elif isinstance(path, str) and ("," in path or "\n" in path):
            paths = [p.strip() for p in path.replace("\n", ",").split(",") if p.strip()]
        else:
            paths = [path]

        self.items: List[Dict[str, Any]] = []
        per_file_counts: List[int] = []
        for p in paths:
            n_before = len(self.items)
            with open(p, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    ex = json.loads(line)
                    if "audio" not in ex or "text" not in ex:
                        raise ValueError(
                            f"Qwen3AsrAudioDataset: each line must have `audio` and "
                            f"`text` keys; got: {list(ex.keys())}"
                        )
                    self.items.append(ex)
            per_file_counts.append(len(self.items) - n_before)

        rank = int(os.environ.get("RANK", 0))
        if rank == 0:
            if len(paths) == 1:
                logging.info(
                    f"Qwen3AsrAudioDataset(path={paths[0]}, n={len(self.items)}, "
                    f"is_training={is_training})"
                )
            else:
                breakdown = ", ".join(
                    f"{os.path.basename(p)}={c:,}"
                    for p, c in zip(paths, per_file_counts)
                )
                logging.info(
                    f"Qwen3AsrAudioDataset(n_sources={len(paths)}, "
                    f"total={len(self.items):,}, breakdown=[{breakdown}], "
                    f"is_training={is_training})"
                )

    # ------------------- map-style iface -------------------
    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return self.items[index]   # collator does the heavy lifting

    # Length hooks for the funasr batch sampler. Used by
    # ``CustomDistributedBufferDynamicBatchSampler`` (batch_type=token) for
    # sort+pack. The unit is "approximate ms"; the sampler treats it as a
    # raw integer for budget comparison.
    #
    # Source-length resolution order:
    #   1. If JSONL contains ``dur_ms`` → use it directly.
    #   2. Else fall back to filesize-based estimate: WenetSpeech /
    #      GigaSpeech archives are all 16 kHz, 16-bit, mono PCM wavs, so
    #      filesize / 32 ≈ duration_ms (32 bytes per ms of audio + ~44 byte
    #      header that gets absorbed in the integer divide). Cached
    #      per-index after first stat call to amortize fs syscalls.
    def get_source_len(self, index):
        ex = self.items[index]
        if "dur_ms" in ex:
            return int(ex["dur_ms"])
        if index in self._size_cache:
            return self._size_cache[index]
        try:
            sz = os.path.getsize(ex["audio"])
            dur_ms = max(1, sz // 32)
        except OSError:
            dur_ms = 1
        self._size_cache[index] = dur_ms
        return dur_ms

    def get_target_len(self, index):
        # Used by some samplers as a secondary key. Cheap proxy: utf-8 char
        # length of the target transcript (after the language prefix).
        ex = self.items[index]
        text = ex.get("text", "")
        idx = text.find("<asr_text>")
        return len(text[idx + len("<asr_text>"):]) if idx >= 0 else len(text)

    # -------------------- collator --------------------
    def _build_prefix_text(self, prompt: str) -> str:
        """Render the chat-template prefix the same way upstream's
        ``make_preprocess_fn_prefix_only`` does, with one audio placeholder."""
        msgs = [
            {"role": "system", "content": prompt or ""},
            {"role": "user", "content": [{"type": "audio", "audio": None}]},
        ]
        # apply_chat_template returns a list when input is a list of conversations;
        # we wrap in [msgs] to match upstream finetuning/qwen3_asr_sft.py:101.
        return self.processor.apply_chat_template(
            [msgs], add_generation_prompt=True, tokenize=False
        )[0]

    def collator(self, samples: List[Dict[str, Any]]):
        # Drop any None samples (e.g. failed loads) and short-circuit.
        samples = [s for s in samples if s is not None]
        if not samples:
            return {}

        prompts = [s.get("prompt", "") for s in samples]
        targets = [s["text"] for s in samples]

        audios: List[np.ndarray] = []
        keep_idx: List[int] = []
        for i, s in enumerate(samples):
            try:
                wav = _load_audio(
                    s["audio"], sr=self.sampling_rate,
                    start=s.get("start"), end=s.get("end"),
                )
            except Exception as e:
                logging.error(
                    f"Qwen3AsrAudioDataset: failed to load {s['audio']}: {e}\n"
                    f"{traceback.format_exc()}"
                )
                continue
            if wav.shape[0] > self.max_audio_samples:
                wav = wav[: self.max_audio_samples]
            audios.append(wav)
            keep_idx.append(i)

        if not audios:
            return {}

        prompts = [prompts[i] for i in keep_idx]
        targets = [targets[i] for i in keep_idx]

        prefix_texts = [self._build_prefix_text(p) for p in prompts]
        eos = self.processor.tokenizer.eos_token or ""
        full_texts = [pfx + tgt + eos for pfx, tgt in zip(prefix_texts, targets)]

        # Run processor twice — once for prefix-only (to know prefix lengths so we
        # can mask labels), once for the full sequence. This matches upstream's
        # DataCollatorForQwen3ASRFinetuning (finetuning/qwen3_asr_sft.py:128-153).
        full_inputs = self.processor(
            text=full_texts,
            audio=audios,
            return_tensors="pt",
            padding=True,
            truncation=False,
        )
        prefix_inputs = self.processor(
            text=prefix_texts,
            audio=audios,
            return_tensors="pt",
            padding=True,
            truncation=False,
        )

        prefix_lens = prefix_inputs["attention_mask"].sum(dim=1).tolist()
        labels = full_inputs["input_ids"].clone()
        # 左 padding 布局:每行 = [pad…][prefix(audio+prompt)][target][eos]。
        # 掩码 = 左侧 pad 区 + 前 prefix_len 个有效 token。
        attn = full_inputs["attention_mask"]
        n_pads = (attn == 0).sum(dim=1).tolist()
        for i, (np_, pl) in enumerate(zip(n_pads, prefix_lens)):
            labels[i, : int(np_) + int(pl)] = -100
        labels[attn == 0] = -100

        pad_id = self.processor.tokenizer.pad_token_id
        if pad_id is not None:
            labels[labels == pad_id] = -100

        full_inputs["labels"] = labels
        return dict(full_inputs)
