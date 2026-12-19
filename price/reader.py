"""A shared Russian encoder with a direct QA head and a dialogue-level choice head."""
import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import numpy as np
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from transformers import AutoConfig, AutoModel
from transformers.utils import logging

from .dialogs import MAX_PRICE
from .fetch_encoders import MODELS, ROOT, check
from .windows import DEFAULT

logging.set_verbosity_error()


def backbone(name, random_init=False):
    """No remote code. The original RoBERTa checkpoint is read with weights_only."""
    folder = DEFAULT if name == "mini" else ROOT / name
    config = AutoConfig.from_pretrained(folder, local_files_only=True)
    if random_init:
        return AutoModel.from_config(config, attn_implementation="sdpa")
    if name == "mini":
        filename = "model.safetensors"
        digest = "eaa086f0ffee582aeb45b36e34cdd1fe2d6de2bef61f8a559a1bbc9bd955917b"
    else:
        filename, digest = MODELS[name][2], MODELS[name][4]
    check(folder / filename, digest)
    encoder, loading = AutoModel.from_pretrained(
        folder, config=config, local_files_only=True, attn_implementation="sdpa",
        weights_only=True, use_safetensors=(name != "large"), output_loading_info=True)
    missing = [k for k in loading["missing_keys"] if "pooler" not in k]
    if missing or loading.get("mismatched_keys"):
        raise ValueError(f"Uninitialized encoder layers: {missing[:5]}")
    return encoder


class JointModel(nn.Module):
    def __init__(self, name, random_init=False):
        super().__init__()
        self.encoder = backbone(name, random_init)
        if name == "mini":
            self.encoder.get_input_embeddings().requires_grad_(False)
        self.large = name == "large"
        if getattr(self.encoder, "pooler", None) is not None:
            self.encoder.pooler.requires_grad_(False)
        size = self.encoder.config.hidden_size
        self.qa = nn.Linear(size, 2)
        self.rank = nn.Sequential(nn.Dropout(.1), nn.Linear(2*size, 192),
                                  nn.GELU(), nn.Dropout(.1), nn.Linear(192, 1))

    def hidden(self, tokens, attention):
        kwargs = {}
        if self.large:
            # The vocabulary uses 0 for padding and 1 for <s>, but config.pad_token_id is 1.
            # Supply explicit RoBERTa positions so that <s> is a real token at position 2.
            positions = torch.arange(2, tokens.shape[1]+2, device=tokens.device)
            kwargs["position_ids"] = positions.unsqueeze(0)
        return self.encoder(input_ids=tokens, attention_mask=attention, **kwargs).last_hidden_state

    def forward(self, tokens, attention, valid, pointers):
        if self.training and tokens.numel() > (3072 if self.large else 6144):
            # Rare very long chats can still participate in a single listwise loss.
            parts = [checkpoint(self.hidden, x, m, use_reentrant=False)
                     for x, m in zip(tokens.split(2), attention.split(2))]
            h = torch.cat(parts)
        else:
            h = self.hidden(tokens, attention)
        qa = self.qa(h).float().masked_fill(~valid.unsqueeze(-1), -1e4)
        row, start, end = pointers.unbind(-1)
        features = torch.cat((h[row, start], h[row, end]), dim=-1)
        rank = self.rank(features).flatten().float()
        return qa, rank


def decode_qa(chat, segment, logits):
    """Highest start+end score relative to CLS for each plausible answer string."""
    turn = np.array([m for m, _, _ in segment.offsets])
    left = np.flatnonzero(turn >= 0)
    right = (left[:, None] + np.arange(MAX_PRICE)).clip(max=len(turn)-1)
    margin = logits[left, 0, None] + logits[right, 1] - logits[0].sum()
    margin[turn[left, None] != turn[right]] = -np.inf
    # Keep alternatives for agreement with the listwise head and for error analysis.
    k = min(margin.size, 16)
    candidates = {}
    for flat in np.argpartition(-margin.ravel(), k-1)[:k]:
        i, j = divmod(int(flat), MAX_PRICE)
        if not np.isfinite(margin[i, j]):
            continue
        msg, a, _ = segment.offsets[left[i]]
        b = segment.offsets[right[i, j]][2]
        text = chat.messages[msg][1][a:b]
        if text.strip() and text == text.strip():
            candidates[text] = max(candidates.get(text, -np.inf), float(margin[i, j]))
    return candidates


def decode_batch(chats, examples, qa, rank):
    """Aggregate repeated mentions and windows without access to any labels."""
    row = pointer = 0
    for ex in examples:
        chat = chats[ex.index]
        direct, by_text, aligned = {}, {}, {}
        for seg in ex.segments:
            logits = qa[row]
            for text, value in decode_qa(chat, seg, logits).items():
                direct[text] = max(direct.get(text, -np.inf), value)
            for a, b, text in seg.candidates:
                by_text.setdefault(text, []).append(rank[pointer])
                score = float(logits[a, 0] + logits[b, 1] - logits[0].sum())
                aligned[text] = max(aligned.get(text, -np.inf), score)
                pointer += 1
            row += 1
        ranked = {text: float(np.logaddexp.reduce(xs)-np.log(len(xs))) for text, xs in by_text.items()}
        # Average endpoint margins before blending. QA may propose an unseen string.
        mixed = {text: .5 * score for text, score in direct.items() if text not in ranked}
        for text, score in ranked.items():
            qa_score = max(aligned[text], direct.get(text, -np.inf))
            mixed[text] = .25 * qa_score + .5 * score
        yield ex.index, (direct, ranked, mixed)
    assert pointer == len(rank) and row == len(qa)
