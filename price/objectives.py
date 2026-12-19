"""Two supervised views of the same chat. Only training batches need annotations."""
from collections import Counter
from dataclasses import dataclass

import numpy as np
import torch

from .data import NONE
from .dialogs import answers


@dataclass
class Supervision:
    # Each row of each tensor contains flat indices for a marginal log likelihood.
    qa_pairs: torch.Tensor
    rank_all: torch.Tensor
    rank_gold: torch.Tensor
    log_count: torch.Tensor


def padded(sequences, device):
    width = max(map(len, sequences), default=0)
    indices = np.full((len(sequences), width), -1, dtype=np.int64)
    for i, row in enumerate(sequences):
        indices[i, :len(row)] = row
    return torch.as_tensor(indices, device=device)


def supervision(chats, examples, width, device):
    qa_pairs, rank_all, rank_gold = [], [], []
    # Flat candidate index zero is the explicit null option with logit zero.
    multiplicities = [1]
    row = 0
    for e in examples:
        chat = chats[e.index]
        choices, correct, texts = [0], [], []
        if chat.target == NONE:
            correct.append(0)
        for part in e.segments:
            pairs = answers(chat, part)
            if pairs:
                qa_pairs.append([(row*width + a, row*width + b) for a, b in pairs])
            for _, _, text in part.candidates:
                idx = len(multiplicities) + len(texts)
                choices.append(idx)
                texts.append(text)
                if text == chat.target:
                    correct.append(idx)
            row += 1
        counts = Counter(texts)
        multiplicities.extend(counts[t] for t in texts)
        if correct and texts:
            rank_all.append(choices)
            rank_gold.append(correct)
    max_answers = max(map(len, qa_pairs), default=0)
    indices = np.full((len(qa_pairs), max_answers, 2), -1, dtype=np.int64)
    for i, pairs in enumerate(qa_pairs):
        indices[i, :len(pairs)] = pairs
    return Supervision(torch.as_tensor(indices, device=device),
                       padded(rank_all, device), padded(rank_gold, device),
                       torch.as_tensor(np.log(multiplicities), device=device, dtype=torch.float32))


def qa_loss(logits, pairs):
    """Marginalize over valid pairs, never over mismatched starts and ends."""
    if not len(pairs):
        return logits[:, 0].sum() * 0
    logs = logits.log_softmax(1).reshape(-1, 2)
    a, b = pairs.clamp_min(0).unbind(-1)
    joint = logs[a, 0] + logs[b, 1]
    return -joint.masked_fill(pairs[..., 0] < 0, -torch.inf).logsumexp(1).mean() * .5


def list_loss(logits, labels):
    """Compare every distinct string with NONE, across all windows of a chat."""
    if not len(labels.rank_all):
        return logits.sum() * 0
    # Subtracting log(count) makes repetitions a mean over exp(scores) per string.
    scores = torch.cat((logits.new_zeros(1), logits)) - labels.log_count

    def marginal(rows):
        return scores[rows.clamp_min(0)].masked_fill(rows < 0, -torch.inf).logsumexp(1)

    return (marginal(labels.rank_all) - marginal(labels.rank_gold)).mean()


def batch_inputs(examples, pad, device):
    segments = [seg for e in examples for seg in e.segments]
    width = (max(len(s.ids) for s in segments) + 7) // 8 * 8
    tokens = np.full((len(segments), width), pad, dtype=np.int64)
    mask = np.zeros_like(tokens, dtype=bool)
    pointers = []
    for row, seg in enumerate(segments):
        tokens[row, :len(seg.ids)] = seg.ids
        mask[row, :len(seg.ids)] = [m >= 0 for m, _, _ in seg.offsets]
        pointers.extend((row, a, b) for a, b, _ in seg.candidates)
    mask[:, 0] = True
    return (torch.as_tensor(tokens, device=device), torch.as_tensor(tokens != pad, device=device),
            torch.as_tensor(mask, device=device),
            torch.as_tensor(pointers, device=device, dtype=torch.long).reshape(-1, 3))


def batch_groups(examples, token_budget, max_chats, rng=None):
    """Sort by padded cost. A chat always belongs to a single group."""
    order = [e for e in examples if e.segments]
    if rng is not None:
        rng.shuffle(order)
    order.sort(key=lambda e: (max(len(s.ids) for s in e.segments)+7)//8)
    batches = []
    group, size = [], 0
    for e in order:
        width = (max(len(s.ids) for s in e.segments)+7)//8*8
        if group and ((size+len(e.segments))*width > token_budget or len(group) >= max_chats):
            batches.append(group)
            group, size = [], 0
        group.append(e)
        size += len(e.segments)
    if group:
        batches.append(group)
    if rng is not None:
        rng.shuffle(batches)
    return batches
