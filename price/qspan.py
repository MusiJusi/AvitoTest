"""Direct extraction SFT. Train only on exact buyer strings and EOS."""
import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

import argparse
from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path
import time

import torch
from torch.nn import functional as F
from transformers import GenerationConfig, set_seed

from .data import NONE
from .nested import prepare
from .qdata import OUT, digest, read_ab, signature, tokenizer, describe
from .qmodel import attach, batches, epoch, load_base, optimizer_for, save
from .qprompt import Formatter, Prompt, TASK, dialogue
from .qtrain import hardware, memory, release, train, verify_weights, write_json
from .specialist import shortlist
from .strong import write_scores

ANSWER_LIMIT = 32


@dataclass(frozen=True)
class Example:
    index: int
    ids: list[int]
    answer_start: int


def valid_answer(chat, text):
    return text == NONE or bool(text and text == text.strip() and any(text in t for t in chat.buyer))


class SpanFormatter(Formatter):
    def build(self, index, chat, options):
        prefix = f"{self.start}{TASK}\nКатегория: {chat.vertical}\n"
        suffix = ("\nОтветь точной строкой из реплики покупателя. Сохрани написание, "
                  f"включая валюту и обозначение разрядности. Только цена или NONE.{self.end}")
        budget = self.length - ANSWER_LIMIT - len(self.encode(prefix)) - len(self.encode(suffix)) - 4
        text, clipped, missing = dialogue(chat, options, budget, self.encode)
        ids = self.encode(prefix + text + suffix)
        if len(ids) + ANSWER_LIMIT > self.length:
            raise ValueError("Span prompt exceeds context budget")
        return Prompt(index, ids, tuple(options), clipped, missing), text

    def example(self, prompt, target, visible):
        answer = self.encode(target)
        if (len(answer) + 1 > ANSWER_LIMIT or
                self.encode(self.end + target) != self.encode(self.end) + answer or
                self.tokenizer.decode(answer, skip_special_tokens=False,
                                      clean_up_tokenization_spaces=False) != target):
            return None
        if target != NONE and target not in visible:
            return None
        return Example(prompt.index, prompt.ids + answer + [self.tokenizer.eos_token_id],
                       len(prompt.ids))


def prepare_rows(chats, plan, fmt, training, seed):
    indices = plan.dev if training else plan.cal + plan.test
    cfg = signature(plan, training, fmt.length, seed)
    cfg.update(mode="span", code_span=digest(Path(__file__)))
    key = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
    directory = OUT / f"outer{plan.outer}" / "inputs"
    directory.mkdir(exist_ok=True, parents=True)
    file = directory / f"{key}.json"
    if not file.exists():
        scores = read_ab(chats, plan, training)
        prompts, examples, skipped = [], [], dict(source=0, format_or_context=0)
        for i in indices:
            chat = chats[i]
            blind = replace(chat, target=None)
            prompt, visible = fmt.build(i, blind, shortlist(scores[chat.chat_id]))
            prompts.append(vars(prompt))
            if training:
                if not valid_answer(blind, chat.target):
                    skipped["source"] += 1
                    continue
                ex = fmt.example(prompt, chat.target, visible)
                if ex is None:
                    skipped["format_or_context"] += 1
                else:
                    examples.append(vars(ex))
        write_json(file, dict(prompts=prompts, examples=examples, skipped=skipped))
    data = json.loads(file.read_text("utf-8"))
    prompts = [Prompt(**{**p, "options": tuple(p["options"])}) for p in data["prompts"]]
    if [p.index for p in prompts] != list(indices):
        raise ValueError("Span prompt cache mismatch")
    examples = [Example(**p) for p in data["examples"]]
    allowed = set(plan.dev)
    if training and any(p.index not in allowed for p in examples):
        raise ValueError("Unexpected training example")
    if not training and examples:
        raise ValueError("Evaluation cache contains targets")
    return prompts, examples, key, data["skipped"]


def span_loss(model, rows, pad):
    """Mean answer-token loss within each dialogue, summed over the microbatch."""
    width = max(len(row.ids) for row in rows)
    ids = torch.tensor([row.ids + [pad]*(width-len(row.ids)) for row in rows], device="cuda")
    base = model.get_base_model()
    positions, owners, answer = [], [], []
    for i, row in enumerate(rows):
        positions.extend(range(row.answer_start-1, len(row.ids)-1))
        answer.extend(row.ids[row.answer_start:])
        owners.extend([i] * (len(row.ids)-row.answer_start))
    row_ids = torch.tensor(owners, device="cuda")
    pos = torch.tensor(positions, device="cuda")
    targets = torch.tensor(answer, device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        hidden = base.model(input_ids=ids, use_cache=False).last_hidden_state
        logits = base.lm_head(hidden[row_ids, pos]).float()
    losses = F.cross_entropy(logits, targets, reduction="none")
    lengths = torch.tensor([len(row.ids)-row.answer_start for row in rows], device="cuda")
    return (losses / lengths[row_ids]).sum()


def span_update(model, group, targets, labels, pad, opt, scheduler, budget, micro):
    opt.zero_grad(set_to_none=True)
    loss = torch.zeros((), device="cuda")
    for chunk in batches(group, budget, micro):
        partial = span_loss(model, chunk, pad) / len(group)
        partial.backward()
        loss += partial.detach()
    norm = torch.nn.utils.clip_grad_norm_(opt.param_groups[0]["params"], 1., error_if_nonfinite=True)
    if not torch.isfinite(loss) or norm.item() == 0:
        raise FloatingPointError("Invalid span loss or gradients")
    opt.step()
    scheduler.step()
    return loss.item(), norm.item()


@torch.inference_mode()
def generate(model, rows, tok, budget):
    model.eval()
    base = model.get_base_model()
    stop = base.generation_config.eos_token_id
    eos = [stop] if isinstance(stop, int) else list(stop)
    cfg = GenerationConfig(do_sample=False, max_new_tokens=ANSWER_LIMIT, use_cache=True,
                           pad_token_id=tok.pad_token_id, eos_token_id=eos)
    results = {}
    for chunk in batches(sorted(rows, key=lambda row: len(row.ids)), budget, 16):
        width = max(len(row.ids) for row in chunk)
        seq = torch.tensor([[tok.pad_token_id]*(width-len(row.ids)) + row.ids for row in chunk],
                           device="cuda")
        mask = torch.tensor([[0]*(width-len(row.ids)) + [1]*len(row.ids) for row in chunk],
                            device="cuda")
        decoded = base.generate(input_ids=seq, attention_mask=mask, generation_config=cfg)
        for row, tokens in zip(chunk, decoded[:, width:].cpu().tolist(), strict=True):
            end = next((i for i, t in enumerate(tokens) if t in eos), len(tokens))
            text = tok.decode(tokens[:end], skip_special_tokens=False,
                              clean_up_tokenization_spaces=False)
            results[row.index] = (text, end < len(tokens))
    return results


def smoke(path, groups, rows, pad, tok, args):
    model = attach(load_base())
    opt, scheduler = optimizer_for(model, 12)
    longest = max(groups, key=lambda g: max(len(r.ids) for r in g))
    examples = groups[:8]
    lookup = {p.index: p for p in rows}
    probe = [lookup[g[0].index] for g in [longest, *examples]]
    before = generate(model, probe, tok, args.budget)
    model.train()
    torch.cuda.reset_peak_memory_stats()
    for i, group in enumerate([longest, *examples]):
        if i == 1:
            start = time.perf_counter()
        loss, norm = span_update(model, group, None, None, pad, opt, scheduler, args.budget, args.micro)
        print("span probe", len(group), max(len(r.ids) for r in group), loss, norm, memory(), flush=True)
    seconds = time.perf_counter()-start
    peak = memory()
    after = generate(model, probe, tok, args.budget)
    save(model, path / "probe")
    del model, opt, scheduler
    release()
    restored = attach(load_base(), path / "probe", train=False)
    if after != generate(restored, probe, tok, args.budget):
        raise ValueError("Greedy decoding changed after reload")
    return dict(seconds=seconds, tokens=sum(len(r.ids) for g in examples for r in g),
                chats=sum(map(len, examples)), peak=peak, changed=sum(before[k] != after[k] for k in after))


def run(args):
    torch.set_num_threads(4)
    set_seed(args.seed)
    chats, plan = prepare(args.outer)
    tok = tokenizer()
    fmt = SpanFormatter(tok, args.length)
    rows, fit, key, skipped = prepare_rows(chats, plan, fmt, True, args.seed)
    print("Span input", describe(rows), "trainable", len(fit), "skipped", skipped, flush=True)
    if args.prepare_only:
        held, _, _, _ = prepare_rows(chats, plan, fmt, False, args.seed)
        print("C+E input", describe(held), flush=True)
        return
    verify_weights()
    groups = epoch(fit, args.seed)
    path = OUT / f"outer{args.outer}" / args.run
    path.mkdir(exist_ok=True, parents=True)
    cfg = dict(inputs=key, budget=args.budget, micro=args.micro, seed=args.seed, length=args.length,
               examples=len(fit), environment=hardware(), mode="span",
               code={f: digest(Path(__file__).with_name(f)) for f in ("qspan.py", "qmodel.py", "qtrain.py")})
    q0 = path / "smoke.json"
    pad = tok.pad_token_id
    if not q0.exists():
        metrics = smoke(path, groups, rows, pad, tok, args)
        write_json(q0, dict(config=cfg, **metrics))
        release()
    if json.loads(q0.read_text("utf-8"))["config"] != cfg:
        raise ValueError("Different span protocol")
    if args.smoke_only:
        return
    if not (path / "trained.json").exists():
        set_seed(args.seed)
        train(path, groups, None, None, pad, args, cfg, update_step=span_update)
        release()
    info = json.loads((path / "trained.json").read_text("utf-8"))
    if info["config"] != cfg or digest(path / "adapter/adapter_model.safetensors") != info["weights"]:
        raise ValueError("Incorrect span adapter")
    held, _, key, _ = prepare_rows(chats, plan, fmt, False, args.seed)
    file = path / "span.json"
    if file.exists():
        doc = json.loads(file.read_text("utf-8"))
        if doc["config"]["train"] != info or doc["config"]["inputs"] != key:
            raise ValueError("Stale span predictions")
        return
    model = attach(load_base(), path / "adapter", train=False)
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    raw = generate(model, held, tok, args.budget)
    scores = {}
    for row in held:
        chat = chats[row.index]
        text, ended = raw[row.index]
        valid = ended and valid_answer(chat, text)
        scores[chat.chat_id] = dict(prediction=text if valid else NONE, invalid=not valid, ended=ended)
    write_scores(file, dict(train=info, inputs=key, seconds=time.perf_counter()-start, peak=memory()), scores)
    print("Span inference complete", len(held), memory(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outer", type=int, default=1)
    parser.add_argument("--run", default="span42")
    parser.add_argument("--length", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--budget", type=int, default=4096)
    parser.add_argument("--micro", type=int, default=16)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--smoke-only", action="store_true")
    run(parser.parse_args())
