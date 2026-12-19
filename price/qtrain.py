"""Train and evaluate the first Qwen choice adapter on nested train folds only."""
import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

import argparse
import gc
from importlib.metadata import version
import json
from pathlib import Path
import time

import torch
from transformers import set_seed

from .fetch_encoders import check
from .fetch_qwen import ROOT, WEIGHTS
from .nested import prepare
from .qdata import OUT, Formatter, describe, digest, prompts, tokenizer, training_rows
from .qmodel import attach, epoch, load_base, optimizer_for, save, score, update
from .strong import write_scores


def log(message):
    print(time.strftime("%H:%M:%S"), message, flush=True)


def hardware():
    return dict(gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda,
                packages={p: version(p) for p in ("torch", "transformers", "peft", "bitsandbytes", "accelerate")})


def memory():
    return dict(allocated_mib=torch.cuda.max_memory_allocated()//2**20,
                reserved_mib=torch.cuda.max_memory_reserved()//2**20)


def verify_weights():
    for idx, (size, digest_) in enumerate(WEIGHTS, 1):
        file = ROOT / f"model-{idx:05d}-of-00003.safetensors"
        if file.stat().st_size != size:
            raise ValueError("Incomplete download")
        check(file, digest_)


def write_json(path, info):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(info, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def release():
    gc.collect()
    torch.cuda.empty_cache()


def smoke(path, groups, targets, labels, pad, args):
    # No held-out predictions or metrics. Compare replay on a fixed sample of D.
    longest = max(groups, key=lambda g: max(len(r.ids) for r in g))
    probe = [min((p for p in group), key=lambda r: len(r.ids)) for group in groups[:6]]
    probe += [max(longest, key=lambda r: len(r.ids))]
    model = attach(load_base())
    opt, scheduler = optimizer_for(model, 12)
    start_scores = score(model, probe, labels, pad, args.budget)
    model.train()
    torch.cuda.reset_peak_memory_stats()
    measured = groups[:8]
    for j, group in enumerate([longest, *measured]):
        if j == 1:
            start = time.perf_counter()
        loss, norm = update(model, group, targets, labels, pad, opt, scheduler, args.budget, args.micro)
        print("probe", len(group), max(len(r.ids) for r in group), round(loss, 4), round(norm, 4), memory())
    elapsed = time.perf_counter() - start
    metrics = dict(seconds=elapsed, tokens=sum(len(r.ids) for g in measured for r in g),
                   chats=sum(map(len, measured)), peak=memory(), trainable=sum(p.numel() for p in model.parameters()
                                                                              if p.requires_grad))
    before = score(model, probe, labels, pad, args.budget)
    if start_scores == before:
        raise ValueError("Training did not change scores")
    save(model, path / "probe")
    del model, opt, scheduler
    release()
    replay = attach(load_base(), path / "probe", train=False)
    if before != score(replay, probe, labels, pad, args.budget):
        raise ValueError("Adapter reload mismatch")
    print("Probe passed", metrics)
    return metrics


def train(path, groups, targets, labels, pad, args, cfg, update_step=update):
    # Alternate checkpoints. Write the pointer only after all state is saved.
    pointer = path / "resume.json"
    previous = json.loads(pointer.read_text("utf-8")) if pointer.exists() else None
    if previous and previous["config"] != cfg:
        raise ValueError("Incompatible checkpoint")
    checkpoint = path / previous["slot"] if previous else None
    model = attach(load_base(), checkpoint)
    opt, scheduler = optimizer_for(model, len(groups))
    offset, seconds = 0, 0.
    if checkpoint:
        log(f"Resuming {checkpoint}")
        state = torch.load(checkpoint / "state.pt", map_location="cpu", weights_only=True)
        opt.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["cpu"])
        torch.cuda.set_rng_state(state["gpu"])
        offset, seconds = state["step"], state["seconds"]
        del state
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    elapsed = seconds
    losses = []
    for i, group in enumerate(groups[offset:], offset+1):
        loss, norm = update_step(model, group, targets, labels, pad, opt, scheduler, args.budget, args.micro)
        losses.append(loss)
        elapsed = seconds + time.perf_counter()-start
        if i == 1 or i % 10 == 0 or i == len(groups):
            print(time.strftime("%H:%M:%S"), i, "/", len(groups), "loss", round(sum(losses)/len(losses), 5),
                  "grad", round(norm, 3), "elapsed", round(elapsed), "remaining_s",
                  round(elapsed/i*(len(groups)-i)), memory(), flush=True)
            losses.clear()
        if i % 100 == 0:
            slot = f"step-{(i//100)%2}"
            dest = path / slot
            save(model, dest)
            torch.save(dict(optimizer=opt.state_dict(), scheduler=scheduler.state_dict(), step=i,
                            seconds=elapsed, cpu=torch.get_rng_state(), gpu=torch.cuda.get_rng_state()),
                       dest / "state.pt")
            write_json(pointer, dict(slot=slot, config=cfg))
    save(model, path / "adapter")
    info = dict(config=cfg, seconds=elapsed, peak=memory(), steps=len(groups),
                weights=digest(path / "adapter/adapter_model.safetensors"))
    write_json(path / "trained.json", info)
    print("Finished training", info)


def inference(chats, plan, fmt, path, labels, pad, args, cfg):
    info = json.loads((path / "trained.json").read_text("utf-8"))
    if info["config"] != cfg or digest(path / "adapter/adapter_model.safetensors") != info["weights"]:
        raise ValueError("Wrong adapter or training configuration")
    model = attach(load_base(), path / "adapter", train=False)
    for reverse, name in ((False, "choice"), (True, "reverse")):
        file = path / f"{name}.json"
        rows, key = prompts(chats, plan, fmt, False, args.seed, reverse)
        meta = dict(train=info, inputs=key)
        if file.exists():
            cached = json.loads(file.read_text("utf-8"))["config"]
            if cached["inputs"] != key or cached["train"] != info:
                raise ValueError("Stale scores")
            continue
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        scores = score(model, rows, labels, pad, args.budget * 2)
        meta.update(seconds=time.perf_counter()-start, peak=memory())
        write_scores(file, meta, {chats[i].chat_id: v for i, v in scores.items()})
        print(name, len(rows), round(meta["seconds"]), memory(), flush=True)


def run(args):
    log("Verifying base weights")
    verify_weights()
    torch.set_num_threads(4)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA BF16 required")
    set_seed(args.seed)
    chats, plan = prepare(args.outer)
    fmt = Formatter(tokenizer(), args.length)
    rows, key = prompts(chats, plan, fmt, True, args.seed)
    print("D", describe(rows), flush=True)
    fit = training_rows(chats, rows)
    groups = epoch([row for row, _ in fit], args.seed)
    targets = {row.index: y for row, y in fit}
    labels = torch.tensor(fmt.labels, device="cuda")
    pad = fmt.tokenizer.pad_token_id
    path = OUT / f"outer{args.outer}" / args.run
    path.mkdir(exist_ok=True, parents=True)
    cfg = dict(inputs=key, budget=args.budget, micro=args.micro, seed=args.seed,
               length=args.length, examples=len(fit), environment=hardware(),
               code={f: digest(Path(__file__).with_name(f)) for f in ("qmodel.py", "qtrain.py")})
    print(cfg, flush=True)
    q0 = path / "smoke.json"
    if not q0.exists():
        metrics = smoke(path, groups, targets, labels, pad, args)
        write_json(q0, dict(config=cfg, **metrics))
        release()
    if json.loads(q0.read_text("utf-8"))["config"] != cfg:
        raise ValueError("Different Q0 protocol, choose a fresh run name")
    if args.smoke_only:
        return
    if not (path / "trained.json").exists():
        set_seed(args.seed)
        train(path, groups, targets, labels, pad, args, cfg)
        release()
    inference(chats, plan, fmt, path, labels, pad, args, cfg)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outer", type=int, default=1)
    parser.add_argument("--run", default="choice42")
    parser.add_argument("--length", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--budget", type=int, default=4096)
    parser.add_argument("--micro", type=int, default=16)
    parser.add_argument("--smoke-only", action="store_true")
    run(parser.parse_args())
