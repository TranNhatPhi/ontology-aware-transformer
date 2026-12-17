"""Train-only capacity test on two nested, family-balanced sets of triplets."""
import argparse
import json
from pathlib import Path
import random

import torch
from torch.nn import functional as F

from experiments.train_counterfactual import DATA, OUT, read_clean, prepare
from paoat.model import OAT, PRESETS


def sample(rows, n=32, seed=522):
    """Round robin across edit families with distinct source ontologies."""
    pool = {k: [] for k in ("rule", "fact", "entailed", "contradicted")}
    for r in rows:
        for v in r["variants"]:
            pool[v["family"]].append(dict(r, variants=[v]))
    rng = random.Random(seed)
    for candidates in pool.values():
        rng.shuffle(candidates)
    used, chosen = set(), []
    while len(chosen) < n:
        for candidates in pool.values():
            candidate = next((r for r in candidates if r["base"] not in used), None)
            if candidate is None:
                raise ValueError("Insufficient distinct training groups")
            used.add(candidate["base"])
            chosen.append(candidate)
            if len(chosen) == n:
                break
    return chosen


def counts(logits, labels):
    correct = logits.argmax(-1).eq(labels).view(-1, 3)
    return dict(correct=int(correct.sum()), triplets=int(correct.all(1).sum()),
                by_role=correct.sum(0).tolist())


def memorize(rows, sources, seed, device, directory, max_steps, cosine=False):
    ids, pairs, labels, _ = prepare(rows, sources, device)
    return memorize_inputs(ids, pairs, labels, seed, directory, max_steps, cosine)


def memorize_inputs(ids, pairs, labels, seed, directory, max_steps, cosine, *, readout="class"):
    if len(labels) % 3 or not len(labels):
        raise ValueError("Expected a nonempty sequence of triples")
    n, device = len(labels) // 3, ids.device
    torch.manual_seed(seed)
    spec = dict(version="V3", order="set", readout=readout, symbols="bound")
    model = OAT(**spec, dropout=0., **PRESETS["tiny"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.)
    scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max_steps - max_steps // 2, eta_min=1e-5) if cosine else None)
    history, streak, best = [], 0, -1
    path = directory / f"fit-{n}-{seed}.pt"
    for step in range(max_steps + 1):
        logits = model(ids, pairs)
        loss = F.cross_entropy(logits, labels)
        if step % 10 == 0 or step == max_steps:
            stat = counts(logits.detach(), labels)
            history.append(dict(step=step, ce=loss.item(), lr=opt.param_groups[0]["lr"], **stat))
            if stat["correct"] > best:
                best = stat["correct"]
                torch.save(dict(**spec, preset="tiny", seed=seed, step=step,
                                state=model.state_dict()), path)
            streak = streak + 1 if best == stat["correct"] == len(labels) else 0
            if streak >= 2 or step == max_steps:
                break
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        if scheduler is not None and step >= max_steps // 2:
            scheduler.step()
    print(n, seed, history[-1], "best", best, flush=True)
    return dict(n=n, seed=seed, best=best, sustained=streak >= 2, history=history)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--dataset", type=Path, default=OUT)
    p.add_argument("--out", type=Path, default=Path("runs/phase522/capacity"))
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--cosine", action="store_true", help="Decay LR during the second half")
    args = p.parse_args()
    if args.steps < 1:
        p.error("--steps must be positive")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    manifest, splits, rows = read_clean(args.data, args.dataset)
    subset = sample(rows)
    args.out.mkdir(parents=True, exist_ok=False)
    report = dict(train_sha256=manifest["train_sha256"], subset=subset, device=str(device),
                  max_steps=args.steps, cosine=args.cosine, trials=[])
    for size in (16, 32):
        for seed in (42, 43, 44):
            report["trials"].append(memorize(subset[:size], splits["train"], seed, device,
                                              args.out, args.steps, args.cosine))
            (args.out / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
