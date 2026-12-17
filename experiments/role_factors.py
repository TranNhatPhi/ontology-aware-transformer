"""Phase 5.2.6. Controlled single-factor isolation on the 16 balanced within-role triplets."""
import argparse
from collections import OrderedDict
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from experiments.role_capacity import balanced
from experiments.role_swaps import ROOT as PHASE525, digest
from experiments.train_counterfactual import objective
from experiments.train_roles import MODES, SEEDS, cache, load_training
from paoat.model import OAT, PRESETS

ROOT = Path("runs/phase526")
TRANSITIONS = (
    "entailed->unknown",
    "contradicted->unknown",
    "unknown->entailed",
    "unknown->contradicted",
)

CONDITIONS = OrderedDict([
    ("ce_pre",           dict(loss="ce",          dropout=0.0, binding="pre")),
    ("wce_pre",          dict(loss="weighted_ce", dropout=0.0, binding="pre")),
    ("paired_pre",       dict(loss="paired",      dropout=0.0, binding="pre")),
    ("ce_drop_pre",      dict(loss="ce",          dropout=0.1, binding="pre")),
    ("paired_drop_pre",  dict(loss="paired",      dropout=0.1, binding="pre")),
    ("ce_post",          dict(loss="ce",          dropout=0.0, binding="post")),
    ("paired_post",      dict(loss="paired",      dropout=0.0, binding="post")),
    ("paired_drop_post", dict(loss="paired",      dropout=0.1, binding="post")),
])


def compute_loss(logits, labels, weights, kind):
    if kind == "ce":
        return F.cross_entropy(logits, labels)
    if kind == "weighted_ce":
        return objective(logits.view(-1, 3, 3), labels.view(-1, 3), weights, False)
    if kind == "paired":
        return objective(logits.view(-1, 3, 3), labels.view(-1, 3), weights, True)
    raise ValueError(f"Unsupported loss kind: {kind}")


def score_batch(logits, labels, transitions):
    correct = logits.argmax(-1).eq(labels).view(-1, 3)
    by_transition = {}
    for name in TRANSITIONS:
        mask = [i for i, t in enumerate(transitions) if t == name]
        sub = correct[mask]
        by_transition[name] = dict(
            n=len(mask),
            triplets=int(sub.all(1).sum()),
            by_role=sub.sum(0).tolist(),
        )
    return dict(
        correct=int(correct.sum()),
        triplets=int(correct.all(1).sum()),
        by_role=correct.sum(0).tolist(),
        by_transition=by_transition,
    )


def fit_subset(ids, pairs, labels, transitions, *, seed, readout, loss_kind, dropout,
               binding, max_steps, dest):
    if len(labels) % 3 or not len(labels):
        raise ValueError("Expected a nonempty sequence of triples")
    n, device = len(labels) // 3, ids.device
    counts_y = labels.bincount(minlength=3)
    if counts_y.min().item() == 0:
        raise ValueError("Every class must appear in the subset")
    weights = counts_y.sum() / (3 * counts_y.float())

    torch.manual_seed(seed)
    spec = dict(version="V3", order="set", readout=readout, symbols="bound", binding=binding)
    model = OAT(**spec, dropout=dropout, **PRESETS["tiny"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max_steps - max_steps // 2, eta_min=1e-5
    )

    history, streak = [], 0
    best_triplets, best_correct, best_step = -1, -1, 0
    final_path = dest / f"final-{n}-{seed}.pt"

    for step in range(max_steps + 1):
        if step % 10 == 0 or step == max_steps:
            model.eval()
            with torch.inference_mode():
                eval_logits = model(ids, pairs)
                eval_ce = F.cross_entropy(eval_logits, labels).item()
                eval_loss = compute_loss(eval_logits, labels, weights, loss_kind).item()
                stat = score_batch(eval_logits, labels, transitions)
            history.append(dict(
                step=step,
                ce=eval_ce,
                loss=eval_loss,
                lr=opt.param_groups[0]["lr"],
                **stat,
            ))
            if (stat["triplets"], stat["correct"]) > (best_triplets, best_correct):
                best_triplets, best_correct, best_step = stat["triplets"], stat["correct"], step
            streak = streak + 1 if stat["correct"] == len(labels) else 0
            if streak >= 2 or step == max_steps:
                torch.save(dict(
                    **spec, preset="tiny", seed=seed, step=step,
                    loss=loss_kind, dropout=dropout,
                    state=model.state_dict(),
                ), final_path)
                break
        model.train()
        logits = model(ids, pairs)
        loss = compute_loss(logits, labels, weights, loss_kind)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if step >= max_steps // 2:
            scheduler.step()

    final = history[-1]
    step140 = next((h for h in history if h["step"] == 140), None)
    print(f"{dest.parent.name}/{readout}-{seed}: step={final['step']} "
          f"triplets={final['triplets']}/{n} best={best_triplets} "
          f"role={final['by_role']} ce={final['ce']:.4f}", flush=True)
    return dict(
        n=n,
        seed=seed,
        readout=readout,
        loss=loss_kind,
        dropout=dropout,
        binding=binding,
        parameters=sum(p.numel() for p in model.parameters()),
        checkpoint=str(final_path),
        checkpoint_sha256=digest(final_path),
        final_step=final["step"],
        final_triplets=final["triplets"],
        final_correct=final["correct"],
        final_by_role=final["by_role"],
        final_by_transition=final["by_transition"],
        step140_triplets=step140["triplets"] if step140 else None,
        best_triplets=best_triplets,
        best_correct=best_correct,
        best_step=best_step,
        sustained=streak >= 2,
        history=history,
    )


def summarize(records):
    by_t = {}
    for t in TRANSITIONS:
        by_t[t] = dict(
            triplets=[r["final_by_transition"][t]["triplets"] for r in records],
            total_triplets=sum(r["final_by_transition"][t]["triplets"] for r in records),
            max_triplets=sum(r["final_by_transition"][t]["n"] for r in records),
            by_role=[sum(r["final_by_transition"][t]["by_role"][k] for r in records) for k in range(3)],
        )
    return dict(
        final_triplets=[r["final_triplets"] for r in records],
        total_triplets=sum(r["final_triplets"] for r in records),
        max_triplets=sum(r["n"] for r in records),
        best_triplets=[r["best_triplets"] for r in records],
        step140_triplets=[r["step140_triplets"] for r in records],
        by_role=[sum(r["final_by_role"][k] for r in records) for k in range(3)],
        by_transition=by_t,
    )


def run(phase525, out, conditions, modes, seeds, max_steps, device_arg=None):
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = torch.device(device_arg or ("cuda" if torch.cuda.is_available() else "cpu"))
    info, sources, parts = load_training(phase525 / "dataset")
    rows = balanced(parts["fit"])
    prior = phase525 / "capacity" / "summary.json"
    if prior.exists():
        saved = json.loads(prior.read_text(encoding="utf-8"))
        if saved["subset"] != rows:
            raise ValueError("Subset mismatch with Phase 5.2.5 capacity summary")

    ids, pairs, labels, groups = cache(rows, sources, device, reference_swap=True)
    idx = torch.tensor([g[0][1] for g in groups], device=device).flatten()
    sub_ids, sub_pairs, sub_labels = ids[idx], pairs[idx], labels[idx]
    transitions = [f"{r['label']}->{r['variants'][0]['cf']['label']}" for r in rows]

    out.mkdir(parents=True, exist_ok=False)
    report = dict(
        data_sha256=info["data_sha256"],
        fit_sha256=info["fit"]["sha256"],
        device=str(device),
        max_steps=max_steps,
        subset=rows,
        transitions=transitions,
        conditions={k: CONDITIONS[k] for k in conditions},
        results={},
        summary={},
    )
    for cname in conditions:
        cfg = CONDITIONS[cname]
        report["results"][cname] = {}
        report["summary"][cname] = {}
        for mode in modes:
            dest = out / cname / mode
            dest.mkdir(parents=True)
            runs = []
            for seed in seeds:
                rec = fit_subset(
                    sub_ids, sub_pairs, sub_labels, transitions,
                    seed=seed, readout=mode, loss_kind=cfg["loss"],
                    dropout=cfg["dropout"], binding=cfg["binding"],
                    max_steps=max_steps, dest=dest,
                )
                runs.append(rec)
                report["results"][cname][mode] = runs
                report["summary"][cname][mode] = summarize(runs)
                (out / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase525", type=Path, default=PHASE525)
    p.add_argument("--out", type=Path, default=ROOT / "factors")
    p.add_argument("--conditions", nargs="+", choices=list(CONDITIONS), default=list(CONDITIONS))
    p.add_argument("--modes", nargs="+", choices=list(MODES), default=list(MODES))
    p.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--device", choices=("cpu", "cuda"))
    args = p.parse_args()
    run(args.phase525, args.out, args.conditions, args.modes, args.seeds, args.steps, args.device)
