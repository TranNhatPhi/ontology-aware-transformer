"""Phase 5.2.6b. Matched full-split within-role comparison of pre vs post binding."""
import argparse
from collections import OrderedDict
import json
from pathlib import Path

import torch

from experiments.role_factors import ROOT
from experiments.role_swaps import ROOT as PHASE525, digest
from experiments.train_counterfactual import BATCH, objective
from experiments.train_rewiring import cache, evaluate, schedule
from experiments.train_roles import MODES, SEEDS, load_training
from paoat.model import OAT, PRESETS

CONFIGS = OrderedDict([
    ("pre_drop0",  dict(binding="pre",  dropout=0.0)),
    ("post_drop0", dict(binding="post", dropout=0.0)),
    ("pre_drop1",  dict(binding="pre",  dropout=0.1)),
    ("post_drop1", dict(binding="post", dropout=0.1)),
])


def fit_within(name, cfg, mode, seed, device, train, val, info, out, epochs, lr):
    folder = out / name / f"{mode}-{seed}"
    folder.mkdir(parents=True, exist_ok=False)
    checkpoint = folder / "best.pt"
    torch.manual_seed(seed)
    spec = dict(version="V3", order="set", readout=mode, symbols="bound", binding=cfg["binding"])
    model = OAT(**spec, dropout=cfg["dropout"], **PRESETS["tiny"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    half = epochs // 2
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, epochs - half), eta_min=1e-5
    )

    ids, pairs, labels, groups = train
    best, steps, history = None, 0, []
    for epoch in range(1, epochs + 1):
        index = torch.tensor(schedule(groups, seed, epoch, "swap"), device=device)
        counts = labels[index].flatten().bincount(minlength=3)
        if counts.min().item() == 0:
            raise ValueError("Empty class")
        weights = counts.sum() / (3 * counts.float())
        model.train()
        total = 0.0
        for idx in index.split(BATCH):
            flat = idx.flatten()
            opt.zero_grad(set_to_none=True)
            logits = model(ids[flat], pairs[flat]).reshape(-1, 3, 3)
            loss = objective(logits, labels[idx], weights, True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            total += loss.item() * len(idx)
            steps += 1
        if epoch > half:
            scheduler.step()
        score = evaluate(model, val)
        history.append(dict(
            epoch=epoch,
            lr=opt.param_groups[0]["lr"],
            loss=total / len(groups),
            counts=counts.tolist(),
            val=score,
        ))
        key = (score["swap"]["joint"], -score["swap"]["ce"])
        if best is None or key > best:
            best = key
            torch.save(dict(
                **spec, preset="tiny", arm="swap", config=name, dropout=cfg["dropout"],
                seed=seed, epoch=epoch, fit_sha256=info["fit"]["sha256"],
                state=model.state_dict(),
            ), checkpoint)

    # Also record final-epoch training fit before reloading best val checkpoint.
    final_fit = evaluate(model, train)
    saved = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(saved["state"])
    best_fit = evaluate(model, train)
    stats = dict(
        **spec,
        preset="tiny",
        arm="swap",
        config=name,
        dropout=cfg["dropout"],
        lr=lr,
        weight_decay=0.0,
        seed=seed,
        best_epoch=saved["epoch"],
        selection="swap",
        parameters=sum(p.numel() for p in model.parameters()),
        device=str(device),
        steps=steps,
        epochs=epochs,
        batch_size=BATCH,
        examples_per_epoch=len(groups) * 3,
        data_sha256=info["data_sha256"],
        fit_sha256=info["fit"]["sha256"],
        val_sha256=info["validation"]["sha256"],
        checkpoint_sha256=digest(checkpoint),
        fit=best_fit,
        final_fit=final_fit,
        history=history,
    )
    (folder / "metrics.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"{name}/{mode}-{seed}: best_ep={saved['epoch']} val={best[0]}/43 "
          f"(ce={-best[1]:.4f}) fit_best={best_fit['swap']['joint']}/186 "
          f"fit_final={final_fit['swap']['joint']}/186", flush=True)


def run(phase525, out, configs, modes, seeds, epochs, lr, device_arg=None):
    if epochs < 2:
        raise ValueError("Require at least 2 epochs")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = torch.device(device_arg or ("cuda" if torch.cuda.is_available() else "cpu"))
    info, sources, rows = load_training(phase525 / "dataset")
    inputs = {k: cache(rs, sources, device, reference_swap=True) for k, rs in rows.items()}
    for seed in seeds:
        for mode in modes:
            for name in configs:
                fit_within(name, CONFIGS[name], mode, seed, device,
                           inputs["fit"], inputs["validation"], info,
                           out, epochs, lr)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase525", type=Path, default=PHASE525)
    p.add_argument("--out", type=Path, default=ROOT / "full_models")
    p.add_argument("--configs", nargs="+", choices=list(CONFIGS), default=list(CONFIGS))
    p.add_argument("--modes", nargs="+", choices=list(MODES), default=list(MODES))
    p.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--device", choices=("cpu", "cuda"))
    args = p.parse_args()
    run(args.phase525, args.out, args.configs, args.modes, args.seeds,
        args.epochs, args.lr, args.device)
