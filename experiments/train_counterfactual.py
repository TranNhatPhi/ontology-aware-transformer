"""Matched-budget original, augmented CE, and paired-loss training on PA-OAT V3."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random

import torch
from torch.nn import functional as F

from experiments.build_counterfactual import DATA, OUT, apply_edit, digest, signature
from paoat.data import LABELS, load
from paoat.features import encode
from paoat.model import OAT, PRESETS
from paoat.train import batch, evaluate, loader

ARMS = ("original", "augmented", "paired")
BATCH = 16
MARGIN = 0.5
RANK_WEIGHT = 0.25
JS_WEIGHT = 0.1


def objective(logits, targets, weights, paired, *, rank_weight=RANK_WEIGHT, js_weight=JS_WEIGHT):
    """Rows are [original, counterfactual, control]. All three receive CE."""
    ce = F.cross_entropy(logits.flatten(0, 1), targets.flatten(), weight=weights,
                         reduction="none").mean()
    if not paired:
        return ce
    orig, cf, ctrl = logits.unbind(1)
    # Prefer the old class over the new one more on the control than on the CF.
    diff = (ctrl - cf).gather(1, targets[:, :2])
    rank = F.relu(MARGIN - (diff[:, 0] - diff[:, 1])).mean()
    a, b = orig.log_softmax(-1), ctrl.log_softmax(-1)
    log_mean = torch.logaddexp(a, b) - 0.6931471805599453
    js = (a.exp() * (a-log_mean) + b.exp() * (b-log_mean)).sum(-1).mean() / 2
    return ce + rank_weight * rank + js_weight * js


def loss_weights(arm):
    return {"original": (0., 0.), "augmented": (0., 0.),
            "rank": (RANK_WEIGHT, 0.), "js": (0., JS_WEIGHT),
            "paired": (RANK_WEIGHT, JS_WEIGHT)}[arm]


def read_clean(data, directory):
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    path = directory / "train.jsonl"
    if digest(data) != manifest["data_sha256"] or digest(path) != manifest["train_sha256"]:
        raise ValueError("Dataset or augmentation checksum mismatch")
    splits = load(data)
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    expected = [i for i, row in enumerate(splits["train"])
                if row["base_ontology_id"] not in manifest["excluded_groups"]]
    if [r["row"] for r in rows] != expected or len(rows) != manifest["clean_originals"]:
        raise ValueError("Unexpected training membership")
    for r in rows:
        source = splits["train"][r["row"]]
        if (r["split"] != "train" or r["base"] != source["base_ontology_id"]
                or r["query"] != source["query"] or r["label"] != source["label"]):
            raise ValueError("Bad train lineage")
        for v in r["variants"]:
            cf, control = v["cf"], v["control"]
            if (cf["op"] != control["op"] or cf["label"] == r["label"]
                    or control["label"] != r["label"]
                    or signature(cf["axiom"]) != signature(control["axiom"])):
                raise ValueError("Invalid matched intervention")
    return manifest, splits, rows


def prepare(rows, sources, device):
    # Only the encoded ontology and query go to OAT. Cache once for all three arms.
    features, targets, groups = [], [], []

    def append(axioms, query, label):
        features.append(encode(axioms, query, order="set"))
        targets.append(LABELS.index(label))
        return len(features)-1

    for r in rows:
        ax, q = sources[r["row"]]["axioms"], r["query"]
        orig = append(ax, q, r["label"])
        variants = []
        for v in r["variants"]:
            variants.append([orig] + [append(apply_edit(ax, v[k]), q, v[k]["label"])
                                      for k in ("cf", "control")])
        groups.append(variants)
    ids, pairs = batch(features)
    return ids.to(device), pairs.to(device), torch.tensor(targets, device=device), groups


def schedule(groups, seed, epoch, original):
    # Cycle through each source's matched edits and shuffle the same sources across arms.
    chosen = []
    for i, group in enumerate(groups):
        trio = group[(i + seed + epoch) % len(group)]
        chosen.append([trio[0]] * 3 if original else trio)
    random.Random(f"{seed}/{epoch}").shuffle(chosen)
    return chosen


def fit(arm, seed, epochs, out, device, cache, splits, manifest):
    rank_weight, js_weight = loss_weights(arm)
    directory = out / f"{arm}-{seed}"
    directory.mkdir(parents=True, exist_ok=False)
    checkpoint = directory / "best.pt"
    torch.manual_seed(seed)
    spec = dict(version="V3", order="set", readout="class", symbols="bound")
    model = OAT(**spec, **PRESETS["tiny"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0005)
    ids, pairs, labels, groups = cache
    dev_batches = loader(splits["dev"], BATCH, False, False, "set")
    history, best, steps = [], -1, 0
    for epoch in range(1, epochs+1):
        indices = torch.tensor(schedule(groups, seed, epoch, arm == "original"), device=device)
        counts = torch.bincount(labels[indices].flatten(), minlength=3)
        if counts.min().item() == 0:
            raise ValueError("An epoch must contain all labels")
        weights = counts.sum() / (3 * counts.float())
        model.train()
        total = 0.0
        for trio in indices.split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            flat = trio.flatten()
            logits = model(ids[flat], pairs[flat]).reshape(-1, 3, 3)
            loss = objective(logits, labels[trio], weights, bool(rank_weight or js_weight),
                             rank_weight=rank_weight, js_weight=js_weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            steps += 1
            total += loss.item() * len(trio)
        dev, _ = evaluate(model, device, splits["dev"], dev_batches)
        history.append(dict(epoch=epoch, loss=total/len(groups), dev=dev, counts=counts.tolist()))
        if dev["macro_f1"] > best:
            best = dev["macro_f1"]
            torch.save(dict(**spec, preset="tiny", arm=arm, seed=seed, epoch=epoch,
                            train_sha256=manifest["train_sha256"], state=model.state_dict()), checkpoint)
    saved = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(saved["state"])
    report = dict(**spec, preset="tiny", arm=arm, seed=seed, best_epoch=saved["epoch"],
                  batch_size=BATCH, steps=steps, examples_per_epoch=3*len(groups), device=str(device),
                  rank_weight=rank_weight, js_weight=js_weight,
                  data_sha256=manifest["data_sha256"], train_sha256=manifest["train_sha256"],
                  labels=LABELS, history=history, dev_f1=best, checkpoint_sha256=digest(checkpoint))
    for name in ("deep-dev", "pairs"):
        rows = splits[name]
        report[name], _ = evaluate(model, device, rows, loader(rows, BATCH, False, False, "set"))
    (directory / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(arm, seed, steps, saved["epoch"], best, report["deep-dev"]["macro_f1"], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--dataset", type=Path, default=OUT)
    p.add_argument("--out", type=Path, default=Path("runs/phase521/models"))
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--device", choices=["cpu", "cuda"])
    p.add_argument("--seeds", type=int, nargs="+", default=[42,43,44])
    p.add_argument("--arms", nargs="+", choices=(*ARMS, "rank", "js"), default=ARMS)
    args = p.parse_args()
    if args.epochs < 1:
        p.error("Positive epochs required")
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.set_num_threads(min(4, torch.get_num_threads()))
    manifest, splits, rows = read_clean(args.data, args.dataset)
    cache = prepare(rows, splits["train"], device)
    print(device, len(rows), Counter(map(len, cache[-1])), flush=True)
    for seed in args.seeds:
        for arm in args.arms:
            fit(arm, seed, args.epochs, args.out, device, cache, splits, manifest)


if __name__ == "__main__":
    main()
