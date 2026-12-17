"""Fit 16 within-role triplets from 16 training ontologies, balanced by transition."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random

import torch

from experiments.capacity import memorize_inputs
from experiments.train_roles import MODES, ROOT, SEEDS, cache, load_training


def balanced(rows):
    pool = defaultdict(list)
    for r in rows:
        for v in r["variants"]:
            pool[r["label"], v["cf"]["label"]].append(dict(r, variants=[v]))
    if len(pool) != 4:
        raise ValueError("Expected four transitions")
    rng = random.Random(525)
    chosen, used = [], set()
    for candidates in sorted(pool.values(), key=len):
        rng.shuffle(candidates)
        for _ in range(4):
            item = next((r for r in candidates if r["base"] not in used), None)
            if item is None:
                raise ValueError("Insufficient independent training sources")
            used.add(item["base"])
            chosen.append(item)
    return chosen


def run(root):
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    info, sources, parts = load_training(root/"dataset")
    rows = balanced(parts["fit"])
    ids, pairs, labels, groups = cache(rows, sources, device, reference_swap=True)
    idx = torch.tensor([g[0][1] for g in groups], device=device).flatten()
    report = dict(fit_sha256=info["fit"]["sha256"], subset=rows, results={})
    folder = root/"capacity"
    folder.mkdir(parents=True, exist_ok=False)
    for mode in MODES:
        dest = folder/mode
        dest.mkdir()
        report["results"][mode] = []
        for seed in SEEDS:
            record = memorize_inputs(ids[idx], pairs[idx], labels[idx], seed, dest, 500, True,
                                     readout=mode)
            report["results"][mode].append(record)
            (folder/"summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    run(parser.parse_args().root)
