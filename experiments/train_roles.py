"""Train both matched 5.2.5 arms, selecting only on strict internal validation."""
import argparse
from collections import Counter
import json
from pathlib import Path

import torch

from experiments.role_swaps import DATA, DEST, KEYS, OUT, ROOT, checked, digest
from experiments.train_rewiring import cache, fit, read_parts

ARMS = {"across": "old", "within": "swap"}
MODES = ("class", "interaction", "cross")
SEEDS = (42, 43, 44)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows_for(folder, name, info):
    path = folder/(name+".jsonl")
    if digest(path) != info[name]["sha256"]:
        raise ValueError("Modified role dataset")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def validate(row, source, parent=None):
    if (row["base"] != source["ontology_id"] or any(row[k] != source[k]
            for k in ("query", "label", "split")) or not row["variants"]):
        raise ValueError("Source mismatch")
    if parent is not None:
        requested = Counter(v["cf"]["label"] for v in row["variants"])
        allowed = Counter(v["cf"]["label"] for v in parent["variants"])
        if requested - allowed or row["split"] != "train":
            raise ValueError("Unmatched parent transition")
    elif row["split"] != "deep-dev" or len(row["variants"]) != 1:
        raise ValueError("Invalid diagnostic row")
    seen = set()
    for v in row["variants"]:
        if v["cf"]["label"] == row["label"] or v["control"]["label"] != row["label"]:
            raise ValueError("Invalid triplet")
        for k in KEYS:
            for strict in ((True, False) if parent is not None else (True,)):
                edit = v[k] if strict else v["reference"][k]
                positions = tuple(sorted(map(tuple, edit["positions"])))
                if edit["label"] != v[k]["label"] or positions in seen:
                    raise ValueError("Unpaired or repeated edit")
                seen.add(positions)
                checked(source["axioms"], positions, strict)


def load_training(folder):
    prior, sources, parts = read_parts(DATA, OUT, DEST)
    info = read(folder/"manifest.json")
    if info["data_sha256"] != prior["data_sha256"] or info["parent_sha256"] != digest(DEST/"manifest.json"):
        raise ValueError("Changed source")
    rows = {}
    for name, parents in parts.items():
        index = {r["row"]: r for r in parents}
        rows[name] = rows_for(folder, name, info)
        if info[name]["conflicts"] or not rows[name]:
            raise ValueError("Invalid partition")
        for r in rows[name]:
            validate(r, sources[r["row"]], index.pop(r["row"]))
    return info, sources, rows


def train(root):
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    info, sources, rows = load_training(root/"dataset")
    inputs = {k: cache(rs, sources, device, reference_swap=True) for k, rs in rows.items()}
    for seed in SEEDS:
        for mode in MODES:
            for name, arm in ARMS.items():
                print(name, flush=True)
                fit(arm, seed, device, inputs["fit"], inputs["validation"], info,
                    root/"models"/name, 20, query_mode=mode)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    train(parser.parse_args().root)
