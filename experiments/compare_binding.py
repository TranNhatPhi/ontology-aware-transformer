"""Phase 5.2.6b. Compare full-split pre vs post binding models on held-out diagnostics."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean

import torch

from experiments.compare_rewiring import by_role
from experiments.compare_roles import challenge, predict, summarize
from experiments.diagnose_role_localization import (
    aggregate_records,
    build_cases,
    encode_cases,
    evaluate_model,
)
from experiments.role_factors import ROOT, TRANSITIONS
from experiments.role_swaps import DATA, ROOT as PHASE525, digest, expanded, overlap
from experiments.train_binding import CONFIGS
from experiments.train_roles import MODES, SEEDS, load_training, read, rows_for
from paoat.data import load
from paoat.model import OAT, PRESETS
from paoat.predict import load_classifier
from paoat.reasoner import Hermit


def transition_counts(cases, predictions):
    rows = defaultdict(dict)
    for c, (before, after) in zip(cases, predictions, strict=True):
        rows[c["row"]][c["label"] != c["gold"]] = (c, before, after)
    out = {t: dict(n=0, orig=0, cf_flip=0, ctrl_flip=0, joint=0) for t in TRANSITIONS}
    from paoat.data import LABELS
    for variants in rows.values():
        cf, i, j = variants[True]
        ctrl, _, k = variants[False]
        t = f"{cf['label']}->{cf['gold']}"
        g, h = LABELS.index(cf["label"]), LABELS.index(cf["gold"])
        slot = out[t]
        slot["n"] += 1
        slot["orig"] += int(i == g)
        slot["cf_flip"] += int(i != j)
        slot["ctrl_flip"] += int(i != k)
        slot["joint"] += int(i == g and j == h and k == g)
    return out


def merge_transitions(runs):
    merged = {}
    for t in TRANSITIONS:
        merged[t] = {
            k: sum(r["strict_transitions"][t][k] for r in runs)
            for k in ("n", "orig", "cf_flip", "ctrl_flip", "joint")
        }
    return merged


@torch.inference_mode()
def compare(phase525, root, device_arg=None):
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = torch.device(device_arg or ("cuda" if torch.cuda.is_available() else "cpu"))
    info, train, parts = load_training(phase525 / "dataset")
    strict = challenge(phase525 / "dataset", info)
    folder = root / "full_evidence"
    summary, old, queries, order = [
        read(folder / (name + ".json"))
        for name in ("summary", "shortcuts", "query_contrasts", "order")
    ]
    if any(r["data_sha256"] != info["data_sha256"] for r in (summary, old, queries, order)):
        raise ValueError("Different sources")

    inputs = [(name + "/" + k, ax) for name, rows in parts.items() for k, ax in expanded(rows, train)]
    held = [dict(ontology_id=str(i), axioms=c["after"]) for i, c in enumerate(old["cases"])]
    if overlap(inputs, held)[1]:
        raise ValueError("Overlap with previous diagnostic")

    # Prepare challenge32 localization cases once using HermiT.
    oracle = Hermit()
    challenge_rows = rows_for(phase525 / "dataset", "challenge", info)
    deep_sources = load(DATA)["deep-dev"]
    loc_cases = build_cases(challenge_rows, deep_sources, oracle)
    loc_ids, loc_pairs, loc_spans = encode_cases(loc_cases, device)

    init_loc = {}
    for binding in ("pre", "post"):
        init_loc[binding] = {}
        for mode in MODES:
            recs = []
            for seed in SEEDS:
                torch.manual_seed(seed)
                model = OAT("V3", order="set", readout=mode, symbols="bound",
                            binding=binding, **PRESETS["tiny"]).to(device).eval()
                recs.extend(evaluate_model(model, loc_cases, loc_ids, loc_pairs, loc_spans))
            init_loc[binding][mode] = aggregate_records(recs)

    groups, budgets, exposures = defaultdict(dict), set(), {}
    loc_by_group = defaultdict(list)

    for path, expected in summary["checkpoints"].items():
        ckpt = Path(path)
        m = read(ckpt.with_name("metrics.json"))
        cfg_name, mode, seed = ckpt.parent.parent.name, m["readout"], m["seed"]
        if cfg_name not in CONFIGS:
            raise ValueError(f"Unknown config {cfg_name}")
        if (digest(ckpt) != expected or m["checkpoint_sha256"] != expected
                or order["checkpoint_sha256"][path] != expected or m["arm"] != "swap"
                or m["binding"] != CONFIGS[cfg_name]["binding"]
                or m["dropout"] != CONFIGS[cfg_name]["dropout"]
                or m["fit_sha256"] != info["fit"]["sha256"]
                or m["data_sha256"] != info["data_sha256"]
                or m["val_sha256"] != info["validation"]["sha256"]):
            raise ValueError(f"Invalid checkpoint {path}")
        history = m["history"]
        best = max(history, key=lambda h: (h["val"]["swap"]["joint"], -h["val"]["swap"]["ce"]))
        if best["epoch"] != m["best_epoch"] or m["selection"] != "swap":
            raise ValueError("Wrong validation protocol")
        budgets.add(tuple(m[k] for k in ("steps", "batch_size", "examples_per_epoch", "parameters",
                                         "order", "version", "preset", "symbols", "lr")) + (len(history),))
        counts = [h["counts"] for h in history]
        key = f"{cfg_name}/{mode}"
        group = groups[key]
        if exposures.setdefault(seed, counts) != counts or seed in group:
            raise ValueError("Different exposure or duplicate run")

        model, _ = load_classifier(path)
        if (model.readout_mode != mode or model.binding_mode != m["binding"]
                or sum(p.numel() for p in model.parameters()) != m["parameters"]):
            raise ValueError("Model metadata mismatch")

        previous = predict(model, old["cases"], old["results"][path]["predictions"])
        role = by_role(old["cases"], previous["predictions"])["change_same"]
        strict_res = predict(model, strict)
        r = summary["results"][path]

        model_dev = model.to(device).eval()
        loc_by_group[key].extend(evaluate_model(model_dev, loc_cases, loc_ids, loc_pairs, loc_spans))

        group[seed] = dict(
            seed=seed,
            checkpoint=path,
            epoch=best["epoch"],
            fit=m["fit"]["swap"],
            fit_own=m["fit"]["swap"],
            final_fit=m["final_fit"]["swap"],
            validation=best["val"]["swap"],
            dev=r["dev"]["baseline"]["macro_f1"],
            deep=r["deep-dev"]["baseline"]["macro_f1"],
            pairs=r["pairs"]["baseline"]["both_correct"],
            tests=r["deep-dev"]["tests"],
            query=queries["results"][path]["matched_roles"],
            same_role=role,
            order_flips=sum(s["any_flip"] for s in order["results"][path].values()),
            strict=strict_res,
            strict_transitions=transition_counts(strict, strict_res["predictions"]),
            previous=previous,
        )

    expected_keys = {f"{c}/{m}" for c in CONFIGS for m in MODES}
    if (len(budgets) != 1 or set(groups) != expected_keys
            or any(set(g) != set(SEEDS) for g in groups.values())):
        raise ValueError("Incomplete comparison or unequal budgets")

    result = {}
    for k, g in sorted(groups.items()):
        runs = [g[s] for s in SEEDS]
        item = summarize(runs)
        item["metrics"]["final_fit_joint"] = sum(r["final_fit"]["joint"] for r in runs)
        item["metrics"]["mean_best_epoch"] = mean(r["epoch"] for r in runs)
        item["metrics"]["rename_flips_all"] = sum(
            summary["results"][r["checkpoint"]][sp]["tests"]["rename"]["prediction_changes"]
            for r in runs for sp in ("train", "dev", "deep-dev", "pairs")
        )
        item["strict_transitions"] = merge_transitions(runs)
        item["localization"] = aggregate_records(loc_by_group[k])
        result[k] = item
        m = item["metrics"]
        loc = item["localization"]["shape_matched"]
        print(f"{k:22s}: val={m['val_joint']:3d}/129 fit={m['fit_joint']:3d}/558 "
              f"final_fit={m['final_fit_joint']:3d}/558 strict={m['joint']:2d}/96 "
              f"(F_flip={m['flips']:2d}, C_flip={m['control_flips']:2d}) "
              f"devF1={m['dev_f1']*100:5.2f} deepF1={m['deep_f1']*100:5.2f} "
              f"rep={loc['rep_win']}/90 attnO={loc['attn_win']}/90 crossO={loc['cross_win']}",
              flush=True)

    report = dict(
        data_sha256=info["data_sha256"],
        challenge_sha256=info["challenge"]["sha256"],
        init_localization=init_loc,
        groups=result,
    )
    (folder / "comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase525", type=Path, default=PHASE525)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--device", choices=("cpu", "cuda"))
    args = p.parse_args()
    compare(args.phase525, args.root, args.device)
