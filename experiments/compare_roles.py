"""Compare the six 5.2.5 configurations on identical held-out interventions."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean

import torch

from experiments.compare_rewiring import by_role, score_triples
from experiments.compare_symbols import aggregate
from experiments.role_swaps import DATA, KEYS, ROOT, checked, digest, expanded, overlap
from experiments.train_roles import ARMS, MODES, SEEDS, load_training, read, rows_for, validate
from paoat.data import load
from paoat.features import encode
from paoat.predict import load_classifier
from paoat.train import batch


def challenge(folder, info):
    rows = rows_for(folder, "challenge", info)
    deep = load(DATA)["deep-dev"]
    cases = []
    for r in rows:
        source = deep[r["row"]]
        validate(r, source)
        ax = source["axioms"]
        for k in KEYS:
            e = r["variants"][0][k]
            cases.append(dict(row=r["row"], split="deep-dev", base=r["base"], query=r["query"],
                              label=r["label"], gold=e["label"], before=ax,
                              after=checked(ax, e["positions"], True)))
    return cases


def predict(model, cases, replay=None):
    features = [encode(c[k], c["query"], order="set") for c in cases for k in ("before", "after")]
    scores = torch.cat([model(*batch(features[i:i+16])).softmax(-1)
                        for i in range(0, len(features), 16)]).view(-1, 2, 3)
    predictions = scores.argmax(-1).tolist()
    if replay is not None and predictions != replay:
        raise ValueError("Changed checkpoint predictions")
    result = score_triples(cases, predictions, scores)
    result["predictions"] = predictions
    result["scores"] = scores.tolist()
    return result


def summarize(runs):
    records = [v for r in runs for v in r["strict"]["records"]]
    totals = {key: sum(r["strict"]["totals"][key] for r in runs)
              for key in runs[0]["strict"]["totals"]}
    for key in ("gap", "cf_delta", "control_delta"):
        totals["mean_"+key] = mean(v[key] for v in records)
    totals.update(dev_f1=mean(r["dev"] for r in runs), deep_f1=mean(r["deep"] for r in runs),
                  pairs_accuracy=mean(r["pairs"] for r in runs),
                  matched_query=sum(r["query"]["correct"] for r in runs),
                  query_count=sum(r["query"]["n"] for r in runs),
                  query_diff=sum(r["query"]["different"] for r in runs),
                  previous_joint=sum(r["previous"]["totals"]["joint"] for r in runs),
                  previous_same_correct=sum(r["same_role"]["correct"] for r in runs),
                  fit_joint=sum(r["fit"]["joint"] for r in runs),
                  fit_own=sum(r["fit_own"]["joint"] for r in runs),
                  val_joint=sum(r["validation"]["joint"] for r in runs),
                  order_flips=sum(r["order_flips"] for r in runs))
    tests = {key: aggregate([r["tests"][key] for r in runs]) for key in runs[0]["tests"]}
    return dict(metrics=totals, deep_tests=tests, seeds=runs)


@torch.inference_mode()
def compare(root):
    torch.set_num_threads(min(4, torch.get_num_threads()))
    info, train, parts = load_training(root/"dataset")
    strict = challenge(root/"dataset", info)
    folder = root/"evidence"
    summary, old, queries, order = [read(folder/(name+".json")) for name in
                                    ("summary", "shortcuts", "query_contrasts", "order")]
    if any(r["data_sha256"] != info["data_sha256"] for r in (summary, old, queries, order)):
        raise ValueError("Different sources")
    inputs = [(name+"/"+k, ax) for name, rows in parts.items() for k, ax in expanded(rows, train)]
    held = [dict(ontology_id=str(i), axioms=c["after"]) for i, c in enumerate(old["cases"])]
    if overlap(inputs, held)[1]:
        raise ValueError("Overlap with previous diagnostic")
    groups, budgets, exposures = defaultdict(dict), set(), {}
    for path, expected in summary["checkpoints"].items():
        ckpt = Path(path)
        m = read(ckpt.with_name("metrics.json"))
        arm, mode, seed = ckpt.parent.parent.name, m["readout"], m["seed"]
        if (digest(ckpt) != expected or m["checkpoint_sha256"] != expected
                or order["checkpoint_sha256"][path] != expected or m["arm"] != ARMS[arm]
                or m["fit_sha256"] != info["fit"]["sha256"] or m["data_sha256"] != info["data_sha256"]
                or m["val_sha256"] != info["validation"]["sha256"]):
            raise ValueError(f"Invalid checkpoint {path}")
        history = m["history"]
        best = max(history, key=lambda h: (h["val"]["swap"]["joint"], -h["val"]["swap"]["ce"]))
        if best["epoch"] != m["best_epoch"] or m["selection"] != "swap":
            raise ValueError("Wrong validation protocol")
        budgets.add(tuple(m[k] for k in ("steps", "batch_size", "examples_per_epoch", "parameters",
                                         "order", "version", "preset", "symbols")) + (len(history),))
        counts = [h["counts"] for h in history]
        group = groups[arm+"/"+mode]
        if exposures.setdefault(seed, counts) != counts or seed in group:
            raise ValueError("Different exposure or duplicate run")
        model, _ = load_classifier(path)
        if model.readout_mode != mode or sum(p.numel() for p in model.parameters()) != m["parameters"]:
            raise ValueError("Model metadata mismatch")
        previous = predict(model, old["cases"], old["results"][path]["predictions"])
        role = by_role(old["cases"], previous["predictions"])["change_same"]
        r = summary["results"][path]
        group[seed] = dict(seed=seed, checkpoint=path, epoch=best["epoch"], fit=m["fit"]["swap"],
                           fit_own=m["fit"][m["arm"]], validation=best["val"]["swap"],
                           dev=r["dev"]["baseline"]["macro_f1"], deep=r["deep-dev"]["baseline"]["macro_f1"],
                           pairs=r["pairs"]["baseline"]["both_correct"], tests=r["deep-dev"]["tests"],
                           query=queries["results"][path]["matched_roles"], same_role=role,
                           order_flips=sum(s["any_flip"] for s in order["results"][path].values()),
                           strict=predict(model, strict), previous=previous)
    if (len(budgets) != 1 or set(groups) != {a+"/"+m for a in ARMS for m in MODES}
            or any(set(g) != set(SEEDS) for g in groups.values())):
        raise ValueError("Incomplete comparison or unequal budgets")
    result = {k: summarize([g[s] for s in SEEDS]) for k, g in sorted(groups.items())}
    for k, r in result.items():
        print(k, r["metrics"])
    report = dict(data_sha256=info["data_sha256"], challenge_sha256=info["challenge"]["sha256"],
                  groups=result)
    (folder/"comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    compare(parser.parse_args().root)
