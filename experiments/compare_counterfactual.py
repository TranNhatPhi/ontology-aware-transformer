"""Summarize matched-budget arms using the phase 5 evaluator."""
import argparse
import json
from pathlib import Path
from statistics import mean

from experiments.build_counterfactual import DATA, OUT, digest
from experiments.compare_symbols import aggregate


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def summarize(directory, dataset, data):
    report = read(directory / "summary.json")
    manifest = read(dataset / "manifest.json")
    if (digest(data) != manifest["data_sha256"] or digest(data) != report["data_sha256"]
            or digest(dataset / "train.jsonl") != manifest["train_sha256"]):
        raise ValueError("Mismatched source or augmentation")
    groups = {a: {} for a in ("original", "augmented", "rank", "js", "paired")}
    budgets = set()
    for path, results in report["results"].items():
        model = Path(path)
        meta = read(model.with_name("metrics.json"))
        if (digest(model) != meta["checkpoint_sha256"] or digest(model) != report["checkpoints"][path]
                or meta["train_sha256"] != manifest["train_sha256"]
                or meta["data_sha256"] != manifest["data_sha256"]):
            raise ValueError(f"Incompatible checkpoint {model}")
        budgets.add(tuple(meta[k] for k in ("steps", "examples_per_epoch", "batch_size",
                                             "order", "symbols", "version", "readout", "preset")))
        arm, seed = meta["arm"], meta["seed"]
        if arm not in groups:
            raise ValueError(f"Unexpected training arm {arm}")
        if seed in groups[arm]:
            raise ValueError("Duplicate arm/seed")
        deep = results["deep-dev"]
        changed = aggregate([v for v in deep["strata"].values() if v["gold_changes"] == v["n"]])
        if changed["n"] != sum(v["gold_changes"] for v in deep["tests"].values()):
            raise ValueError("Unexpected mixed stratum")
        groups[arm][seed] = dict(epoch=meta["best_epoch"], dev=results["dev"]["baseline"]["macro_f1"],
            deep=deep["baseline"]["macro_f1"], pairs=results["pairs"]["baseline"]["both_correct"],
            changed=changed, matched=deep["matched"], tests=deep["tests"], strata=deep["strata"],
            rename=results["all"]["tests"]["rename"])
    if len(budgets) != 1:
        raise ValueError("Unequal training budgets or architectures")
    if not groups["rank"] and not groups["js"]:
        del groups["rank"], groups["js"]
    output = {}
    for arm, seeds in groups.items():
        if set(seeds) != {42,43,44}:
            raise ValueError("Expected seeds 42, 43, 44 in each arm")
        runs = list(seeds.values())
        def totals(key):
            return {k: aggregate([r[key][k] for r in runs]) for k in runs[0][key]}
        matched = {k:sum(r["matched"][k] for r in runs) for k in
                   ("n", "all_three_correct", "essential_flips", "control_flips", "gap_positive")}
        means = {k:mean(r[k] for r in runs) for k in ("dev", "deep", "pairs")}
        changed = aggregate([r["changed"] for r in runs])
        rename = aggregate([r["rename"] for r in runs])
        output[arm] = dict(seeds=seeds, means=means, changed=changed, matched=matched,
                           deep_tests=totals("tests"), deep_strata=totals("strata"), rename=rename)
        print(arm, means, changed, matched, "rename flips", rename["prediction_changes"])
        print([(s,r["epoch"],round(r["deep"]*100,2),r["changed"]["both_correct"],
                r["matched"]["all_three_correct"]) for s,r in sorted(seeds.items())])
        print("flips/joint/n", " ".join(f"{k}={v['prediction_changes']}/{v['both_correct']}/{v['n']}"
                                      for k,v in totals("tests").items()))
        print("changed joint", {k:v["both_correct"] for k,v in totals("strata").items()
                               if v["gold_changes"]})
    return dict(manifest=manifest, evaluation_seed=report["seed"], budget=budgets.pop(), results=output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=Path("runs/phase521/evidence"))
    parser.add_argument("--dataset", type=Path, default=OUT)
    parser.add_argument("--data", type=Path, default=DATA)
    args = parser.parse_args()
    result = summarize(args.evidence, args.dataset, args.data)
    (args.evidence / "comparison.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
