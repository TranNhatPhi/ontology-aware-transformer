"""Compare phase 5/5.1 reports, checking that the interventions match."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from statistics import mean


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def aggregate(results):
    fields = ("n", "original_correct", "prediction_changes", "both_correct", "gold_changes")
    return {k: sum(r[k] for r in results) for k in fields}


def compare(directories):
    protocol = None
    signature = None
    groups = defaultdict(dict)
    for directory in directories:
        report = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
        header = {k: report[k] for k in ("data_sha256", "seed", "labels", "splits")}
        if protocol is None:
            protocol = header
        if protocol != header:
            raise ValueError(f"Different protocol in {directory}")
        fingerprints = defaultdict(hashlib.sha256)
        max_delta = defaultdict(float)
        counts = defaultdict(int)
        with (directory / "decisions.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                rec = json.loads(line)
                path = rec["checkpoint"]
                edit = [rec[k] for k in ("split", "row", "base", "stratum", "edit",
                                         "query", "new_query", "gold", "new_gold")]
                fingerprints[path].update(json.dumps(edit, sort_keys=True).encode())
                if rec["test"] == "rename":
                    counts[path] += 1
                    delta = max(abs(x-y) for x, y in zip(rec["scores"], rec["new_scores"], strict=True))
                    max_delta[path] = max(max_delta[path], delta)
        for path, r in report["results"].items():
            meta = json.loads(Path(path).with_name("metrics.json").read_text(encoding="utf-8"))
            if meta.get("readout", "cls") != "class":
                continue
            if signature is None:
                signature = fingerprints[path].hexdigest()
            if (signature != fingerprints[path].hexdigest()
                    or counts[path] != r["all"]["tests"]["rename"]["n"]
                    or sha(Path(path)) != report["checkpoints"][path]
                    or meta["data_sha256"] != header["data_sha256"]):
                raise ValueError(f"Incompatible decisions or checkpoint for {path}")
            key = f'{meta["order"]}-{meta.get("symbols", "id")}'
            seed = meta["seed"]
            if seed in groups[key]:
                raise ValueError(f"Duplicate seed {seed} for {key}")
            if (meta["version"], meta["preset"], meta["batch_size"]) != ("V3", "tiny", 16):
                raise ValueError(f"Unexpected architecture/batch size for {path}")
            groups[key][seed] = (r, dict(path=path, epochs=len(meta["history"]), best=meta["best_epoch"],
                dev=r["dev"]["baseline"]["macro_f1"], deep=r["deep-dev"]["baseline"]["macro_f1"],
                pairs=r["pairs"]["baseline"]["both_correct"], delta=max_delta[path]))
    output = {}
    epochs = {info["epochs"] for g in groups.values() for _, info in g.values()}
    if len(epochs) != 1:
        raise ValueError("Run each training budget separately")
    for key, group in groups.items():
        if set(group) != {42, 43, 44}:
            raise ValueError(f"Missing seeds for {key}")
        info = {s: group[s][1] for s in sorted(group)}
        deep = [r["deep-dev"] for r, _ in group.values()]
        tests = {t: aggregate([d["tests"][t] for d in deep]) for t in deep[0]["tests"]}
        strata = {t: aggregate([d["strata"][t] for d in deep]) for t in deep[0]["strata"]}
        change = aggregate([r for r in strata.values() if r["gold_changes"] == r["n"]])
        if change["n"] != sum(t["gold_changes"] for t in tests.values()):
            raise ValueError("Mixed gold transitions in a stratum")
        matched = {k: sum(d["matched"][k] for d in deep) for k in
                   ("n", "original_correct", "essential_flips", "control_flips", "all_three_correct")}
        renamed = aggregate([r["all"]["tests"]["rename"] for r, _ in group.values()])
        means = {k: mean(rep[k] for rep in info.values()) for k in ("dev", "deep", "pairs")}
        delta = max(rep["delta"] for rep in info.values())
        output[key] = dict(seeds=info, means=means, rename_all_splits=renamed, max_delta=delta,
                           deep_tests=tests, deep_strata=strata, changed_gold=change, matched=matched)
        print(key, [round(a["deep"]*100, 2) for a in info.values()], means, renamed, delta)
        print("changed gold", change, "matched", matched)
        for col in (tests, strata):
            print(" ".join(f"{t}={v['prediction_changes']}/{v['both_correct']}/{v['n']}"
                           for t, v in col.items()))
    return dict(protocol=protocol, edit_sha256=signature, epochs=epochs.pop(), results=output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = compare(args.directories)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
