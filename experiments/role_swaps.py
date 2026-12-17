"""Phase 5.2.5. Match swaps within vs across individual argument positions."""
import argparse
from collections import Counter
from itertools import combinations
import json
from pathlib import Path
import random

import networkx as nx

from experiments.build_rewiring import DATA, DEST, OUT, digest, graph, overlap, slots, swap
from experiments.train_rewiring import read_parts
from paoat.data import load
from paoat.reasoner import Hermit, InconsistentOntology

ROOT = Path("runs/phase525")
SEED = 525
KEYS = ("cf", "control")


def profile(ax):
    return Counter((ax[i][j], ax[i][0], j) for i, j in slots(ax))


def checked(ax, positions, strict):
    altered = swap(ax, positions)
    if (profile(ax) == profile(altered)) != strict:
        raise ValueError("Wrong role condition")
    return altered


def candidates(source, oracle, stats, *, strict_only=False):
    ax, q, y = source["axioms"], source["query"], source["label"]
    if source["split"] != ("deep-dev" if strict_only else "train"):
        raise ValueError("Wrong source split")
    if oracle.label(ax, q) != y:
        raise ValueError("Wrong source label")
    original = graph(ax, q)
    same = nx.algorithms.isomorphism.categorical_node_match("kind", None)
    pools = {True: [], False: []}
    choices = list(combinations(slots(ax), 2))
    random.Random(f'{SEED}/{source["ontology_id"]}/{q}').shuffle(choices)
    for positions in choices:
        (i, j), (k, l) = positions
        if i == k or ax[i][j] == ax[k][l]:
            continue
        shape = sorted((ax[t][0], s) for t, s in positions)
        strict = shape[0] == shape[1]
        if strict_only and not strict:
            continue
        try:
            edited = swap(ax, positions)
        except ValueError:
            stats["duplicate"] += 1
            continue
        if (profile(edited) == profile(ax)) != strict:
            raise ValueError("Role count mismatch")
        try:
            label = oracle.label(edited, q)
        except InconsistentOntology:
            stats["inconsistent"] += 1
            continue
        if label == y and nx.is_isomorphic(original, graph(edited, q), node_match=same):
            stats["isomorphic_control"] += 1
            continue
        pools[strict].append(dict(label=label, positions=positions, shape=shape))
    return pools


def match(pools, y, targets):
    """One distinct changed and stable edit per target per arm, with identical golds."""
    variants = []
    for target in targets:
        pairs = {}
        for strict, edits in pools.items():
            choices = [(f, c) for f in edits if f["label"] != y and target in (None, f["label"])
                       for c in edits if c["label"] == y]
            if not choices:
                break
            pairs[strict] = min(choices, key=lambda p: p[0]["shape"] != p[1]["shape"])
        if len(pairs) != len(pools):
            continue
        for strict, pair in pairs.items():
            for e in pair:
                pools[strict].remove(e)
        v = dict(zip(KEYS, pairs[True]))
        if False in pairs:
            v["reference"] = dict(zip(KEYS, pairs[False]))
        variants.append(v)
    return variants


def make_part(rows, sources, oracle, *, challenge=False):
    records, stats = [], Counter()
    for row in rows:
        source = sources[row["row"]]
        pools = candidates(source, oracle, stats, strict_only=challenge)
        targets = [None] if challenge else [v["cf"]["label"] for v in row["variants"]]
        if challenge:
            del pools[False]
        y = row["label"]
        if any(e["label"] != y for e in pools[True]):
            stats["has_strict_cf"] += 1
            if any(e["label"] == y for e in pools[True]):
                stats["has_strict_pair"] += 1
        variants = match(pools, y, targets)
        if variants:
            records.append(dict(row, variants=variants))
    vs = [v for r in records for v in r["variants"]]
    report = dict(eligible=len(rows), counts=stats, originals=len(records), triplets=len(vs),
                  groups=len({r["base"] for r in records}),
                  labels=Counter(r["label"] for r in records),
                  matched_shape=sum(v["cf"]["shape"] == v["control"]["shape"] for v in vs),
                  transitions=Counter(r["label"]+"->"+v["cf"]["label"]
                                      for r in records for v in r["variants"]))
    print(report, flush=True)
    return records, report


def expanded(rows, sources):
    for r in rows:
        ax = sources[r["row"]]["axioms"]
        yield str(r["row"]), ax
        for i, v in enumerate(r["variants"]):
            for k in KEYS:
                ident = f'{r["row"]}/{i}/{k}'
                yield ident, checked(ax, v[k]["positions"], True)
                if "reference" in v:
                    yield ident+"/ref", checked(ax, v["reference"][k]["positions"], False)


def build(out):
    origin, train, parts = read_parts(DATA, OUT, DEST)
    splits = load(DATA)
    oracle = Hermit()
    summary = dict(seed=SEED, data_sha256=origin["data_sha256"], parent_sha256=digest(DEST/"manifest.json"))
    records = {}
    deep = splits["deep-dev"]
    questions = [dict(row=i, base=r["ontology_id"], split=r["split"], label=r["label"], query=r["query"])
                 for i, r in enumerate(deep)]
    records["challenge"], summary["challenge"] = make_part(questions, deep, oracle, challenge=True)
    held = [r for name, rows in splits.items() if name != "train" for r in rows]
    held.extend(dict(ontology_id="challenge/"+key, axioms=ax)
                for key, ax in expanded(records["challenge"], deep))
    for name in ("validation", "fit"):
        rows, report = make_part(parts[name], train, oracle)
        records[name], summary[name] = rows, report
        inputs = list(expanded(rows, train))
        n, conflicts = overlap(inputs, held)
        report.update(graph_comparisons=n, conflicts=conflicts)
        if conflicts:
            raise ValueError(f"Structural overlap in {name}: {conflicts[:10]}")
        if name == "validation":
            held.extend(train[r["row"]] for r in parts[name])
            held.extend(dict(ontology_id="val/"+k, axioms=ax) for k, ax in inputs)
    if digest(DATA) != summary["data_sha256"]:
        raise ValueError("Changed dataset")
    out.mkdir(parents=True, exist_ok=False)
    for name, rows in records.items():
        path = out/(name+".jsonl")
        path.write_text("".join(json.dumps(r)+"\n" for r in rows), encoding="utf-8")
        summary[name]["sha256"] = digest(path)
    (out/"manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT/"dataset")
    build(parser.parse_args().out)
