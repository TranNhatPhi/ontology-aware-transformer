"""Check count-only baselines and rewire facts without changing the token histogram."""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path

import networkx as nx
import torch

from experiments.build_counterfactual import digest, apply_edit, graph, bucket
from experiments.train_counterfactual import DATA, OUT, read_clean
from paoat.data import LABELS
from paoat.evidence import leaves
from paoat.features import OPS, encode
from paoat.predict import load_classifier
from paoat.reasoner import Hermit, InconsistentOntology
from paoat.train import batch


def ceiling(samples, feature):
    """Upper bound for any deterministic classifier using just the feature."""
    groups = defaultdict(Counter)
    for ax, label in samples:
        groups[feature(ax)][label] += 1
    return sum(max(c.values()) for c in groups.values())


def lengths(ax):
    return sum(1 for _ in leaves(ax))


def operators(ax):
    counts = Counter(leaves(ax))
    return tuple(counts[op] for op in OPS)


def structural_groups(rows):
    """Group ordered syntax trees up to renaming and top-level permutation."""
    index = defaultdict(list)
    same = nx.algorithms.isomorphism.categorical_node_match("kind", None)
    groups = []
    for i, row in enumerate(rows):
        key = bucket(row["axioms"])
        g = graph(row["axioms"], row["query"])
        for h, members in index[key]:
            if nx.is_isomorphic(g, h, node_match=same):
                members.append(i)
                break
        else:
            members = [i]
            index[key].append((g, members))
            groups.append(members)
    return groups


def break_pair(axioms):
    # Move the asserted class to the LHS of an unrelated inclusion and vice versa.
    i = next(k for k, a in enumerate(axioms) if a[0] == "isa")
    j = next(k for k, a in enumerate(axioms) if a[0] == "sub"
             and isinstance(a[1], str) and isinstance(a[2], str))
    return exchange(axioms, (i, 1), (j, 1))


def exchange(ax, first, second):
    i, k = first
    j, l = second
    if i == j:
        raise ValueError("Use different axioms")
    result = list(ax)
    result[i], result[j] = list(ax[i]), list(ax[j])
    result[i][k], result[j][l] = ax[j][l], ax[i][k]
    return result


def rewires(row, oracle):
    """First consistent answer-changing and stable swap of individuals across facts."""
    ax, q = row["axioms"], row["query"]
    slots = [(i, j) for i,a in enumerate(ax) if a[0] in ("isa","edge") for j in range(2,len(a))]
    seen = set()
    for (i,k),(j,l) in combinations(slots,2):
        if i == j or ax[i][k] == ax[j][l]:
            continue
        new = exchange(ax, (i,k), (j,l))
        if len({json.dumps(a) for a in new}) != len(new):
            continue
        try:
            y = oracle.label(new, q)
        except InconsistentOntology:
            continue
        change = y != row["label"]
        if change not in seen:
            seen.add(change)
            yield new, y
        if len(seen) == 2:
            break


def challenge(splits, oracle):
    cases = []
    for split in ("deep-dev", "pairs"):
        for i,row in enumerate(splits[split]):
            ax, q, y = row["axioms"], row["query"], row["label"]
            if oracle.label(ax, q) != y:
                raise ValueError("Bad original")
            if split == "pairs":
                new = break_pair(ax)
                variants = [(new, oracle.label(new, q))]
            else:
                variants = rewires(row, oracle)
            for edited, gold in variants:
                if Counter(leaves(ax)) != Counter(leaves(edited)) or operators(ax) != operators(edited):
                    raise ValueError("Changed histogram")
                cases.append(dict(split=split, row=i, base=row["base_ontology_id"], query=q,
                                  before=ax, after=edited, label=y, gold=gold))
    return cases


def baseline(rows, splits):
    result = {}
    for name, group in (("train", [splits["train"][r["row"]] for r in rows]),
                        ("dev", splits["dev"]), ("deep-dev", splits["deep-dev"]),
                        ("pairs", splits["pairs"])):
        examples = [(r["axioms"], r["label"]) for r in group]
        result[name] = dict(n=len(group), length=ceiling(examples, lengths),
                            operators=ceiling(examples, operators),
                            unique_structures=len(structural_groups(group)))
    edits = [(apply_edit(splits["train"][r["row"]]["axioms"], v["cf"]),
              apply_edit(splits["train"][r["row"]]["axioms"], v["control"]))
             for r in rows for v in r["variants"]]
    result["indistinguishable_cf_control"] = dict(
        n=len(edits), length=sum(lengths(a)==lengths(b) for a,b in edits),
        operators=sum(operators(a)==operators(b) for a,b in edits))
    return result


@torch.inference_mode()
def diagnose(report, cases):
    inputs = [encode(c[side], c["query"], order="set") for c in cases for side in ("before","after")]
    batches = [batch(inputs[i:i+16]) for i in range(0,len(inputs),16)]
    results = {}
    for path, expected in report["checkpoints"].items():
        if digest(Path(path)) != expected:
            raise ValueError("Checkpoint changed")
        model, _ = load_classifier(path)
        preds = torch.cat([model(*x).argmax(-1) for x in batches]).view(-1,2).tolist()
        summary = defaultdict(Counter)
        for c, (i,j) in zip(cases, preds, strict=True):
            family = c["split"] if c["split"] != "pairs" else c["base"].split("-")[-2]
            key = family + ("_change" if c["label"] != c["gold"] else "_keep")
            row = summary[key]
            row["n"] += 1
            row["before_correct"] += LABELS[i] == c["label"]
            row["both_correct"] += LABELS[i] == c["label"] and LABELS[j] == c["gold"]
            row["flips"] += i != j
        results[path] = dict(summary=summary, predictions=preds)
        print(Path(path).parent.name, [(k,s["flips"],s["both_correct"]) for k,s in summary.items()])
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--evidence", type=Path, default=Path("runs/phase522/evidence"))
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--dataset", type=Path, default=OUT)
    args = p.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    manifest, splits, rows = read_clean(args.data, args.dataset)
    report = json.loads((args.evidence / "summary.json").read_text(encoding="utf-8"))
    if report["data_sha256"] != manifest["data_sha256"]:
        raise ValueError("Source mismatch")
    stats = baseline(rows, splits)
    print(stats, flush=True)
    cases = challenge(splits, Hermit())
    results = diagnose(report, cases)
    out = dict(data_sha256=manifest["data_sha256"], labels=LABELS,
               pair_groups=structural_groups(splits["pairs"]),
               ceilings=stats, cases=cases, results=results)
    (args.evidence / "shortcuts.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
