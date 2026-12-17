"""Construct verified single-axiom triplets for the training split only."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random

import networkx as nx

from paoat.data import load
from paoat.evidence import additions, leaves, without
from paoat.reasoner import Hermit, InconsistentOntology

DATA = Path("data/generated/smoke.jsonl")
OUT = Path("runs/phase521/dataset")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def signature(ax):
    return ax[0], sum(1 for _ in leaves(ax))


def apply_edit(axioms, edit):
    if edit["op"] == "remove":
        idx = edit["index"]
        if idx < 0 or axioms[idx] != edit["axiom"]:
            raise ValueError("Deletion does not match its source")
        return without(axioms, idx)
    if edit["op"] != "add" or edit["axiom"] in axioms:
        raise ValueError("Invalid addition")
    return axioms + [edit["axiom"]]


def options(row, engine, seed, stats):
    ax, q, y = row["axioms"], row["query"], row["label"]
    if row["split"] != "train":
        raise ValueError("Refusing to augment a non-training row")
    if engine.label(ax, q) != y:
        raise ValueError("Source label mismatch")
    rng = random.Random(f'{seed}/{row["base_ontology_id"]}/{q}')
    if y == "unknown":
        # Try one-step completions involving the queried individual. No direct answer.
        edits = [dict(op="add", axiom=fact) for fact, _ in additions(ax, q)]
    else:
        # Also test axioms outside the stored proof. A single proof can be incomplete.
        edits = [dict(op="remove", index=i, axiom=a) for i, a in enumerate(ax)]
    rng.shuffle(edits)
    controls = defaultdict(list)
    changed = defaultdict(list)
    for edit in edits:
        try:
            label = engine.label(apply_edit(ax, edit), q)
        except InconsistentOntology:
            if edit["op"] != "add":
                raise
            stats["inconsistent_additions"] += 1
            continue
        edit["label"] = label
        if label == y:
            controls[signature(edit["axiom"])].append(edit)
        else:
            if y != "unknown" and label != "unknown":
                raise ValueError("Non-monotone deletion")
            family = label if y == "unknown" else ("rule" if edit["axiom"][0] == "sub" else "fact")
            changed[family].append(edit)
    families = ("entailed", "contradicted") if y == "unknown" else ("rule", "fact")
    for family in families:
        for cf in changed[family]:
            matches = controls[signature(cf["axiom"])]
            if matches:
                yield dict(family=family, cf=cf, control=matches.pop())
                break
        else:
            stats["unmatched_" + family] += 1


def graph(axioms, query=()):
    """Incidence graph with shared name nodes and ordered syntax arguments."""
    g = nx.DiGraph()

    def visit(tree):
        if isinstance(tree, str):
            g.add_node(tree, kind=tree if tree == "bottom" else tree[0])
            return tree
        idx = len(g)
        g.add_node(idx, kind=tree[0])
        for slot, child in enumerate(tree[1:]):
            # Slot nodes also preserve repeated arguments such as edge(r, x, x).
            arg = len(g)
            g.add_node(arg, kind=f"arg{slot}")
            g.add_edge(idx, arg)
            g.add_edge(arg, visit(child))
        return idx

    for a in axioms:
        visit(a)
    if query:
        visit(["query", *query])
    return g


def bucket(axioms):
    """Cheap necessary condition for isomorphism before running exact VF2."""
    def outline(tree):
        if isinstance(tree, str):
            return tree if tree == "bottom" else tree[0]
        return (tree[0], *(outline(t) for t in tree[1:]))
    return tuple(sorted(map(repr, map(outline, axioms))))


def overlap(rows, held):
    """Identify exact or renamed ontologies crossing the train/held-out boundary."""
    index = defaultdict(dict)
    for r in held:
        index[bucket(r["axioms"])][r["ontology_id"]] = r
    matches = []
    checked = 0
    same = nx.algorithms.isomorphism.categorical_node_match("kind", None)
    for ident, ax in rows:
        candidates = index.get(bucket(ax))
        if not candidates:
            continue
        g = graph(ax)
        for target in candidates.values():
            checked += 1
            if nx.is_isomorphic(g, graph(target["axioms"]), node_match=same):
                matches.append((ident, target["ontology_id"]))
    return checked, matches


def build(data, out, seed):
    checksum = digest(data)
    splits = load(data)
    train = splits["train"]
    engine = Hermit()
    stats, families, transitions = Counter(), Counter(), Counter()
    records, audit = [], []
    for i, row in enumerate(train):
        variants = list(options(row, engine, seed, stats))
        if not variants:
            raise ValueError(f"No matched triplet for row {i}: {stats}")
        audit.append((f"{i}/original", row["axioms"]))
        for item in variants:
            families[item["family"]] += 1
            transitions[row["label"] + "->" + item["cf"]["label"]] += 1
            for key in ("cf", "control"):
                audit.append((f"{i}/{item['family']}/{key}", apply_edit(row["axioms"], item[key])))
        records.append(dict(row=i, split="train", base=row["base_ontology_id"], query=row["query"],
                            label=row["label"], variants=variants))
        if (i+1) % 24 == 0:
            print(f"Verified {i+1}/{len(train)}", flush=True)
    held = [r for name, rows in splits.items() if name != "train" for r in rows]
    checked, collisions = overlap(audit, held)
    blocked = {records[int(source.split("/")[0])]["base"] for source, _ in collisions}
    clean = [r for r in records if r["base"] not in blocked]
    quarantine = [r for r in records if r["base"] in blocked]
    if not clean:
        raise ValueError("All training groups overlap held-out data")
    if checksum != digest(data):
        raise ValueError("Source changed during generation")
    out.mkdir(parents=True, exist_ok=True)
    target = out / "train.jsonl"
    excluded = out / "quarantine.jsonl"
    if target.exists() or excluded.exists() or (out / "manifest.json").exists():
        raise FileExistsError("Use a new output directory")
    for path, rows in ((target, clean), (excluded, quarantine)):
        path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    manifest = dict(data_sha256=checksum, train_sha256=digest(target), seed=seed,
                    splits={k:len(v) for k,v in splits.items()}, train_groups=len({r["base"] for r in records}),
                    families=families, transitions=transitions, skipped=stats,
                    originals=len(records), triplets=sum(families.values()), audited_rows=len(audit),
                    isomorphism_candidates=checked, conflicts=collisions, excluded_groups=sorted(blocked),
                    quarantine_sha256=digest(excluded), clean_originals=len(clean),
                    clean_triplets=sum(len(r["variants"]) for r in clean),
                    clean_labels=Counter(r["label"] for r in clean),
                    clean_families=Counter(v["family"] for r in clean for v in r["variants"]))
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--seed", type=int, default=521)
    args = parser.parse_args()
    build(args.data, args.out, args.seed)
