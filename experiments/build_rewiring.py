"""Construct frequency-preserving swaps aligned with the clean add/delete triplets."""
import argparse
from collections import Counter
from itertools import combinations
import json
from pathlib import Path
import random

import networkx as nx

from experiments.build_counterfactual import apply_edit, digest, graph, overlap
from experiments.diagnose_shortcuts import exchange
from experiments.train_counterfactual import DATA, OUT, read_clean
from paoat.evidence import leaves
from paoat.reasoner import Hermit, InconsistentOntology

DEST = Path("runs/phase523/dataset")
SEED = 523


def slots(ax):
    return [(i,j) for i,a in enumerate(ax) if a[0] in ("isa","edge") for j in range(2,len(a))]


def swap(ax, positions):
    """Swap individuals in two distinct facts. Never modify a rule or the query."""
    first, second = map(tuple, positions)
    valid = slots(ax)
    if first not in valid or second not in valid:
        raise ValueError("Only individual positions in facts may be exchanged")
    new = exchange(ax, first, second)
    if new == ax or len({json.dumps(a) for a in new}) != len(new):
        raise ValueError("Null swap or repeated axiom")
    if Counter(leaves(ax)) != Counter(leaves(new)):
        raise ValueError("Changed token counts")
    return new


def candidates(row, source, oracle, stats):
    ax, q, y = source["axioms"], row["query"], row["label"]
    if source["split"] != "train" or row["split"] != "train":
        raise ValueError("Refusing to augment evaluation data")
    if oracle.label(ax, q) != y:
        raise ValueError("Source label mismatch")
    choices = list(combinations(slots(ax),2))
    rng = random.Random(f'{SEED}/{row["base"]}/{q}')
    rng.shuffle(choices)
    controls, changed = [], []
    original = graph(ax,q)
    same = nx.algorithms.isomorphism.categorical_node_match("kind", None)
    needed = Counter(v["cf"]["label"] for v in row["variants"])
    # Prioritize swaps involving the queried individual. No access to proof indices.
    choices.sort(key=lambda pair: all(ax[i][j] != q[1] for i,j in pair))
    for positions in choices:
        (i,j),(k,l) = positions
        if i == k or ax[i][j] == ax[k][l]:
            continue
        try:
            new = swap(ax, positions)
        except ValueError:
            stats["duplicate"] += 1
            continue
        try:
            gold = oracle.label(new, q)
        except InconsistentOntology:
            stats["inconsistent"] += 1
            continue
        shape = sorted((ax[t][0], s) for t,s in positions)
        edit = dict(positions=positions, label=gold, shape=shape)
        if gold == y:
            if nx.is_isomorphic(original, graph(new,q), node_match=same):
                stats["isomorphic_control"] += 1
                continue
            controls.append(edit)
        elif gold in needed:
            changed.append(edit)
        if len(controls) >= 4 and not (needed - Counter(e["label"] for e in changed)):
            break
    variants = []
    for index, old in enumerate(row["variants"]):
        pairs = [(f,c) for f in changed for c in controls if f["label"] == old["cf"]["label"]]
        if not pairs:
            stats["unmatched"] += 1
            continue
        cf,ctrl = min(pairs,key=lambda p:p[0]["shape"] != p[1]["shape"])
        changed.remove(cf)
        controls.remove(ctrl)
        variants.append(dict(index=index, cf=cf, control=ctrl))
    return variants


def allocate(rows, holdout=8):
    bases = sorted({r["base"] for r in rows})
    if not 0 < holdout < len(bases):
        raise ValueError("Need distinct groups for selection and training")
    reserve = set(random.Random(SEED).sample(bases, holdout))
    return {name:[r for r in rows if (r["base"] in reserve)==is_val]
            for name,is_val in (("fit",False),("validation",True))}


def materialize(record, sources):
    ax = sources[record["row"]]["axioms"]
    yield "original",ax
    for j,v in enumerate(record["variants"]):
        for key in ("cf","control"):
            yield f"swap-{j}-{key}", swap(ax, v[key]["positions"])
            yield f"old-{j}-{key}", apply_edit(ax,v["old"][key])


def build(data, clean, out):
    manifest,splits,rows = read_clean(data,clean)
    oracle = Hermit()
    records,stats = [],Counter()
    for i,row in enumerate(rows):
        variants = candidates(row,splits["train"][row["row"]],oracle,stats)
        for v in variants:
            v["old"] = row["variants"][v["index"]]
        if len(variants) != len(row["variants"]):
            raise ValueError(f"Cannot match all target labels for row {row['row']}")
        records.append(dict(row,variants=variants))
        if (i+1)%24 == 0:
            print(i+1,stats,flush=True)
    parts = allocate(records)
    held = [r for k,rs in splits.items() if k!="train" for r in rs]
    expanded = {name:[(f"{r['row']}/{key}",ax) for r in group
                      for key,ax in materialize(r,splits["train"])] for name,group in parts.items()}
    # Check both families of edits against the fixed evaluation sets and one another.
    validation = [dict(ontology_id=f"val/{k}",axioms=ax) for k,ax in expanded["validation"]]
    checks = {}
    for part,inputs in expanded.items():
        n, conflicts = overlap(inputs, held + (validation if part=="fit" else []))
        checks[part] = dict(candidates=n, conflicts=conflicts)
        print(part,n,conflicts[:10],flush=True)
        if conflicts:
            raise ValueError(f"Overlap in {part}: {conflicts[:10]}")
    if digest(data) != manifest["data_sha256"]:
        raise ValueError("Changed source")
    out.mkdir(parents=True,exist_ok=False)
    summary = dict(data_sha256=manifest["data_sha256"], train_sha256=manifest["train_sha256"],
                   seed=SEED, skipped=stats, checks=checks)
    for name,group in parts.items():
        path = out / (name+".jsonl")
        path.write_text("".join(json.dumps(r)+"\n" for r in group),encoding="utf-8")
        variants = [v for r in group for v in r["variants"]]
        summary[name] = dict(sha256=digest(path), groups=len({r["base"] for r in group}),
            originals=len(group),triplets=len(variants),
            same_slots=sum(v["cf"]["shape"]==v["control"]["shape"] for v in variants),
            transitions=Counter(r["label"]+"->"+v["cf"]["label"] for r in group for v in r["variants"]))
    (out/"manifest.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=DATA)
    p.add_argument("--clean",type=Path,default=OUT)
    p.add_argument("--out",type=Path,default=DEST)
    args = p.parse_args()
    build(args.data,args.clean,args.out)
