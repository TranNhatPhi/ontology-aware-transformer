"""Independently replay triplets, check split leakage and export the clean examples."""
import argparse
from collections import Counter
import json
from pathlib import Path

import networkx as nx

from experiments.build_counterfactual import DATA, OUT, apply_edit, bucket, digest, graph, overlap, signature
from paoat.data import load
from paoat.reasoner import Hermit


def audit(data, directory):
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    splits = load(data)
    held = [r for k, group in splits.items() if k != "train" for r in group]
    if digest(data) != manifest["data_sha256"]:
        raise ValueError("Changed source")
    oracle = Hermit()
    seen, verified, export, clean_inputs, matches = set(), Counter(), [], [], []
    same = nx.algorithms.isomorphism.categorical_node_match("kind", None)
    for part in ("train", "quarantine"):
        path = directory / (part + ".jsonl")
        if digest(path) != manifest[part + "_sha256"]:
            raise ValueError("Changed triplets")
        for line in path.read_text(encoding="utf-8").splitlines():
            entry = json.loads(line)
            i, q = entry["row"], entry["query"]
            source = splits["train"][i]
            if (i in seen or entry["split"] != "train" or source["base_ontology_id"] != entry["base"]
                    or source["query"] != q or source["label"] != entry["label"]
                    or (entry["base"] in manifest["excluded_groups"]) != (part == "quarantine")):
                raise ValueError(f"Invalid source {i}")
            seen.add(i)
            ax, y = source["axioms"], source["label"]
            if oracle.label(ax, q) != y:
                raise ValueError("Original label mismatch")
            verified[part + "_originals"] += 1
            if part == "train":
                clean_inputs.append((str(i), ax))
            else:
                for target in held:
                    if bucket(ax) == bucket(target["axioms"]) and nx.is_isomorphic(
                            graph(ax,q), graph(target["axioms"], target["query"]), node_match=same):
                        matches.append(dict(row=i, held=target["ontology_id"], query=target["query"]))
            for v in entry["variants"]:
                cf, ctrl = v["cf"], v["control"]
                op = "add" if y == "unknown" else "remove"
                if (cf["op"] != op or ctrl["op"] != op or cf["label"] == y or ctrl["label"] != y
                        or (op == "remove" and cf["label"] != "unknown")
                        or signature(cf["axiom"]) != signature(ctrl["axiom"])):
                    raise ValueError("Incorrect transition or unmatched edit")
                triple = dict(row=i, base=entry["base"], split="train", family=v["family"], query=q,
                              original=dict(axioms=ax, label=y))
                for key in ("cf", "control"):
                    edit = v[key]
                    if op == "add" and (edit["axiom"][0] not in ("isa","edge") or
                            (edit["axiom"][0] == "isa" and (not isinstance(edit["axiom"][1], str)
                                                           or edit["axiom"][1] == q[0]))):
                        raise ValueError("Invalid or direct assertion")
                    new = apply_edit(ax, edit)
                    if oracle.label(new, q) != edit["label"]:
                        raise ValueError("Variant label mismatch")
                    verified[part + "_" + key] += 1
                    triple[key] = dict(axioms=new, label=edit["label"])
                    if part == "train":
                        clean_inputs.append((f"{i}/{v['family']}/{key}", new))
                if part == "train":
                    export.append(triple)
    if seen != set(range(len(splits["train"]))) or digest(data) != manifest["data_sha256"]:
        raise ValueError("Incomplete source coverage or changed source")
    candidates, collisions = overlap(clean_inputs, held)
    if collisions or len(export) != manifest["clean_triplets"]:
        raise ValueError(f"Clean split failed audit: {collisions}")
    target = directory / "triplets.jsonl"
    target.write_text("".join(json.dumps(t)+"\n" for t in export), encoding="utf-8")
    report = dict(verified=verified, clean_vs_heldout_candidates=candidates,
                  clean_vs_heldout_conflicts=collisions, quarantined_query_matches=matches,
                  export_sha256=digest(target), data_sha256=digest(data))
    (directory / "audit.json").write_text(json.dumps(report,indent=2), encoding="utf-8")
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--dataset", type=Path, default=OUT)
    args = p.parse_args()
    audit(args.data, args.dataset)
