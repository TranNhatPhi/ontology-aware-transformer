"""Replay the stored swaps, verify HermiT labels and export split-specific triples."""
import argparse
from collections import Counter
import json
from pathlib import Path

from experiments.build_rewiring import DATA, DEST, OUT, apply_edit, digest, swap
from experiments.train_rewiring import read_parts
from paoat.features import encode
from paoat.reasoner import Hermit


def verify(ax, new, q):
    before = encode(ax,q,order="set")[0]
    after = encode(new,q,order="set")[0]
    if Counter(before) != Counter(after) or (before != after).sum() != 2:
        raise ValueError("Expected exactly two exchanged tokens")
    if any(a!=b for a,b in zip(ax,new,strict=True) if a[0]=="sub"):
        raise ValueError("Changed rules")


def audit(data, clean, folder):
    info, sources, parts = read_parts(data,clean,folder)
    oracle = Hermit()
    results = {}
    for name,rs in parts.items():
        calls = 0
        examples = []
        for r in rs:
            ax,q,y = sources[r["row"]]["axioms"],r["query"],r["label"]
            if oracle.label(ax,q) != y:
                raise ValueError("Source label changed")
            calls += 1
            for v in r["variants"]:
                entry = dict(row=r["row"],base=r["base"],split=name,query=q,
                             original=dict(axioms=ax,label=y))
                for key in ("cf","control"):
                    edit = v[key]
                    new = swap(ax,edit["positions"])
                    verify(ax,new,q)
                    old = apply_edit(ax,v["old"][key])
                    gold = oracle.label(new,q)
                    if (gold != edit["label"] or gold != oracle.label(old,q)
                            or (gold == y) != (key == "control")):
                        raise ValueError("Wrong target or unmatched intervention")
                    calls += 2
                    entry[key] = dict(axioms=new,label=gold,positions=edit["positions"])
                examples.append(entry)
        path = folder / f"{name}_triplets.jsonl"
        path.write_text("".join(json.dumps(v)+"\n" for v in examples),encoding="utf-8")
        results[name] = dict(oracle_checks=calls,triplets=len(examples),digest=digest(path))
    if digest(data)!=info["data_sha256"]:
        raise ValueError("Source changed")
    (folder/"audit.json").write_text(json.dumps(results,indent=2),encoding="utf-8")
    print(results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=DATA)
    p.add_argument("--clean",type=Path,default=OUT)
    p.add_argument("--dataset",type=Path,default=DEST)
    args = p.parse_args()
    audit(args.data,args.clean,args.dataset)
