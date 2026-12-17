"""Replay all stored 5.2.5 triplets using HermiT and the actual set tokenizer."""
import argparse
from collections import Counter
import json
from pathlib import Path

import torch

from experiments.audit_rewiring import verify
from experiments.role_swaps import DATA, KEYS, ROOT, checked, digest
from experiments.train_roles import load_training, rows_for, validate
from paoat.data import load
from paoat.features import encode
from paoat.model import axiom_layout
from paoat.reasoner import Hermit


def peer_positions(ax, query):
    """Positions feeding the first peer average at the query individual."""
    ids = torch.as_tensor(encode(ax, query, order="set")[0]).unsqueeze(0)
    pos, _ = axiom_layout(ids)
    peers = ids == ids[0, 3]
    peers[0, 3] = False
    return sorted(pos[peers].tolist())


def audit(folder):
    torch.set_num_threads(2)
    info, sources, parts = load_training(folder)
    parts["challenge"] = rows_for(folder, "challenge", info)
    oracle = Hermit()
    results = {}
    for name, rows in parts.items():
        challenge = name == "challenge"
        data = load(DATA)["deep-dev"] if challenge else sources
        examples, counts = [], Counter()
        for r in rows:
            src = data[r["row"]]
            if challenge:
                validate(r, src)
            ax, q, y = src["axioms"], r["query"], r["label"]
            if oracle.label(ax, q) != y:
                raise ValueError("Source label mismatch")
            counts["oracle"] += 1
            pos = peer_positions(ax, q)
            for v in r["variants"]:
                example = dict(base=r["base"], row=r["row"], query=q, original=dict(axioms=ax, label=y))
                for arm in (["within"] if challenge else ["within", "across"]):
                    edits = v if arm == "within" else v["reference"]
                    example[arm] = {}
                    for key in KEYS:
                        e = edits[key]
                        new = checked(ax, e["positions"], arm == "within")
                        verify(ax, new, q)
                        if oracle.label(new, q) != e["label"]:
                            raise ValueError("Oracle disagrees")
                        counts["oracle"] += 1
                        same = pos == peer_positions(new, q)
                        if arm == "within" and not same:
                            raise ValueError("First peer inputs differ")
                        counts[arm+"_"+key+"_same_peer_positions"] += int(same)
                        example[arm][key] = dict(axioms=new, label=e["label"])
                examples.append(example)
        path = folder/(name+"_triplets.jsonl")
        path.write_text("".join(json.dumps(r)+"\n" for r in examples), encoding="utf-8")
        results[name] = dict(triplets=len(examples), sha256=digest(path), **counts)
    (folder/"audit.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT/"dataset")
    audit(parser.parse_args().dataset)
