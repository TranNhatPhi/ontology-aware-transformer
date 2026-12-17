"""Change only the queried individual on deep-dev, matching its frequency in the axioms."""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path
from statistics import mean

import torch

from experiments.build_rewiring import DATA, digest, slots
from experiments.compare_counterfactual import read
from paoat.data import LABELS, load
from paoat.features import encode
from paoat.predict import load_classifier
from paoat.reasoner import Hermit
from paoat.train import batch


def alternatives(row, oracle):
    """Generate every frequency-matched pair with distinct oracle labels."""
    ax = row["axioms"]
    cls,original = row["query"]
    roles = defaultdict(list)
    for i,j in slots(ax):
        roles[ax[i][j]].append((ax[i][0],j))
    labels = {x:oracle.label(ax,[cls,x]) for x in sorted(roles)}
    if labels[original] != row["label"]:
        raise ValueError("Bad source label")
    for a,b in combinations(labels,2):
        if labels[a] == labels[b] or len(roles[a]) != len(roles[b]):
            continue
        yield dict(queries=[[cls,a],[cls,b]], gold=[labels[a],labels[b]],
                   frequency=len(roles[a]),same_roles=Counter(roles[a])==Counter(roles[b]))


def summarize(cases, predictions, scores):
    counts = Counter()
    gaps = []
    for c, (x,y), (p,q) in zip(cases,predictions,scores,strict=True):
        a,b = map(LABELS.index,c["gold"])
        counts["n"] += 1
        counts["different"] += int(x!=y)
        counts["correct"] += int(x==a and y==b)
        gaps.append(float((p[a]-p[b])-(q[a]-q[b])))
    return dict(counts, mean_margin=mean(gaps) if gaps else None)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=DATA)
    parser.add_argument("--evidence",type=Path,default=Path("runs/phase524/evidence"))
    args = parser.parse_args()
    torch.set_num_threads(min(4,torch.get_num_threads()))
    src = read(args.evidence/"summary.json")
    if digest(args.data)!=src["data_sha256"]:
        raise ValueError("Data mismatch")
    oracle = Hermit()
    rows = load(args.data)["deep-dev"]
    cases = [dict(row=i,base=r["base_ontology_id"],**v) for i,r in enumerate(rows)
             for v in alternatives(r,oracle)]
    if not cases:
        raise ValueError("No frequency-matched questions")
    encodings = [encode(rows[c["row"]]["axioms"],q,order="set") for c in cases for q in c["queries"]]
    batches = [batch(encodings[i:i+16]) for i in range(0,len(encodings),16)]
    mask = [i for i,c in enumerate(cases) if c["same_roles"]]
    print(len(cases), "matched pairs from", len({c["row"] for c in cases}), "rows,",
          len(mask), "with identical roles", flush=True)
    results = {}
    for path,expected in src["checkpoints"].items():
        if digest(Path(path))!=expected:
            raise ValueError("Checkpoint changed")
        model,_ = load_classifier(path)
        scores = torch.cat([model(*data).softmax(-1) for data in batches]).view(-1,2,3)
        pred = scores.argmax(-1).tolist()
        all_pairs = summarize(cases,pred,scores)
        strict = summarize([cases[i] for i in mask],[pred[i] for i in mask],scores[mask])
        results[path] = dict(all_pairs=all_pairs,matched_roles=strict,predictions=pred,scores=scores.tolist())
        print(Path(path).parent.name,all_pairs,strict)
    report = dict(data_sha256=digest(args.data),labels=LABELS,cases=cases,results=results)
    (args.evidence/"query_contrasts.json").write_text(json.dumps(report,indent=2),encoding="utf-8")


if __name__ == "__main__":
    main()
