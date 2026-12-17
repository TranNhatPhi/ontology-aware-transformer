"""Memorize identical sources and targets with either swaps or add/delete edits."""
import argparse
import json
from pathlib import Path

import torch

from experiments.capacity import memorize_inputs, sample
from experiments.train_rewiring import DATA, DEST, OUT, QUERY_MODES, cache, read_parts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=DATA)
    p.add_argument("--clean",type=Path,default=OUT)
    p.add_argument("--dataset",type=Path,default=DEST)
    p.add_argument("--out",type=Path)
    p.add_argument("--query-study",action="store_true",help="Use identical swaps across 5 readouts")
    args = p.parse_args()
    if args.out is None:
        args.out = Path("runs/phase524/capacity" if args.query_study else "runs/phase523/capacity")
    torch.set_num_threads(min(4,torch.get_num_threads()))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    info,sources,parts = read_parts(args.data,args.clean,args.dataset)
    pool = [dict(r,variants=[dict(v,family=v["old"]["family"]) for v in r["variants"]])
            for r in parts["fit"]]
    chosen = sample(pool,n=16,seed=523)
    ids,pairs,labels,groups = cache(chosen,sources,device)
    indices = torch.tensor([g[0] for g in groups],device=device)
    if not torch.equal(labels[indices[:,0]],labels[indices[:,1]]):
        raise ValueError("Mismatched targets")
    args.out.mkdir(parents=True,exist_ok=False)
    results = dict(fit_sha256=info["fit"]["sha256"],subset=chosen)
    for arm in (QUERY_MODES if args.query_study else ("old","swap")):
        results[arm] = []
        mode = arm if args.query_study else "class"
        directory = args.out/arm
        directory.mkdir()
        idx = indices[:,0 if arm=="old" else 1].flatten()
        for seed in (42,43,44):
            result = memorize_inputs(ids[idx],pairs[idx],labels[idx],seed,directory,500,True,
                                     readout=mode)
            results[arm].append(result)
            (args.out/"summary.json").write_text(json.dumps(results,indent=2),encoding="utf-8")


if __name__ == "__main__":
    main()
