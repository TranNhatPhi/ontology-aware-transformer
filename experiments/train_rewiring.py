"""Matched 5.2.3 experiment, with an internal ontology-disjoint validation split."""
import argparse
import json
from pathlib import Path
import random

import torch
from torch.nn import functional as F

from experiments.build_rewiring import DATA, DEST, OUT, allocate, apply_edit, digest, swap
from experiments.train_counterfactual import BATCH, objective, read_clean
from paoat.data import LABELS
from paoat.features import encode
from paoat.model import OAT, PRESETS, READOUTS
from paoat.train import batch

ARMS = ("old", "swap", "mixed")
QUERY_MODES = tuple(mode for mode in READOUTS if mode != "cls")
MODELS = Path("runs/phase523/models")


def read_parts(data, clean, directory):
    manifest, splits, rows = read_clean(data,clean)
    info = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    for key in ("data_sha256", "train_sha256"):
        if manifest[key] != info[key]:
            raise ValueError("Mismatched source")
    parts = {}
    for name, expected in allocate(rows).items():
        path = directory / (name+".jsonl")
        if digest(path) != info[name]["sha256"]:
            raise ValueError("Modified interventions")
        parts[name] = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        for new, old in zip(parts[name],expected,strict=True):
            if any(new[k]!=old[k] for k in ("row","split","base","label","query")):
                raise ValueError("Changed training membership")
            for v,ref in zip(new["variants"],old["variants"],strict=True):
                if v["old"] != ref or any(v[k]["label"]!=ref[k]["label"] for k in ("cf","control")):
                    raise ValueError("Mismatched target")
    return info,splits["train"],parts


def cache(rows, sources, device, *, reference_swap=False):
    features, labels, groups = [],[],[]
    def append(ax,q,y):
        features.append(encode(ax,q,order="set"))
        labels.append(LABELS.index(y))
        return len(features)-1

    for r in rows:
        ax, q = sources[r["row"]]["axioms"], r["query"]
        orig = append(ax,q,r["label"])
        variants = []
        for v in r["variants"]:
            old, new = [orig], [orig]
            for k in ("cf","control"):
                y = v[k]["label"]
                baseline = (swap(ax,v["reference"][k]["positions"]) if reference_swap
                            else apply_edit(ax,v["old"][k]))
                old.append(append(baseline,q,y))
                new.append(append(swap(ax,v[k]["positions"]),q,y))
            variants.append((old,new))
        groups.append(variants)
    ids,pairs = batch(features)
    return ids.to(device),pairs.to(device),torch.tensor(labels,device=device),groups


def schedule(groups, seed, epoch, arm):
    if arm not in ARMS:
        raise ValueError("Unknown condition")
    chosen = []
    for i,group in enumerate(groups):
        version = (i + seed + epoch - 1) % len(group)
        # Alternate within each variant, not just each row, to avoid tying
        # swap vs old to a particular target polarity or deletion family.
        alternate = ((epoch-1)//len(group) + i + seed) % 2
        which = int(arm == "swap" or (arm == "mixed" and alternate == 1))
        chosen.append(group[version][which])
    random.Random(f"{seed}/{epoch}").shuffle(chosen)
    return chosen


@torch.inference_mode()
def evaluate(model, inputs):
    model.eval()
    ids,pairs,labels,groups = inputs
    logits = torch.cat([model(ids[i:i+48],pairs[i:i+48]) for i in range(0,len(ids),48)])
    report = {}
    for j,name in enumerate(("old","swap")):
        idx = torch.tensor([v[j] for group in groups for v in group],device=ids.device)
        z, y = logits[idx],labels[idx]
        ok = z.argmax(-1) == y
        report[name] = dict(n=len(idx), correct=ok.sum().item(), joint=ok.all(1).sum().item(),
                            ce=F.cross_entropy(z.flatten(0,1),y.flatten()).item())
    return report


def fit(arm,seed,device,train,val,info,out,epochs,*,query_mode=None):
    folder = out / f"{query_mode or arm}-{seed}"
    folder.mkdir(parents=True,exist_ok=False)
    checkpoint = folder / "best.pt"
    torch.manual_seed(seed)
    spec = dict(version="V3",order="set",readout=query_mode or "class",symbols="bound")
    model = OAT(**spec,**PRESETS["tiny"]).to(device)
    opt = torch.optim.AdamW(model.parameters(),lr=0.0005)
    ids,pairs,labels,groups = train
    best, steps, history = None,0,[]
    for epoch in range(1,epochs+1):
        index = torch.tensor(schedule(groups,seed,epoch,arm),device=device)
        counts = labels[index].flatten().bincount(minlength=3)
        if counts.min().item()==0:
            raise ValueError("Empty class")
        weights = counts.sum() / (3*counts.float())
        model.train()
        total = 0.
        for idx in index.split(BATCH):
            flat = idx.flatten()
            opt.zero_grad(set_to_none=True)
            logits = model(ids[flat],pairs[flat]).reshape(-1,3,3)
            loss = objective(logits,labels[idx],weights,True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            total += loss.item()*len(idx)
            steps += 1
        score = evaluate(model,val)
        history.append(dict(epoch=epoch, loss=total/len(groups), counts=counts.tolist(), val=score))
        if query_mode:
            # 5.2.4 isolates the swap task. Old edits do not select checkpoints.
            key = (score["swap"]["joint"], -score["swap"]["ce"])
        else:
            key = (sum(r["joint"] for r in score.values()), -sum(r["ce"] for r in score.values()))
        if best is None or key > best:
            best = key
            torch.save(dict(**spec, preset="tiny",arm=arm,seed=seed,epoch=epoch,
                            fit_sha256=info["fit"]["sha256"],state=model.state_dict()),checkpoint)
    saved = torch.load(checkpoint,map_location=device,weights_only=True)
    model.load_state_dict(saved["state"])
    stats = dict(**spec, preset="tiny", arm=arm,seed=seed,best_epoch=saved["epoch"],
                 selection="swap" if query_mode else "both",
                 parameters=sum(p.numel() for p in model.parameters()),
                 device=str(device),steps=steps,batch_size=BATCH,examples_per_epoch=len(groups)*3,
                 data_sha256=info["data_sha256"], fit_sha256=info["fit"]["sha256"],
                 val_sha256=info["validation"]["sha256"],checkpoint_sha256=digest(checkpoint),
                 fit=evaluate(model,train), history=history)
    (folder/"metrics.json").write_text(json.dumps(stats,indent=2),encoding="utf-8")
    print(query_mode or arm,seed,steps,saved["epoch"],best,stats["fit"]["swap"]["joint"],flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=DATA)
    p.add_argument("--clean",type=Path,default=OUT)
    p.add_argument("--dataset",type=Path,default=DEST)
    p.add_argument("--out",type=Path,default=MODELS)
    p.add_argument("--epochs",type=int,default=20)
    p.add_argument("--query-study",action="store_true",
                   help="Run 5.2.4, varying only the readout on swap examples")
    p.add_argument("--device",choices=("cpu","cuda"))
    args = p.parse_args()
    if args.epochs < 1:
        p.error("Require positive epochs")
    if args.query_study and args.out == MODELS:
        args.out = Path("runs/phase524/models")
    torch.set_num_threads(min(torch.get_num_threads(),4))
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    info,sources,parts = read_parts(args.data,args.clean,args.dataset)
    train = cache(parts["fit"],sources,device)
    val = cache(parts["validation"],sources,device)
    for seed in (42,43,44):
        if args.query_study:
            for mode in QUERY_MODES:
                fit("swap",seed,device,train,val,info,args.out,args.epochs,query_mode=mode)
        else:
            for arm in ARMS:
                fit(arm,seed,device,train,val,info,args.out,args.epochs)
