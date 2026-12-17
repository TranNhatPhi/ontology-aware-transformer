"""Report the paired swap, control and joint decisions on the same 36 deep-dev queries."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import mean

import torch

from experiments.build_rewiring import DATA, DEST, OUT, digest, materialize, overlap, slots
from experiments.compare_counterfactual import read
from experiments.compare_symbols import aggregate
from experiments.train_rewiring import ARMS, QUERY_MODES, read_parts
from paoat.data import LABELS
from paoat.features import encode
from paoat.predict import load_classifier
from paoat.train import batch


def score_triples(cases, predictions, scores):
    rows = defaultdict(dict)
    for c, (before, after), (p,q) in zip(cases,predictions,scores,strict=True):
        if c["split"] != "deep-dev":
            continue
        changed = c["label"] != c["gold"]
        if changed in rows[c["row"]]:
            raise ValueError("Duplicate intervention")
        if p.argmax().item()!=before or q.argmax().item()!=after:
            raise ValueError("Prediction replay mismatch")
        rows[c["row"]][changed] = (c,before,after,p,q)
    totals = Counter()
    records = []
    for row, variants in rows.items():
        cf,i,j,p,f = variants[True]
        ctrl,i2,k,p2,c = variants[False]
        if (i!=i2 or cf["before"]!=ctrl["before"] or cf["query"]!=ctrl["query"]
                or cf["label"]!=ctrl["label"]):
            raise ValueError("Interventions on different questions")
        g,h = LABELS.index(cf["label"]),LABELS.index(cf["gold"])
        gap = ((f[h]-f[g])-(c[h]-c[g])).item()
        totals.update(n=1, original=int(i==g), flips=int(i!=j), control_flips=int(i!=k),
                      cf_correct=int(i==g and j==h), control_correct=int(i==g and k==g),
                      joint=int(i==g and j==h and k==g), positive=int(gap>0))
        records.append(dict(row=row, base=cf["base"], gap=gap, cf_delta=(p-f).abs().max().item(),
                            control_delta=(p2-c).abs().max().item()))
    return dict(totals=totals, records=records)


def role_profile(ax, individual):
    """Counts only isa membership, edge source and edge destination occurrences."""
    return Counter((ax[i][0],j) for i,j in slots(ax) if ax[i][j] == individual)


def by_role(cases, predictions):
    strata = defaultdict(Counter)
    for c,(i,j) in zip(cases,predictions,strict=True):
        if c["split"] != "deep-dev":
            continue
        who = c["query"][1]
        same = role_profile(c["before"],who) == role_profile(c["after"],who)
        key = ("change" if c["gold"] != c["label"] else "keep") + ("_same" if same else "_diff")
        strata[key].update(n=1, flips=int(i!=j), original=int(LABELS[i]==c["label"]),
                           correct=int(LABELS[i]==c["label"] and LABELS[j]==c["gold"]))
    return strata


def class_sensitivity(cases, scores):
    """Compare the three natural queries for an identical ontology and individual."""
    groups = defaultdict(list)
    for case, (original, _) in zip(cases, scores, strict=True):
        if case["split"] == "deep-dev" and case["label"] != case["gold"]:
            groups[case["base"]].append((case,original))
    if not groups:
        raise ValueError("No held-out query triples")
    result = []
    for base, group in groups.items():
        cases_in_group, prob = zip(*group)
        first = cases_in_group[0]
        if (len(group)!=3 or len({c["query"][0] for c in cases_in_group})!=3
                or {c["label"] for c in cases_in_group}!=set(LABELS)
                or any(c["before"]!=first["before"] or c["query"][1]!=first["query"][1]
                       for c in cases_in_group)):
            raise ValueError("Expected three queries on the same individual")
        p = torch.stack(prob)
        pred = p.argmax(-1).tolist()
        correct = sum(LABELS[i]==c["label"] for i,c in zip(pred,cases_in_group,strict=True))
        result.append(dict(base=base, distinct=len(set(pred)), correct=correct,
                           spread=(p.amax(0)-p.amin(0)).max().item()))
    return result


@torch.inference_mode()
def compare(data, clean, directory, evidence, *, query_study=False):
    info, sources, parts = read_parts(data,clean,directory)
    summary = read(evidence/"summary.json")
    challenge = read(evidence/"shortcuts.json")
    if info["data_sha256"]!=summary["data_sha256"] or info["data_sha256"]!=challenge["data_sha256"]:
        raise ValueError("Mismatched data")
    cases = challenge["cases"]
    held = [dict(ontology_id=f"challenge-{i}",axioms=c["after"]) for i,c in enumerate(cases)]
    inputs = [(str(r["row"])+key,ax) for rows in parts.values() for r in rows
              for key,ax in materialize(r,sources)]
    if overlap(inputs,held)[1]:
        raise ValueError("Challenge overlaps training/selection examples")
    features = [encode(c[side],c["query"],order="set") for c in cases for side in ("before","after")]
    batches = [batch(features[i:i+16]) for i in range(0,len(features),16)]
    groups = {arm:{} for arm in (QUERY_MODES if query_study else ARMS)}
    budgets, distributions = set(), {}
    for path,r in summary["results"].items():
        ckpt = Path(path)
        m = read(ckpt.with_name("metrics.json"))
        if (digest(ckpt)!=m["checkpoint_sha256"] or digest(ckpt)!=summary["checkpoints"][path]
                or m["fit_sha256"]!=info["fit"]["sha256"] or m["val_sha256"]!=info["validation"]["sha256"]
                or m["data_sha256"]!=info["data_sha256"]):
            raise ValueError(f"Invalid checkpoint {path}")
        arm,seed = m["readout" if query_study else "arm"], m["seed"]
        if seed in groups[arm]:
            raise ValueError("Duplicate seed")
        fixed = ("arm","parameters","selection") if query_study else ("readout",)
        budgets.add(tuple(m[k] for k in ("steps","examples_per_epoch","batch_size","version",
                                         "order",*fixed,"symbols","preset")))
        hist = m["history"]
        if query_study:
            best = max(hist, key=lambda e: (e["val"]["swap"]["joint"],-e["val"]["swap"]["ce"]))
            if m["selection"] != "swap" or m["arm"] != "swap" or best["epoch"] != m["best_epoch"]:
                raise ValueError("Expected validation-only swap selection")
        counts = [v["counts"] for v in hist]
        if distributions.setdefault(seed,counts)!=counts:
            raise ValueError("Different target exposure")
        model,_ = load_classifier(path)
        if query_study and (model.readout_mode != arm or
                            sum(p.numel() for p in model.parameters()) != m["parameters"]):
            raise ValueError("Readout or parameter count mismatch")
        scores = torch.cat([model(*b).softmax(-1) for b in batches]).view(-1,2,3)
        test = score_triples(cases,challenge["results"][path]["predictions"],scores)
        if query_study:
            test["class_sensitivity"] = class_sensitivity(cases,scores)
            test["by_role"] = by_role(cases,challenge["results"][path]["predictions"])
        deep = r["deep-dev"]
        changes = aggregate([v for v in deep["strata"].values() if v["n"]==v["gold_changes"]])
        groups[arm][seed] = dict(epoch=m["best_epoch"], fit=m["fit"], val=hist[m["best_epoch"]-1]["val"],
            dev=r["dev"]["baseline"]["macro_f1"], deep=deep["baseline"]["macro_f1"],
            pairs=r["pairs"]["baseline"]["both_correct"], old_changes=changes,
            matched=deep["matched"], rename=r["all"]["tests"]["rename"], swap=test)
    if len(budgets)!=1:
        raise ValueError("Training budgets differ")
    out = {}
    for arm,runs in groups.items():
        if set(runs)!={42,43,44}:
            raise ValueError("Missing seeds")
        all_runs = list(runs.values())
        records = [s for t in all_runs for s in t["swap"]["records"]]
        totals = Counter()
        for t in all_runs:
            totals.update(t["swap"]["totals"])
        means = {k:mean(x[k] for x in records) for k in ("gap","cf_delta","control_delta")}
        means.update({k:mean(r[k] for r in all_runs) for k in ("dev","deep","pairs")})
        old = aggregate([r["old_changes"] for r in all_runs])
        rename = aggregate([r["rename"] for r in all_runs])
        out[arm] = dict(seeds=runs,means=means,totals=totals,old_changes=old,rename=rename)
        if query_study:
            strata = defaultdict(Counter)
            for run in all_runs:
                for key,counts in run["swap"]["by_role"].items():
                    strata[key].update(counts)
            out[arm]["by_role"] = strata
            classes = [q for run in all_runs for q in run["swap"]["class_sensitivity"]]
            out[arm]["class_sensitivity"] = dict(
                n=len(classes), constant=sum(q["distinct"]==1 for q in classes),
                all_correct=sum(q["correct"]==3 for q in classes),
                spread=mean(q["spread"] for q in classes))
        print(arm,totals,means,old,rename["prediction_changes"])
        print([(k,t["epoch"],t["fit"]["swap"]["joint"],t["val"]["swap"]["joint"],
                round(t["deep"]*100,2),t["swap"]["totals"]["joint"]) for k,t in runs.items()])
    return dict(dataset=info,budget=budgets.pop(),results=out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=DATA)
    p.add_argument("--clean",type=Path,default=OUT)
    p.add_argument("--dataset",type=Path,default=DEST)
    p.add_argument("--evidence",type=Path)
    p.add_argument("--query-study",action="store_true")
    args = p.parse_args()
    if args.evidence is None:
        args.evidence = Path("runs/phase524/evidence" if args.query_study else "runs/phase523/evidence")
    torch.set_num_threads(min(4,torch.get_num_threads()))
    result = compare(args.data,args.clean,args.dataset,args.evidence,query_study=args.query_study)
    (args.evidence/"comparison.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
