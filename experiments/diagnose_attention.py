"""Compare query attention with same-shape HermiT deletion tests and initialization."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean

import torch

from experiments.build_counterfactual import digest, signature
from experiments.capacity import counts
from experiments.train_counterfactual import DATA, OUT, read_clean, prepare
from paoat.data import LABELS
from paoat.evidence import leaves
from paoat.features import encode
from paoat.model import OAT, PRESETS
from paoat.predict import load_classifier
from paoat.train import batch


def attention_row(block, x, bias, index):
    """Reconstruct one row of softmax(Q Kᵀ / sqrt(d) + bias) before dropout."""
    b,n,d = x.shape
    qkv = block.qkv(block.norm1(x)).reshape(b,n,3,block.heads,d // block.heads)
    q,k,_ = qkv.permute(2,0,3,1,4).unbind()
    dots = (q[:,:,index,None] @ k.transpose(-2,-1)) / (k.size(-1)**0.5)
    mask = bias if bias.size(-2) == 1 else bias[:,:,index:index+1]
    return (dots + mask).softmax(-1).squeeze(-2)


@torch.inference_mode()
def capture(model, inputs):
    if model.training:
        raise ValueError("Disable dropout before attention diagnostics")
    layers = []
    def save(block, args):
        indices = (2, 3) if model.readout_index is None else (model.readout_index,)
        layers.append(torch.stack([attention_row(block, *args, i) for i in indices]).mean(0))
    handles = [b.register_forward_pre_hook(save) for b in model.blocks]
    try:
        logits = model(*inputs)
    finally:
        for h in handles:
            h.remove()
    return logits, torch.stack(layers,dim=1)


def matched(path, checkpoint):
    selected = defaultdict(dict)
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            r = json.loads(line)
            if (r["checkpoint"] == checkpoint and r["split"] == "deep-dev"
                    and r["test"] in ("remove", "control")):
                selected[r["row"], r["edit"]["family"]][r["test"]] = r
    return [(i,f,p["remove"]["edit"]["index"],p["control"]["edit"]["index"])
            for (i,f),p in selected.items() if "remove" in p and "control" in p
            and p["control"]["edit"]["matched"]]


def span(ax, i):
    start = 4 + sum(sum(1 for _ in leaves(t)) for t in ax[:i])
    return slice(start, start+signature(ax[i])[1])


def deletion_inputs(rows, cases):
    features = []
    for i, family, a, b in cases:
        ax, q = rows[i]["axioms"], rows[i]["query"]
        if signature(ax[a]) != signature(ax[b]):
            raise ValueError("Unmatched control")
        for j in (a,b):
            features.append(encode(ax[:j]+ax[j+1:],q,order="set"))
    return [batch(features[k:k+16]) for k in range(0,len(features),16)]


def summarize(records):
    result = {}
    for family in ("rule","fact","all"):
        data = [r for r in records if family == "all" or r["family"] == family]
        if not data:
            continue
        result[family] = dict(n=len(data), attention_win=sum(r["delta"] > 1e-8 for r in data),
            ties=sum(abs(r["delta"]) <= 1e-8 for r in data),
            mean_delta=mean(r["delta"] for r in data),
            score_win=sum(r["score_gap"] > 0 for r in data),
            both_positive=sum(r["score_gap"] > 0 and r["delta"] > 1e-8 for r in data),
            joint=sum(r["joint"] for r in data))
    return result


@torch.inference_mode()
def evaluate_model(model, rows, cases, base, deleted, training):
    logits, attention = capture(model, base)
    scores = torch.cat([model(*x).softmax(-1) for x in deleted]).view(-1,2,3)
    records = []
    for j,(i,family,a,b) in enumerate(cases):
        ax = rows[i]["axioms"]
        y = LABELS.index(rows[i]["label"])
        cf, ctrl = scores[j]
        mass = [attention[i,:,:,span(ax,k)].sum(-1) for k in (a,b)]
        delta = mass[0]-mass[1]
        records.append(dict(row=i, family=family, essential=a, control=b,
            delta=delta.mean().item(), by_layer_head=delta.tolist(),
            score_gap=(ctrl[y]-cf[y]).item(),
            joint=(logits[i].argmax().item()==y==ctrl.argmax().item() and
                   cf.argmax().item()==LABELS.index("unknown"))))
    ids,pairs,labels,groups = training
    train_logits = torch.cat([model(ids[k:k+16],pairs[k:k+16]) for k in range(0,len(ids),16)])
    idx = torch.tensor([trio for group in groups for trio in group])
    return dict(records=records, scores=summarize(records),
                fit=counts(train_logits[idx].flatten(0,1), labels[idx].flatten()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--dataset", type=Path, default=OUT)
    p.add_argument("--evidence", type=Path, default=Path("runs/phase522/evidence"))
    args = p.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    manifest, splits, clean = read_clean(args.data,args.dataset)
    report = json.loads((args.evidence / "summary.json").read_text(encoding="utf-8"))
    if report["data_sha256"] != manifest["data_sha256"]:
        raise ValueError("Data mismatch")
    training = prepare(clean,splits["train"],"cpu")
    rows = splits["deep-dev"]
    base = batch([encode(r["axioms"],r["query"],order="set") for r in rows])
    cases = matched(args.evidence / "decisions.jsonl",next(iter(report["checkpoints"])))
    deleted = deletion_inputs(rows,cases)
    stats = {}
    for seed in (42,43,44):
        torch.manual_seed(seed)
        model = OAT("V3", order="set", readout="class", symbols="bound", **PRESETS["tiny"]).eval()
        stats[f"init-{seed}"] = evaluate_model(model,rows,cases,base,deleted,training)
    for path,sha in report["checkpoints"].items():
        if digest(Path(path)) != sha:
            raise ValueError("Changed checkpoint")
        model, _ = load_classifier(path)
        evaluation = evaluate_model(model,rows,cases,base,deleted,training)
        recorded = report["results"][path]["deep-dev"]["matched"]
        if (evaluation["scores"]["all"]["joint"] != recorded["all_three_correct"] or
                evaluation["scores"]["all"]["n"] != recorded["n"]):
            raise ValueError("Mismatched decisions")
        stats[Path(path).parent.name] = evaluation
    totals = {}
    for arm in sorted({name.split("-")[0] for name in stats}):
        runs = [v for k,v in stats.items() if k.startswith(arm+"-")]
        totals[arm] = summarize([r for run in runs for r in run["records"]])
        print(arm, "train triplets", [v["fit"]["triplets"] for v in runs],
              "wins", [totals[arm][k]["attention_win"] for k in ("rule","fact")], totals[arm]["all"])
    out = dict(data_sha256=manifest["data_sha256"], train_sha256=manifest["train_sha256"],
               totals=totals, results=stats)
    (args.evidence/"attention.json").write_text(json.dumps(out,indent=2),encoding="utf-8")


if __name__ == "__main__":
    main()
