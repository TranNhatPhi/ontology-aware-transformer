"""Phase 5. Diagnose evidence dependence on the existing smoke file, without training."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import torch

from paoat.data import LABELS, load
from paoat.evidence import TESTS, interventions
from paoat.predict import load_classifier, prepare
from paoat.reasoner import Hermit
from paoat.train import batch, metrics

DEFAULTS = [Path(f"runs/invariance/V3-tiny-{s}-canonical-class/best.pt") for s in (42,43,44)]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stratum(test, gold, after, edit):
    if test in ("remove", "control"):
        return test + "_" + edit["family"]
    if test == "operator":
        return "operator_change" if gold != after else "operator_keep"
    if test == "rename":
        if "symbol" in edit:
            return "rename_class" if edit["symbol"] == "E" else "rename_individual"
        return "rename_context" if edit["fix_query"] else "rename_all"
    if test == "add":
        return "add_" + after
    return test


def classify(model, inputs):
    logits = model(*inputs)
    if not torch.isfinite(logits).all():
        raise ValueError("Nonfinite logits")
    return logits.softmax(-1).tolist()


def decision(scores):
    return LABELS[max(range(len(scores)), key=scores.__getitem__)]


def measure(records):
    n = len(records)
    correct = sum(r["before"] == r["gold"] for r in records)
    after_correct = sum(r["after"] == r["new_gold"] for r in records)
    joint = sum(r["before"] == r["gold"] and r["after"] == r["new_gold"] for r in records)
    changed = sum(r["before"] != r["after"] for r in records)
    return dict(n=n, source_rows=len({(r["split"],r["row"]) for r in records}),
                groups=len({r["base"] for r in records}),
                original_correct=correct, edited_correct=after_correct, both_correct=joint,
                pair_accuracy=joint/n, given_original_correct=joint/correct if correct else None,
                gold_changes=sum(r["gold"] != r["new_gold"] for r in records),
                prediction_changes=changed, flip_rate=changed/n,
                mean_abs_max_score_change=sum(max(abs(a-b) for a,b in zip(r["scores"],r["new_scores"]))
                                              for r in records)/n)


def matched_controls(records):
    # A stricter within-query test. Identical query, one essential and
    # one dispensable deletion with matching root type and token count.
    lookup = defaultdict(dict)
    for r in records:
        if r["test"] in ("remove", "control"):
            lookup[r["split"],r["row"],r["edit"]["family"]][r["test"]] = r
    valid = [(v["remove"],v["control"]) for v in lookup.values()
             if "remove" in v and "control" in v and v["control"]["edit"]["matched"]]
    correct = sum(rem["before"] == rem["gold"] and rem["after"] == rem["new_gold"]
                  and ctrl["after"] == ctrl["new_gold"] for rem,ctrl in valid)
    # Positive gap means selective attenuation of the original class score.
    gaps = [ctrl["new_scores"][LABELS.index(rem["gold"])] -
            rem["new_scores"][LABELS.index(rem["gold"])] for rem,ctrl in valid]
    return dict(n=len(valid), all_three_correct=correct,
                original_correct=sum(r["before"] == r["gold"] for r,_ in valid),
                essential_flips=sum(r["before"] != r["after"] for r,_ in valid),
                control_flips=sum(r["before"] != r["after"] for _,r in valid),
                gap_positive=sum(g > 0 for g in gaps),
                mean_score_gap=sum(gaps)/len(gaps) if gaps else None)


def summarize(records):
    by_test = defaultdict(list)
    by_stratum = defaultdict(list)
    transitions = defaultdict(list)
    for r in records:
        by_test[r["test"]].append(r)
        by_stratum[r["stratum"]].append(r)
        transitions[f'{r["test"]}/{r["gold"]}->{r["new_gold"]}'].append(r)
    return dict(tests={k:measure(v) for k,v in by_test.items()},
                strata={k:measure(v) for k,v in by_stratum.items()},
                transitions={k:measure(v) for k,v in transitions.items()},
                matched=matched_controls(records),
                matched_by_family={k:matched_controls([r for r in records if r["edit"].get("family")==k])
                                   for k in ("rule", "fact")})


@torch.inference_mode()
def evaluate_split(rows, models, engine, seed):
    skipped = defaultdict(Counter)
    entries = {name: [] for name in models}
    for start in range(0, len(rows), 8):
        batch_rows = []
        for i, row in enumerate(rows[start:start+8], start):
            cases, reasons = interventions(row, engine, seed)
            assert {item.test for item in cases} | set(reasons) == set(TESTS)
            for key, reason in reasons.items():
                skipped[key][reason] += 1
            batch_rows.append((i,row,cases))
        variants = []
        indices = []
        for i, row, cases in batch_rows:
            original = len(variants)
            variants.append((row["axioms"],row["query"]))
            for item in cases:
                indices.append((original,len(variants),i,row,item))
                variants.append((item.axioms,item.query))
        for (version,order), group in models_by_mode(models).items():
            probs = {name: [] for name in group}
            for j in range(0,len(variants),16):
                inputs = batch([prepare(a,q,version,order) for a,q in variants[j:j+16]])
                for name, model in group.items():
                    probs[name].extend(classify(model, inputs))
            for orig, idx, i, row, case in indices:
                for name, scores in probs.items():
                    p, q = scores[orig], scores[idx]
                    entries[name].append(dict(
                        row=i, split=row["split"], base=row["base_ontology_id"],
                        ontology=row["ontology_id"], query=row["query"], new_query=case.query,
                        depth=row["reference_depth"], test=case.test, edit=case.edit,
                        stratum=stratum(case.test,row["label"],case.gold,case.edit),
                        gold=row["label"], new_gold=case.gold, before=decision(p),
                        after=decision(q), scores=p, new_scores=q))
    return entries, dict(skipped)


def models_by_mode(models):
    groups = defaultdict(dict)
    for name,(model,version) in models.items():
        groups[version,model.order][name] = model
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="*", type=Path, default=DEFAULTS)
    parser.add_argument("--data", type=Path, default=Path("data/generated/smoke.jsonl"))
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out", type=Path, default=Path("runs/evidence_phase5"))
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    models = {p.as_posix():load_classifier(p) for p in args.checkpoints}
    engine = Hermit()
    splits = load(args.data)
    report = dict(data_sha256=sha(args.data), seed=args.seed, labels=LABELS,
                  torch_version=str(torch.__version__), device="cpu", splits={},
                  checkpoints={p.as_posix():sha(p) for p in args.checkpoints}, results={})
    args.out.mkdir(parents=True,exist_ok=True)
    all_records = {name:[] for name in models}
    for split,rows in splits.items():
        entries, excluded = evaluate_split(rows,models,engine,args.seed)
        n = len(next(iter(entries.values())))
        report["splits"][split] = dict(rows=len(rows), verified_edits=n, skipped=excluded)
        for name, records in entries.items():
            all_records[name].extend(records)
        print(f"{split}: {len(rows)} originals, {n} verified edits per checkpoint",flush=True)
    with (args.out/"decisions.jsonl").open("w",encoding="utf-8") as out:
        for name, records in all_records.items():
            for r in records:
                out.write(json.dumps(dict(checkpoint=name,**r))+"\n")
            result = {}
            for split,rows in splits.items():
                part = [r for r in records if r["split"]==split]
                result[split] = summarize(part)
                originals = {r["row"]:LABELS.index(r["before"]) for r in part}
                result[split]["baseline"] = metrics(rows,[originals[i] for i in range(len(rows))])
            result["all"] = summarize(records)
            report["results"][name] = result
            print(name, result["deep-dev"]["matched"],flush=True)
    (args.out/"summary.json").write_text(json.dumps(report,indent=2),encoding="utf-8")


if __name__ == "__main__":
    main()
