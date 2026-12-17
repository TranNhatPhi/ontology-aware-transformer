"""Reproducible top-level permutation audit, CPU, no new datasets or training."""
import argparse
import hashlib
import json
import random
from pathlib import Path

import torch

from paoat.data import load
from paoat.predict import load_classifier, prepare
from paoat.train import batch, metrics


def permute(axioms, trial, seed, group):
    if trial == 0:
        return axioms
    if trial == 1:
        return axioms[::-1]
    result = list(axioms)
    random.Random(f"{seed}/{trial}/{group}").shuffle(result)
    return result


@torch.inference_mode()
def probabilities(models, rows, trial, seed):
    """Share identical preprocessing between seeds, keep each inference independent."""
    scores = {name: [] for name in models}
    for start in range(0, len(rows), 16):
        chunk = rows[start:start + 16]
        variants = [(permute(r['axioms'], trial, seed, r['base_ontology_id']), r['query'])
                    for r in chunk]
        cache = {}
        for name, (model, version) in models.items():
            key = (model.order, version == 'C1')
            if key not in cache:
                cache[key] = batch([prepare(ax, q, version, model.order) for ax, q in variants])
            scores[name].append(model(*cache[key]).softmax(-1))
    return {name: torch.cat(parts) for name, parts in scores.items()}


def audit(models, splits, seed, shuffles):
    report = {key: {} for key in models}
    for split, rows in splits.items():
        ref = probabilities(models, rows, 0, seed)
        changed = {key: torch.zeros(len(rows), dtype=torch.bool) for key in models}
        for name, probs in ref.items():
            report[name][split] = dict(n=len(rows), original=metrics(rows, probs.argmax(1).tolist()),
                                       flips=[], max_delta=0.0)
        for trial in range(1, shuffles + 2):
            variant = probabilities(models, rows, trial, seed)
            for name, probs in variant.items():
                stat = report[name][split]
                flips = ref[name].argmax(1) != probs.argmax(1)
                changed[name] |= flips
                stat['flips'].append(int(flips.sum()))
                stat['max_delta'] = max(stat['max_delta'], float((ref[name] - probs).abs().max()))
        for name in models:
            report[name][split]['any_flip'] = int(changed[name].sum())
        if split == 'deep-dev':
            # Inference ablation only, not a question-only trained baseline.
            hidden = probabilities(models, [dict(r, axioms=[]) for r in rows], 0, seed)
            for name, probs in hidden.items():
                pred = probs.argmax(1)
                report[name][split]['without_axioms'] = metrics(rows, pred.tolist())
                report[name][split]['same_without_axioms'] = int((pred == ref[name].argmax(1)).sum())
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('checkpoints', nargs='+', type=Path)
    parser.add_argument('--data', type=Path, default=Path('data/generated/smoke.jsonl'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--shuffles', type=int, default=5)
    parser.add_argument('--seed', type=int, default=2026)
    args = parser.parse_args()
    if args.shuffles < 0:
        parser.error('shuffles must be nonnegative')
    torch.set_num_threads(min(4, torch.get_num_threads()))
    models = {}
    digests = {}
    for ckpt in args.checkpoints:
        key = ckpt.as_posix()
        digests[key] = hashlib.sha256(ckpt.read_bytes()).hexdigest()
        models[key] = load_classifier(ckpt)
        if models[key][0].order == 'sequence':
            models[key + '+sorted'] = load_classifier(ckpt, canonical=True)
    splits = load(args.data)
    report = audit(models, splits, args.seed, args.shuffles)
    for name, stats in report.items():
        reverse = sum(s['flips'][0] for s in stats.values())
        any_flip = sum(s['any_flip'] for s in stats.values())
        delta = max(s['max_delta'] for s in stats.values())
        score = stats['deep-dev']['original']['macro_f1']
        print(f'{name}: reverse={reverse} any={any_flip} delta={delta:.3g} deep-F1={score:.5f}')
    args.out.parent.mkdir(exist_ok=True, parents=True)
    obj = dict(data_sha256=hashlib.sha256(args.data.read_bytes()).hexdigest(),
               checkpoint_sha256=digests, seed=args.seed, shuffles=args.shuffles,
               device='cpu', torch_version=str(torch.__version__),
               trials=['reverse'] + [f'shuffle-{i+1}' for i in range(args.shuffles)],
               results=report)
    args.out.write_text(json.dumps(obj, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
