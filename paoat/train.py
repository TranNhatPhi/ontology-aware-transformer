"""Train on train, select on dev, evaluate once on the two diagnostic sets."""
import hashlib
import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .data import LABELS, load
from .features import encode
from .model import OAT, PRESETS


def batch(features):
    n = max(len(ids) for ids, _ in features)
    ids = torch.zeros((len(features), n), dtype=torch.long)
    pairs = torch.zeros((len(features), 4, n, n), dtype=torch.int16)
    for i, (tokens, values) in enumerate(features):
        length = len(tokens)
        ids[i, :length] = torch.from_numpy(tokens)
        pairs[i, :, :length, :length] = torch.from_numpy(values)
    return ids, pairs


def loader(rows, batch_size, shuffle, control, order="sequence"):
    @lru_cache(maxsize=256)
    def features(i):
        row = rows[i]
        return encode(row["axioms"], row["query"], shuffle=control, order=order)

    def collate(indices):
        ids, pairs = batch([features(i) for i in indices])
        targets = torch.tensor([LABELS.index(rows[i]["label"]) for i in indices])
        return ids, pairs, targets

    return DataLoader(range(len(rows)), batch_size=batch_size, shuffle=shuffle,
                      collate_fn=collate)


def metrics(rows, predictions):
    truth = [LABELS.index(row["label"]) for row in rows]
    cm = [[0] * 3 for _ in LABELS]
    pairs = defaultdict(list)
    for row, y, pred in zip(rows, truth, predictions, strict=True):
        cm[y][pred] += 1
        if row.get("pair_id") is not None:
            pairs[row["pair_id"]].append(y == pred)
    if pairs:
        if any(len(p) != 2 for p in pairs.values()):
            raise ValueError("Every minimal pair requires exactly two answers")
        return {"both_correct": sum(map(all, pairs.values())) / len(pairs), "n_pairs": len(pairs)}
    f1 = {}
    for i, label in enumerate(LABELS):
        denom = sum(cm[i]) + sum(row[i] for row in cm)
        f1[label] = 2 * cm[i][i] / denom if denom else 0.0
    return {"macro_f1": sum(f1.values()) / 3, "f1": f1, "confusion": cm, "n": len(rows)}


@torch.no_grad()
def evaluate(model, device, rows, batches):
    model.eval()
    predictions = []
    for ids, pairs, _ in batches:
        logits = model(ids.to(device), pairs.to(device))
        predictions.extend(logits.argmax(dim=1).tolist())
    return metrics(rows, predictions), predictions


def train(data, out, versions, preset, epochs, batch_size, seed, device,
          order="canonical", readout="cls", symbols="id"):
    if epochs < 1:
        raise ValueError("epochs must be positive")
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    splits = load(data)
    checksum = hashlib.sha256(Path(data).read_bytes()).hexdigest()
    print("Device:", torch.cuda.get_device_name(device) if device.type == "cuda" else device,
          flush=True)
    for version in versions:
        torch.manual_seed(seed)
        batches = {name: loader(rows, batch_size, name == "train", version == "C1", order)
                   for name, rows in splits.items()}
        suffix = "" if order == "sequence" else f"-{order}"
        if readout != "cls":
            suffix += f"-{readout}"
        if symbols != "id":
            suffix += f"-{symbols}"
        folder = Path(out) / f"{version}-{preset}-{seed}{suffix}"
        folder.mkdir(parents=True, exist_ok=True)
        model = OAT(version, order=order, readout=readout, symbols=symbols,
                    **PRESETS[preset]).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.0005)
        best, history = -1, []
        checkpoint = folder / "best.pt"
        torch.manual_seed(seed)  # align data order even with extra bias parameters
        for epoch in range(1, epochs + 1):
            model.train()
            loss_sum = 0.0
            for ids, pairs, target in batches["train"]:
                optimizer.zero_grad(set_to_none=True)
                logits = model(ids.to(device), pairs.to(device))
                loss = torch.nn.functional.cross_entropy(logits, target.to(device))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
                loss_sum += loss.item() * len(target)
            dev, _ = evaluate(model, device, splits["dev"], batches["dev"])
            mean_loss = loss_sum / len(splits["train"])
            history.append(dict(epoch=epoch, loss=mean_loss, dev=dev))
            print(f"{version} epoch {epoch} loss={mean_loss:.4f} dev-F1={dev['macro_f1']:.4f}",
                  flush=True)
            if dev["macro_f1"] > best:
                best = dev["macro_f1"]
                torch.save(dict(version=version, preset=preset, seed=seed, epoch=epoch,
                                order=order, readout=readout, symbols=symbols,
                                state=model.state_dict()), checkpoint)

        saved = torch.load(checkpoint, map_location=device, weights_only=True)
        model.load_state_dict(saved["state"])
        report = dict(version=version, preset=preset, seed=seed, batch_size=batch_size,
                      order=order, readout=readout, symbols=symbols,
                      data_sha256=checksum, device=str(device), labels=LABELS,
                      parameters=sum(p.numel() for p in model.parameters()),
                      best_epoch=saved["epoch"], history=history)
        with (folder / "predictions.jsonl").open("w", encoding="utf-8") as stream:
            for name in ("dev", "deep-dev", "pairs"):
                rows = splits[name]
                report[name], predictions = evaluate(model, device, rows, batches[name])
                for row, pred in zip(rows, predictions, strict=True):
                    obj = {k: row[k] for k in ("ontology_id", "query", "label", "split", "pair_id")}
                    stream.write(json.dumps(dict(obj, prediction=LABELS[pred])) + "\n")
        (folder / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(version, "deep-dev", report["deep-dev"]["macro_f1"], "pairs",
              report["pairs"]["both_correct"], flush=True)
