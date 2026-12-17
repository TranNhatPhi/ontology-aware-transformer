"""Run a saved classifier on one instance query without starting Java."""
import json
from pathlib import Path

import torch

from .data import LABELS
from .features import VOCAB, encode
from .model import OAT, PRESETS
from .train import batch


def normalize(axioms, query, *, stable=True):
    """Keep in-vocabulary IDs. Rename other symbols within their own namespace."""
    names = {p: {} for p in "Eir"}

    def symbol(prefix, name):
        if not isinstance(name, str) or not name:
            raise ValueError(f"Expected an atomic name, got {name!r}")
        if prefix == "E" and name == "bottom":
            return name
        mapping = names[prefix]
        if name not in mapping:
            # Reserve canonical IDs before assigning any new ones.
            mapping[name] = name if name.startswith(prefix) and name in VOCAB and name[1:].isdigit() else None
        return mapping[name]

    def convert(expr):
        match expr:
            case str():
                return symbol("E", expr)
            case ["sub" | "and" | "or" as op, a, b]:
                return op, convert(a), convert(b)
            case ["not", a]:
                return "not", convert(a)
            case ["some" | "all" as op, r, a]:
                return op, symbol("r", r), convert(a)
            case ["isa", a, x]:
                return "isa", convert(a), symbol("i", x)
            case ["edge", r, x, y]:
                return "edge", symbol("r", r), symbol("i", x), symbol("i", y)
            case _:
                raise ValueError(f"Invalid expression: {expr!r}")

    def transform():
        return [convert(a) for a in axioms], (symbol("E", query[0]), symbol("i", query[1]))

    transform()
    for prefix, mapping in names.items():
        available = iter(t for t in VOCAB if t.startswith(prefix) and t[1:].isdigit()
                         and t not in mapping.values())
        for name in (sorted(mapping) if stable else mapping):
            if mapping[name] is None:
                mapping[name] = next(available, None)
                if mapping[name] is None:
                    raise ValueError(f"Too many symbols for namespace {prefix}")
    return transform()


def load_classifier(checkpoint, canonical=False):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    version = saved["version"]
    order = saved.get("order", "sequence")
    if canonical and order == "sequence":
        order = "canonical"
    model = OAT(version, order=order, readout=saved.get("readout", "cls"),
                symbols=saved.get("symbols", "id"), binding=saved.get("binding", "pre"),
                **PRESETS[saved["preset"]])
    model.load_state_dict(saved["state"])
    model.eval()
    return model, version


def prepare(axioms, query, version, order):
    axioms, query = normalize(axioms, query, stable=order != "sequence")
    return encode(axioms, query, shuffle=version == "C1", order=order)


@torch.no_grad()
def predict(file, checkpoint, canonical=False):
    obj = json.loads(Path(file).read_text(encoding="utf-8-sig"))
    model, version = load_classifier(checkpoint, canonical)
    inputs = batch([prepare(obj["axioms"], obj["query"], version, model.order)])
    scores = model(*inputs)[0].softmax(dim=-1)
    print(json.dumps({"model": version, "order": model.order, "prediction": LABELS[scores.argmax().item()],
                      "scores": dict(zip(LABELS, scores.tolist()))}, indent=2))
