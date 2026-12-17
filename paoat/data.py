"""Controlled D1 starter data. Labels always come from the complete ontology."""
import json
import random
import time
from pathlib import Path

from .reasoner import Hermit

LABELS = ("entailed", "contradicted", "unknown")


def names(rng, prefix, count):
    values = [f"{prefix}{i}" for i in range(count)]
    rng.shuffle(values)
    return values.pop


def group(rng, depth):
    """Give each target a positive and a negative path of equal length.

    The first rule consumes two facts. Each subsequent rule adds one
    necessary axiom. No other rule can derive any intermediate concept.
    """
    concept = names(rng, "E", 64)
    person = names(rng, "i", 16)
    role = names(rng, "r", 16)
    x, y = person(), person()
    common_x, common_y = concept(), concept()
    axioms = [("isa", common_x, x), ("isa", common_y, y)]
    questions = []

    def path(end, active):
        # An inactive path replaces one supporting fact by one about a
        # fresh individual. The target remains connected to x in the graph.
        start = x if active else person()
        chain = [concept() for _ in range(depth - 3)] + [end]
        mode = rng.choice(("and", "some", "all"))
        if mode == "and":
            b = concept()
            proof = [axioms[0], ("isa", b, start),
                     ("sub", ("and", common_x, b), chain[0])]
        elif mode == "some":
            r = role()
            proof = [axioms[1], ("edge", r, start, y),
                     ("sub", ("some", r, common_y), chain[0])]
        else:
            r = role()
            proof = [axioms[1], ("edge", r, y, start),
                     ("sub", common_y, ("all", r, chain[0]))]
        for lhs, rhs in zip(chain, chain[1:]):
            if rng.random() < 0.5:
                lhs = ("or", lhs, concept())
            proof.append(("sub", lhs, rhs))
        axioms.extend(proof[1:])
        return proof

    for expected in LABELS:
        target = concept()
        positive = path(target, expected == "entailed")
        negative = path(("not", target), expected == "contradicted")
        proof = negative if expected == "contradicted" else positive
        questions.append(((target, x), expected, proof))

    # A common superclass joins x and y even when only one mode is sampled.
    hub = concept()
    axioms.extend([("sub", common_x, hub), ("sub", common_y, hub)])
    rng.shuffle(axioms)
    rng.shuffle(questions)
    return axioms, questions


def minimal_pair(rng, kind):
    concept = names(rng, "E", 64)
    person = names(rng, "i", 16)
    a, b, c, x, y = concept(), concept(), concept(), person(), person()
    r = names(rng, "r", 16)()
    noise = [("sub", concept(), concept()) for _ in range(8)]
    noise.append(("isa", a, x))
    if kind == "boolean":
        variants = [("sub", (op, a, b), c) for op in ("and", "or")]
        query = (c, x)
    else:
        noise.append(("edge", r, x, y))
        variants = [("sub", a, (op, r, b)) for op in ("some", "all")]
        query = (b, y)
    rng.shuffle(noise)
    position = rng.randrange(len(noise) + 1)
    for ax, expected in zip(variants, ("unknown", "entailed")):
        yield noise[:position] + [ax] + noise[position:], query, expected


def record(engine, base, split, axioms, query, expected, depth=None, proof=None):
    label = engine.label(axioms, query)
    if label != expected:
        raise RuntimeError(f"{base}: expected {expected}, HermiT returned {label}")
    pair = split == "pairs"
    proven = label != "unknown" and proof is not None
    return dict(base_ontology_id=base, ontology_id=f"{base}-{label}" if pair else base,
                split=split, source="synthetic", axioms=axioms, query=query, label=label,
                depth=depth if proven else None, reference_depth=depth,
                justifications=[[axioms.index(ax) for ax in proof]] if proven else [],
                pair_id=base if pair else None)


def generate(path, groups=48, seed=42):
    if groups < 6:
        raise ValueError("Use at least 6 training groups")
    rng = random.Random(seed)
    engine = Hermit()
    held_out = max(6, groups // 4)
    start = time.perf_counter()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    count = 0
    with temp.open("w", encoding="utf-8") as stream:
        def write(row):
            nonlocal count
            stream.write(json.dumps(row) + "\n")
            count += 1

        for split, n, depths in [("train", groups, (3, 4)), ("dev", held_out, (3, 4)),
                                 ("deep-dev", held_out, (5, 6, 7))]:
            for i in range(n):
                depth = depths[i % len(depths)]
                axioms, questions = group(rng, depth)
                for query, expected, proof in questions:
                    write(record(engine, f"{seed}-{split}-{i}", split, axioms,
                                 query, expected, depth, proof))
            print(f"{split}: {3*n} queries", flush=True)
        for i in range(held_out):
            kind = ("boolean", "restriction")[i % 2]
            for axioms, query, expected in minimal_pair(rng, kind):
                write(record(engine, f"{seed}-{kind}-{i}", "pairs", axioms, query, expected))
    temp.replace(path)
    print(f"{count} queries, {count/(time.perf_counter()-start):.1f} queries/s -> {path}")


def load(path):
    splits, owners = {}, {}
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            split = row["split"]
            key = tuple(sorted(json.dumps(ax) for ax in row["axioms"]))
            for ident in (row["base_ontology_id"], row["ontology_id"], key):
                if owners.setdefault(ident, split) != split:
                    raise ValueError(f"Ontology crosses splits: {row['ontology_id']}")
            splits.setdefault(split, []).append(row)
    return splits
