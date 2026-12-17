"""Encode prefix trees. No labels, proof paths or ontology IDs are inputs."""
import hashlib
import json
import numpy as np

OPS = ("sub", "isa", "edge", "and", "or", "not", "some", "all")
TOKENS = ("PAD", "CLS", "query", "bottom", *OPS,
          *(f"E{i}" for i in range(64)), *(f"i{i}" for i in range(16)),
          *(f"r{i}" for i in range(16)))
VOCAB = {name: i for i, name in enumerate(TOKENS)}
# Pair codes: graph (padding/no symbol, distances 0..4, far, unreachable),
# relation (none, same, directed sub/isa/edge + reverse), ordered token types,
# and syntax (outside axiom or ordered roles + lowest common operator).
SIZES = (8, 11, 16, 1 + 6 * 6 * len(OPS))
ROOT_IDS = tuple(VOCAB[key] for key in ("sub", "isa", "edge"))
ORDERS = ("sequence", "canonical", "set")
NODE, LEFT, RIGHT, ROLE, FILLER, INDIVIDUAL = range(6)

def axiom_key(ax):
    """Canonicalize only the order of top-level axioms, never their arguments."""
    return json.dumps(ax, ensure_ascii=False, separators=(",", ":"))


def merge_direction(old, new):
    # In well-typed ALC each name pair has a single relation family.
    # Codes 8, 9, 10 record BOTH directions of sub, isa, edge respectively.
    if old is None or old == new:
        return new
    return 8 + (new - 2) // 2


def kind(token):
    if token == "bottom" or token.startswith("E"):
        return 1
    if token.startswith("i") and token != "isa":
        return 2
    if token.startswith("r"):
        return 3
    return 0


def encode(axioms, query, shuffle=False, *, order="sequence"):
    if order not in ORDERS:
        raise ValueError(f"Unsupported order: {order}")
    if order == "canonical":
        axioms = sorted(axioms, key=axiom_key)
    words = ["CLS", "query", *query]
    roles = [NODE, NODE, RIGHT, INDIVIDUAL]
    nodes, edges, links = [], set(), {}

    def visit(tree, role):
        start = len(words)
        roles.append(role)
        if isinstance(tree, str):
            words.append(tree)
            return [tree]
        op, *args = tree
        words.append(op)
        child_roles = {"sub": (LEFT, RIGHT), "isa": (LEFT, INDIVIDUAL),
                       "edge": (ROLE, INDIVIDUAL, INDIVIDUAL),
                       "some": (ROLE, FILLER), "all": (ROLE, FILLER)}
        children = [visit(arg, child_role) for arg, child_role in
                    zip(args, child_roles.get(op, [role]*len(args)), strict=True)]
        # Children are recorded first, so a smaller subtree wins for the LCA.
        nodes.append((start, len(words), OPS.index(op)))
        if op in ("sub", "isa", "edge"):
            code = {"sub": 2, "isa": 4, "edge": 6}[op]
            for a in children[-2]:
                for b in children[-1]:
                    links[a, b] = merge_direction(links.get((a, b)), code)
                    links[b, a] = merge_direction(links.get((b, a)), code + 1)
        return sum(children, [])

    spans = []
    for ax in axioms:
        start = len(words)
        symbols = visit(ax, NODE)
        spans.append(range(start, len(words)))
        edges.update((a, b) for a in symbols for b in symbols if a != b)

    n = len(words)
    ids = np.array([VOCAB[w] for w in words], dtype=np.int64)
    types = np.array([kind(w) for w in words])
    pairs = np.zeros((4, n, n), dtype=np.int16)
    pairs[2] = types[:, None] * 4 + types[None, :]
    positions = np.flatnonzero(types)
    symbols = sorted(set(words[i] for i in positions))
    index = {s: i for i, s in enumerate(symbols)}
    m = len(symbols)
    distance = np.full((m, m), 1000, dtype=np.int16)
    relation = np.zeros_like(distance)
    for a, b in edges:
        distance[index[a], index[b]] = 1
    for (a, b), code in links.items():
        relation[index[a], index[b]] = code
    np.fill_diagonal(distance, 0)
    np.fill_diagonal(relation, 1)
    for k in range(m):
        np.minimum(distance, distance[:, k, None] + distance[None, k, :], out=distance)
    lookup = np.ix_(*([np.array([index[words[i]] for i in positions])] * 2))
    slot = np.ix_(positions, positions)
    pairs[0][slot] = np.where(distance == 1000, 7, np.minimum(distance+1, 6))[lookup]
    pairs[1][slot] = relation[lookup]

    for start, stop, op in reversed(nodes):
        r = np.asarray(roles[start:stop])
        pairs[3, start:stop, start:stop] = 1 + (op*6 + r[:, None])*6 + r[None, :]
    if shuffle:
        # Shuffle complete codes (including cross-axiom zeros) once per ontology.
        # For a set, sample C1 in canonical coordinates, then undo the
        # coordinate change on both axes. The model still sees unsorted tokens.
        permutation = list(range(len(axioms)))
        if order == "set":
            permutation.sort(key=lambda i: axiom_key(axioms[i]))
        canonical = [axioms[i] for i in permutation]
        digest = hashlib.sha256(json.dumps(canonical).encode()).digest()
        rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
        if order == "set":
            ids_sorted = list(range(4)) + [j for i in permutation for j in spans[i]]
            slot = np.ix_(ids_sorted, ids_sorted)
            shuffled = pairs[3][slot].copy(order="C")
            rng.shuffle(shuffled.reshape(-1))
            pairs[3][slot] = shuffled
        else:
            rng.shuffle(pairs[3].reshape(-1))
    return ids, pairs
