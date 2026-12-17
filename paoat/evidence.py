"""In-memory, HermiT-checked interventions for the PA-OAT smoke ontologies.

All selection is independent of classifier outputs. Use the oracle on the
complete edited ontology. No proof metadata is passed to the classifier.
"""
from dataclasses import dataclass
import random

from .reasoner import InconsistentOntology

SWAPS = {"and": "or", "or": "and", "some": "all", "all": "some"}
TESTS = ("remove", "control", "add", "operator", "rename", "replace")
SIZES = {"E": 64, "i": 16, "r": 16}


@dataclass
class Case:
    test: str
    axioms: list
    query: list
    gold: str
    edit: dict


def leaves(expr):
    if isinstance(expr, str):
        yield expr
    else:
        for child in expr:
            yield from leaves(child)


def substitute(expr, mapping):
    if isinstance(expr, str):
        return mapping.get(expr, expr)
    return [substitute(child, mapping) for child in expr]


def rename(axioms, query, seed, fix_query=False):
    """Bijective derangement of the smoke vocabulary, by namespace."""
    rng = random.Random(seed)
    mapping = {}
    for prefix, size in SIZES.items():
        names = [f"{prefix}{i}" for i in range(size)]
        if fix_query:
            names = [name for name in names if name not in query]
        rng.shuffle(names)
        mapping.update(zip(names, names[1:] + names[:1]))
    return substitute(axioms, mapping), substitute(query, mapping)


def operator_edits(tree, path=()):
    """Replace exactly one operator in a (possibly nested) concept."""
    if isinstance(tree, str):
        return
    op = tree[0]
    if op in SWAPS:
        yield [SWAPS[op], *tree[1:]], dict(path=path, before=op, after=SWAPS[op])
    for i, child in enumerate(tree[1:], 1):
        for new, edit in operator_edits(child, path + (i,)):
            yield [*tree[:i], new, *tree[i+1:]], edit


def additions(axioms, query):
    """Try restoring one missing supporting fact, never asserting q or its negation."""
    target, who = query
    seen = set()
    for i, ax in enumerate(axioms):
        if ax[0] == "isa" and isinstance(ax[1], str) and ax[1] != target:
            positions = (2,)
        elif ax[0] == "edge":
            positions = (2, 3)
        else:
            continue
        for pos in positions:
            new = list(ax)
            new[pos] = who
            if new not in axioms and tuple(new) not in seen:
                seen.add(tuple(new))
                yield new, dict(source=i, position=pos, fact=new)


def replace_rule(axioms, query, i):
    """Factor L <= R through a fresh class. Preserves the old signature."""
    used = set(leaves(axioms)) | set(query)
    fresh = next((f"E{k}" for k in range(SIZES["E"]) if f"E{k}" not in used), None)
    if fresh is None:
        return None
    op, lhs, rhs = axioms[i]
    if op != "sub":
        raise ValueError("Expected an inclusion")
    return (axioms[:i] + [["sub", lhs, fresh], ["sub", fresh, rhs]] + axioms[i+1:],
            dict(index=i, fresh=fresh))


def without(axioms, i):
    return axioms[:i] + axioms[i+1:]


def deletion_cases(ax, q, y, indices, known, engine):
    """For E/C, remove one essential rule and one essential fact if available.

    Match a same-shape control within each family. For Unknown, measure
    one label-preserving deletion only. Family is explicit even on fallback.
    """
    def shape(i):
        return ax[i][0], sum(1 for _ in leaves(ax[i]))

    groups = ("rule", "fact") if y != "unknown" else ("unknown",)
    for family in groups:
        is_fact = family == "fact"
        ordered = sorted(indices, key=lambda i: i not in known)
        essential = None
        if family != "unknown":
            for i in ordered:
                if (ax[i][0] != "sub") != is_fact:
                    continue
                edited = without(ax, i)
                gold = engine.label(edited, q)
                if gold == "unknown":
                    essential = i
                    yield Case("remove", edited, q, gold,
                               dict(index=i, kind=ax[i][0], family=family))
                    break
                if gold != y:
                    raise ValueError("Deletion reversed an entailment")
            if essential is None and is_fact:
                continue

        controls = [i for i in indices if i not in known and i != essential
                    and (family == "unknown" or (ax[i][0] != "sub") == is_fact)]
        if essential is not None:
            controls.sort(key=lambda i: (shape(i) != shape(essential), ax[i][0] != ax[essential][0]))
        for i in controls:
            edited = without(ax, i)
            if engine.label(edited, q) == y:
                match = essential is not None and shape(i) == shape(essential)
                yield Case("control", edited, q, y, dict(index=i, matched=match, family=family))
                break


def interventions(row, engine, seed=2026):
    """Return at most one case per row per test stratum, plus exclusion reasons."""
    ax, q, y = row["axioms"], row["query"], row["label"]
    if engine.label(ax, q) != y:
        raise ValueError(f"Gold label mismatch: {row['ontology_id']} {q}")
    cases, skipped = [], {}
    key = f"{seed}/{row['base_ontology_id']}"
    rng = random.Random(key + "/" + str(q))
    indices = list(range(len(ax)))
    rng.shuffle(indices)
    known = {i for proof in row.get("justifications", []) for i in proof}
    # First try a rule in the recorded proof. For the minimal pairs there
    # are no proof indices, so search the entire ontology by deletion.
    candidates = sorted(indices, key=lambda i: (i not in known, ax[i][0] != "sub"))
    cases.extend(deletion_cases(ax, q, y, indices, known, engine))
    removed = [c for c in cases if c.test == "remove"]
    essential = next((c.edit["index"] for c in removed if c.edit["family"] == "rule"), None)
    if not removed:
        skipped["remove"] = "already_unknown" if y == "unknown" else "no_single_essential_axiom"
    if not any(c.test == "control" for c in cases):
        skipped["control"] = "no_preserving_deletion_outside_known_proof"

    if y == "unknown":
        # Select one verified completion per reachable polarity. A refused
        # candidate is never relabelled Unknown after a reasoner error.
        pending = {"entailed", "contradicted"}
        options = list(additions(ax, q))
        rng.shuffle(options)
        for fact, edit in options:
            edited = ax + [fact]
            try:
                gold = engine.label(edited, q)
            except InconsistentOntology:
                continue
            if gold in pending:
                cases.append(Case("add", edited, q, gold, edit))
                pending.remove(gold)
            if not pending:
                break
        if len(pending) == 2:
            skipped["add"] = "no_indirect_single_fact_completion"
    else:
        skipped["add"] = "already_decided"

    found = set()
    for i in candidates:
        for new, info in operator_edits(ax[i]):
            edited = [*ax[:i], new, *ax[i+1:]]
            try:
                gold = engine.label(edited, q)
            except InconsistentOntology:
                continue
            change = gold != y
            if change not in found:
                cases.append(Case("operator", edited, q, gold, dict(index=i, **info)))
                found.add(change)
            if len(found) == 2:
                break
        if len(found) == 2:
            break
    if not found:
        skipped["operator"] = "no_consistent_operator_swap"

    for fixed in (False, True):
        edited, new_q = rename(ax, q, key, fixed)
        gold = engine.label(edited, new_q)
        if gold != y:
            raise ValueError("Renaming changed the logical answer")
        cases.append(Case("rename", edited, new_q, gold, dict(fix_query=fixed, seed=key)))

    # Change one symbol everywhere it occurs, leaving all others untouched.
    # A fresh symbol avoids accidentally merging distinct entities.
    used = set(leaves(ax)) | set(q)
    for prefix, original in zip(("E", "i"), q, strict=True):
        free = [f"{prefix}{i}" for i in range(SIZES[prefix]) if f"{prefix}{i}" not in used]
        if free:
            fresh = random.Random(key + "/" + original).choice(free)
            mapping = {original: fresh}
            edited, new_q = substitute(ax, mapping), substitute(q, mapping)
            if engine.label(edited, new_q) != y:
                raise ValueError("Single-symbol renaming changed the logical answer")
            cases.append(Case("rename", edited, new_q, y, dict(symbol=prefix, mapping=mapping)))

    if essential is None or ax[essential][0] != "sub":
        skipped["replace"] = "no_selected_essential_inclusion"
    else:
        result = replace_rule(ax, q, essential)
        if result is None:
            skipped["replace"] = "no_free_class_id"
        else:
            edited, info = result
            if engine.label(edited, q) != y or any(
                engine.label(without(edited, j), q) != "unknown"
                for j in (essential, essential+1)
            ):
                raise ValueError("Invalid replacement proof")
            cases.append(Case("replace", edited, q, y, info))
    return cases, skipped
