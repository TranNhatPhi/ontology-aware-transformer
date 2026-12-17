import json
import random
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from multiprocessing import get_context

import pytest

from paoat.data import LABELS, group, load, minimal_pair
from paoat.examples import examples
from paoat.evidence import interventions
from paoat.reasoner import Hermit, InconsistentOntology


@lru_cache(maxsize=1)
def _engine():
    return Hermit()


def _label(axioms, query):
    return _engine().label(axioms, query)


@pytest.fixture(scope="module")
def engine():
    # Isolate the JVM's Windows exception handling from pytest's faulthandler.
    # Keep one worker so all logic tests still share the same JVM.
    with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as pool:
        class Worker:
            def label(self, axioms, query):
                return pool.submit(_label, axioms, query).result(timeout=60)

        yield Worker()


@pytest.mark.parametrize("axioms, query, expected", list(examples()))
def test_handwritten(engine, axioms, query, expected):
    assert engine.label(axioms, query) == expected


def test_reject_inconsistent(engine):
    with pytest.raises(InconsistentOntology):
        engine.label([("isa", "A", "x"), ("isa", ("not", "A"), "x")], ("B", "x"))
    assert engine.label([("isa", "A", "x")], ("A", "x")) == "entailed"


@pytest.mark.parametrize("depth", range(3, 8))
def test_necessary_axioms(engine, depth):
    axioms, questions = group(random.Random(depth), depth)
    assert 10 <= len(axioms) <= 40
    assert {q[1] for q in questions} == set(LABELS)
    for query, expected, proof in questions:
        assert engine.label(axioms, query) == expected
        assert len(proof) == depth
        # The two polarities must occur for every target, even for Unknown.
        def leaves(expr):
            if isinstance(expr, str):
                return [expr]
            return [token for item in expr for token in leaves(item)]

        tokens = leaves(axioms)
        assert tokens.count(query[0]) == 2
        assert sum(a == "not" and b == query[0]
                   for a, b in zip(tokens, tokens[1:])) == 1
        if expected == "unknown":
            # Restoring the original fact should activate the positive path.
            fact = proof[1]
            original = tuple(query[1] if arg.startswith("i") and arg != proof[0][2]
                             and arg != "isa" else arg for arg in fact)
            assert engine.label(axioms + [original], query) == "entailed"
        if expected != "unknown":
            assert engine.label(proof, query) == expected
            for ax in proof:
                assert engine.label([a for a in axioms if a != ax], query) == "unknown"


@pytest.mark.parametrize("kind", ["boolean", "restriction"])
def test_minimal_pair(engine, kind):
    a, b = minimal_pair(random.Random(4), kind)
    assert a[1] == b[1]
    assert sum(i != j for i, j in zip(a[0], b[0], strict=True)) == 1
    for axioms, query, label in (a, b):
        assert engine.label(axioms, query) == label


def test_reject_cross_split(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text("".join(json.dumps(dict(base_ontology_id="a", ontology_id=split,
                                           split=split, axioms=[["isa", split, "x"]]))
                            + "\n" for split in ["train", "dev"]))
    with pytest.raises(ValueError, match="crosses splits"):
        load(path)


def test_verified_interventions(engine):
    row = dict(ontology_id="unit", base_ontology_id="u", label="entailed",
               axioms=[["isa", "E0", "i0"], ["sub", ["or", "E0", "E1"], "E2"],
                       ["sub", ["or", "E3", "E4"], "E5"]],
               query=["E2", "i0"], justifications=[[0, 1]])
    snapshot = json.dumps(row)
    cases, skipped = interventions(row, engine)
    assert json.dumps(row) == snapshot
    assert skipped == {"add": "already_decided"}
    assert {c.gold for c in cases if c.test == "operator"} == {"unknown", "entailed"}
    assert [c.edit["index"] for c in cases if c.test == "remove"] == [1, 0]
    assert [c.edit["matched"] for c in cases if c.test == "control"] == [True]
    replacement = next(c for c in cases if c.test == "replace")
    assert replacement.gold == row["label"]
    assert replacement.edit["fresh"] == "E6"
    assert all(engine.label(c.axioms, c.query) == c.gold for c in cases)


def test_alternative_proof_keeps_answer(engine):
    row = dict(ontology_id="unit", base_ontology_id="u", label="entailed",
               axioms=[["isa","E0","i0"], ["sub","E0","E2"],
                       ["isa","E1","i0"], ["sub","E1","E2"]],
               query=["E2","i0"], justifications=[[0,1]])
    cases, skipped = interventions(row, engine)
    assert skipped["remove"] == "no_single_essential_axiom"
    assert not any(c.test in ("replace", "remove") for c in cases)


def test_addition_restores_either_sign_without_asserting_query(engine):
    row = dict(ontology_id="unit", base_ontology_id="u", label="unknown",
               axioms=[["isa","E0","i1"], ["sub","E0","E2"],
                       ["isa","E1","i2"], ["sub","E1",["not","E2"]]],
               query=["E2","i0"])
    cases, skipped = interventions(row, engine)
    additions = [c for c in cases if c.test == "add"]
    assert {c.gold for c in additions} == {"entailed", "contradicted"}
    assert all(c.axioms[-1][1] != "E2" for c in additions)
    assert skipped["remove"] == "already_unknown"
    with pytest.raises(ValueError, match="Gold label mismatch"):
        interventions(dict(row, label="contradicted"), engine)
