"""Ten hand-labelled checks, including both minimal pairs from PLAN.md."""

TOM = [
    ("sub", "Cat", "Mammal"),
    ("sub", "Mammal", "Animal"),
    ("sub", ("and", "Bird", "Mammal"), "bottom"),
    ("isa", "Cat", "Tom"),
]


def examples():
    for concept, label in zip(("Animal", "Bird", "Grey"),
                              ("entailed", "contradicted", "unknown")):
        yield TOM, (concept, "Tom"), label
    fact = ("isa", "A", "x")
    edge = ("edge", "r", "x", "y")
    for op, label in [("and", "unknown"), ("or", "entailed")]:
        yield [fact, ("sub", (op, "A", "B"), "C")], ("C", "x"), label
    for op, label in [("some", "unknown"), ("all", "entailed")]:
        yield [fact, edge, ("sub", "A", (op, "r", "B"))], ("B", "y"), label
    yield [fact, ("sub", "A", ("not", "B"))], ("B", "x"), "contradicted"
    yield [fact, edge, ("sub", ("some", "r", "A"), "C")], ("C", "x"), "unknown"
    yield [fact, ("isa", "B", "y"), edge,
           ("sub", ("some", "r", "B"), "C")], ("C", "x"), "entailed"


def check():
    from .reasoner import Hermit

    engine = Hermit()
    for i, (axioms, query, expected) in enumerate(examples(), 1):
        actual = engine.label(axioms, query)
        print(f"{i:2}. {query[0]}({query[1]}) -> {actual}")
        if actual != expected:
            raise AssertionError(f"Expected {expected}, received {actual}")
    print("10/10 HermiT checks passed")
