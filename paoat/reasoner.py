"""Translate a small prefix ALC syntax to OWL API. Reuse one JVM per process."""
from pathlib import Path
from urllib.parse import quote


class InconsistentOntology(ValueError):
    pass


class Hermit:
    def __init__(self):
        import jdk4py
        import jpype
        import owlready2

        if not jpype.isJVMStarted():
            jar = Path(owlready2.__file__).parent / "hermit" / "HermiT.jar"
            home = Path(jdk4py.JAVA_HOME)
            lib = next(p for p in home.rglob("*jvm.*")
                       if p.name in ("jvm.dll", "libjvm.so", "libjvm.dylib"))
            jpype.startJVM(str(lib), "-Xmx1g", classpath=[str(jar)])
        cls = jpype.JClass
        self.iri = cls("org.semanticweb.owlapi.model.IRI")
        self.manager = cls("org.semanticweb.owlapi.apibinding.OWLManager").createOWLOntologyManager()
        self.df = self.manager.getOWLDataFactory()
        self.factory = cls("org.semanticweb.HermiT.Reasoner$ReasonerFactory")()
        self.set_type = cls("java.util.HashSet")

    def _name(self, kind, name):
        if not isinstance(name, str) or not name:
            raise ValueError(f"Expected a name, got {name!r}")
        return self.iri.create(f"urn:paoat:{kind}:{quote(name, safe='')}")

    def _individual(self, name):
        return self.df.getOWLNamedIndividual(self._name("i", name))

    def _relation(self, name):
        return self.df.getOWLObjectProperty(self._name("r", name))

    def _concept(self, expr):
        df = self.df
        match expr:
            case "bottom":
                return df.getOWLNothing()
            case str():
                return df.getOWLClass(self._name("c", expr))
            case ["not", child]:
                return df.getOWLObjectComplementOf(self._concept(child))
            case ["and" | "or" as op, a, b]:
                children = self.set_type()
                children.add(self._concept(a))
                children.add(self._concept(b))
                combine = df.getOWLObjectIntersectionOf if op == "and" else df.getOWLObjectUnionOf
                return combine(children)
            case ["some" | "all" as op, role, filler]:
                restrict = df.getOWLObjectSomeValuesFrom if op == "some" else df.getOWLObjectAllValuesFrom
                return restrict(self._relation(role), self._concept(filler))
            case _:
                raise ValueError(f"Bad concept {expr!r}")

    def _axiom(self, ax):
        match ax:
            case ["sub", lhs, rhs]:
                return self.df.getOWLSubClassOfAxiom(self._concept(lhs), self._concept(rhs))
            case ["isa", concept, who]:
                return self.df.getOWLClassAssertionAxiom(self._concept(concept), self._individual(who))
            case ["edge", role, x, y]:
                return self.df.getOWLObjectPropertyAssertionAxiom(
                    self._relation(role), self._individual(x), self._individual(y))
            case _:
                raise ValueError(f"Bad axiom {ax!r}")

    def _consistent(self, ont):
        reasoner = self.factory.createReasoner(ont)
        try:
            return bool(reasoner.isConsistent())
        finally:
            reasoner.dispose()

    def label(self, axioms, query):
        concept, who = query
        manager = self.manager
        ont = manager.createOntology()
        try:
            for ax in axioms:
                manager.addAxiom(ont, self._axiom(ax))
            if not self._consistent(ont):
                raise InconsistentOntology("The original ontology is inconsistent")

            def possible(expr):
                assertion = self._axiom(("isa", expr, who))
                if ont.containsAxiom(assertion):
                    return True
                manager.addAxiom(ont, assertion)
                try:
                    return self._consistent(ont)
                finally:
                    manager.removeAxiom(ont, assertion)

            positive, negative = possible(concept), possible(("not", concept))
            if not positive and not negative:
                raise RuntimeError("Incompatible HermiT results")
            if not negative:
                return "entailed"
            return "unknown" if positive else "contradicted"
        finally:
            manager.removeOntology(ont)
