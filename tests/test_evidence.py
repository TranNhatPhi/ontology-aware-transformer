from experiments.evidence_dependency import measure, matched_controls
from paoat.evidence import rename, operator_edits, replace_rule


def test_rename_respects_namespaces_and_fixed_query():
    ax = [["edge","r1","i1","i2"], ["isa","E1","i2"], ["sub","E1","bottom"]]
    q = ["E1","i1"]
    original, query = rename(ax, q, "seed", True)
    assert query == q and original[0][2] == "i1" and original[1][1] == "E1"
    assert original[0][3] == original[1][2] != "i2"
    assert original[2][2] == "bottom"
    other, new_q = rename(ax, q, "seed")
    assert new_q[0] != q[0] and new_q[1] != q[1]
    assert new_q == [other[1][1], other[0][2]]
    assert rename(ax, q, "seed") == (other, new_q)


def test_nested_edit_paths_and_fresh_class():
    ax = ["sub",["and","E1","E2"],["some","r0",["not",["or","E1","E3"]]]]
    edits = list(operator_edits(ax))
    assert [e["path"] for _,e in edits] == [(1,), (2,), (2,2,1)]
    assert edits[-1][0][2][2][1][0] == "and" and ax[2][2][1][0] == "or"
    replacement, meta = replace_rule([ax], ["E0","i1"], 0)
    assert meta["fresh"] == "E4"
    assert replacement[0][2] == replacement[1][1] == "E4"


def test_stats_count_edits_separately_from_source_rows_and_random_flips():
    def record(split, test, family):
        return dict(row=0, split=split, base=split, test=test, edit=dict(family=family, matched=True),
                    before="entailed", after="contradicted" if test=="remove" else "entailed",
                    gold="entailed", new_gold="unknown" if test=="remove" else "entailed",
                    scores=[.6,.2,.2], new_scores=[.3,.5,.2] if test=="remove" else [.6,.2,.2])
    rows = [record(s,t,f) for s in ("train","dev") for t in ("remove","control")
            for f in ("rule","fact")]
    stats = measure(rows)
    assert stats["n"] == 8 and stats["source_rows"] == 2
    assert stats["prediction_changes"] == 4 and stats["both_correct"] == 4
    assert matched_controls(rows)["n"] == 4
    assert matched_controls(rows)["all_three_correct"] == 0
    assert measure([dict(rows[0],before="unknown")])["given_original_correct"] is None
