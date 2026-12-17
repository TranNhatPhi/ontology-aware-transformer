"""Phase 5.2.6. Check swapped-axiom and HermiT-evidence localization vs untrained init."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean

import torch
from torch.nn import functional as F

from experiments.diagnose_attention import attention_row, span
from experiments.role_factors import ROOT as PHASE526, TRANSITIONS
from experiments.role_swaps import DATA, ROOT as PHASE525, checked, digest
from experiments.train_roles import load_training, read, rows_for
from paoat.data import LABELS, load
from paoat.features import encode
from paoat.model import OAT, PRESETS, axiom_layout, peer_weights, query_pool
from paoat.predict import load_classifier
from paoat.reasoner import Hermit, InconsistentOntology
from paoat.train import batch


def axiom_spans(ax, ids):
    """Verify exact token slices of every top-level axiom against axiom_layout."""
    position, same = axiom_layout(ids.unsqueeze(0))
    roots = torch.nonzero(position[0] == 4, as_tuple=False).flatten().tolist()
    if len(roots) != len(ax):
        raise ValueError(f"Root count {len(roots)} != axiom count {len(ax)}")
    spans = []
    for i, root in enumerate(roots):
        sl = span(ax, i)
        expected = list(range(sl.start, sl.stop))
        actual = torch.nonzero(same[0, root], as_tuple=False).flatten().tolist()
        if actual != expected:
            raise ValueError(f"Axiom {i} span mismatch: {actual} vs {expected}")
        spans.append(sl)
    return spans


@torch.inference_mode()
def trace_model(model, ids, pairs):
    """Return logits, query attention per layer/head, pooled query vector, and cross attn."""
    if model.training:
        raise ValueError("Model must be in eval mode for deterministic diagnostics")
    attn_class, attn_indiv = [], []
    last_block_out = []

    def pre_hook(block, args):
        attn_class.append(attention_row(block, *args, 2))
        attn_indiv.append(attention_row(block, *args, 3))

    def post_hook(block, args, out):
        last_block_out.append(out.detach())

    handles = [b.register_forward_pre_hook(pre_hook) for b in model.blocks]
    handles.append(model.blocks[-1].register_forward_hook(post_hook))
    try:
        logits = model(ids, pairs)
    finally:
        for h in handles:
            h.remove()

    x_final = last_block_out[0]
    if model.symbols == "bound" and model.binding_mode == "post":
        peers = peer_weights(ids, x_final.dtype)
        x_final = x_final + model.binding[-1] * torch.bmm(
            peers, F.layer_norm(x_final, (x_final.size(-1),))
        )
    layout = axiom_layout(ids) if model.order == "set" else None
    pooled = query_pool(x_final, ids, model.readout_mode, layout)
    if not torch.allclose(model.readout(pooled), logits, atol=1e-5, rtol=1e-5):
        raise ValueError("Traced pooled state diverged from model forward output")

    cross_attn = None
    if model.readout_mode == "cross":
        position, same = layout
        root = position.eq(4)
        weights = same.to(x_final.dtype) / same.sum(-1, keepdim=True).clamp_min(1)
        memory = F.layer_norm(torch.bmm(weights, x_final), (x_final.size(-1),))
        q = F.layer_norm(x_final[:, 2:4], (x_final.shape[-1],))
        mask = root.clone()
        mask[:, 0] = ~root.any(dim=1)
        scores = torch.bmm(q, memory.transpose(1, 2)) * (x_final.shape[-1] ** -0.5)
        cross_attn = scores.masked_fill(~mask[:, None], -torch.inf).softmax(-1)

    return dict(
        logits=logits,
        attn_class=torch.stack(attn_class, dim=1),  # [B, L, H, N]
        attn_indiv=torch.stack(attn_indiv, dim=1),  # [B, L, H, N]
        pooled=pooled,                               # [B, D]
        cross_attn=cross_attn,                       # [B, 2, N] or None
    )


def essential_axioms(ax, query, gold, oracle):
    """Find HermiT-essential axioms via single deletion (only meaningful for E/C)."""
    if gold == "unknown":
        return []
    ess = []
    for i in range(len(ax)):
        edited = ax[:i] + ax[i + 1:]
        try:
            y = oracle.label(edited, query)
        except InconsistentOntology:
            raise ValueError("Deleting an axiom from a consistent ontology cannot be inconsistent")
        if y != gold:
            ess.append(i)
    return ess


def build_cases(rows, sources, oracle):
    """Build triplet records with swapped axiom indices and HermiT essential evidence."""
    cases = []
    for r in rows:
        ax = sources[r["row"]]["axioms"]
        q = r["query"]
        y = r["label"]
        v = r["variants"][0]
        cf_ax = checked(ax, v["cf"]["positions"], True)
        ctrl_ax = checked(ax, v["control"]["positions"], True)
        ess_o = essential_axioms(ax, q, y, oracle)
        ess_f = essential_axioms(cf_ax, q, v["cf"]["label"], oracle)
        cf_idx = sorted({p[0] for p in v["cf"]["positions"]})
        ctrl_idx = sorted({p[0] for p in v["control"]["positions"]})
        cases.append(dict(
            row=r["row"],
            base=r["base"],
            split=r["split"],
            query=q,
            label=y,
            cf_label=v["cf"]["label"],
            transition=f"{y}->{v['cf']['label']}",
            axioms=ax,
            cf_axioms=cf_ax,
            ctrl_axioms=ctrl_ax,
            cf_indices=cf_idx,
            ctrl_indices=ctrl_idx,
            shape_matched=v["cf"]["shape"] == v["control"]["shape"],
            essential_o=ess_o,
            essential_f=ess_f,
            cf_hits_essential_o=len(set(cf_idx) & set(ess_o)),
            ctrl_hits_essential_o=len(set(ctrl_idx) & set(ess_o)),
            cf_hits_essential_f=len(set(cf_idx) & set(ess_f)),
        ))
    return cases


def encode_cases(cases, device):
    feats = []
    spans_o = []
    for c in cases:
        o_feat = encode(c["axioms"], c["query"], order="set")
        f_feat = encode(c["cf_axioms"], c["query"], order="set")
        k_feat = encode(c["ctrl_axioms"], c["query"], order="set")
        spans_o.append(axiom_spans(c["axioms"], torch.as_tensor(o_feat[0])))
        feats.extend([o_feat, f_feat, k_feat])
    ids, pairs = batch(feats)
    return ids.to(device), pairs.to(device), spans_o


def evaluate_model(model, cases, ids, pairs, spans_o):
    traced = trace_model(model, ids, pairs)
    logits = traced["logits"].view(len(cases), 3, 3)
    probs = logits.softmax(-1)
    pooled = traced["pooled"].view(len(cases), 3, -1)
    attn_c = traced["attn_class"].view(len(cases), 3, *traced["attn_class"].shape[1:])
    attn_i = traced["attn_indiv"].view(len(cases), 3, *traced["attn_indiv"].shape[1:])
    cross = (traced["cross_attn"].view(len(cases), 3, *traced["cross_attn"].shape[1:])
             if traced["cross_attn"] is not None else None)

    records = []
    for idx, (c, sp) in enumerate(zip(cases, spans_o, strict=True)):
        y_o, y_f = LABELS.index(c["label"]), LABELS.index(c["cf_label"])
        preds = logits[idx].argmax(-1).tolist()
        joint = preds[0] == y_o and preds[1] == y_f and preds[2] == y_o
        z_o, z_f, z_c = logits[idx]
        p_o, p_f, p_c = probs[idx]
        logit_gap = ((z_c[y_o] - z_c[y_f]) - (z_f[y_o] - z_f[y_f])).item()
        prob_gap = ((p_f[y_f] - p_f[y_o]) - (p_c[y_f] - p_c[y_o])).item()
        rep_f = (pooled[idx, 1] - pooled[idx, 0]).norm().item()
        rep_c = (pooled[idx, 2] - pooled[idx, 0]).norm().item()

        # Attention on O and F: [L, H, N] -> mean across heads: [L, N]
        ac_o, ai_o = attn_c[idx, 0].mean(1), attn_i[idx, 0].mean(1)
        ab_o = 0.5 * (ac_o + ai_o)
        ab_f = 0.5 * (attn_c[idx, 1].mean(1) + attn_i[idx, 1].mean(1))

        def group_mass(attn_ln, indices):
            return sum(attn_ln[:, sp[j]].sum(-1) for j in indices)  # [L]

        df_c = (group_mass(ac_o, c["cf_indices"]) - group_mass(ac_o, c["ctrl_indices"])).tolist()
        df_i = (group_mass(ai_o, c["cf_indices"]) - group_mass(ai_o, c["ctrl_indices"])).tolist()
        df_b = (group_mass(ab_o, c["cf_indices"]) - group_mass(ab_o, c["ctrl_indices"])).tolist()
        df_f = (group_mass(ab_f, c["cf_indices"]) - group_mass(ab_f, c["ctrl_indices"])).tolist()

        # Fact-matched essential vs dispensable attention on the proved side (O for E/C, F for U->E/C).
        ess_fact_delta = None
        ess_rule_delta = None
        proved_ax = c["axioms"] if c["essential_o"] else c["cf_axioms"]
        proved_ess = c["essential_o"] if c["essential_o"] else c["essential_f"]
        proved_attn = ab_o if c["essential_o"] else ab_f
        if proved_ess:
            ess_set = set(proved_ess)
            for is_fact in (True, False):
                e_idx = [j for j, a in enumerate(proved_ax) if (a[0] != "sub") == is_fact and j in ess_set]
                d_idx = [j for j, a in enumerate(proved_ax) if (a[0] != "sub") == is_fact and j not in ess_set]
                if e_idx and d_idx:
                    e_mean = (group_mass(proved_attn, e_idx) / len(e_idx)).mean().item()
                    d_mean = (group_mass(proved_attn, d_idx) / len(d_idx)).mean().item()
                    if is_fact:
                        ess_fact_delta = e_mean - d_mean
                    else:
                        ess_rule_delta = e_mean - d_mean

        cross_delta = None
        cross_delta_f = None
        cross_ess_fact_delta = None
        if cross is not None:
            # cross[idx, k]: [2, N], nonzero at axiom roots sp[j].start
            cw_o = cross[idx, 0].mean(0)  # [N]
            cw_f = cross[idx, 1].mean(0)  # [N]
            cross_delta = (
                sum(cw_o[sp[j].start].item() for j in c["cf_indices"])
                - sum(cw_o[sp[j].start].item() for j in c["ctrl_indices"])
            )
            cross_delta_f = (
                sum(cw_f[sp[j].start].item() for j in c["cf_indices"])
                - sum(cw_f[sp[j].start].item() for j in c["ctrl_indices"])
            )
            if proved_ess:
                cw_p = cw_o if c["essential_o"] else cw_f
                ess_set = set(proved_ess)
                e_idx = [j for j, a in enumerate(proved_ax) if a[0] != "sub" and j in ess_set]
                d_idx = [j for j, a in enumerate(proved_ax) if a[0] != "sub" and j not in ess_set]
                if e_idx and d_idx:
                    cross_ess_fact_delta = (
                        mean(cw_p[sp[j].start].item() for j in e_idx)
                        - mean(cw_p[sp[j].start].item() for j in d_idx)
                    )

        records.append(dict(
            row=c["row"],
            base=c["base"],
            transition=c["transition"],
            shape_matched=c["shape_matched"],
            preds=preds,
            gold=[y_o, y_f, y_o],
            joint=joint,
            cf_correct=preds[1] == y_f,
            logit_gap=logit_gap,
            prob_gap=prob_gap,
            rep_f=rep_f,
            rep_c=rep_c,
            rep_win=rep_f > rep_c + 1e-8,
            attn_delta_class=df_c,
            attn_delta_indiv=df_i,
            attn_delta_both=df_b,
            attn_delta_mean=mean(df_b),
            attn_win=mean(df_b) > 1e-8,
            attn_delta_f_mean=mean(df_f),
            attn_f_win=mean(df_f) > 1e-8,
            ess_fact_delta=ess_fact_delta,
            ess_rule_delta=ess_rule_delta,
            cross_delta=cross_delta,
            cross_win=(cross_delta > 1e-8) if cross_delta is not None else None,
            cross_delta_f=cross_delta_f,
            cross_f_win=(cross_delta_f > 1e-8) if cross_delta_f is not None else None,
            cross_ess_fact_delta=cross_ess_fact_delta,
        ))
    return records


def aggregate_records(records):
    def agg(items):
        if not items:
            return None
        ess_f = [r["ess_fact_delta"] for r in items if r["ess_fact_delta"] is not None]
        ess_r = [r["ess_rule_delta"] for r in items if r["ess_rule_delta"] is not None]
        cross_d = [r["cross_delta"] for r in items if r["cross_delta"] is not None]
        cross_df = [r["cross_delta_f"] for r in items if r["cross_delta_f"] is not None]
        cross_ef = [r["cross_ess_fact_delta"] for r in items if r["cross_ess_fact_delta"] is not None]
        return dict(
            n=len(items),
            joint=sum(r["joint"] for r in items),
            cf_correct=sum(r["cf_correct"] for r in items),
            rep_win=sum(r["rep_win"] for r in items),
            mean_rep_f=mean(r["rep_f"] for r in items),
            mean_rep_c=mean(r["rep_c"] for r in items),
            mean_logit_gap=mean(r["logit_gap"] for r in items),
            attn_win=sum(r["attn_win"] for r in items),
            mean_attn_delta=mean(r["attn_delta_mean"] for r in items),
            mean_attn_delta_l0=mean(r["attn_delta_both"][0] for r in items),
            mean_attn_delta_l1=mean(r["attn_delta_both"][1] for r in items),
            attn_f_win=sum(r["attn_f_win"] for r in items),
            mean_attn_delta_f=mean(r["attn_delta_f_mean"] for r in items),
            ess_fact_n=len(ess_f),
            ess_fact_win=sum(x > 1e-8 for x in ess_f) if ess_f else None,
            mean_ess_fact_delta=mean(ess_f) if ess_f else None,
            ess_rule_n=len(ess_r),
            ess_rule_win=sum(x > 1e-8 for x in ess_r) if ess_r else None,
            mean_ess_rule_delta=mean(ess_r) if ess_r else None,
            cross_win=sum(x > 1e-8 for x in cross_d) if cross_d else None,
            mean_cross_delta=mean(cross_d) if cross_d else None,
            cross_f_win=sum(x > 1e-8 for x in cross_df) if cross_df else None,
            mean_cross_delta_f=mean(cross_df) if cross_df else None,
            cross_ess_fact_win=sum(x > 1e-8 for x in cross_ef) if cross_ef else None,
            mean_cross_ess_fact_delta=mean(cross_ef) if cross_ef else None,
        )

    out = dict(
        all=agg(records),
        shape_matched=agg([r for r in records if r["shape_matched"]]),
        by_transition={t: agg([r for r in records if r["transition"] == t]) for t in TRANSITIONS},
    )
    return out


def run(phase525, factors_dir, out_path, device_arg=None):
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = torch.device(device_arg or ("cuda" if torch.cuda.is_available() else "cpu"))
    info, train_sources, _ = load_training(phase525 / "dataset")
    factors = read(factors_dir / "summary.json")
    if factors["fit_sha256"] != info["fit"]["sha256"]:
        raise ValueError("Mismatched fit SHA-256")

    oracle = Hermit()
    fit_cases = build_cases(factors["subset"], train_sources, oracle)
    challenge_rows = rows_for(phase525 / "dataset", "challenge", info)
    deep_sources = load(DATA)["deep-dev"]
    challenge_cases = build_cases(challenge_rows, deep_sources, oracle)

    datasets = {
        "fit16": (fit_cases, *encode_cases(fit_cases, device)),
        "challenge32": (challenge_cases, *encode_cases(challenge_cases, device)),
    }

    report = dict(
        data_sha256=info["data_sha256"],
        fit_sha256=info["fit"]["sha256"],
        challenge_sha256=info["challenge"]["sha256"],
        oracle_audit={
            name: dict(
                n=len(cases),
                shape_matched=sum(c["shape_matched"] for c in cases),
                ec_count=sum(c["label"] != "unknown" for c in cases),
                ec_cf_hits_essential=sum(c["cf_hits_essential_o"] > 0 for c in cases if c["label"] != "unknown"),
                ec_ctrl_hits_essential=sum(c["ctrl_hits_essential_o"] > 0 for c in cases if c["label"] != "unknown"),
                u_count=sum(c["label"] == "unknown" for c in cases),
                u_cf_hits_essential_in_f=sum(c["cf_hits_essential_f"] > 0 for c in cases if c["label"] == "unknown"),
            )
            for name, (cases, _, _, _) in datasets.items()
        },
        init={},
        conditions={},
    )

    # Untrained initialization baselines (pre and post) for every readout.
    for binding in ("pre", "post"):
        report["init"][binding] = {}
        for mode in factors["results"][next(iter(factors["results"]))]:
            seeds_used = [r["seed"] for r in factors["results"][next(iter(factors["results"]))][mode]]
            per_ds = defaultdict(list)
            for seed in seeds_used:
                torch.manual_seed(seed)
                model = OAT("V3", order="set", readout=mode, symbols="bound",
                            binding=binding, **PRESETS["tiny"]).to(device).eval()
                for ds_name, (cases, ids, pairs, spans_o) in datasets.items():
                    per_ds[ds_name].extend(evaluate_model(model, cases, ids, pairs, spans_o))
            report["init"][binding][mode] = {
                ds_name: aggregate_records(recs) for ds_name, recs in per_ds.items()
            }

    # Trained checkpoints from role_factors.py.
    for cname, mode_map in factors["results"].items():
        report["conditions"][cname] = {}
        for mode, runs in mode_map.items():
            per_ds = defaultdict(list)
            for r in runs:
                ckpt = Path(r["checkpoint"])
                if digest(ckpt) != r["checkpoint_sha256"]:
                    raise ValueError(f"Checksum mismatch for {ckpt}")
                model, _ = load_classifier(ckpt)
                model = model.to(device).eval()
                for ds_name, (cases, ids, pairs, spans_o) in datasets.items():
                    per_ds[ds_name].extend(evaluate_model(model, cases, ids, pairs, spans_o))
            report["conditions"][cname][mode] = {
                ds_name: aggregate_records(recs) for ds_name, recs in per_ds.items()
            }
            s = report["conditions"][cname][mode]["fit16"]["all"]
            print(f"{cname}/{mode} fit16: joint={s['joint']}/{s['n']} "
                  f"rep_win={s['rep_win']}/{s['n']} attn_win={s['attn_win']}/{s['n']} "
                  f"cross_win={s['cross_win']} ess_fact_win={s['ess_fact_win']}/{s['ess_fact_n']}",
                  flush=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase525", type=Path, default=PHASE525)
    p.add_argument("--factors", type=Path, default=PHASE526 / "factors")
    p.add_argument("--out", type=Path, default=PHASE526 / "localization.json")
    p.add_argument("--device", choices=("cpu", "cuda"))
    args = p.parse_args()
    run(args.phase525, args.factors, args.out, args.device)
