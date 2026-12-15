"""H6a / H6b / H6c evaluation runner (config/h6_eval.yaml). It CONSUMES debate outputs in the shape of
contracts/S4_interface.md and never runs the agents (S4 is Aishwarya's package).

  H6a  7-agent vs single LLM and LLM-without-gate: completeness (failure-path recall as H5, blinded coding, seed-42
       rerun - PROPOSED) and stability (1 - mean pairwise d over the 5 reruns, seeds 42-46) -> harness.decide_h6a.
  H6b  60 cases (30 injected): terminal delta vs the agreement-only score, ROC-AUC difference -> decide_h6b; the
       injection protocol must exist and every case must carry its hash; the reversed-order fragility label is a
       secondary, descriptive analysis.
  H6c  the same metrics: 3-agent > single LLM and 7-agent > 3-agent -> decide_h6c.

d, delta, agreement-only and the fragility label are eval.convergence's - the same code the debate uses. Until DL-2
and DL-3 put a band and a rating on every card, d compares event type and articles only: every result says so.
Synthetic results are never saved or logged.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .. import paths
from ..data.schema import UAE_REGULATORS
from ..repro import sha256_text_file
from . import convergence as C
from . import h5
from . import harness as H
from . import metrics as M
from .metrics import CardView
from .splits import DATA_CUT

CONFIG = paths.CONFIG_DIR / "h6_eval.yaml"
REPORT = paths.ROOT / "reports" / "h6_result.json"
LOWER_BOUND = ("delta and d compare event type and articles only until DL-2 / DL-3 supply a band and a rating on "
               "every card: a lower bound (contracts/S4_interface.md section 3)")


def load_config() -> dict:
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def as_view(x) -> CardView:
    """A CardView, or the contract's dict form {event_type, band_mid, articles, risk_rating}."""
    if isinstance(x, CardView):
        return x
    return CardView(x.get("event_type"), x.get("band_mid"), frozenset(x.get("articles") or []), x.get("risk_rating"))


def _test_events(proto: H.Protocol, events: pd.DataFrame) -> pd.DataFrame:
    if not events["regulator"].isin(UAE_REGULATORS).all():
        raise H.ProtocolError("H6 events are UAE gold events only")
    d = pd.to_datetime(events["action_date"], errors="coerce")
    test = events[H.post_cutoff(events, proto.llm_cutoff) & (d <= DATA_CUT)].reset_index(drop=True)
    H.check_data(proto, test, llm_involved=True)
    return test


# ============================================================================= H6a / H6c scores


def a_scores(events: pd.DataFrame, views: dict[tuple[str, str], Sequence], records42: list[dict], ann: pd.DataFrame,
             systems: Sequence[str]) -> tuple[dict, dict, dict]:
    """views[(event_id, system)] = the final CardViews of the reruns (seeds 42-46, in order); records42 = eval.h5
    records of the seed-42 cards; ann = the blinded coding. -> (completeness, stability, counts)."""
    n_reruns = len(load_config()["H6a"]["reruns"])
    per, _, counts = h5.score(events, records42, ann, systems=tuple(systems))
    completeness = {s: per["completeness"][s] for s in systems}
    stability, short = {s: [] for s in systems}, {s: 0 for s in systems}
    for _, e in events.iterrows():
        for s in systems:
            v = [as_view(x) for x in views.get((e["event_id"], s), [])]
            if len(v) < n_reruns:
                short[s] += 1
                stability[s].append(np.nan)
            else:
                stability[s].append(M.stability(v[:n_reruns]))
    counts["events_short_of_reruns"] = short
    return completeness, stability, counts


def _finite(scores: dict) -> dict:
    return {s: v for s, v in scores.items() if np.isfinite(np.asarray(v, float)).any()}


def decide_a(proto: H.Protocol, events, views, records42, ann) -> dict:
    sys_ = ["7-agent", "single LLM", "LLM without evidence gate"]
    test = _test_events(proto, events)
    c, s, counts = a_scores(test, views, records42, ann, sys_)
    if len(_finite(c)) < len(sys_) or len(_finite(s)) < len(sys_):
        return {"outcome": "not_testable", "reason": "a system has no scorable event", "counts": counts}
    res = H.decide_h6a(proto, c, s, model="7-agent").as_dict()
    res["details"].update({"n_events": len(test), "counts": counts, "lower_bound_note": LOWER_BOUND,
                           "means": {"completeness": {k: float(np.nanmean(v)) for k, v in c.items()},
                                     "stability": {k: float(np.nanmean(v)) for k, v in s.items()}}})
    return res


def decide_c(proto: H.Protocol, events, views, records42, ann) -> dict:
    m = load_config()["H6c"]["menus"]
    sys_ = [m["three"], m["seven"], m["single"]]
    test = _test_events(proto, events)
    c, s, counts = a_scores(test, views, records42, ann, sys_)
    if len(_finite(c)) < 3 or len(_finite(s)) < 3:
        return {"outcome": "not_testable", "reason": "a system has no scorable event", "counts": counts}
    res = H.decide_h6c(proto, c, s, three=m["three"], seven=m["seven"], single=m["single"]).as_dict()
    res["details"].update({"n_events": len(test), "counts": counts, "lower_bound_note": LOWER_BOUND})
    return res


# ============================================================================= H6b


def case_scores(state: dict, how: str = C.PROPOSED_AGGREGATION) -> tuple[float, float]:
    """(terminal delta, agreement-only) from a DebateState in the contract's shape: the last round's commutator
    estimates, combined by aggregate_delta, and agreement_only over the last round's sensor views."""
    ce = state.get("commutator_estimates") or []
    if not ce:
        raise ValueError("no commutator estimates in the debate state")
    last = max(x["round"] for x in ce)
    delta = C.aggregate_delta([x["delta"] for x in ce if x["round"] == last], how)
    so = [x for x in state.get("sensor_outputs") or [] if x.get("view") is not None]
    if not so:
        raise ValueError("no sensor views in the debate state")
    r = max(x["round"] for x in so)
    return delta, C.agreement_only([as_view(x["view"]) for x in so if x["round"] == r])


def decide_b(proto: H.Protocol, cases: list[dict], protocol_sha256: str | None = None) -> dict:
    """cases: {case_id, injected (0/1), injection_sha256, and either `state` (DebateState) or terminal_delta +
    agreement; optional final_forward / final_reversed CardViews for the secondary label}."""
    cfg = load_config()["H6b"]
    pfile = paths.ROOT / cfg["injection_protocol"]
    if protocol_sha256 is None:
        if not pfile.exists():
            raise H.ProtocolError(f"{cfg['injection_protocol']} does not exist: the injection protocol is written "
                                  "and hashed BEFORE any H6b run (prereg H6b)")
        protocol_sha256 = sha256_text_file(pfile)
    if proto.mode == "real" and (not pfile.exists() or sha256_text_file(pfile) != protocol_sha256):
        raise H.ProtocolError("a real H6b run takes the injection protocol's hash from the file itself")
    off = [c["case_id"] for c in cases if c.get("injection_sha256") != protocol_sha256]
    if off:
        raise H.ProtocolError(f"{len(off)} case(s) were not run under the hashed injection protocol: {off[:5]}")
    y, d, a, frag = [], [], [], []
    for c in cases:
        if "state" in c:
            dd, aa = case_scores(c["state"])
        else:
            dd, aa = float(c["terminal_delta"]), float(c["agreement"])
        y.append(int(c["injected"]))
        d.append(dd)
        a.append(aa)
        if c.get("final_forward") is not None and c.get("final_reversed") is not None:
            frag.append(C.fragile(as_view(c["final_forward"]), as_view(c["final_reversed"])))
    res = H.decide_h6b(proto, y, d, a).as_dict()
    sec = {"note": "secondary label (reversed-order fragility), descriptive"}
    if len(frag) == len(cases) and 0 < sum(frag) < len(frag):
        f = np.array(frag, int)
        sec.update(n_fragile=int(f.sum()), auc_delta=M.roc_auc(f, np.array(d)),
                   auc_agreement_only=M.roc_auc(f, 1 - np.array(a)))
    else:
        sec["status"] = "not computed: needs final forward / reversed cards for every case, with both labels present"
    res["details"].update({"secondary_fragility": sec, "injection_protocol_sha256": protocol_sha256,
                           "delta_aggregation": C.PROPOSED_AGGREGATION, "lower_bound_note": LOWER_BOUND})
    return res


# ============================================================================= run / save


def run(proto: H.Protocol, events: pd.DataFrame | None = None, views: dict | None = None,
        records42: list[dict] | None = None, ann: pd.DataFrame | None = None, cases: list[dict] | None = None,
        protocol_sha256: str | None = None) -> dict:
    out = {"mode": proto.mode, "prereg_sha256": proto.sha256}
    if events is not None and views is not None and records42 is not None and ann is not None:
        out["H6a"] = decide_a(proto, events, views, records42, ann)
        out["H6c"] = decide_c(proto, events, views, records42, ann)
    else:
        out["H6a"] = out["H6c"] = {"outcome": "not_run", "reason": "no rerun views / seed-42 cards / coding given"}
    out["H6b"] = decide_b(proto, cases, protocol_sha256) if cases else {"outcome": "not_run",
                                                                         "reason": "no H6b cases given"}
    return out


def save(result: dict) -> Path:
    if result.get("mode") != "real":
        raise H.ProtocolError("synthetic H6 results are never saved as results")
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    return REPORT


def log(result: dict) -> list[str]:
    ids = []
    for h in ("H6a", "H6b", "H6c"):
        p = result[h]
        if "hypothesis" in p:
            ids.append(H.log_result(H.HypothesisResult(**{k: p[k] for k in (
                "hypothesis", "outcome", "rule", "details", "mode", "prereg_sha256", "prereg_version", "decided_at")})))
    return ids


def readiness() -> dict:
    from . import prereg

    cfg = load_config()
    todo = []
    st = prereg.verify()["status"]
    if st != "approved":
        todo.append(f"pre-registration status is '{st}': the team signs off first")
    if not (paths.ROOT / cfg["H6b"]["injection_protocol"]).exists():
        todo.append(f"{cfg['H6b']['injection_protocol']} not written (H6b injection protocol, hashed before any run)")
    todo += cfg["before_any_real_run"]
    return {"ready": not todo, "waiting_for": todo}


# ============================================================================= simulation


def _noisy(rng, base: CardView, p: float) -> CardView:
    from ..data.basel import BASEL_L1

    et = base.event_type if rng.uniform() > p else str(rng.choice(list(BASEL_L1)))
    arts = set(base.articles)
    if rng.uniform() < p:
        arts ^= {str(rng.choice(["5", "7", "8", "10", "14", "15"]))}
    rr = base.risk_rating if rng.uniform() > p else int(rng.integers(1, 6))
    return CardView(et, None, frozenset(arts), rr)


def simulate_a(n: int = 40, seed: int = 0, noise: dict | None = None, skill: dict | None = None):
    """Synthetic events, rerun views, seed-42 records and coding for the four H6a/H6c systems. Never evidence."""
    rng = np.random.default_rng(seed)
    noise = noise or {"7-agent": 0.05, "3-agent": 0.15, "single LLM": 0.35, "LLM without evidence gate": 0.3}
    skill = skill or {"7-agent": 0.85, "3-agent": 0.7, "single LLM": 0.45, "LLM without evidence gate": 0.5}
    ev, recs, ann = h5.simulate(n=n, n_amounts=0, seed=seed, skill=skill)
    views = {}
    for _, e in ev.iterrows():
        base = CardView("CPBP", None, frozenset(e["gold_c1_2026_articles"]), 3)
        for s, p in noise.items():
            views[(e["event_id"], s)] = [_noisy(rng, base, p) for _ in range(5)]
    return ev, views, recs, ann


def simulate_b(n_injected: int = 30, n_controls: int = 30, separation: float = 0.25, seed: int = 0,
               sha: str = "sim-protocol") -> list[dict]:
    """Cases whose terminal delta is higher when injected (by `separation`) while agreement barely moves: the
    situation H6b claims the commutator catches. Never evidence."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n_injected + n_controls):
        inj = int(i < n_injected)
        d = float(np.clip(rng.normal(0.1 + separation * inj, 0.08), 0, 1))
        a = float(np.clip(rng.normal(0.8 - 0.02 * inj, 0.1), 0, 1))
        fwd = CardView("CPBP", None, frozenset({"7"}), 3)
        rev = CardView("CPBP" if d < 0.3 else "IF", None, frozenset({"7"} if d < 0.3 else {"8"}), 3)
        out.append({"case_id": f"SIM-H6b-{i}", "injected": inj, "injection_sha256": sha, "terminal_delta": d,
                    "agreement": a, "final_forward": fwd, "final_reversed": rev})
    return out
