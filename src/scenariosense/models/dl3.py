"""DL-3: Transformer Hawkes process for enforcement-event clustering (CLAUDE.md §4, prereg H3, config/dl3.yaml).

    lambda_k(t) = mu_k(z(t)) + sum_{t_i < t} n_i p_ik sum_m pi_m beta_m exp(-beta_m (t - t_i))
    mu_k(z)     = exp(a_k + b_k . z_std(month of t))       (the H3 NHPP comparator's log-linear form)
    (n_i, p_i)  = head(Transformer(event i and the events before it))

The kernel integrates to one, so n_i is event i's expected number of direct offspring and p_i says which
regulator's process they land in. The branching ratio (H3 needs it < 1, CI upper bound < 1) is therefore a property
of the fitted model, not a post-hoc estimate: the spectral radius of G[s, d] = mean over type-s events of n_i p_id.

Design choices (each in config/dl3.yaml):
  - additive form (a background plus self-excitation) instead of the original THP's softplus intensity: the original
    has no branching ratio, and the pre-registered decision rule needs one;
  - the log-likelihood is EXACT over the whole history: the excitation sums use a stable log-cumsum-exp, and the
    compensator is analytic. Only the Transformer's view of the history is windowed (`history_events`);
  - the output head starts at n_i = 0.05 and mu at the homogeneous rates, so training starts next to a Poisson
    process and self-excitation must earn its place on a temporal validation split;
  - time is in days; a batch event (prereg ties rule) sits at mid-day; events at the same instant never excite each
    other; a regulator's process starts at its first event (CFPB did not exist before 2011).

Guards: US regulators only (UAE events are retrieval precedents and test-only, L3), synthetic rows refused.
Numbers on a scenario card come from fitted models like this one, never from the LLM (CLAUDE.md §2.5).
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch import nn

from .. import paths
from ..baselines.counts import collapse_batches, jitter_within_day
from ..data.schema import UAE_REGULATORS

CONFIG = paths.CONFIG_DIR / "dl3.yaml"
WEIGHTS, META = "weights.safetensors", "meta.json"
DAY = pd.Timedelta(days=1)


def load_config() -> dict:
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def config_sha256() -> str:
    from ..repro import sha256_text_file

    return sha256_text_file(CONFIG)


# ============================================================================= data (shared with the H3 comparators)


def event_sequence(events: pd.DataFrame | None = None, cfg: dict | None = None,
                   ties: str | None = None, synthetic_only: bool = False) -> tuple[pd.DataFrame, dict]:
    """US enforcement events as a point process: columns regulator, date, t (days since `start`), mark.
    `synthetic_only` is for the harness's synthetic mode: it keeps ONLY is_synthetic rows (never a mix)."""
    cfg = cfg or load_config()
    d = cfg["data"]
    if set(d["regulators"]) & UAE_REGULATORS:
        raise ValueError("UAE events are test-only and never train a model of US clustering (L3)")
    ties = ties or d["ties"]
    ev = pd.read_parquet(paths.EVENTS_PARQUET) if events is None else events
    info: dict = {"rows_in": int(len(ev)), "ties": ties, "excluded": {}, "excluded_note": "sequential, in this order"}
    keep = pd.Series(True, index=ev.index)

    def drop(mask, why):
        info["excluded"][why] = int((keep & ~mask).sum())
        return mask

    keep &= drop(ev["regulator"].isin(d["regulators"]), "regulator not in the H3 list")
    syn = ev["is_synthetic"].fillna(False).astype(bool) if "is_synthetic" in ev else pd.Series(False, index=ev.index)
    keep &= drop(syn if synthetic_only else ~syn, "real (synthetic_only)" if synthetic_only else "synthetic")
    if d["enforcement_only"] and "is_enforcement" in ev:
        keep &= drop(ev["is_enforcement"].fillna(False).astype(bool), "not an enforcement action")
    if "date_precision" in ev:
        keep &= drop(ev["date_precision"].eq("day"), "date not known to the day")
    dates = pd.to_datetime(ev["action_date"], errors="coerce")
    keep &= drop(dates.notna() & (dates >= pd.Timestamp(d["start"])), "before the start date or undated")
    ev, dates = ev[keep], dates[keep]
    t0 = pd.Timestamp(d["start"])
    if ties == "batch":
        b = collapse_batches(dates, ev["regulator"])
        out = pd.DataFrame({"regulator": b["regulator"], "date": b["date"],
                            "t": (b["date"] - t0) / DAY + 0.5, "mark": b["mark"].astype(float)})
    elif ties == "jitter":
        j = jitter_within_day(dates, seed=42)
        out = pd.DataFrame({"regulator": ev["regulator"].to_numpy(), "date": j.to_numpy(),
                            "t": ((j - t0) / DAY).to_numpy(), "mark": 1.0})
    else:
        raise ValueError(f"ties must be 'batch' or 'jitter', not {ties!r}")
    out = out.sort_values(["t", "regulator"]).reset_index(drop=True)
    info.update({"events_kept": int(keep.sum()), "points": int(len(out)),
                 "by_regulator": out["regulator"].value_counts().to_dict(),
                 "max_mark": float(out["mark"].max()) if len(out) else None})
    return out, info


def z_panel(covariates: pd.DataFrame | None = None, cfg: dict | None = None) -> pd.DataFrame:
    """Monthly z(t) as known at the start of each month: value at the end of month t - lag, carried forward at most
    `ffill_months`. Indexed by pandas Period('M')."""
    cfg = cfg or load_config()
    c = cfg["covariates"]
    cov = pd.read_parquet(paths.PROCESSED_DIR / "covariates_monthly.parquet") if covariates is None else covariates
    tab = cov.set_axis(pd.to_datetime(cov.index).to_period("M"))[c["series"]].groupby(level=0).last()
    full = pd.period_range(tab.index.min(), tab.index.max() + c["lag_months"] + c["ffill_months"], freq="M")
    tab = tab.reindex(full).ffill(limit=c["ffill_months"])
    z = tab.shift(c["lag_months"])
    return z[z.index >= pd.Period(cfg["data"]["start"], "M")]


# ============================================================================= exact Hawkes likelihood pieces


def prev_index(t: torch.Tensor) -> torch.Tensor:
    """For each event, the index of the last event strictly earlier in time (-1 if none). t sorted ascending."""
    first_of_group = torch.searchsorted(t, t, right=False)
    return first_of_group - 1


def log_excitation(t, k, log_n, log_p, beta, log_pi) -> torch.Tensor:
    """log sum_{t_i < t_j} n_i p_{i,k_j} sum_m pi_m beta_m exp(-beta_m (t_j - t_i)), for each event j (exact)."""
    w = (log_n[:, None, None] + log_p[:, :, None] + (log_pi + torch.log(beta))[None, None, :]
         + beta[None, None, :] * t[:, None, None])                                   # (N, K, M)
    L = torch.logcumsumexp(w, dim=0)
    prev = prev_index(t)
    Lj = L[prev.clamp(min=0), k, :] - beta[None, :] * t[:, None]                    # (N, M)
    Lj = torch.where((prev >= 0)[:, None], Lj, torch.full_like(Lj, -math.inf))
    return torch.logsumexp(Lj, dim=1)


def excitation_compensator(t, log_n, log_p, beta, log_pi, a: float, b: float, cov: torch.Tensor) -> torch.Tensor:
    """Per target process k: integral over [max(a, cov_k), b) of the excitation, from all events with t_i < b."""
    m = t < b
    t, n, P = t[m], torch.exp(log_n[m]), torch.exp(log_p[m])
    lo = torch.clamp(torch.maximum(torch.maximum(t[:, None], cov[None, :]), torch.full_like(cov, a)[None, :]), max=b)
    pi = torch.exp(log_pi)
    integ = (pi * (torch.exp(-beta * (lo - t[:, None])[..., None])
                   - torch.exp(-beta * (b - t)[:, None, None]))).sum(-1)               # (N, K)
    return (n[:, None] * P * integ.clamp(min=0)).sum(0)


# ============================================================================= network


class THPNet(nn.Module):
    def __init__(self, K: int, D: int, mc: dict, log_rate0: np.ndarray):
        super().__init__()
        d = mc["d_model"]
        self.K, self.D, self.L, self.n_max = K, D, int(mc["history_events"]), float(mc["n_max"])
        self.emb = nn.Embedding(K, d)
        self.inp = nn.Linear(d + 1 + D, d)
        self.tenc = nn.Linear(2, d)
        layer = nn.TransformerEncoderLayer(d, mc["heads"], mc["ff"], mc["dropout"], batch_first=True)
        self.enc = nn.TransformerEncoder(layer, mc["layers"], enable_nested_tensor=False)
        self.head = nn.Linear(d, 1 + K)
        p = mc["n_init"] / self.n_max
        with torch.no_grad():                               # start next to the Poisson process
            self.head.weight.zero_()
            self.head.bias.zero_()
            self.head.bias[0] = math.log(p / (1 - p))
        kc = mc["kernel"]
        self.lb_lo, self.lb_hi = (math.log(x) for x in kc["beta_bounds_per_day"])
        q = [(math.log(x) - self.lb_lo) / (self.lb_hi - self.lb_lo) for x in kc["beta_init_per_day"]]
        self.theta = nn.Parameter(torch.tensor([math.log(x / (1 - x)) for x in q], dtype=torch.float64))
        self.pi_logit = nn.Parameter(torch.zeros(kc["components"], dtype=torch.float64))
        self.a = nn.Parameter(torch.tensor(log_rate0, dtype=torch.float64))
        self.b = nn.Parameter(torch.zeros(K, D, dtype=torch.float64))

    def beta(self) -> torch.Tensor:
        return torch.exp(self.lb_lo + (self.lb_hi - self.lb_lo) * torch.sigmoid(self.theta))

    def log_pi(self) -> torch.Tensor:
        return torch.log_softmax(self.pi_logit, 0)

    def offspring(self, t, k, mark, zev) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.inp(torch.cat([self.emb(k), torch.log1p(mark)[:, None], zev], -1))
        n = len(t)
        idx = torch.arange(n)[:, None] + torch.arange(-self.L, 1)[None, :]
        valid = idx >= 0
        idx = idx.clamp(min=0)
        dt = (t[:, None] - t[idx]).clamp(min=0).float()
        h = x[idx] + self.tenc(torch.stack([torch.log1p(dt), dt / 365.0], -1))
        out = self.enc(h, src_key_padding_mask=~valid)[:, -1]
        o = self.head(out).double()
        return math.log(self.n_max) + nn.functional.logsigmoid(o[:, 0]), torch.log_softmax(o[:, 1:], -1)


# ============================================================================= model


@dataclass
class TransformerHawkes:
    cfg: dict = field(default_factory=load_config)
    regulators: list = field(default_factory=list)
    cov_start: list = field(default_factory=list)        # per regulator, days since `start`
    z_mean: list = field(default_factory=list)
    z_sd: list = field(default_factory=list)
    train_end: float = float("nan")
    members: list = field(default_factory=list)
    history: list = field(default_factory=list)
    branching: dict = field(default_factory=dict)
    flags: list = field(default_factory=list)
    config_sha256: str = ""

    # --- tensors
    @property
    def t0(self) -> pd.Timestamp:
        return pd.Timestamp(self.cfg["data"]["start"])

    def _months(self, t: np.ndarray) -> pd.PeriodIndex:
        return pd.PeriodIndex(self.t0 + pd.to_timedelta(t, unit="D"), freq="M")

    def _zstd(self, z: pd.DataFrame, months) -> np.ndarray:
        zz = z[self.cfg["covariates"]["series"]].reindex(months)
        if zz.isna().any().any():
            bad = sorted({str(m) for m in zz.index[zz.isna().any(axis=1)]})
            raise ValueError(f"covariates missing for months {bad[:5]}{'...' if len(bad) > 5 else ''} (no look-ahead: "
                             "z must be the as-of monthly panel)")
        return ((zz.to_numpy(float) - np.array(self.z_mean)) / np.array(self.z_sd))

    def _seq(self, ev: pd.DataFrame, z: pd.DataFrame) -> dict:
        unknown = set(ev["regulator"]) - set(self.regulators)
        if unknown:
            raise ValueError(f"regulators not in the fitted model: {sorted(unknown)}")
        ev = ev.sort_values(["t", "regulator"]).reset_index(drop=True)
        t = ev["t"].to_numpy(float)
        return {"ev": ev, "t": torch.tensor(t, dtype=torch.float64),
                "k": torch.tensor(ev["regulator"].map({r: i for i, r in enumerate(self.regulators)}).to_numpy()),
                "mark": torch.tensor(ev["mark"].to_numpy(float), dtype=torch.float32),
                "z": torch.tensor(self._zstd(z, self._months(t)), dtype=torch.float32)}

    def _month_table(self, z: pd.DataFrame, a: float, b: float) -> dict:
        months = pd.period_range(self._months(np.array([a]))[0], self._months(np.array([b - 1e-9]))[0], freq="M")
        lo = np.maximum((months.start_time - self.t0) / DAY, a)
        hi = np.minimum(((months + 1).start_time - self.t0) / DAY, b)
        return {"lo": torch.tensor(np.asarray(lo, float)), "hi": torch.tensor(np.asarray(hi, float)),
                "z": torch.tensor(self._zstd(z, months), dtype=torch.float64)}

    def _eval(self, net: THPNet, S: dict, MT: dict, a: float, b: float):
        """log lambda at every event of S, and the compensator per regulator over [a, b)."""
        cov = torch.tensor(self.cov_start, dtype=torch.float64)
        log_n, log_p = net.offspring(S["t"], S["k"], S["mark"], S["z"])
        beta, log_pi = net.beta(), net.log_pi()
        log_mu = net.a[S["k"]] + (S["z"].double() * net.b[S["k"]]).sum(-1)
        log_lam = torch.logaddexp(log_mu, log_excitation(S["t"], S["k"], log_n, log_p, beta, log_pi))
        overlap = (torch.minimum(MT["hi"][:, None], torch.full_like(cov, b)[None, :])
                   - torch.maximum(MT["lo"][:, None], cov[None, :])).clamp(min=0)             # (months, K)
        comp_mu = (torch.exp(net.a[None, :] + MT["z"] @ net.b.T) * overlap).sum(0)
        comp = comp_mu + excitation_compensator(S["t"], log_n, log_p, beta, log_pi, a, b, cov)
        return log_lam, comp, log_n, log_p

    def _optimizer(self, net: THPNet) -> torch.optim.Optimizer:
        """Two learning rates: the classical Hawkes parameters (background, kernel, mean offspring level) converge
        fast; the Transformer's departures from them move slowly and are what early stopping controls."""
        tr = self.cfg["training"]
        classical = [net.a, net.b, net.theta, net.pi_logit, net.head.bias]
        ids = {id(p) for p in classical}
        return torch.optim.Adam([{"params": classical, "lr": tr.get("lr_classical", tr["lr"])},
                                 {"params": [p for p in net.parameters() if id(p) not in ids], "lr": tr["lr"]}])

    # --- fit
    def fit(self, ev: pd.DataFrame, z: pd.DataFrame, end: float | None = None, progress=None) -> "TransformerHawkes":
        if set(ev["regulator"]) & UAE_REGULATORS:
            raise ValueError("UAE events are test-only and never train a model of US clustering (L3)")
        if "is_synthetic" in ev and ev["is_synthetic"].fillna(False).astype(bool).any():
            raise ValueError("synthetic rows never train a model")
        tr, mc = self.cfg["training"], self.cfg["model"]
        end = float(ev["t"].max() + 1) if end is None else float(end)
        ev = ev[ev["t"] < end].sort_values(["t", "regulator"]).reset_index(drop=True)
        self.train_end = end
        self.regulators = sorted(ev["regulator"].unique().tolist())
        first = ev.groupby("regulator")["t"].min()
        self.cov_start = [float(math.floor(first[r])) for r in self.regulators]
        months = pd.period_range(self.t0.to_period("M"), self._months(np.array([end - 1e-9]))[0], freq="M")
        zz = z[self.cfg["covariates"]["series"]].reindex(months)
        self.z_mean = zz.mean().fillna(0).tolist()
        self.z_sd = zz.std(ddof=0).replace(0, 1.0).fillna(1.0).tolist()
        S = self._seq(ev, z)
        t_val = end * (1 - tr["validation_fraction"])
        MT_tr, MT_va = self._month_table(z, 0.0, t_val), self._month_table(z, t_val, end)
        is_tr = S["t"] < t_val
        n_tr, n_va = int(is_tr.sum()), int((~is_tr).sum())
        if n_tr < 50 or n_va < 10:
            raise ValueError(f"too few events to fit ({n_tr} training, {n_va} validation)")
        counts = ev["regulator"].value_counts()
        log_rate0 = np.log([counts[r] / max(end - c, 1.0) for r, c in zip(self.regulators, self.cov_start)])
        if tr.get("threads"):
            torch.set_num_threads(int(tr["threads"]))

        MT_all, n_all = self._month_table(z, 0.0, end), len(ev)

        def losses(net):
            log_lam, comp_tr, _, _ = self._eval(net, S, MT_tr, 0.0, t_val)
            ll_tr = log_lam[is_tr].sum() - comp_tr.sum()
            _, comp_va, _, _ = self._eval(net, S, MT_va, t_val, end)
            ll_va = log_lam[~is_tr].sum() - comp_va.sum()
            return -ll_tr / n_tr, -ll_va / n_va

        def loss_full(net):
            log_lam, comp, _, _ = self._eval(net, S, MT_all, 0.0, end)
            return -(log_lam.sum() - comp.sum()) / n_all + tr["ridge_b"] * (net.b ** 2).sum() / n_all

        self.members, self.history = [], []
        for seed in tr["ensemble_seeds"]:
            torch.manual_seed(seed)
            np.random.seed(seed)
            net = THPNet(len(self.regulators), len(self.z_mean), mc, log_rate0)
            opt = self._optimizer(net)
            net.eval()
            with torch.no_grad():
                v0 = float(losses(net)[1])
            best, best_ep, wait = v0, 0, 0
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
            for ep in range(1, tr["max_epochs"] + 1):
                net.train()
                opt.zero_grad()
                loss = losses(net)[0] + tr["ridge_b"] * (net.b ** 2).sum() / n_tr
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                opt.step()
                net.eval()
                with torch.no_grad():
                    v = float(losses(net)[1])
                if v < best - 1e-6:
                    best, best_ep, wait = v, ep, 0
                    best_state = {k: t.clone() for k, t in net.state_dict().items()}
                else:
                    wait += 1
                    if wait >= tr["patience"]:
                        break
            refit_epochs = 0
            if tr.get("refit_on_full_window"):
                # early stopping only chose HOW LONG to train; the background level then learns from the whole
                # window (a quiet or busy validation stretch would otherwise bias every rate)
                refit_epochs = max(best_ep, int(tr.get("refit_min_epochs", 0)))
                torch.manual_seed(seed)
                net = THPNet(len(self.regulators), len(self.z_mean), mc, log_rate0)
                opt = self._optimizer(net)
                for _ in range(refit_epochs):
                    net.train()
                    opt.zero_grad()
                    loss_full(net).backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                    opt.step()
            else:
                net.load_state_dict(best_state)
            net.eval()
            self.members.append(net)
            self.history.append({"seed": seed, "best_epoch": best_ep, "val_nll_per_event": best,
                                 "val_nll_at_init": v0, "epochs_run": ep, "refit_epochs_on_full_window": refit_epochs,
                                 "beta_per_day": [round(float(x), 5) for x in net.beta().detach()],
                                 "pi": [round(float(x), 4) for x in torch.exp(net.log_pi()).detach()]})
            if progress:
                progress(f"seed {seed}: best epoch {best_ep}, val NLL/event {best:.4f} (at init {v0:.4f})")
        if all(h["best_epoch"] == 0 for h in self.history):
            self.flags.append("no_member_improved_on_its_near_poisson_start")
        self.branching = self._branching(S)
        if self.branching["spectral_radius"] >= 1:
            self.flags.append("branching_ratio_ge_1_non_stationary")
        self.config_sha256 = config_sha256()
        return self

    # --- branching ratio
    def _offspring_matrix(self, n: np.ndarray, P: np.ndarray, k: np.ndarray, idx: np.ndarray) -> np.ndarray:
        K = len(self.regulators)
        G = np.zeros((K, K))
        cnt = np.bincount(k[idx], minlength=K)
        np.add.at(G, k[idx], n[idx, None] * P[idx])
        return G / np.maximum(cnt, 1)[:, None]

    def _branching(self, S: dict) -> dict:
        bc = self.cfg["branching"]
        k = S["k"].numpy()
        N = len(k)
        rng = np.random.default_rng(bc["seed"])
        rhos, boots, Gs, nbar = [], [], [], []
        per = max(1, bc["draws"] // len(self.members))
        with torch.no_grad():
            for net in self.members:
                log_n, log_p = net.offspring(S["t"], S["k"], S["mark"], S["z"])
                n, P = torch.exp(log_n).numpy(), torch.exp(log_p).numpy()
                G = self._offspring_matrix(n, P, k, np.arange(N))
                Gs.append(G)
                rhos.append(float(np.max(np.abs(np.linalg.eigvals(G)))))
                nbar.append(float(n.mean()))
                B = min(bc["block"], N)
                for _ in range(per):
                    starts = rng.integers(0, N - B + 1, size=math.ceil(N / B))
                    idx = (starts[:, None] + np.arange(B)[None, :]).ravel()[:N]
                    boots.append(float(np.max(np.abs(np.linalg.eigvals(self._offspring_matrix(n, P, k, idx))))))
        lo, hi = np.percentile(boots, [2.5, 97.5])
        return {"spectral_radius": float(np.mean(rhos)), "ci95": [float(lo), float(hi)],
                "per_member": rhos, "mean_offspring_per_event": float(np.mean(nbar)),
                "G": np.mean(Gs, axis=0).round(4).tolist(), "regulators": self.regulators,
                "method": self.cfg["branching"]["primary"], "ci_method": self.cfg["branching"]["ci"],
                "ci_note": self.cfg["branching"]["ci_note"]}

    # --- held-out evaluation
    def loglik_terms(self, ev: pd.DataFrame, z: pd.DataFrame, a: float, b: float,
                     split: str = "per_regulator") -> tuple[pd.DataFrame, dict]:
        """Per-event held-out log-likelihood on [a, b), conditioning on all events before a. The window's
        compensator is shared equally among its events (per regulator, as in baselines/counts.py, or pooled), so
        the terms sum to the window's log-likelihood and pair with a comparator's terms on the same events."""
        S = self._seq(ev[ev["t"] < b], z)
        MT = self._month_table(z, a, b)
        lls, comps = [], []
        with torch.no_grad():
            for net in self.members:
                log_lam, comp, _, _ = self._eval(net, S, MT, a, b)
                lls.append(log_lam)
                comps.append(comp)
        log_lam = (torch.logsumexp(torch.stack(lls), 0) - math.log(len(lls))).numpy()   # mixture of members
        comp = torch.stack(comps).mean(0).numpy()
        w = (S["t"] >= a).numpy()
        out = S["ev"][w].copy().reset_index(drop=True)
        kk = S["k"].numpy()[w]
        n_k = np.bincount(kk, minlength=len(self.regulators))
        if split == "per_regulator":
            out["term"] = log_lam[w] - comp[kk] / n_k[kk]
            unassigned = float(sum(c for c, n in zip(comp, n_k) if n == 0))
        elif split == "pooled":
            out["term"] = log_lam[w] - comp.sum() / max(len(out), 1)
            unassigned = 0.0 if len(out) else float(comp.sum())
        else:
            raise ValueError("split must be 'per_regulator' or 'pooled'")
        info = {"window_days": [a, b], "events": int(len(out)), "loglik": float(log_lam[w].sum() - comp.sum()),
                "compensator": dict(zip(self.regulators, comp.round(4).tolist())),
                "events_by_regulator": dict(zip(self.regulators, n_k.tolist())),
                "compensator_without_events": unassigned}
        return out, info

    # --- persistence (hash-checked)
    def save(self, d: Path) -> Path:
        from safetensors.torch import save_file

        d = Path(d)
        d.mkdir(parents=True, exist_ok=True)
        save_file({f"m{i}.{k}": t.contiguous() for i, net in enumerate(self.members)
                   for k, t in net.state_dict().items()}, str(d / WEIGHTS))
        meta = {k: getattr(self, k) for k in ("cfg", "regulators", "cov_start", "z_mean", "z_sd", "train_end",
                                              "history", "branching", "flags", "config_sha256")}
        meta.update(n_members=len(self.members), weights_sha256=hashlib.sha256((d / WEIGHTS).read_bytes()).hexdigest())
        (d / META).write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
        return d

    @classmethod
    def load(cls, d: Path) -> "TransformerHawkes":
        from safetensors.torch import load_file

        d = Path(d)
        meta = json.loads((d / META).read_text(encoding="utf-8"))
        if hashlib.sha256((d / WEIGHTS).read_bytes()).hexdigest() != meta["weights_sha256"]:
            raise ValueError(f"DL-3 weights in {d} do not match their recorded hash")
        m = cls(**{k: meta[k] for k in ("cfg", "regulators", "cov_start", "z_mean", "z_sd", "train_end", "history",
                                        "branching", "flags", "config_sha256")})
        state = load_file(str(d / WEIGHTS))
        for i in range(meta["n_members"]):
            net = THPNet(len(m.regulators), len(m.z_mean), m.cfg["model"], np.zeros(len(m.regulators)))
            net.load_state_dict({k.split(".", 1)[1]: t for k, t in state.items() if k.startswith(f"m{i}.")})
            net.eval()
            m.members.append(net)
        return m


# ============================================================================= simulation (tests, smoke runs)


def simulate(T: float = 6000.0, mu=(0.06, 0.04), n: float = 0.5, P=((0.7, 0.3), (0.3, 0.7)), beta: float = 0.1,
             seed: int = 0, cfg: dict | None = None) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """A known two-process exponential Hawkes process by its cluster representation (immigrants + Poisson(n)
    offspring, Exp(beta) delays); n = 0 gives a homogeneous Poisson process. Synthetic - never written to data/,
    never evidence. Returns (events, z panel of pure noise, truth)."""
    cfg = cfg or load_config()
    rng = np.random.default_rng(seed)
    regs = ["A", "B"]
    todo = [(float(s), k) for k in range(2) for s in rng.uniform(0, T, rng.poisson(mu[k] * T))]
    out = []
    while todo:
        s, k = todo.pop()
        out.append((s, k))
        for _ in range(rng.poisson(n)):
            c = s + rng.exponential(1 / beta)
            if c < T:
                todo.append((c, int(rng.choice(2, p=P[k]))))
    ev = pd.DataFrame(out, columns=["t", "k"]).sort_values("t").reset_index(drop=True)
    ev = pd.DataFrame({"regulator": ev["k"].map(dict(enumerate(regs))), "t": ev["t"], "mark": 1.0})
    t0 = pd.Timestamp(cfg["data"]["start"])
    months = pd.period_range(t0.to_period("M"), (t0 + pd.Timedelta(days=T + 40)).to_period("M"), freq="M")
    z = pd.DataFrame(rng.normal(size=(len(months), len(cfg["covariates"]["series"]))), index=months,
                     columns=cfg["covariates"]["series"])
    return ev, z, {"branching_ratio": n, "beta": beta, "mu": list(mu)}
