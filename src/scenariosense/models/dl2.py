"""DL-2: neural conditional GPD severity tail (CLAUDE.md §4, prereg H2, config/dl2.yaml).

    e = y - u > 0,  u = 90th percentile of the training fold (same rule as the H2 comparators in baselines/tail.py)
    G(e; xi, sigma) = 1 - (1 + xi e / sigma)^(-1/xi),   (xi(x), sigma(x)) = NN_theta(x)
    q_tau(x) = u + sigma(x)/xi(x) * (((1 - tau)/zeta_u)^(-xi(x)) - 1),   zeta_u = P(Y > u)

Design (each choice in config/dl2.yaml):
  - the net outputs xi(x) (bounded like the GAM-GPD comparator) and log nu(x) with nu = sigma (1 + xi), the
    orthogonal parametrisation that decouples the two in the Fisher information;
  - its output layer starts at the unconditional GPD MLE (zero weights), so training begins at the classical LDA tail
    and the covariates must earn any departure from it;
  - early stopping on the last 20% of the training fold's exceedances by date; a 5-seed ensemble averages quantiles.

Guards: UAE events never train a severity tail (L3) - refused here as in the baselines; synthetic rows are refused;
a fit without the DL-1 covariate is flagged `incomplete_covariates` and is not an H2 result. Numbers on a scenario
card come from a fitted model like this one, never from the LLM (CLAUDE.md §2.5).
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from scipy.optimize import minimize
from torch import nn

from .. import paths
from ..baselines import load_config as load_baselines
from ..baselines.tail import InsufficientTailData, _gpd_nll, _refuse_uae, cpi_adjust
from ..data.schema import UAE_REGULATORS

CONFIG = paths.CONFIG_DIR / "dl2.yaml"
WEIGHTS, META = "weights.safetensors", "meta.json"
_SMALL_XI = 1e-4


def load_config() -> dict:
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def config_sha256() -> str:
    from ..repro import sha256_text_file

    return sha256_text_file(CONFIG)


# ============================================================================= data (shared with the H2 comparators)


def macro_at(dates: pd.Series, cov: pd.DataFrame, series: Sequence[str], lag_months: int) -> pd.DataFrame:
    """Monthly covariates at the end of the month `lag_months` before each action (no look-ahead)."""
    idx = pd.to_datetime(cov.index).to_period("M")
    table = cov.set_axis(idx)[list(series)].groupby(level=0).last()
    months = pd.to_datetime(dates).dt.to_period("M") - lag_months
    return pd.DataFrame({s: months.map(table[s]).to_numpy(float) for s in series}, index=dates.index)


def severity_frame(events: pd.DataFrame | None = None, covariates: pd.DataFrame | None = None,
                   dl1_pred: dict[str, str] | None = None, cfg: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """US penalty severities for H2: CPI-adjusted y + covariates, with every exclusion counted."""
    cfg = cfg or load_config()
    d, f = cfg["data"], cfg["features"]
    if set(d["regulators"]) & UAE_REGULATORS:
        raise ValueError("UAE events never train a severity tail (L3)")
    ev = pd.read_parquet(paths.EVENTS_PARQUET) if events is None else events
    cov = (pd.read_parquet(paths.PROCESSED_DIR / "covariates_monthly.parquet") if covariates is None else covariates)
    info: dict = {"rows_in": int(len(ev)), "excluded": {}, "excluded_note": "sequential, in this order"}

    keep = pd.Series(True, index=ev.index)

    def drop(mask, why):                                   # sequential: counted on the rows still kept
        info["excluded"][why] = int((keep & ~mask).sum())
        return mask

    keep &= drop(ev["regulator"].isin(d["regulators"]), "regulator not in the H2 list")
    syn = ev["is_synthetic"].fillna(False).astype(bool) if "is_synthetic" in ev else pd.Series(False, index=ev.index)
    keep &= drop(~syn, "synthetic")
    amt = pd.to_numeric(ev["amount_usd"], errors="coerce")
    keep &= drop(amt.notna() & (amt >= d["min_amount_usd"]), "no amount")
    keep &= drop(ev["amount_kind"].isin(d["amount_kinds"]), "amount kind not a penalty")
    if d["exclude_aggregate"] and "amount_is_aggregate" in ev:
        keep &= drop(~ev["amount_is_aggregate"].fillna(False).astype(bool), "aggregate amount")
    keep &= drop(pd.to_datetime(ev["action_date"], errors="coerce").notna(), "no date")
    ev = ev[keep].copy()
    ev["action_date"] = pd.to_datetime(ev["action_date"])
    cpi = cov[[d["cpi"]["series"]]].dropna().rename(columns={d["cpi"]["series"]: "value"})
    cpi = cpi.assign(date=pd.to_datetime(cpi.index)).reset_index(drop=True)
    have_cpi = ev["action_date"].dt.to_period("M").isin(set(cpi["date"].dt.to_period("M")))
    info["excluded"]["no CPI for the action month"] = int((~have_cpi).sum())
    ev = ev[have_cpi]
    out = pd.DataFrame({"event_id": ev["event_id"].to_numpy(), "action_date": ev["action_date"].to_numpy(),
                        "y": cpi_adjust(ev["amount_usd"].to_numpy(float), ev["action_date"], cpi, d["cpi"]["base"])})
    for c in f["categorical"]:
        if c == "basel_L1_dl1":
            out[c] = ev["event_id"].map(dl1_pred).to_numpy() if dl1_pred else None
        else:
            out[c] = ev[c].astype("string").to_numpy() if c in ev else None
    m = macro_at(pd.Series(ev["action_date"].to_numpy()), cov, f["macro"]["series"], f["macro"]["lag_months"])
    for s in f["macro"]["series"]:
        out[s] = m[s].to_numpy()
    out = out.sort_values(["action_date", "event_id"]).reset_index(drop=True)
    info.update({"rows": int(len(out)), "by_regulator": out["regulator"].value_counts().to_dict(),
                 "missing_share": {c: round(float(out[c].isna().mean()), 4)
                                   for c in f["categorical"] + f["macro"]["series"]},
                 "incomplete_covariates": [c for c in f["categorical"] if out[c].isna().all()],
                 "y_usd_dec2025": {"min": float(out["y"].min()) if len(out) else None,
                                   "median": float(out["y"].median()) if len(out) else None,
                                   "max": float(out["y"].max()) if len(out) else None}})
    return out, info


# ============================================================================= features


@dataclass
class Featuriser:
    categorical: list[str]
    numeric: list[str]
    min_count: int = 10
    levels: dict = field(default_factory=dict)
    medians: dict = field(default_factory=dict)
    means: dict = field(default_factory=dict)
    stds: dict = field(default_factory=dict)

    def fit(self, X: pd.DataFrame) -> "Featuriser":
        for c in self.categorical:
            vc = X[c].astype("string").fillna("<missing>").value_counts()
            self.levels[c] = sorted(vc[vc >= self.min_count].index.tolist())
        for c in self.numeric:
            v = pd.to_numeric(X[c], errors="coerce")
            med = float(v.median()) if v.notna().any() else 0.0
            v = v.fillna(med)
            self.medians[c], self.means[c] = med, float(v.mean())
            self.stds[c] = float(v.std()) if float(v.std() or 0) > 0 else 1.0
        return self

    def names(self) -> list[str]:
        out = [f"{c}={lv}" for c in self.categorical for lv in self.levels[c] + ["<other>"]]
        return out + [f"{c}" for c in self.numeric] + [f"{c}:missing" for c in self.numeric]

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        cols = []
        for c in self.categorical:
            v = X[c].astype("string").fillna("<missing>")
            lv = self.levels[c]
            v = v.where(v.isin(lv), "<other>")
            cols += [(v == x).to_numpy(np.float32) for x in lv + ["<other>"]]
        miss = []
        for c in self.numeric:
            v = pd.to_numeric(X[c], errors="coerce")
            miss.append(v.isna().to_numpy(np.float32))
            cols.append(((v.fillna(self.medians[c]) - self.means[c]) / self.stds[c]).to_numpy(np.float32))
        mat = np.stack(cols + miss, axis=1) if cols or miss else np.zeros((len(X), 0), np.float32)
        return mat.astype(np.float32)

    def to_dict(self) -> dict:
        return self.__dict__.copy()


# ============================================================================= network and loss


class GPDNet(nn.Module):
    def __init__(self, d_in: int, hidden: Sequence[int], dropout: float, xi_bounds: Sequence[float],
                 xi0: float, log_nu0: float):
        super().__init__()
        layers, d = [], d_in
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ELU(), nn.Dropout(dropout)]
            d = h
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(d, 2)
        self.lo, self.hi = float(xi_bounds[0]), float(xi_bounds[1])
        p = min(max((xi0 - self.lo) / (self.hi - self.lo), 1e-4), 1 - 1e-4)
        with torch.no_grad():                               # start exactly at the unconditional GPD
            self.head.weight.zero_()
            self.head.bias.copy_(torch.tensor([math.log(p / (1 - p)), log_nu0]))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        a = self.head(self.body(x))
        xi = self.lo + (self.hi - self.lo) * torch.sigmoid(a[:, 0])
        log_sigma = a[:, 1] - torch.log1p(xi)               # sigma = nu / (1 + xi)
        return xi, log_sigma


def gpd_nll(xi: torch.Tensor, log_sigma: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """Mean GPD negative log-likelihood; outside the support (xi < 0, z > -sigma/xi) a steep penalty, not NaN."""
    t = z * torch.exp(-log_sigma)
    small = xi.abs() < _SMALL_XI
    xs = torch.where(small, torch.full_like(xi, _SMALL_XI), xi)
    arg = 1 + xs * t
    out_of_support = torch.relu(1e-8 - arg)
    main = log_sigma + (1 + 1 / xs) * torch.log(torch.clamp(arg, min=1e-8))
    expo = log_sigma + t
    return (torch.where(small, expo, main) + 1e6 * out_of_support).mean()


def gpd_quantile(u: float, xi: np.ndarray, sigma: np.ndarray, zeta: float, tau: float) -> np.ndarray:
    r = (1 - tau) / zeta
    if r >= 1:
        raise ValueError(f"tau={tau} is below the threshold's quantile level; use the empirical body")
    xi, sigma = np.asarray(xi, float), np.asarray(sigma, float)
    small = np.abs(xi) < _SMALL_XI
    safe = np.where(small, 1.0, xi)
    return np.where(small, u + sigma * (-np.log(r)), u + sigma / safe * (r ** (-safe) - 1))


# ============================================================================= model


@dataclass
class NeuralGPD:
    cfg: dict = field(default_factory=load_config)
    threshold_quantile: float | None = None
    u: float = float("nan")
    zeta: float = float("nan")
    s0: float = float("nan")
    n_exceed: int = 0
    feat: Featuriser | None = None
    members: list = field(default_factory=list)
    history: list = field(default_factory=list)
    flags: list = field(default_factory=list)
    unconditional: dict = field(default_factory=dict)
    config_sha256: str = ""

    def fit(self, y: Sequence[float], X: pd.DataFrame, dates: Sequence, regulators: Sequence[str] | None = None,
            progress=None) -> "NeuralGPD":
        X = X.reset_index(drop=True)
        _refuse_uae(regulators if regulators is not None else (X["regulator"] if "regulator" in X else None))
        h2 = load_baselines()["H2"]                        # threshold + minimum: one source with the comparators
        tr = self.cfg["training"]
        y = np.asarray(y, float)
        dates = pd.to_datetime(pd.Series(dates)).reset_index(drop=True)
        if len(y) != len(X) or len(y) != len(dates):
            raise ValueError("y, X and dates must have the same length")
        self.u = float(np.quantile(y, self.threshold_quantile or h2["threshold_quantile"]))
        m = y > self.u
        self.n_exceed = int(m.sum())
        if self.n_exceed < h2["min_exceedances"]:
            raise InsufficientTailData(f"{self.n_exceed} exceedances < {h2['min_exceedances']}")
        self.zeta = self.n_exceed / len(y)
        e = y[m] - self.u
        self.s0 = float(np.median(e))
        z = e / self.s0
        Xe, de = X.loc[m].reset_index(drop=True), dates[m].reset_index(drop=True)
        order = np.argsort(de.to_numpy(), kind="stable")
        n_val = max(1, int(round(len(order) * tr["validation_fraction"])))
        i_tr, i_va = order[:-n_val], order[-n_val:]
        f = self.cfg["features"]
        cats = [c for c in f["categorical"] if c in Xe and Xe[c].notna().any()]
        self.flags = [f"incomplete_covariates({c})" for c in f["categorical"] if c not in cats]
        self.feat = Featuriser(cats, [c for c in f["macro"]["series"] if c in Xe],
                               f["min_category_count"]).fit(Xe.iloc[i_tr])
        A = torch.tensor(self.feat.transform(Xe))
        Z = torch.tensor(z, dtype=torch.float32)
        # unconditional MLE on the training part: the starting point and the yardstick
        res = minimize(lambda p: _gpd_nll(p[0], np.full(len(i_tr), p[1]), z[i_tr]), [0.1, 0.0], method="Nelder-Mead",
                       options={"xatol": 1e-8, "fatol": 1e-8, "maxiter": 5000})
        lo, hi = self.cfg["model"]["xi_bounds"]
        xi0, ls0 = float(np.clip(res.x[0], lo + 1e-3, hi - 1e-3)), float(res.x[1])
        self.unconditional = {"xi": xi0, "sigma": float(math.exp(ls0) * self.s0)}
        if tr.get("threads"):
            torch.set_num_threads(int(tr["threads"]))
        self.members, self.history = [], []
        for seed in tr["ensemble_seeds"]:
            torch.manual_seed(seed)
            np.random.seed(seed)
            net = GPDNet(A.shape[1], self.cfg["model"]["hidden"], self.cfg["model"]["dropout"],
                         self.cfg["model"]["xi_bounds"], xi0, ls0 + math.log1p(xi0))
            opt = torch.optim.Adam(net.parameters(), lr=tr["lr"], weight_decay=tr["weight_decay"])
            with torch.no_grad():
                net.eval()
                v0 = float(gpd_nll(*net(A[i_va]), Z[i_va]))
            best, best_ep, best_state, wait = v0, 0, {k: t.clone() for k, t in net.state_dict().items()}, 0
            for ep in range(1, tr["max_epochs"] + 1):
                net.train()
                opt.zero_grad()
                loss = gpd_nll(*net(A[i_tr]), Z[i_tr])
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                opt.step()
                net.eval()
                with torch.no_grad():
                    v = float(gpd_nll(*net(A[i_va]), Z[i_va]))
                if v < best - 1e-6:
                    best, best_ep, wait = v, ep, 0
                    best_state = {k: t.clone() for k, t in net.state_dict().items()}
                else:
                    wait += 1
                    if wait >= tr["patience"]:
                        break
            net.load_state_dict(best_state)
            net.eval()
            self.members.append(net)
            self.history.append({"seed": seed, "best_epoch": best_ep, "val_nll": best, "val_nll_unconditional": v0,
                                 "epochs_run": ep})
            if progress:
                progress(f"seed {seed}: best epoch {best_ep}, val NLL {best:.4f} (unconditional {v0:.4f})")
        if all(h["best_epoch"] == 0 for h in self.history):
            self.flags.append("no_member_improved_on_the_unconditional_tail")
        self.config_sha256 = config_sha256()
        return self

    # --- prediction
    def params(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """(xi, sigma) per member: arrays of shape (n_members, n)."""
        A = torch.tensor(self.feat.transform(X.reset_index(drop=True)))
        xs, ss = [], []
        with torch.no_grad():
            for net in self.members:
                xi, ls = net(A)
                xs.append(xi.numpy())
                ss.append(np.exp(ls.numpy()) * self.s0)
        return np.array(xs, float), np.array(ss, float)

    def quantile(self, tau: float, X: pd.DataFrame) -> np.ndarray:
        xi, sigma = self.params(X)
        return np.mean([gpd_quantile(self.u, xi[k], sigma[k], self.zeta, tau) for k in range(len(xi))], axis=0)

    # --- persistence (hash-checked, like DL-1)
    def save(self, d: Path) -> Path:
        from safetensors.torch import save_file

        d = Path(d)
        d.mkdir(parents=True, exist_ok=True)
        save_file({f"m{i}.{k}": t.contiguous() for i, net in enumerate(self.members)
                   for k, t in net.state_dict().items()}, str(d / WEIGHTS))
        meta = {"u": self.u, "zeta": self.zeta, "s0": self.s0, "n_exceed": self.n_exceed,
                "feat": self.feat.to_dict(), "history": self.history, "flags": self.flags,
                "unconditional": self.unconditional, "config_sha256": self.config_sha256, "cfg": self.cfg,
                "d_in": len(self.feat.names()), "n_members": len(self.members),
                "weights_sha256": hashlib.sha256((d / WEIGHTS).read_bytes()).hexdigest()}
        (d / META).write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
        return d

    @classmethod
    def load(cls, d: Path) -> "NeuralGPD":
        from safetensors.torch import load_file

        d = Path(d)
        meta = json.loads((d / META).read_text(encoding="utf-8"))
        if hashlib.sha256((d / WEIGHTS).read_bytes()).hexdigest() != meta["weights_sha256"]:
            raise ValueError(f"DL-2 weights in {d} do not match their recorded hash")
        m = cls(cfg=meta["cfg"])
        for k in ("u", "zeta", "s0", "n_exceed", "history", "flags", "unconditional", "config_sha256"):
            setattr(m, k, meta[k])
        m.feat = Featuriser(**meta["feat"])
        state = load_file(str(d / WEIGHTS))
        mc = meta["cfg"]["model"]
        for i in range(meta["n_members"]):
            net = GPDNet(meta["d_in"], mc["hidden"], mc["dropout"], mc["xi_bounds"], 0.1, 0.0)
            net.load_state_dict({k.split(".", 1)[1]: t for k, t in state.items() if k.startswith(f"m{i}.")})
            net.eval()
            m.members.append(net)
        return m


# ============================================================================= simulation (tests, smoke runs)


def simulate(n: int = 4000, seed: int = 0) -> tuple[np.ndarray, pd.DataFrame, pd.Series, dict]:
    """A known conditional tail: sigma doubles for regulator B, xi rises with a stress index. Synthetic - never
    written to data/raw, never used as evidence."""
    rng = np.random.default_rng(seed)
    reg = rng.choice(["A", "B"], size=n)
    stress = rng.normal(size=n)
    base = rng.lognormal(10, 1, size=n)                 # the body below the threshold
    sigma = np.where(reg == "B", 2.0, 1.0) * 1e5
    xi = np.clip(0.25 + 0.15 * stress, 0.02, 0.8)
    tail = sigma / xi * ((1 - rng.uniform(size=n)) ** (-xi) - 1)
    is_tail = rng.uniform(size=n) < 0.15
    y = np.where(is_tail, np.quantile(base, 0.85) + tail, base)
    X = pd.DataFrame({"regulator": reg, "entity_sector": "banking", "action_type": "monetary_penalty",
                      "basel_L1_dl1": "CPBP", "STLFSI4": stress, "T10Y3M": rng.normal(size=n),
                      "VIXCLS": rng.normal(20, 5, size=n), "USREC": rng.integers(0, 2, size=n).astype(float)})
    dates = pd.Series(pd.date_range("2000-01-01", periods=n, freq="D"))
    return y, X, dates, {"sigma_ratio_B_over_A": 2.0, "xi_slope_on_stress": 0.15}
