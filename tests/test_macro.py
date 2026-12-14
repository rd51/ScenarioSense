"""Macro covariate collectors and the as-of panel: sourcing, key hygiene, politeness, no look-ahead."""

from __future__ import annotations

import io

import pandas as pd
import pytest
import requests

from scenariosense import paths
from scenariosense.data import covariates as cov
from scenariosense.data.collectors import CollectorBlocked, macro

KEY = "FAKE-KEY-0123456789abcdef"


class FakeResp:
    def __init__(self, status=200, payload=None, text="", headers=None, content=b""):
        self.status_code, self._payload, self.text = status, payload, text
        self.headers, self.content = headers or {}, content

    def json(self):
        return self._payload


class FakeSession:
    def __init__(self, responses):
        self.responses, self.calls = list(responses), []

    def get(self, url, params=None, timeout=None):
        self.calls.append((url, dict(params or {})))
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


class FakeSettings:
    def require(self, name):
        return KEY


FRED_SPEC = {"id": "VIXCLS", "source": "fred", "page_url": "https://fred.stlouisfed.org/series/VIXCLS"}


# ----------------------------------------------------------------------------- spec

def test_spec_is_valid_and_every_series_is_sourced():
    spec = macro.load_covariate_spec()
    ids = [s["id"] for s in spec["series"]]
    assert len(ids) == len(set(ids))
    assert all(s["requested_by"] and s["page_url"].startswith("https://") for s in spec["series"])
    by = {s["id"]: s for s in spec["series"]}
    assert by["USREC"]["real_time"] is False                 # NBER dates recessions after the fact
    assert all(not s["real_time"] for s in spec["series"] if s["source"] == "imf")
    assert "STLFSI4" in by and "STLFSI" not in by            # STLFSI was discontinued in 2020
    assert by["CPIAUCSL"]["used_for"].startswith("H2")       # pre-registered CPI adjustment


def test_spec_rejects_unknown_lag_and_plain_http(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("version: 1\nseries:\n  - {id: X, source: fred, frequency: daily, lag: whenever, real_time: true,"
                 " name: x, used_for: x, requested_by: x, page_url: 'http://x'}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown lag") as e:
        macro.load_covariate_spec(p)
    assert "https" in str(e.value)


# ----------------------------------------------------------------------------- fetch: politeness and key masking

def test_fetch_backs_off_then_succeeds():
    waits = []
    s = FakeSession([FakeResp(429), FakeResp(503), FakeResp(200, payload={})])
    assert macro._fetch(s, "https://x", sleep=waits.append).status_code == 200
    assert waits == [5, 10]


def test_fetch_honours_retry_after():
    waits = []
    s = FakeSession([FakeResp(429, headers={"Retry-After": "30"}), FakeResp(200)])
    macro._fetch(s, "https://x", sleep=waits.append)
    assert waits == [30.0]


def test_fetch_403_is_not_retried():
    s = FakeSession([FakeResp(403)])
    with pytest.raises(CollectorBlocked):
        macro._fetch(s, "https://x", sleep=lambda _: None)
    assert len(s.calls) == 1


def test_fetch_error_messages_never_contain_the_key():
    s = FakeSession([FakeResp(400, text=f"Bad Request. api_key={KEY} is not valid")])
    with pytest.raises(RuntimeError) as e:
        macro._fetch(s, "https://api.example/obs", {"api_key": KEY}, secrets=(KEY,), sleep=lambda _: None)
    assert KEY not in str(e.value) and "<redacted>" in str(e.value)


def test_fetch_gives_up_after_max_tries():
    s = FakeSession([requests.Timeout()] * macro.MAX_TRIES)
    with pytest.raises(RuntimeError, match="failed after"):
        macro._fetch(s, "https://x", sleep=lambda _: None)


# ----------------------------------------------------------------------------- parsers

def test_fred_rows_drop_missing_and_carry_the_public_page():
    df = macro._fred_rows({"observations": [{"date": "2020-01-02", "value": "13.8"},
                                            {"date": "2020-01-03", "value": "."}]}, FRED_SPEC)
    assert list(df["value"]) == [13.8]
    assert set(df["source_url"]) == {FRED_SPEC["page_url"]}


def test_collect_fred_sends_the_key_but_never_stores_it(monkeypatch):
    saved = {}
    monkeypatch.setattr(macro, "get_settings", lambda: FakeSettings())
    monkeypatch.setattr(macro, "_series", lambda source, spec=None: [FRED_SPEC])
    monkeypatch.setattr(macro, "_save", lambda df, name, origin, note="": saved.update(df=df, origin=origin, note=note)
                        or {"ok": True, "rows": len(df)})
    s = FakeSession([FakeResp(200, payload={"observations": [{"date": "2020-01-02", "value": "13.8"}]})])
    macro.collect_fred(session=s, sleep=lambda _: None)
    assert s.calls[0][1]["api_key"] == KEY
    stored = saved["df"].to_csv(index=False) + saved["origin"] + saved["note"]
    assert KEY not in stored


def test_eia_pages_until_total(monkeypatch):
    spec = {"id": "RBRTE", "source": "eia", "page_url": "https://www.eia.gov/dnav/pet/hist/RBRTED.htm"}

    def row(d, v):
        return {"period": d, "value": v, "units": "$/BBL"}

    s = FakeSession([
        FakeResp(200, payload={"response": {"total": "3", "data": [row("2020-01-01", 1), row("2020-01-02", 2)]}}),
        FakeResp(200, payload={"response": {"total": "3", "data": [row("2020-01-03", 3)]}}),
    ])
    saved = {}
    monkeypatch.setattr(macro, "get_settings", lambda: FakeSettings())
    monkeypatch.setattr(macro, "_series", lambda source, sp=None: [spec])
    monkeypatch.setattr(macro, "_save", lambda df, name, origin, note="": saved.update(df=df) or {"ok": True})
    macro.collect_eia(session=s, sleep=lambda _: None, page=2)
    assert list(saved["df"]["value"]) == [1, 2, 3]
    assert [c[1]["offset"] for c in s.calls] == [0, 2]
    assert KEY not in saved["df"].to_csv(index=False)


def test_imf_keeps_configured_countries_and_flags_projections():
    spec = {"id": "NGDP_RPCH", "countries": ["ARE"], "page_url": "https://www.imf.org/external/datamapper/NGDP_RPCH@WEO"}
    payload = {"values": {"NGDP_RPCH": {"ARE": {"2024": 3.8, "2026": 4.0}, "USA": {"2024": 2.8}}}}
    df = macro._imf_rows(payload, spec, retrieved_year=2026)
    assert set(df["country"]) == {"ARE"}
    assert df.set_index("year")["is_projection"].to_dict() == {2024: False, 2026: True}


def test_nyfed_value_is_dated_by_the_spread_that_produced_it():
    buf = io.BytesIO()
    pd.DataFrame({"Date": pd.to_datetime(["2027-11-30"]), "Rec_prob": [0.16]}).to_excel(buf, sheet_name="rec_prob", index=False)
    df = macro._nyfed_rows(buf.getvalue(), {"id": "NYFED_RECPROB", "page_url": "https://www.newyorkfed.org/x"})
    assert df.loc[0, "date"] == "2027-11-30" and df.loc[0, "info_date"] == "2026-11-30"


# ----------------------------------------------------------------------------- as-of panel

@pytest.mark.parametrize("lag,date,expected", [
    ("daily_1d", "2020-03-16", "2020-03-17"),
    ("weekly_7d", "2020-03-13", "2020-03-20"),
    ("eia_7d", "2020-03-16", "2020-03-23"),
    ("month_end_plus_1m", "2020-01-01", "2020-02-29"),
    ("imf_annual", "2020-12-31", "2021-05-01"),
])
def test_available_date_rules(lag, date, expected):
    assert cov.available_dates(pd.Series([date]), lag).iloc[0] == pd.Timestamp(expected)


def test_nyfed_available_at_end_of_the_spread_month():
    got = cov.available_dates(pd.Series(["2027-11-30"]), "nyfed_12m", info_dates=pd.Series(["2026-11-30"]))
    assert got.iloc[0] == pd.Timestamp("2026-11-30")


def test_panel_never_shows_a_value_before_it_is_available():
    long = pd.DataFrame({"column": "A", "series_id": "A", "date": pd.to_datetime(["2020-01-05", "2020-01-10"]),
                         "available": pd.to_datetime(["2020-01-06", "2020-01-11"]), "value": [1.0, 2.0]})
    p = cov.build_panel(long, start="2020-01-01", end="2020-01-12")["A"]
    assert p[:"2020-01-05"].isna().all()
    assert (p["2020-01-06":"2020-01-10"] == 1.0).all() and (p["2020-01-11":] == 2.0).all()


def test_built_panel_lags_vix_by_one_day():
    if not cov.DAILY.exists():
        pytest.skip("covariate panel not built - run `python -m scenariosense build-covariates`")
    d = pd.read_parquet(cov.DAILY)
    raw = pd.read_csv(paths.RAW_DIR / "macro_fred.csv", parse_dates=["date"])
    vix = raw[raw.series_id == "VIXCLS"].set_index("date")["value"]
    day = pd.Timestamp("2020-03-16")
    assert d.loc[day + pd.Timedelta(days=1), "VIXCLS"] == vix[day] != d.loc[day, "VIXCLS"]
    meta = cov.load_meta()
    assert "USREC" in meta["not_realtime_columns"] and "USREC" not in meta["realtime_columns"]
