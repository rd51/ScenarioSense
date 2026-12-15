import pytest

from scenariosense.eval import prereg


def test_protocol_matches_its_lock():
    v = prereg.verify()
    assert v["matches"], "preregistration.yaml changed without an amendment"
    assert v["status"] in prereg.STATUSES


def test_evaluation_refuses_until_team_signoff():
    if prereg.verify()["status"] == "approved":
        assert prereg.require_locked()
    else:
        with pytest.raises(prereg.PreregError, match="sign off"):
            prereg.require_locked()


def test_every_hypothesis_is_preregistered_with_a_rule():
    h = prereg.load()["hypotheses"]
    assert set(h) == {"H1", "H2", "H3", "H4", "H5", "H6a", "H6b", "H6c"}
    for k, spec in h.items():
        rule = spec.get("decision_rule") or ""
        assert rule, f"{k} has no decision rule"
        inherits = any(f"on {other} metrics" in rule for other in h if other != k)
        assert spec.get("primary_metric") or spec.get("primary_metrics") or inherits, f"{k} has no metric"


def test_amend_requires_a_reason():
    with pytest.raises(prereg.PreregError, match="reason"):
        prereg.amend("   ")


# ----------------------------------------------------------------------------- line-ending-independent hash


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    """A copy of the protocol + lock in tmp_path; MLflow says no evaluation runs exist."""
    y, lk = tmp_path / "preregistration.yaml", tmp_path / "LOCK.json"
    y.write_bytes(prereg.PREREG_YAML.read_bytes())
    lk.write_bytes(prereg.LOCK.read_bytes())
    for name, val in (("PREREG_YAML", y), ("LOCK", lk), ("AMENDMENTS", tmp_path / "AMENDMENTS.md"),
                      ("RENDERED", tmp_path / "PREREGISTRATION.md")):
        monkeypatch.setattr(prereg, name, val)
    monkeypatch.setattr(prereg, "evaluation_runs_exist", lambda: False)
    return y


def _flip(path):
    raw = path.read_bytes()
    lf = raw.replace(b"\r\n", b"\n")
    path.write_bytes(lf if raw != lf else lf.replace(b"\n", b"\r\n"))


def test_rehash_records_the_same_content_and_then_ignores_line_endings(sandbox):
    before = prereg.verify()
    if before["hash_method"] != prereg.TEXT_HASH_METHOD:
        entry = prereg.rehash("test: hash method only")
        assert entry["version"] == before["version"] and entry["content_unchanged_from_previous"]
        assert entry["previous"]["sha256"] == before["sha256_locked"]
        assert "UNCHANGED" in prereg.AMENDMENTS.read_text(encoding="utf-8")
    v = prereg.verify()
    assert v["matches"] and v["status"] == before["status"]                 # status never touched
    _flip(sandbox)                                                         # a teammate's checkout
    assert prereg.verify()["matches"]
    assert "nothing to do" in prereg.rehash("again")["message"]


def _old_style_lock(path):
    """Turn the sandbox lock into a pre-15-Dec-2026 entry: raw-byte hash, no hash_method."""
    import json

    lk = json.loads(prereg.LOCK.read_text(encoding="utf-8"))
    lk.pop("hash_method", None)
    lk["sha256"] = prereg.sha256_file(path)
    prereg.LOCK.write_text(json.dumps(lk), encoding="utf-8")


def test_rehash_refuses_changed_content(sandbox):
    _old_style_lock(sandbox)
    sandbox.write_text(sandbox.read_text(encoding="utf-8") + "\n# edited\n", encoding="utf-8")
    with pytest.raises(prereg.PreregError, match="differs"):
        prereg.rehash("should fail")


def test_raw_byte_entries_still_verify_and_rehash(sandbox):
    _old_style_lock(sandbox)
    assert prereg.verify()["matches"] and prereg.verify()["hash_method"] == "sha256 of the raw bytes"
    entry = prereg.rehash("test: hash method only")
    assert entry["content_unchanged_from_previous"] and prereg.verify()["matches"]
    _flip(sandbox)
    assert prereg.verify()["matches"]
