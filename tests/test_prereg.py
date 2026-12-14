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
