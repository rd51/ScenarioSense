import pytest

from scenariosense.data.basel import BASEL_L1, PCOLD_LOSSTYPE_TO_BASEL, weak_label


@pytest.mark.parametrize("text,code,rule", [
    ("failed to maintain an effective anti-money laundering programme", "CPBP", "cpbp_aml_sanctions"),
    ("conducted virtual asset activities without a licence", "CPBP", "cpbp_unlicensed_activity"),
    ("employee embezzled customer funds", "IF", "if_embezzlement"),
    ("customers lost funds to a phishing campaign", "EF", "ef_external_fraud"),
    ("branch destroyed by fire", "DPA", "dpa_physical_damage"),
    ("failed to file CRS returns", "EDPM", "edpm_reporting"),
])
def test_rules_fire_on_conduct(text, code, rule):
    got, rid, _ = weak_label(text)
    assert (got, rid) == (code, rule)


@pytest.mark.parametrize("text", [
    "the officer was fired in 2019",           # 'fire' inside 'fired'
    "laboratory equipment supplier",            # 'labour' inside 'laboratory' (v0 bug)
    "Federal Reserve written agreement",        # names the action, not the conduct
])
def test_word_boundaries_prevent_false_hits(text):
    assert weak_label(text)[0] is None


def test_candidates_record_every_match_first_rule_wins():
    code, rid, cands = weak_label("unlicensed money laundering scheme")
    assert code == "CPBP" and rid == "cpbp_aml_sanctions"
    assert cands == "CPBP"
    code, _, cands = weak_label("embezzlement concealed through money laundering")
    assert code == "IF" and cands.split(";") == ["IF", "CPBP"]


def test_source_rule_only_when_text_is_silent():
    assert weak_label("", "FinCEN")[:2] == ("CPBP", "source_fincen_bsa_aml")
    assert weak_label("employee embezzled funds", "FinCEN")[0] == "IF"
    assert weak_label("", "OCC")[0] is None


def test_pcold_mapping_covers_all_seven_basel_types():
    assert set(PCOLD_LOSSTYPE_TO_BASEL.values()) == set(BASEL_L1)
