import pandas as pd
import pytest

from scenariosense.data.basel import BASEL_L1, PCOLD_LOSSTYPE_TO_BASEL
from scenariosense.data.pcold import VAL_FRACTION, PcoldMappingError, _map


def test_unknown_pcold_label_raises_instead_of_guessing():
    with pytest.raises(PcoldMappingError):
        _map(pd.Series(["内部欺诈", "未知类别"]), PCOLD_LOSSTYPE_TO_BASEL, "loss_type")


def test_pcold_table(pcold):
    assert len(pcold) == 1299
    assert set(pcold["basel_L1_label"]) <= set(BASEL_L1)
    assert pcold["basel_L1_label"].notna().all()


def test_pcold_split_is_disjoint_and_about_15_percent(pcold):
    split_col = next(c for c in ("split", "fold") if c in pcold.columns)
    val = pcold[split_col].eq("val")
    assert abs(val.mean() - VAL_FRACTION) < 0.02
    text_col = next(c for c in ("text_hash", "text") if c in pcold.columns)
    assert not set(pcold.loc[val, text_col]) & set(pcold.loc[~val, text_col])
