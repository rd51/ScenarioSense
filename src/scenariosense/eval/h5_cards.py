"""H5 card-generation stage: all four systems on the SAME held-out events -> normalised records + the blinded sheet
(config/h5_eval.yaml `generation`). Scoring is eval.h5.

  ScenarioSense        rag.card.ScenarioCardGenerator (the S3 evidence-gated card), DL-1 event type, DL-2 band via
                       `band_predict` (a fitted model's band, or no band - never an LLM number)
  expert checklist     baselines.checklist (frozen in a real run), event type from DL-1
  single LLM           baselines.single_llm, seed 42
  LLM + raw retrieval  baselines.raw_retrieval (same index, no gate), seed 42

Every system reads the same trigger text with the same card date (the day after the action is public), and every LLM
call goes through the harness's post-cutoff check. Running this on real held-out events IS part of the H5 test, so a
real run needs the approved protocol. Outputs: <name>_records.jsonl (the normalised records), <name>_cards.jsonl (each
card as produced, for audit) and the blinded sheet + its git-ignored key.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict, is_dataclass
from pathlib import Path

import pandas as pd

from . import h5
from . import harness as H

Dl1 = Callable[[str], tuple[str, dict]]


def _as_dict(card) -> dict:
    if hasattr(card, "to_dict"):
        return card.to_dict()
    return asdict(card) if is_dataclass(card) else dict(card)


def generate(proto: H.Protocol, events: pd.DataFrame, client, index, dl1_predict: Dl1 | None,
             band_predict: Callable | None = None, *, name: str = "h5", out_dir: Path | None = None,
             audit=None, checklist_path: Path | None = None) -> dict:
    """events: event_id, text, action_date, date_precision, source_url, regulator, is_synthetic (the H5 test set).
    Returns {records, sheet, key, records_file, cards_file, counts}."""
    from ..baselines.checklist import CHECKLIST, ChecklistBaseline
    from ..baselines.raw_retrieval import RawRetrievalCard, card_date
    from ..baselines.single_llm import SingleLLMCard
    from ..rag.card import ScenarioCardGenerator

    cfg = h5.load_config()
    choice = cfg["systems"][h5.MODEL]["card"]
    if not choice.startswith("rag.card.ScenarioCardGenerator"):
        raise NotImplementedError(f"ScenarioSense card {choice!r}: only the S3 card generator is wired here")
    if proto.mode == "real" and dl1_predict is None:
        raise H.ProtocolError("a real H5 run takes the event type from DL-1 (pass dl1_predict)")
    H.check_data(proto, events, llm_involved=True)
    df = events.reset_index(drop=True).copy()
    df["as_of"] = [card_date(d, p) for d, p in zip(df["action_date"], df.get("date_precision",
                                                                             pd.Series([None] * len(df))))]
    seed = int(cfg["generation"]["seed"])
    trig = dict(zip(df["event_id"], df["text"].astype(str)))

    def text_of(cid: str) -> str:
        row = index.get(cid)
        return "" if row is None else str(row.get("text", ""))[: int(cfg["generation"]["source_chars"])]

    records, raw, problems = [], [], {s: 0 for s in h5.SYSTEMS}
    gen = ScenarioCardGenerator(client, index, dl1_predict=dl1_predict, audit=audit, band_predict=band_predict)
    for _, r in df.iterrows():
        # the stage checked every event above; in synthetic mode the generator's own one-row check would lack the
        # is_synthetic column, so it is passed the protocol in real mode only
        card, _ = gen.assess(r["event_id"], r["text"], r["as_of"], r.get("source_url", "") or "",
                             proto=proto if proto.mode == "real" else None)
        problems[h5.MODEL] += bool(card.problems)
        records.append(h5.normalise(h5.MODEL, card, source_text=text_of, trigger=trig[r["event_id"]]))
        raw.append({"system": h5.MODEL, "card": _as_dict(card)})

    et = {}
    for e, t in trig.items():
        if dl1_predict is not None:
            code, _ = dl1_predict(t)
            et[e] = {"event_type": code, "source": "dl1"}
    cl = ChecklistBaseline(checklist_path or CHECKLIST)
    for card in cl.assess(proto, df, et):
        problems["expert checklist"] += bool(card.problems)
        records.append(h5.normalise("expert checklist", card))
        raw.append({"system": "expert checklist", "card": _as_dict(card)})

    for card in SingleLLMCard(client).assess(proto, df, seed=seed).cards:
        problems["single LLM"] += bool(card.problems)
        records.append(h5.normalise("single LLM", card, trigger=trig[card.event_id]))
        raw.append({"system": "single LLM", "card": _as_dict(card)})

    rr = RawRetrievalCard(client, index).assess(proto, df, seed=seed)
    for card in rr.cards:
        problems["LLM + raw retrieval"] += bool(card.problems)
        offered = [s["chunk_id"] for s in rr.sources.get(card.event_id, [])]
        records.append(h5.normalise("LLM + raw retrieval", card, offered=offered, source_text=text_of,
                                    trigger=trig[card.event_id]))
        raw.append({"system": "LLM + raw retrieval", "card": _as_dict(card)})

    d = out_dir or h5.SHEETS
    d.mkdir(parents=True, exist_ok=True)
    rec_f, card_f = d / f"{name}_records.jsonl", d / f"{name}_cards.jsonl"
    rec_f.write_text("".join(json.dumps(x, default=str) + "\n" for x in records), encoding="utf-8")
    card_f.write_text("".join(json.dumps(x, default=str) + "\n" for x in raw), encoding="utf-8")
    sheet, key = h5.export_sheet(records, name, triggers=trig, seed=seed, out_dir=d)
    return {"records": records, "records_file": rec_f, "cards_file": card_f, "sheet": sheet, "key": key,
            "counts": {"events": len(df), "cards_with_problems": problems,
                       "sheet_rows": int(len(pd.read_csv(sheet)))}}


def load_records(path: Path) -> list[dict]:
    """The records written by `generate` (bands back to tuples)."""
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            r["band"] = tuple(r["band"]) if r.get("band") else None
            out.append(r)
    return out
