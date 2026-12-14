"""H1 LLM baselines: zero-shot and few-shot Basel L1 classification with the local sensor model.

Both run through the evaluation harness's data check, so they refuse:
  * any test event not strictly after the pre-registered LLM training cutoff (memorisation);
  * real events while the protocol is unsigned (synthetic mode accepts only synthetic rows);
  * few-shot examples that also appear in the test set (leakage).
An unparseable or out-of-vocabulary reply is scored as the abstain label (always wrong), never dropped.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..data.basel import BASEL_L1
from ..eval import harness as H
from ..llm import LLMCall, LLMClient, parse_json
from ..prompts import Prompt, load_prompt
from . import config_sha256, load_config

LABEL_SCHEMA = {
    "type": "object",
    "properties": {"label": {"type": "string", "enum": list(BASEL_L1)},
                   "confidence": {"type": "number", "minimum": 0, "maximum": 1}},
    "required": ["label", "confidence"],
}


def _prompt(ref: str) -> Prompt:
    agent, version = ref.split("/")
    return load_prompt(agent, version)


def _norm(t: str) -> str:
    return " ".join(str(t).split()).lower()


@dataclass
class LLMPredictions:
    labels: list[str]
    confidences: list[float | None]
    calls: list[LLMCall]
    n_invalid: int
    prompt: str
    prompt_sha256: str
    config_sha256: str
    examples: list[dict] = field(default_factory=list)


class LLMClassifier:
    """mode 'zero' or 'few'. Few-shot needs fit(train_text, train_y) to draw the k-per-class examples."""

    def __init__(self, client: LLMClient, mode: str = "zero"):
        if mode not in ("zero", "few"):
            raise ValueError("mode must be 'zero' or 'few'")
        self.client, self.mode = client, mode
        self.cfg = load_config()["H1"]["llm"]
        self.prompt = _prompt(self.cfg["prompts"]["zero_shot" if mode == "zero" else "few_shot"])
        self.examples: list[dict] = []

    def fit(self, train_text: Sequence[str], train_y: Sequence[str]) -> "LLMClassifier":
        """Draw k examples per class with the fixed seed (classes with fewer than k give all they have)."""
        if self.mode == "zero":
            return self
        rng = np.random.default_rng(load_config()["seed"])
        df = pd.DataFrame({"text": list(train_text), "y": list(train_y)})
        k, cut = self.cfg["k_per_class"], self.cfg["max_example_chars"]
        ex = []
        for c in BASEL_L1:                      # fixed class order
            pool = df.index[df["y"] == c].to_numpy()
            take = rng.choice(pool, size=min(k, len(pool)), replace=False) if len(pool) else []
            ex += [{"label": c, "text": str(df.at[i, "text"])[:cut], "train_row": int(i)} for i in sorted(take)]
        self.examples = ex
        return self

    def _examples_block(self) -> str:
        return "\n\n".join(f'Text: """{e["text"]}"""\nLabel: {e["label"]}' for e in self.examples)

    def predict(self, proto: H.Protocol, df: pd.DataFrame, text_col: str = "text",
                labels_source: Sequence[str] | None = None) -> LLMPredictions:
        H.check_data(proto, df, labels_source=labels_source, llm_involved=True)
        if self.mode == "few":
            if not self.examples:
                raise ValueError("few-shot: call fit() on the training data first")
            test = {_norm(t)[:200] for t in df[text_col]}
            leaked = [e for e in self.examples if _norm(e["text"])[:200] in test]
            if leaked:
                raise H.ProtocolError(f"{len(leaked)} few-shot example(s) also appear in the test set")
        abstain, cut = self.cfg["abstain_label"], self.cfg["max_input_chars"]
        labels, conf, calls, bad = [], [], [], 0
        for text in df[text_col].astype(str):
            slots = {"text": text[:cut]}
            if self.mode == "few":
                slots["examples"] = self._examples_block()
            call = self.client.chat(self.prompt.render(**slots), schema=LABEL_SCHEMA, options=self.cfg["options"],
                                    call_tag=f"h1_{self.mode}_shot")
            call.meta.update({"prompt": f"{self.prompt.agent}/{self.prompt.version}",
                              "prompt_sha256": self.prompt.sha256, "input_truncated": len(text) > cut})
            calls.append(call)
            reply = parse_json(call.text) if not call.error else None
            lab = (reply or {}).get("label")
            if lab not in BASEL_L1:
                bad += 1
                labels.append(abstain)
                conf.append(None)
                continue
            c = (reply or {}).get("confidence")
            labels.append(lab)
            conf.append(float(c) if isinstance(c, (int, float)) and 0 <= c <= 1 else None)
        return LLMPredictions(labels, conf, calls, bad, f"{self.prompt.agent}/{self.prompt.version}",
                              self.prompt.sha256, config_sha256(), list(self.examples))
