"""S6 committee cockpit (Gradio). A thin client over the API: it never loads a model or touches data itself, so the
committee sees exactly what the API computed and recorded.

Tabs: Events (source records) -> Card (generate one now; read its evidence and what the gate rejected) -> Committee
(record the committee's own decision against the card's audit record) -> Audit (verify the chain, trace an event).
"""

from __future__ import annotations

import json
from collections.abc import Callable

from .app import DISCLAIMER
from .store import load_config

Caller = Callable[[str, str, dict | None], dict | list]


def http_caller(base_url: str, timeout_s: float = 900.0) -> Caller:
    import httpx

    def call(method: str, path: str, body: dict | None = None):
        r = httpx.request(method, base_url.rstrip("/") + path, json=body if method == "POST" else None,
                          params=body if method == "GET" else None, timeout=timeout_s)
        if r.status_code >= 400:
            try:
                detail = r.json().get("detail")
            except Exception:  # noqa: BLE001
                detail = r.text[:500]
            raise RuntimeError(f"{r.status_code}: {detail}")
        return r.json()
    return call


def build_cockpit(call: Caller):
    import gradio as gr

    decisions = load_config()["committee"]["decisions"]

    def search(regulator, jurisdiction, q, since, until, limit):
        p = {k: v for k, v in {"regulator": regulator, "jurisdiction": jurisdiction, "q": q, "since": since,
                               "until": until, "limit": int(limit or 50)}.items() if v}
        r = call("GET", "/events", p)
        rows = [[x.get(k) for k in ("event_id", "regulator", "action_date", "entity", "amount", "currency",
                                    "basel_L1_label", "source_url")] for x in r["rows"]]
        return rows, f"{r['total']} matching events. {r['notes']['amount']}. {r['notes']['label']}."

    def card(event_id, as_of):
        if not event_id:
            raise gr.Error("enter an event id")
        r = call("POST", "/cards", {"event_id": event_id.strip(), "as_of": as_of or None})
        c = r["card"]
        rec = (c.get("provenance") or {}).get("audit", {}).get("card_record", "")
        return r["markdown"], rec, json.dumps(c.get("unsupported", []), indent=2, ensure_ascii=False)

    def decide(card_record, decision, rationale, committee):
        r = call("POST", "/committee/decisions", {"card_record": (card_record or "").strip(), "decision": decision,
                                                   "rationale": rationale, "committee": committee})
        return json.dumps(r, indent=2)

    def history(card_record):
        return json.dumps(call("GET", "/committee/decisions", {"card_record": (card_record or "").strip()}), indent=2)

    def verify(log):
        return json.dumps(call("GET", f"/audit/{log or 'main'}/verify", None), indent=2)

    def trace(log, subject):
        return json.dumps(call("GET", f"/audit/{log or 'main'}/trace/{subject}", None), indent=2)

    with gr.Blocks(title="ScenarioSense UAE - committee cockpit") as ui:
        gr.Markdown(f"## ScenarioSense UAE — committee cockpit\n**{DISCLAIMER}**")
        with gr.Tab("Events"):
            with gr.Row():
                reg = gr.Textbox(label="Regulator (e.g. DFSA)")
                jur = gr.Textbox(label="Jurisdiction prefix (e.g. UAE)")
                q = gr.Textbox(label="Text search")
            with gr.Row():
                since = gr.Textbox(label="From (YYYY-MM-DD)")
                until = gr.Textbox(label="To (YYYY-MM-DD)")
                lim = gr.Number(label="Rows", value=50, precision=0)
            go = gr.Button("Search")
            table = gr.Dataframe(headers=["event_id", "regulator", "action_date", "entity", "amount", "currency",
                                          "basel_L1_label", "source_url"], interactive=False, wrap=True)
            note = gr.Markdown()
            go.click(search, [reg, jur, q, since, until, lim], [table, note])
        with gr.Tab("Scenario card"):
            with gr.Row():
                eid = gr.Textbox(label="Event id")
                aso = gr.Textbox(label="Card date (blank = day after the action)")
            gen = gr.Button("Generate card now (takes minutes on CPU)")
            md = gr.Markdown()
            rec = gr.Textbox(label="Card audit record (use it to record the committee decision)", interactive=False)
            uns = gr.Code(label="Rejected by the evidence gate", language="json")
            gen.click(card, [eid, aso], [md, rec, uns])
        with gr.Tab("Committee decision"):
            gr.Markdown("The committee's decision is recorded against the card's audit record. "
                        "Use a committee or role name, not personal names.")
            crec = gr.Textbox(label="Card audit record (64 hex)")
            dec = gr.Dropdown(decisions, label="Decision")
            rat = gr.Textbox(label="Rationale", lines=4)
            com = gr.Textbox(label="Committee / role", value="Operational Risk Committee")
            save = gr.Button("Record decision")
            out = gr.Code(language="json")
            save.click(decide, [crec, dec, rat, com], out)
            gr.Button("Show decisions for this card").click(history, crec, out)
        with gr.Tab("Audit"):
            with gr.Row():
                logn = gr.Textbox(label="Log", value="main")
                subj = gr.Textbox(label="Event id to trace")
            aout = gr.Code(language="json")
            with gr.Row():
                gr.Button("Verify chain").click(verify, logn, aout)
                gr.Button("Trace event").click(trace, [logn, subj], aout)
    return ui


def launch(api_base: str | None = None, port: int = 7860) -> None:
    cfg = load_config()["api"]
    ui = build_cockpit(http_caller(api_base or f"http://{cfg['host']}:{cfg['port']}"))
    ui.launch(server_name="127.0.0.1", server_port=port, share=False)
