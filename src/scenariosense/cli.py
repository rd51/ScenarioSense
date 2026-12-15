"""Command-line entry point:  python -m scenariosense <command>   (Windows-friendly; the Makefile wraps it)."""

from __future__ import annotations

import argparse
import json
import sys

from .logging_utils import get_logger, setup_logging

log = get_logger("cli")


def _print(obj) -> None:
    print(json.dumps(obj, indent=2, ensure_ascii=False, default=str))


def cmd_check_env(_a) -> int:
    from .config import get_settings
    from . import paths

    print(f"secrets/.env present: {paths.ENV_FILE.exists()}")
    _print(get_settings().status())
    return 0


def cmd_import_raw(a) -> int:
    from .data.raw_import import import_hand_scraped, import_pcold
    from . import paths

    paths.ensure_dirs()
    _print({"raw": import_hand_scraped(force=a.force), "pcold": import_pcold(force=a.force)})
    return 0


def cmd_collect(a) -> int:
    from .data.collectors import run_collectors

    if "gdelt_bulk" in a.sources:
        from .data.collectors.gdelt_bulk import collect_gdelt_bulk

        _print({"gdelt_bulk": collect_gdelt_bulk(start=a.start, end=a.end)})
        a.sources = [x for x in a.sources if x != "gdelt_bulk"]
        if not a.sources:
            return 0
    res = run_collectors(a.sources, refresh=a.refresh)
    _print(res)
    return 0 if all(v.get("ok") for v in res.values()) else 2


def cmd_build_events(_a) -> int:
    from .data.normalise import build

    _, manifest = build()
    _print({k: manifest[k] for k in ("rows", "rows_by_regulator", "exact_duplicates_dropped",
                                     "possible_duplicates_flagged", "unparsed_dates")})
    return 0


def cmd_load_pcold(_a) -> int:
    from .data.pcold import build_pcold

    df = build_pcold()
    _print({"rows": len(df), "label_counts": df["basel_L1_label"].value_counts().to_dict()})
    return 0


def cmd_build_covariates(_a) -> int:
    from .data.covariates import build_covariates

    _print(build_covariates())
    return 0


def cmd_documents(a) -> int:
    from .data import documents as d

    if a.action == "index":
        _print(d.index_cbuae())
    elif a.action == "pilot":
        _print(d.pilot())
    else:
        _print(d.run(tuple(a.regulator)))
    return 0


def cmd_annotate(a) -> int:
    from pathlib import Path

    from .data import annotation as an

    q = an.US_DEV_QUEUE if a.set == "us_dev" else None
    if a.action == "build-us-dev":
        _print(an.build_us_dev_queue())
    elif a.action == "export":
        print(f"wrote {an.export_sheet(a.annotator, queue=q)}")
    elif a.action == "import":
        if not a.sheet:
            raise SystemExit("annotate import needs the sheet path")
        _print(an.import_sheet(a.annotator, Path(a.sheet), queue=q))
    elif a.action == "check":
        r = an.check(an.load_queue(q))
        _print({**r, "problems": r["problems"][:50], "n_problems": len(r["problems"])})
    elif a.action == "agreement":
        if q is not None:
            raise SystemExit("agreement/finalise write the UAE adjudication and gold files; US dev uses check only for now")
        _print(an.agreement())
    else:
        if q is not None:
            raise SystemExit("agreement/finalise write the UAE adjudication and gold files; US dev uses check only for now")
        _print(an.finalise())
    return 0


def cmd_translate(a) -> int:
    from .data.translate import translate_pcold

    _print(translate_pcold(limit=a.limit))
    return 0


def cmd_dl1(a) -> int:
    from .models import dl1

    if a.action == "download":
        print(f"checkpoint in {dl1.download()}")
    elif a.action == "info":
        cfg = dl1.load_config()
        d = dl1.model_dir(cfg)
        _print({"config_sha256": dl1.config_sha256(), "model": cfg["model"]["id"], "revision": cfg["model"]["revision"],
                "checkpoint_present": all((d / f).exists() for f in cfg["model"]["files"]),
                "runs": sorted(x.name for x in (dl1.paths.ROOT / cfg["outputs"]["artifacts_dir"]).glob("*") if x.is_dir())})
    elif a.action == "preflight":
        r = dl1.preflight()
        _print(r)
        return 0 if r["ok"] else 1
    else:
        _print(dl1.run_training(limit=a.limit, epochs=a.epochs, smoke=a.smoke, log_mlflow=not a.no_mlflow,
                                force=a.force))
    return 0


def cmd_rag(a) -> int:
    from .rag import corpus, index

    cfg = corpus.load_config()
    if a.action == "download":
        from huggingface_hub import snapshot_download

        e = cfg["embedding"]
        print(snapshot_download(e["id"], revision=e["revision"], allow_patterns=e["files"],
                                local_dir=str(index.paths.ROOT / e["local_dir"])))
    elif a.action == "build":
        idx = index.RagIndex.build()
        _print({k: v for k, v in idx.manifest.items() if not k.endswith("sha256")} | {"dir": str(index.out_dir(cfg))})
    elif a.action == "info":
        d = index.out_dir(cfg)
        _print(json.loads((d / index.MANIFEST).read_text(encoding="utf-8")) if (d / index.MANIFEST).exists()
               else {"index": "not built"})
    else:
        if not a.query:
            raise SystemExit("rag search needs a query")
        idx = index.RagIndex.load()
        hits = idx.search(a.query, k=a.k, as_of=a.as_of, exclude_event_id=a.exclude,
                          collections=a.collection or None)
        for h in hits:
            d = h.as_dict()
            print(f"{d['score']:.4f}  d{d['dense_rank']} l{d['lexical_rank']}  {d['chunk_id']}  {d['regulator']}  "
                  f"{d['action_date'] or '-'}  {d['source_kind']}\n        {d['text'][:220]}\n        {d['source_url']}")
    return 0


def cmd_card(a) -> int:
    """One S3 scenario card for an event in the normalised table (its decision document is the trigger text)."""
    import pandas as pd

    from . import paths
    from .llm import OllamaClient
    from .rag import card as K
    from .rag.index import RagIndex

    ev = pd.read_parquet(paths.EVENTS_PARQUET)
    row = ev[ev["event_id"] == a.event_id]
    if row.empty:
        raise SystemExit(f"no event {a.event_id!r} in {paths.EVENTS_PARQUET}")
    row = row.iloc[0]
    text = str(row.get("description") or "")
    from .data.documents import OUT as DOCS

    if paths.Path(DOCS).exists():
        docs = pd.read_parquet(DOCS, columns=["source_url", "text"])
        d = docs[docs["source_url"] == row["source_url"]]
        if not d.empty and len(str(d.iloc[0]["text"])) >= 500:
            text = str(d.iloc[0]["text"])
    if a.as_of:
        as_of = a.as_of
    else:
        hi = pd.Timestamp(row["action_date"]) + (pd.offsets.MonthEnd(0) if row.get("date_precision") == "month"
                                                 else pd.Timedelta(0))
        as_of = str((hi + pd.Timedelta(days=1)).date())   # the day after the action is public
    dl1 = None
    if a.dl1:
        from .models import dl1 as D

        dcfg = D.load_config()
        factory, tok = D.pretrained(dcfg)
        m = D.DL1.load(paths.Path(a.dl1), factory, tok, dcfg)
        classes = list(m.classes or dcfg["loss"]["classes"])

        def dl1(t: str):
            p = dict(zip(classes, (round(float(x), 4) for x in m.predict_proba([""], [t])[0])))
            return max(p, key=p.get), p
    from .observability.audit import AuditLog

    gen = K.ScenarioCardGenerator(OllamaClient.for_role(), RagIndex.load(), dl1_predict=dl1, dl1_ref=a.dl1,
                                  audit=AuditLog())
    card, call = gen.assess(a.event_id, text, as_of=as_of, source_url=str(row["source_url"]))
    out = K.save_card(card, call)
    print(f"wrote {out} (+ .json)  evidence_share={card.evidence_share}  items={card.n_items}  "
          f"unsupported={len(card.unsupported)}  problems={card.problems}  latency={call.latency_s:.0f}s")
    return 1 if card.problems else 0


def cmd_audit(a) -> int:
    """S5 audit log: verify the hash chain, anchor the head, list a subject's trail, or walk a record's lineage."""
    from .observability.audit import AuditLog

    log = AuditLog(a.log)
    if a.action == "verify":
        v = log.verify()
        _print(v.as_dict())
        return 0 if v.ok else 1
    if a.action == "anchor":
        _print(log.anchor(note=a.arg or "") or {"anchor": "log is empty"})
    elif a.action == "trace":
        if not a.arg:
            raise SystemExit("audit trace needs a subject (event id)")
        for r in log.trace(a.arg):
            print(f"{r['seq']:>6}  {r['ts'][:19]}  {r['layer']}  {r['kind']:<14} {r['actor']:<24} {r['hash'][:12]}  "
                  f"refs={[x[:12] for x in r['refs']]}")
    else:
        if not a.arg:
            raise SystemExit("audit lineage needs a record hash")
        full = [r["hash"] for r in log.records() if r["hash"].startswith(a.arg)]
        if len(full) != 1:
            raise SystemExit(f"{len(full)} records match {a.arg!r}")
        for r in log.lineage(full[0]):
            print(f"{r['seq']:>6}  {r['layer']}  {r['kind']:<14} {r['actor']:<24} {r['hash'][:12]}")
    return 0


def cmd_serve(a) -> int:
    """S6: the API (FastAPI, local only) or the committee cockpit (Gradio, a client of the API)."""
    from .serving.store import load_config

    cfg = load_config()["api"]
    if a.what == "api":
        import uvicorn

        from .serving.app import create_app

        uvicorn.run(create_app(), host=cfg["host"], port=a.port or cfg["port"], log_level="info")
    else:
        from .serving.cockpit import launch

        launch(api_base=a.api, port=a.port or 7860)
    return 0


def cmd_schedule(a) -> int:
    from .serving.scheduler import Scheduler

    sch = Scheduler()
    if a.action == "status":
        _print({"due_now": sch.due(), "state": sch.state()})
        return 0
    res = sch.run(dry_run=a.action == "due", only=a.only or None)
    _print(res or {"due": "nothing"})
    return 0 if all(r["status"] != "failed" for r in res) else 1


def cmd_dl2(a) -> int:
    """DL-2: describe the shared H2 severity frame, or fit on simulated data. No real-data fit here: that runs in the
    H2 harness once config/dl2.yaml `before_any_real_run` is met."""
    from .models import dl2 as D

    if a.action == "frame":
        _, info = D.severity_frame()
        _print(info)
        return 0
    y, X, dates, truth = D.simulate(n=6000, seed=1)
    m = D.NeuralGPD().fit(y, X, dates, progress=print)
    probe = X.iloc[:2].assign(regulator=["A", "B"], STLFSI4=0.0)
    xi, sigma = m.params(probe)
    _print({"kind": "SIMULATED smoke run - not evidence", "truth": truth, "u": m.u, "n_exceed": m.n_exceed,
            "sigma_ratio_B_over_A": round(float((sigma[:, 1] / sigma[:, 0]).mean()), 3),
            "q99_A_B": [round(float(v)) for v in m.quantile(0.99, probe)], "flags": m.flags, "history": m.history})
    return 0


def cmd_dl3(a) -> int:
    """DL-3: describe the shared H3 event sequence, or fit on simulated data. No real-data fit here: that runs in the
    H3 harness once config/dl3.yaml `before_any_real_run` is met."""
    from .models import dl3 as D

    if a.action == "frame":
        _, info = D.event_sequence()
        z = D.z_panel()
        info["z_months"] = [str(z.index.min()), str(z.index.max())]
        _print(info)
        return 0
    ev, z, truth = D.simulate(T=7000, n=0.5, seed=1)
    m = D.TransformerHawkes().fit(ev, z, end=5000.0, progress=print)
    _, info = m.loglik_terms(ev, z, 5000.0, 7000.0)
    _print({"kind": "SIMULATED smoke run - not evidence", "truth": truth, "branching": m.branching,
            "held_out_loglik": info["loglik"], "flags": m.flags, "history": m.history})
    return 0


def cmd_kind2(a) -> int:
    """Kind-2 early warning: describe the real panel, or backtest on simulated data. No real backtest here: that runs
    once config/kind2.yaml `before_any_real_run` is met."""
    from .models import kind2 as K

    if a.action == "frame":
        streams, info = K.event_streams()
        panel = K.build_panel(streams)
        lab = panel.dropna(subset=["y"])
        info.update({"rows": int(len(panel)), "labelled": int(len(lab)), "base_rate": round(float(lab["y"].mean()), 4),
                     "positives_by_stream": lab.groupby("stream")["y"].sum().astype(int).to_dict(),
                     "first_origin": str(panel["t"].min().date()), "last_origin": str(panel["t"].max().date()),
                     "features": K.feature_sets(panel, K.load_config())})
        _print(info)
        return 0
    ev, cov = K.simulate(seed=1)
    r = K.backtest(K.build_panel(ev, cov))
    _print({"kind": "SIMULATED smoke run - not evidence", "pooled": r["pooled"]})
    return 0


def cmd_overdispersion(a) -> int:
    """H3 prerequisite. Default: a SIMULATED demo through the synthetic protocol. --real: the real events through
    open_protocol("real"), which refuses until the prereg lock matches AND status is approved; the result is saved
    for decide_h3."""
    import pandas as pd

    from . import paths
    from .eval import overdispersion as O
    from .eval.harness import open_protocol

    if a.real:
        r = O.run(open_protocol("real"), pd.read_parquet(paths.EVENTS_PARQUET))
        print("saved", O.save(r))
        _print(O.summary_for_h3(r))
        return 0
    ev, z = O.simulate_events(overdispersed=True, seed=1)
    _print({"kind": "SIMULATED demo - not evidence", **O.summary_for_h3(O.run(open_protocol("synthetic"), ev, z))})
    return 0


def cmd_h1_eval(a) -> int:
    """H1: DL-1 vs TF-IDF+SVM, Complement NB, LLM zero-/few-shot. `status` lists what a real run waits for; `run`
    goes through open_protocol("real"), which refuses until the team has signed off the pre-registration."""
    from .eval import h1
    from .eval.harness import open_protocol

    if a.action == "status":
        r = h1.readiness()
        _print(r)
        return 0 if r["ready"] else 1
    from pathlib import Path

    from .llm import OllamaClient

    proto = open_protocol("real")
    out = h1.run(proto, h1.test_frame(), h1.build_predictors(OllamaClient.for_role(), Path(a.dl1) if a.dl1 else None))
    print("saved", h1.save(out))
    if "hypothesis" in out["primary"]:
        print("mlflow run", h1.log(out))
    _print({"primary": {k: out["primary"].get(k) for k in ("outcome", "rule")}, "scope": out["scope"]})
    return 0


def cmd_h2_eval(a) -> int:
    """H2: DL-2 vs unconditional GPD, GAM-GPD, gbex on rolling-origin folds. `status` lists what a real run waits for;
    `run` goes through open_protocol("real"), which refuses until the team has signed off the pre-registration."""
    from .eval import h2
    from .eval.harness import open_protocol

    if a.action == "status":
        r = h2.readiness()
        _print(r)
        return 0 if r["ready"] else 1
    import pandas as pd

    proto = open_protocol("real")
    events = pd.read_parquet(h2.paths.EVENTS_PARQUET)
    frame, info = h2.real_frame(h2.dl1_labels(events))
    out = h2.run(proto, frame, progress=print)
    out["frame"] = info
    print("saved", h2.save(out))
    if "hypothesis" in out["primary"]:
        print("mlflow run", h2.log(out))
    _print({"primary": {k: out["primary"].get(k) for k in ("outcome", "rule")}})
    return 0


def cmd_h3_eval(a) -> int:
    """H3: DL-3 vs homogeneous and non-homogeneous Poisson at annual origins. `status` lists what a real run waits for;
    `run` goes through open_protocol("real"), which refuses until the team has signed off the pre-registration."""
    from .eval import h3
    from .eval.harness import open_protocol

    if a.action == "status":
        r = h3.readiness()
        _print(r)
        return 0 if r["ready"] else 1
    proto = open_protocol("real")
    seqs, z, od = h3.real_inputs()
    out = h3.run(proto, seqs, z, overdispersion=od, progress=print)
    print("saved", h3.save(out))
    if "hypothesis" in out["primary"]:
        print("mlflow run", h3.log(out))
    _print({"primary": {k: out["primary"].get(k) for k in ("outcome", "rule")}})
    return 0


def cmd_kind2_eval(a) -> int:
    """Kind-2 (auxiliary, not a hypothesis): the early-warning backtest reported against its baseline and the trivial
    policies. `status` lists what a real run waits for; `run` goes through open_protocol("real"), which refuses until
    the team has signed off the pre-registration."""
    from .eval import kind2 as E
    from .eval.harness import open_protocol

    if a.action == "status":
        r = E.readiness()
        _print(r)
        return 0 if r["ready"] else 1
    proto = open_protocol("real")
    out = E.run(proto, E.real_inputs())
    print("saved", E.save(out))
    print("mlflow run", E.log(out))
    _print({k: out[k].get("reading") for k in ("primary", "alternative")})
    return 0


def cmd_h4_eval(a) -> int:
    """H4: reweighted US mix vs UAE-only and the US un-weighted mix. `status` lists what a real run waits for; `run`
    goes through open_protocol("real"), which refuses until the team has signed off the pre-registration."""
    from .eval import h4
    from .eval.harness import open_protocol

    if a.action == "status":
        r = h4.readiness()
        _print(r)
        return 0 if r["ready"] else 1
    proto = open_protocol("real")
    dl1_pred = None
    if h4.load_config()["us_labels"]["source"] == "dl1_predicted":
        import pandas as pd

        from .eval.h2 import dl1_labels

        ev = pd.read_parquet(h4.paths.EVENTS_PARQUET)
        dl1_pred = dl1_labels(ev[~ev["regulator"].isin(h4.UAE_REGULATORS)])
    out = h4.run(proto, *h4.real_inputs(dl1_pred))
    print("saved", h4.save(out))
    if "hypothesis" in out["primary"]:
        print("mlflow run", h4.log(out))
    _print({"primary": {k: out["primary"].get(k) for k in ("outcome", "rule")}})
    return 0


def cmd_h5_eval(a) -> int:
    """H5: ScenarioSense cards vs checklist, single LLM, LLM + raw retrieval. `status` lists what a real run waits
    for; `cards` generates every system's cards on the held-out events and the blinded sheet; `run` scores the
    annotated sheet. Both go through open_protocol("real"), which refuses until the team has signed off."""
    from .eval import h5
    from .eval.harness import open_protocol

    if a.action == "status":
        r = h5.readiness()
        _print(r)
        return 0 if r["ready"] else 1
    proto = open_protocol("real")
    if a.action == "cards":
        from pathlib import Path

        from .eval import h5_cards
        from .eval.h1 import latest_dl1_run
        from .llm import OllamaClient
        from .models import dl1 as D
        from .observability.audit import AuditLog
        from .rag.index import RagIndex

        dcfg = D.load_config()
        factory, tok = D.pretrained(dcfg)
        m = D.DL1.load(Path(a.dl1) if a.dl1 else latest_dl1_run(), factory, tok, dcfg)
        classes = list(m.classes or dcfg["loss"]["classes"])

        def dl1(t: str):
            p = dict(zip(classes, (round(float(x), 4) for x in m.predict_proba([""], [t])[0])))
            return max(p, key=p.get), p

        # band_predict stays None until the DL-2 band for UAE triggers is built (config/h5_eval.yaml): no band shown
        out = h5_cards.generate(proto, h5.real_events(), OllamaClient.for_role(), RagIndex.load(), dl1, None,
                                audit=AuditLog())
        _print({k: str(v) for k, v in out.items() if k != "records"})
        print("next: annotate", out["sheet"], "(blinded), then `h5-eval run`")
        return 0
    from .eval import h5_cards

    out = h5.run(proto, h5.real_events(), h5_cards.load_records(h5.SHEETS / "h5_records.jsonl"),
                 h5.import_sheet(h5.SHEETS / "h5_sheet.csv", h5.SHEETS / "h5_key.json"))
    print("saved", h5.save(out))
    print("mlflow run", h5.log(out))
    _print({"primary": {k: out["primary"].get(k) for k in ("outcome", "rule")}})
    return 0


def cmd_h6_eval(a) -> int:
    """H6a/b/c: the agent debate vs single-LLM comparators, and the commutator vs agreement-only. `status` lists what
    a real run waits for; `run` goes through open_protocol("real"), which refuses until the team has signed off."""
    from .eval import h6
    from .eval.harness import open_protocol

    if a.action == "status":
        r = h6.readiness()
        _print(r)
        return 0 if r["ready"] else 1
    open_protocol("real")
    raise SystemExit("H6 consumes S4 debate outputs (contracts/S4_interface.md); S4 is not integrated yet - see "
                     "config/h6_eval.yaml before_any_real_run")


def cmd_checklist(a) -> int:
    """H5 expert checklist: validate the team's file, freeze it (lock + SHA-256), or show its state."""
    from .baselines import checklist as C

    if a.action == "freeze":
        _print(C.freeze())
        return 0
    if a.action == "status":
        _print({"status": C.load().get("status"), **C.verify()})
        return 0
    errors, warnings = C.validate(C.load(), require_written=a.strict)
    _print({"errors": errors, "warnings": warnings})
    return 1 if errors else 0


def cmd_amounts(a) -> int:
    from .data import us_amounts as u

    names = {"fincen": "FinCEN", "cfpb": "CFPB", "sec": "SEC"}
    if a.action == "fetch":
        for r in a.regulators:
            _print(u.fetch(names[r], limit=a.limit))
    else:
        _print(u.extract(tuple(names[r] for r in a.regulators)))
    return 0


def cmd_data_card(_a) -> int:
    from .data.data_card import write_data_card

    p = write_data_card()
    print(f"wrote {p}")
    return 0


def cmd_gcc(a) -> int:
    from .gcc.readiness import readiness_table

    _print(readiness_table(cutoff=a.cutoff))
    return 0


def cmd_prereg(a) -> int:
    from .eval import prereg

    if a.action == "lock":
        _print(prereg.lock(note=a.note))
    elif a.action == "verify":
        _print(prereg.verify())
    elif a.action == "render":
        print(f"wrote {prereg.render_markdown()}")
    elif a.action == "amend":
        _print(prereg.amend(reason=a.note))
    elif a.action == "rehash":
        _print(prereg.rehash(reason=a.note))
    return 0


def cmd_phase1(a) -> int:
    """Offline Phase-1 pipeline: import -> build -> P-COLD -> data card -> MLflow data run."""
    from .data.pipeline import run_phase1

    _print(run_phase1(collect=a.collect))
    return 0


def cmd_check_models(_a) -> int:
    """Registry verdicts + the startup gate for the configured models (prints no secrets)."""
    from .config import get_settings
    from .llm_registry import ModelCutoffError, registry_report, require_llm_cutoffs

    s = get_settings()
    rows = registry_report(s.LLM_TRAINING_CUTOFF_MAX)
    print(f"LLM_TRAINING_CUTOFF_MAX = {s.LLM_TRAINING_CUTOFF_MAX}  (config/llm_models.yaml)")
    print()
    w = {k: max(len(k), *(len(str(r[k])) for r in rows)) for k in ("model", "vendor", "cutoff", "status", "allowed")}
    print("  ".join(k.ljust(w[k]) for k in w) + "  reason")
    for r in rows:
        print("  ".join(str(r[k]).ljust(w[k]) for k in w) + "  " + r["reason"])
    print()
    try:
        ok = require_llm_cutoffs(s)
    except ModelCutoffError as e:
        print(e)
        return 1
    print("Configured models pass:", {k: v.id for k, v in ok.items()})
    return 0


# Commands that send held-out events to an LLM. Each refuses to start unless every configured model passes the
# training-cutoff gate (scenariosense.llm_registry). Add agent / baseline / serving commands here as they are built.
LLM_COMMANDS: set[str] = set()


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):  # Windows consoles default to cp1252
        try:
            stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    setup_logging()
    p = argparse.ArgumentParser(prog="scenariosense", description=__doc__)
    p.add_argument("-v", "--verbose", action="store_true", help="show full tracebacks")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("check-env", help="show which settings are set (never prints secrets)").set_defaults(fn=cmd_check_env)
    s = sub.add_parser("import-raw", help="copy hand-scraped CSVs + P-COLD into data/")
    s.add_argument("--force", action="store_true")
    s.set_defaults(fn=cmd_import_raw)
    s = sub.add_parser("collect", help="run collectors (default: fed occ fdic cfpb; 'sec' only when named, "
                                       "because it sends SEC_CONTACT_EMAIL to sec.gov; 'macro' = fred eia gpr nyfed imf; 'gdelt' = news)")
    s.add_argument("sources", nargs="*", default=["fed", "occ", "fdic", "cfpb"])
    s.add_argument("--refresh", action="store_true", help="sec/gdelt: re-fetch even if cached in data/raw/sec/ or data/raw/news/gdelt/")
    s.add_argument("--start", default="2024-01-01", help="gdelt_bulk: first day YYYY-MM-DD")
    s.add_argument("--end", default=None, help="gdelt_bulk: last day YYYY-MM-DD (default yesterday)")
    s.set_defaults(fn=cmd_collect)
    sub.add_parser("build-events", help="normalise data/raw -> data/processed/events.parquet").set_defaults(
        fn=cmd_build_events)
    sub.add_parser("load-pcold", help="P-COLD train.xlsx -> data/processed/pcold_train.parquet").set_defaults(
        fn=cmd_load_pcold)
    sub.add_parser("build-covariates", help="data/raw/macro_*.csv -> as-of covariate panels in data/processed/"
                   ).set_defaults(fn=cmd_build_covariates)
    sub.add_parser("data-card", help="generate data/data_card.md").set_defaults(fn=cmd_data_card)
    s = sub.add_parser("annotate", help="gold labelling: export | import | check | agreement | finalise")
    s.add_argument("action", choices=["export", "import", "check", "agreement", "finalise", "build-us-dev"])
    s.add_argument("--set", choices=["uae", "us_dev"], default="uae", help="which queue (default: the UAE test set)")
    s.add_argument("--annotator", choices=["a1", "a2"], default="a1")
    s.add_argument("sheet", nargs="?", help="path of the annotator's sheet (import only)")
    s.set_defaults(fn=cmd_annotate)
    s = sub.add_parser("translate", help="P-COLD zh->en with the pinned MT model (prereg H1 mt_model)")
    s.add_argument("what", choices=["pcold"])
    s.add_argument("--limit", type=int, default=None, help="translate at most N new items (resumable)")
    s.set_defaults(fn=cmd_translate)
    s = sub.add_parser("dl1", help="DL-1 XLM-R event classifier (config/dl1.yaml): download | info | preflight | train")
    s.add_argument("action", choices=["download", "info", "preflight", "train"])
    s.add_argument("--force", action="store_true", help="run a full training run even if preflight fails (recorded)")
    s.add_argument("--limit", type=int, default=None, help="train on a seeded slice of N items (a smoke run)")
    s.add_argument("--epochs", type=int, default=None, help="override the configured epochs (smoke runs only)")
    s.add_argument("--smoke", action="store_true", help="tag the run as a smoke run")
    s.add_argument("--no-mlflow", action="store_true", help="do not log to MLflow")
    s.set_defaults(fn=cmd_dl1)
    s = sub.add_parser("dl2", help="DL-2 neural conditional GPD: frame (describe H2 severity data) | smoke (simulated fit)")
    s.add_argument("action", choices=["frame", "smoke"])
    s.set_defaults(fn=cmd_dl2)
    s = sub.add_parser("dl3", help="DL-3 Transformer Hawkes: frame (describe H3 event sequence) | smoke (simulated fit)")
    s.add_argument("action", choices=["frame", "smoke"])
    s.set_defaults(fn=cmd_dl3)
    s = sub.add_parser("kind2", help="Kind-2 early warning: frame (describe the real panel) | smoke (simulated backtest)")
    s.add_argument("action", choices=["frame", "smoke"])
    s.set_defaults(fn=cmd_kind2)
    s = sub.add_parser("overdispersion", help="H3 prerequisite: dispersion index + Cameron-Trivedi (simulated demo; --real needs an approved prereg)")
    s.add_argument("--real", action="store_true")
    s.set_defaults(fn=cmd_overdispersion)
    s = sub.add_parser("h1-eval", help="H1 evaluation: status (what a real run waits for) | run (needs the approved prereg)")
    s.add_argument("action", choices=["status", "run"])
    s.add_argument("--dl1", default=None, help="a DL-1 run directory (default: the latest full run for the current config)")
    s.set_defaults(fn=cmd_h1_eval)
    s = sub.add_parser("h2-eval", help="H2 evaluation: status (what a real run waits for) | run (needs the approved prereg)")
    s.add_argument("action", choices=["status", "run"])
    s.set_defaults(fn=cmd_h2_eval)
    s = sub.add_parser("h3-eval", help="H3 evaluation: status (what a real run waits for) | run (needs the approved prereg)")
    s.add_argument("action", choices=["status", "run"])
    s.set_defaults(fn=cmd_h3_eval)
    s = sub.add_parser("kind2-eval", help="Kind-2 evaluation (auxiliary): status | run (needs the approved prereg)")
    s.add_argument("action", choices=["status", "run"])
    s.set_defaults(fn=cmd_kind2_eval)
    s = sub.add_parser("h4-eval", help="H4 evaluation: status (what a real run waits for) | run (needs the approved prereg)")
    s.add_argument("action", choices=["status", "run"])
    s.set_defaults(fn=cmd_h4_eval)
    s = sub.add_parser("h5-eval", help="H5 evaluation: status | cards (generate + blinded sheet) | run (score the "
                                       "annotated sheet); cards and run need the approved prereg")
    s.add_argument("action", choices=["status", "cards", "run"])
    s.add_argument("--dl1", help="a DL-1 run directory (default: the latest full run)")
    s.set_defaults(fn=cmd_h5_eval)
    s = sub.add_parser("h6-eval", help="H6a/b/c evaluation: status (what a real run waits for) | run (needs the approved prereg)")
    s.add_argument("action", choices=["status", "run"])
    s.set_defaults(fn=cmd_h6_eval)
    s = sub.add_parser("checklist", help="H5 expert checklist: validate [--strict] | freeze | status")
    s.add_argument("action", choices=["validate", "freeze", "status"])
    s.add_argument("--strict", action="store_true", help="also require it to be team-written and complete")
    s.set_defaults(fn=cmd_checklist)
    s = sub.add_parser("rag", help="S3 retrieval (config/rag.yaml): download | build | info | search")
    s.add_argument("action", choices=["download", "build", "info", "search"])
    s.add_argument("query", nargs="?", help="search text")
    s.add_argument("--k", type=int, default=None)
    s.add_argument("--as-of", default=None, help="card date: only precedents dated before it (prereg guard)")
    s.add_argument("--exclude", default=None, help="event id being assessed (it and its document are excluded)")
    s.add_argument("--collection", action="append", choices=["uae_precedents", "us_precedents", "regulation"])
    s.set_defaults(fn=cmd_rag)
    s = sub.add_parser("serve", help="S6: api (FastAPI on 127.0.0.1) | cockpit (Gradio committee UI)")
    s.add_argument("what", choices=["api", "cockpit"])
    s.add_argument("--port", type=int, default=None)
    s.add_argument("--api", default=None, help="cockpit: API base URL (default from config/serving.yaml)")
    s.set_defaults(fn=cmd_serve)
    s = sub.add_parser("schedule", help="S6 live-data jobs: run (due jobs) | due (dry run) | status")
    s.add_argument("action", choices=["run", "due", "status"])
    s.add_argument("--only", action="append", help="run this job now regardless of its interval")
    s.set_defaults(fn=cmd_schedule)
    s = sub.add_parser("audit", help="S5 hash-chained audit log: verify | anchor | trace SUBJECT | lineage HASH")
    s.add_argument("action", choices=["verify", "anchor", "trace", "lineage"])
    s.add_argument("arg", nargs="?", help="subject (trace), hash prefix (lineage) or note (anchor)")
    s.add_argument("--log", default=None, help="log name (default from config/observability.yaml)")
    s.set_defaults(fn=cmd_audit)
    s = sub.add_parser("card", help="S3 evidence-gated scenario card for one event (config/card.yaml)")
    s.add_argument("event_id")
    s.add_argument("--as-of", default=None, help="card date (default: the day after the action date)")
    s.add_argument("--dl1", default=None, help="DL-1 artifact dir: its prediction supplies the event type")
    s.set_defaults(fn=cmd_card)
    s = sub.add_parser("amounts", help="US penalty amounts from SEC / FinCEN / CFPB documents: fetch | extract")
    s.add_argument("action", choices=["fetch", "extract"])
    s.add_argument("regulators", nargs="*", choices=["fincen", "cfpb", "sec"], default=["fincen", "cfpb", "sec"])
    s.add_argument("--limit", type=int, default=None, help="fetch at most N new documents per regulator")
    s.set_defaults(fn=cmd_amounts)
    s = sub.add_parser("documents", help="UAE decision documents: index (CBUAE) | pilot (DFSA go/no-go) | run")
    s.add_argument("action", choices=["index", "pilot", "run"])
    s.add_argument("--regulator", nargs="+", default=["DFSA", "CBUAE", "FSRA"], choices=["DFSA", "CBUAE", "FSRA"],
                   help="run rewrites the documents table with exactly these regulators - name all of them")
    s.set_defaults(fn=cmd_documents)
    s = sub.add_parser("gcc", help="evaluate jurisdiction profiles -> readiness matrix")
    s.add_argument("--cutoff", default=None, help="LLM training cutoff YYYY-MM-DD (default: settings)")
    s.set_defaults(fn=cmd_gcc)
    s = sub.add_parser("prereg", help="pre-registration: lock | verify | render | amend | rehash")
    s.add_argument("action", choices=["lock", "verify", "render", "amend", "rehash"])
    s.add_argument("--note", default="")
    s.set_defaults(fn=cmd_prereg)
    sub.add_parser("check-models", help="LLM training-cutoff registry + startup gate").set_defaults(
        fn=cmd_check_models)
    s = sub.add_parser("phase1", help="run the whole offline Phase-1 pipeline")
    s.add_argument("--collect", action="store_true", help="also run network collectors first")
    s.set_defaults(fn=cmd_phase1)

    a = p.parse_args(argv)
    try:
        if a.cmd in LLM_COMMANDS:
            from .llm_registry import require_llm_cutoffs

            require_llm_cutoffs()
        return a.fn(a)
    except Exception as e:  # surface clear messages (e.g. MissingSettingError) without a wall of traceback
        log.error("%s: %s", type(e).__name__, e)
        if a.verbose:
            raise
        return 1


if __name__ == "__main__":
    sys.exit(main())
