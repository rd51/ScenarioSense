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
    s = sub.add_parser("prereg", help="pre-registration: lock | verify | render | amend")
    s.add_argument("action", choices=["lock", "verify", "render", "amend"])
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
