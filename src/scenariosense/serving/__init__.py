"""S6 serving: FastAPI + DuckDB (app.py, store.py) running models live and serving no stored numbers; the Gradio
committee cockpit (cockpit.py, a client of the API); the live-data scheduler (scheduler.py) for cron / Task Scheduler.
Settings: config/serving.yaml. `python -m scenariosense serve api|cockpit`, `schedule run|due|status`.
"""
