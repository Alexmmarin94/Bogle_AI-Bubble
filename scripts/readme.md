# Active pipeline

Run `python scripts/99_update_all.py --offline` to validate quotes and compute the same comparisons as the web UI. The optional `--export DIRECTORY` argument writes accounting and target ledgers.

GitHub Actions runs `refresh.py` with private environment variables. The scheduled job then checks the report before committing the data. Streamlit never calls the providers. All model code lives in `app/lab`.

The earlier numbered scripts 01 through 08 are retained for historical reference only. They belong to the original data format, some expect a local configuration file, and they must not be chained into the new job. Archived outputs in `data/state` do not feed the app.
