"""Refresh complete quotes as a batch. No secrets in the application or its outputs."""

import os
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import requests
import tomli

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from lab.market import CONTEXT, ROOT, UNIVERSE, check_quotes, validate  # noqa: E402


def credentials():
    names = ("TIINGO_API_KEY", "FRED_API_KEY")
    keys = [os.getenv(k, "").strip() for k in names]
    if all(keys):
        return keys
    bundle = os.getenv("STREAMLIT_SECRETS_TOML", "").strip()
    if not bundle:
        local = ROOT / ".streamlit/secrets.toml"
        if local.is_file():
            bundle = local.read_text()
    try:
        fallback = tomli.loads(bundle)
    except ValueError:
        raise RuntimeError("The Actions TOML secret is invalid") from None
    keys = [v or str(fallback.get(k, "")).strip() for k, v in zip(names, keys)]
    if not all(keys):
        raise RuntimeError("Both Tiingo and FRED keys are required for refresh")
    return keys


def request_json(session, url, label, params, headers=None):
    for attempt in range(3):
        try:
            r = session.get(
                url,
                params=params,
                headers=headers,
                allow_redirects=False,
                timeout=(10, 70),
            )
            if r.status_code == 200:
                return r.json()
            if r.status_code not in (429, 500, 502, 503, 504):
                break
        except (requests.RequestException, ValueError):
            pass
        time.sleep(2**attempt)
    # HTTP exceptions, response bodies and request URLs may contain credentials.
    raise RuntimeError(
        f"Unable to refresh {label}. Check provider access and quotas."
    ) from None


def prices(session, key, ticker):
    raw = request_json(
        session,
        f"https://api.tiingo.com/tiingo/daily/{ticker}/prices",
        ticker,
        {"startDate": "2010-01-01", "resampleFreq": "daily"},
        {"Authorization": f"Token {key}"},
    )
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"Empty Tiingo response for {ticker}")
    frame = pd.DataFrame(raw)[
        ["date", "open", "high", "low", "close", "adjClose", "volume"]
    ].copy()
    frame["date"] = (
        pd.to_datetime(frame.date, utc=True).dt.tz_localize(None).dt.normalize()
    )
    for col in frame.columns.drop("date"):
        frame[col] = pd.to_numeric(frame[col])
    return frame.loc[frame.volume != 0].sort_values("date").reset_index(drop=True)


def series(session, key, sid):
    raw = request_json(
        session,
        "https://api.stlouisfed.org/fred/series/observations",
        sid,
        {"api_key": key, "file_type": "json", "series_id": sid},
    )
    frame = pd.DataFrame(raw["observations"])[["date", "value"]].copy()
    frame["date"] = pd.to_datetime(frame.date)
    frame["value"] = pd.to_numeric(frame.value.replace(".", None))
    if frame.dropna().empty or frame.date.duplicated().any() or frame.date.isna().any():
        raise ValueError(f"Invalid FRED data for {sid}")
    return frame.sort_values("date").reset_index(drop=True)


def refresh(root=ROOT):
    token, key = credentials()
    with requests.Session() as session, TemporaryDirectory(dir=root / "data") as tmp:
        staged = {}
        batch = {}
        for ticker in UNIVERSE:
            frame = prices(session, token, ticker)
            path = root / "data/raw/tiingo" / f"{ticker}.parquet"
            checked = check_quotes(frame, ticker)
            if path.exists():
                old = check_quotes(pd.read_parquet(path), ticker)
                if old.index.difference(checked.index).size:
                    raise ValueError(f"{ticker} would lose previously traded dates")
            batch[ticker] = frame
            staged[path] = frame
            time.sleep(0.65)
        market = validate(batch)
        if market.alerts:
            raise ValueError("Rejected the new batch. " + " | ".join(market.alerts))
        if (
            pd.Timestamp.now(tz="UTC").tz_localize(None).normalize() - market.through
        ).days > 7:
            raise ValueError("The complete ETF batch is stale")
        for sid in CONTEXT:
            path = root / "data/raw/fred" / f"{sid}.parquet"
            frame = series(session, key, sid)
            if (
                path.exists()
                and frame.dropna().date.max()
                < pd.read_parquet(path).dropna().date.max()
            ):
                raise ValueError(f"Stale response for {sid}")
            if path.exists():
                # Some providers return only a rolling window. Keep older observations.
                original = pd.read_parquet(path)
                prefix = original.loc[original.date < frame.date.min()]
                frame = pd.concat([prefix, frame], ignore_index=True)
            staged[path] = frame
            time.sleep(0.4)
        for path, frame in staged.items():
            frame.to_parquet(Path(tmp) / path.name, index=False)
        for path in staged:
            path.parent.mkdir(parents=True, exist_ok=True)
            (Path(tmp) / path.name).replace(path)
        print(
            f"Validated {len(market.prices)} complete sessions through {market.through.date()}"
        )


if __name__ == "__main__":
    refresh()
    if os.getenv("GITHUB_ACTIONS") == "true":
        from lab.audit import record
        from lab.market import load_market

        record(load_market(), os.environ["GITHUB_SHA"], pd.Timestamp.now(tz="UTC"))
