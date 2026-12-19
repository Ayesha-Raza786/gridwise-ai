"""Run:  python -m pytest -q tests   (or: python tests/test_forecast_ml.py)"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from modules import forecast_ml as fm  # noqa: E402


def make_df(days=110, seed=1):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-01-01", periods=days * 24, freq="h")
    rows = []
    for b, (base, peak) in {"A": (10, 40), "B": (5, 25)}.items():
        day = np.exp(-0.5 * ((idx.hour.values - 13) / 3.5) ** 2)
        kwh = np.where(idx.dayofweek.values >= 5, base, base + peak * day) * rng.normal(1, 0.03, len(idx))
        rows.append(pd.DataFrame({"timestamp": idx, "building": b, "kwh": kwh}))
    return pd.concat(rows, ignore_index=True)


def test_shapes_and_bounds():
    r = fm.run_forecast(make_df())
    f = r["forecast"]
    assert len(f) == 720 and f["timestamp"].is_monotonic_increasing
    assert (f["predicted_kwh"] >= 0).all()
    assert (f["lower_kwh"] <= f["predicted_kwh"] + 1e-9).all() and (f["upper_kwh"] >= f["predicted_kwh"] - 1e-9).all()
    assert r["holdout_days"] in (29, 30) and r["scores"]["mape"] > 0
    assert set(r["peaks"].columns) >= {"weekday", "peak_start", "peak_end"} and len(r["peaks"]) == 30
    assert r["forecast"]["timestamp"].min() == r["series"].index.max() + pd.Timedelta(hours=1)


def test_beats_average_week_on_regular_data():
    r = fm.run_forecast(make_df())
    assert r["scores"]["mape"] < 10 and r["scores"]["mae"] <= r["baseline_scores"]["mae"] * 1.2


def test_holdout_days_never_leak_into_their_own_predictions():
    df = make_df()
    r1 = fm.run_forecast(df)
    start = r1["holdout"]["timestamp"].min()
    df2 = df.copy()
    df2.loc[df2["timestamp"] >= start, "kwh"] *= 3          # change only the hidden days
    r2 = fm.run_forecast(df2)
    np.testing.assert_allclose(r1["holdout"]["predicted_kwh"], r2["holdout"]["predicted_kwh"])
    assert r2["scores"]["mape"] > r1["scores"]["mape"]       # the score notices the change
    assert not np.allclose(r1["forecast"]["predicted_kwh"], r2["forecast"]["predicted_kwh"])


def test_correction_weight_is_chosen_before_the_test_period():
    r = fm.run_forecast(make_df())
    assert r["correction_weight"] in fm.WEIGHTS and r["selection_note"]
    assert set(r["validation_mae"]) == {str(w) for w in fm.WEIGHTS}
    if r["correction_weight"] == 0:                     # then the result must equal the plain profile forecast
        assert r["scores"]["mae"] == r["profile_scores"]["mae"]
    else:
        assert r["scores"]["mae"] != r["profile_scores"]["mae"]


def test_holiday_drop_in_test_period_is_reported_honestly():
    df = make_df(days=120)
    cut = df["timestamp"].max() - pd.Timedelta(days=14)
    df.loc[df["timestamp"] > cut, "kwh"] *= 0.5               # a break the model cannot know about
    r = fm.run_forecast(df)
    assert r["scores"]["mape"] > 20                           # error is large and is shown, not hidden
    assert r["scores"]["mape"] < r["baseline_scores"]["mape"] * 1.5


def test_short_or_gappy_data_raises_value_error():
    df = make_df(days=40)
    for bad in (df, make_df()[lambda d: ~((d.building == "A") & (d.timestamp.dt.dayofyear % 3 == 0))]):
        try:
            fm.run_forecast(bad)
            assert False
        except ValueError:
            pass


def test_missing_column():
    try:
        fm.run_forecast(make_df().drop(columns=["building"]))
        assert False
    except ValueError:
        pass


if __name__ == "__main__":
    n = 0
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v()
            n += 1
    print(f"{n} tests passed")