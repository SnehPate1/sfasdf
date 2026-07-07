# weekday_intraday_bias_spy_qqq_tsla.py

import os
import time
import math
import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy import stats
from statsmodels.stats.multitest import multipletests

try:
    import pandas_market_calendars as mcal
except ImportError:
    raise ImportError(
        "Install pandas_market_calendars first: pip install pandas_market_calendars"
    )

# =========================
# CONFIG
# =========================

API_KEY = os.getenv("POLYGON_API_KEY")
if not API_KEY:
    raise ValueError("Set POLYGON_API_KEY as an environment variable.")

TICKERS = ["SPY", "QQQ", "TSLA"]

START_DATE = "2023-07-07"
END_DATE = "2026-07-06"

SOURCE = "Polygon aggregate bars"
BASE_URL = "https://api.polygon.io/v2/aggs/ticker/{ticker}/range/1/minute/{start}/{end}"

PRIMARY_METRIC = "po_to_aft_pct"
SECONDARY_METRIC = "open_to_close_pct"

OUTDIR = "weekday_intraday_output"


# =========================
# STEP 1 — DATA ACQUISITION
# =========================

def nyse_full_sessions(start_date, end_date):
    nyse = mcal.get_calendar("NYSE")
    sched = nyse.schedule(start_date=start_date, end_date=end_date)

    sched = sched.copy()
    sched["open_et"] = sched["market_open"].dt.tz_convert("America/New_York")
    sched["close_et"] = sched["market_close"].dt.tz_convert("America/New_York")

    full = sched[
        (sched["open_et"].dt.strftime("%H:%M") == "09:30") &
        (sched["close_et"].dt.strftime("%H:%M") == "16:00")
    ]

    return full


def fetch_polygon_chunk(ticker, start, end):
    url = BASE_URL.format(ticker=ticker, start=start, end=end)
    params = {
        "adjusted": "true",
        "sort": "asc",
        "limit": 50000,
        "apiKey": API_KEY,
    }

    rows = []
    next_url = url

    while next_url:
        if next_url == url:
            r = requests.get(next_url, params=params, timeout=60)
        else:
            r = requests.get(next_url, params={"apiKey": API_KEY}, timeout=60)

        if r.status_code != 200:
            raise RuntimeError(f"{ticker} fetch failed: {r.status_code}, {r.text[:300]}")

        js = r.json()
        rows.extend(js.get("results", []))

        next_url = js.get("next_url")
        time.sleep(0.15)

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    df["ticker"] = ticker
    df["dt_utc"] = pd.to_datetime(df["t"], unit="ms", utc=True)
    df["dt_et"] = df["dt_utc"].dt.tz_convert("America/New_York")
    df["date"] = df["dt_et"].dt.date
    df["time"] = df["dt_et"].dt.strftime("%H:%M")

    # Polygon fields:
    # o=open, h=high, l=low, c=close, v=volume, vw=volume weighted avg price
    if "vw" not in df.columns:
        df["vw"] = (df["h"] + df["l"] + df["c"]) / 3.0

    return df[["ticker", "dt_et", "date", "time", "o", "h", "l", "c", "v", "vw"]]


def month_chunks(start, end):
    dates = pd.date_range(start, end, freq="MS")
    boundaries = list(dates)

    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)

    if not boundaries or boundaries[0] > start_ts:
        boundaries = [start_ts] + boundaries

    if boundaries[-1] < end_ts:
        boundaries.append(end_ts)

    chunks = []
    for i in range(len(boundaries) - 1):
        s = boundaries[i]
        e = boundaries[i + 1] - pd.Timedelta(days=1)
        if e < s:
            e = s
        if e > end_ts:
            e = end_ts
        chunks.append((s.strftime("%Y-%m-%d"), e.strftime("%Y-%m-%d")))

    return chunks


def fetch_all_data():
    os.makedirs(OUTDIR, exist_ok=True)

    all_parts = []
    for ticker in TICKERS:
        ticker_parts = []
        for s, e in month_chunks(START_DATE, END_DATE):
            print(f"Fetching {ticker}: {s} to {e}")
            part = fetch_polygon_chunk(ticker, s, e)
            ticker_parts.append(part)

        tdf = pd.concat(ticker_parts, ignore_index=True)
        tdf.to_parquet(f"{OUTDIR}/{ticker}_1min_raw.parquet")
        all_parts.append(tdf)

    bars = pd.concat(all_parts, ignore_index=True)
    bars.to_parquet(f"{OUTDIR}/all_1min_raw.parquet")
    return bars


# =========================
# STEP 2 — TIME WINDOWS
# =========================

def vwap_window(day_df, start_time, end_time):
    w = day_df[(day_df["time"] >= start_time) & (day_df["time"] < end_time)]

    if w.empty or w["v"].sum() == 0:
        return np.nan

    return (w["vw"] * w["v"]).sum() / w["v"].sum()


def session_features(bars, full_sessions):
    valid_dates = set(full_sessions.index.date)

    bars = bars[bars["date"].isin(valid_dates)].copy()

    # Regular session only
    bars = bars[(bars["time"] >= "09:30") & (bars["time"] < "16:00")].copy()

    records = []

    for (ticker, date), g in bars.groupby(["ticker", "date"]):
        g = g.sort_values("dt_et")

        if g.empty:
            continue

        po_vwap = vwap_window(g, "09:30", "10:00")
        mm_vwap = vwap_window(g, "10:00", "11:30")
        aft_vwap = vwap_window(g, "13:00", "16:00")

        first_bar = g.iloc[0]
        last_bar = g.iloc[-1]

        open_px = first_bar["o"]
        close_px = last_bar["c"]
        high_px = g["h"].max()
        low_px = g["l"].min()

        records.append({
            "ticker": ticker,
            "date": pd.Timestamp(date),
            "weekday": pd.Timestamp(date).day_name(),
            "po_vwap": po_vwap,
            "mm_vwap": mm_vwap,
            "aft_vwap": aft_vwap,
            "open": open_px,
            "close": close_px,
            "high": high_px,
            "low": low_px,
            "po_to_aft_pct": (aft_vwap - po_vwap) / po_vwap * 100 if po_vwap else np.nan,
            "open_to_close_pct": (close_px - open_px) / open_px * 100 if open_px else np.nan,
            "intraday_range_pct": (high_px - low_px) / open_px * 100 if open_px else np.nan,
        })

    daily = pd.DataFrame(records)
    daily = daily.dropna(subset=["po_to_aft_pct", "open_to_close_pct"])

    return daily


def verify_coverage(daily, full_sessions):
    expected_sessions = len(full_sessions)

    summary = (
        daily.groupby("ticker")["date"]
        .nunique()
        .reset_index(name="sessions")
    )
    summary["expected_full_sessions"] = expected_sessions
    summary["coverage_pct"] = summary["sessions"] / expected_sessions * 100
    summary["source"] = SOURCE
    summary["date_range"] = f"{START_DATE} to {END_DATE}"

    session_counts_match = summary["sessions"].nunique() == 1

    return summary, session_counts_match


# =========================
# STEP 3 — WEEKDAY TABLE
# =========================

WEEKDAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]

def summarize_group(x):
    x = pd.Series(x).dropna()
    n = len(x)

    if n == 0:
        return pd.Series({
            "n": 0,
            "mean": np.nan,
            "median": np.nan,
            "std": np.nan,
            "ci95_low": np.nan,
            "ci95_high": np.nan,
            "win_rate": np.nan,
            "expectancy": np.nan,
            "sharpe_like": np.nan,
        })

    mean = x.mean()
    median = x.median()
    std = x.std(ddof=1)

    if n > 1 and std > 0:
        se = std / np.sqrt(n)
        ci_low, ci_high = stats.t.interval(0.95, n - 1, loc=mean, scale=se)
    else:
        ci_low, ci_high = np.nan, np.nan

    wins = x[x > 0]
    losses = x[x < 0]

    win_rate = len(wins) / n
    loss_rate = len(losses) / n

    avg_win = wins.mean() if len(wins) else 0
    avg_loss = abs(losses.mean()) if len(losses) else 0

    expectancy = (avg_win * win_rate) - (avg_loss * loss_rate)
    sharpe_like = mean / std if std and std > 0 else np.nan

    return pd.Series({
        "n": n,
        "mean": mean,
        "median": median,
        "std": std,
        "ci95_low": ci_low,
        "ci95_high": ci_high,
        "win_rate": win_rate,
        "expectancy": expectancy,
        "sharpe_like": sharpe_like,
    })


def weekday_summary(daily, metric):
    out = (
        daily.groupby(["ticker", "weekday"])[metric]
        .apply(summarize_group)
        .reset_index()
    )

    out = out.pivot_table(
        index=["ticker", "weekday"],
        columns="level_2",
        values=metric,
        aggfunc="first"
    ).reset_index()

    out["weekday"] = pd.Categorical(out["weekday"], WEEKDAY_ORDER, ordered=True)
    out = out.sort_values(["ticker", "weekday"])

    return out


# =========================
# STEP 4 — RELATIVE / RESIDUAL ANALYSIS
# =========================

def wide_returns(daily, metric):
    w = daily.pivot(index="date", columns="ticker", values=metric)
    w = w.dropna(subset=TICKERS)
    return w


def rolling_beta(y, x, window=60):
    cov = y.rolling(window).cov(x)
    var = x.rolling(window).var()
    beta = cov / var
    return beta.shift(1)  # avoid lookahead


def residual_analysis(daily, metric):
    w = wide_returns(daily, metric)

    res = pd.DataFrame(index=w.index)
    res["SPY"] = w["SPY"]
    res["QQQ"] = w["QQQ"]
    res["TSLA"] = w["TSLA"]

    res["tsla_minus_spy"] = w["TSLA"] - w["SPY"]
    res["tsla_minus_qqq"] = w["TSLA"] - w["QQQ"]
    res["qqq_minus_spy"] = w["QQQ"] - w["SPY"]

    res["beta_tsla_qqq_60d"] = rolling_beta(w["TSLA"], w["QQQ"], 60)
    res["beta_tsla_spy_60d"] = rolling_beta(w["TSLA"], w["SPY"], 60)

    res["tsla_resid_vs_qqq"] = w["TSLA"] - res["beta_tsla_qqq_60d"] * w["QQQ"]
    res["tsla_resid_vs_spy"] = w["TSLA"] - res["beta_tsla_spy_60d"] * w["SPY"]

    res["weekday"] = pd.Series(res.index, index=res.index).dt.day_name()

    return res.reset_index()


# =========================
# STEP 5 — STATISTICAL TESTS
# =========================

def one_sample_tests(daily, metrics):
    rows = []

    for metric in metrics:
        for ticker in TICKERS:
            for weekday in WEEKDAY_ORDER:
                x = daily[
                    (daily["ticker"] == ticker) &
                    (daily["weekday"] == weekday)
                ][metric].dropna()

                if len(x) < 5:
                    continue

                t_stat, p_t = stats.ttest_1samp(x, 0.0)

                try:
                    w_stat, p_w = stats.wilcoxon(x)
                except ValueError:
                    w_stat, p_w = np.nan, np.nan

                rows.append({
                    "test_family": "one_sample",
                    "metric": metric,
                    "ticker": ticker,
                    "weekday": weekday,
                    "n": len(x),
                    "mean": x.mean(),
                    "ci95_low": stats.t.interval(
                        0.95, len(x) - 1,
                        loc=x.mean(),
                        scale=x.std(ddof=1) / np.sqrt(len(x))
                    )[0],
                    "ci95_high": stats.t.interval(
                        0.95, len(x) - 1,
                        loc=x.mean(),
                        scale=x.std(ddof=1) / np.sqrt(len(x))
                    )[1],
                    "t_stat": t_stat,
                    "p_t": p_t,
                    "wilcoxon_stat": w_stat,
                    "p_wilcoxon": p_w,
                })

    out = pd.DataFrame(rows)

    if not out.empty:
        out["p_t_fdr"] = multipletests(out["p_t"], method="fdr_bh")[1]
        out["p_t_bonf"] = multipletests(out["p_t"], method="bonferroni")[1]
        out["significant_fdr"] = out["p_t_fdr"] <= 0.05

    return out


def paired_cross_ticker_tests(daily, metric):
    w = wide_returns(daily, metric)
    weekdays = pd.Series(w.index, index=w.index).dt.day_name()

    pairs = [("TSLA", "SPY"), ("TSLA", "QQQ"), ("QQQ", "SPY")]
    rows = []

    for a, b in pairs:
        for weekday in WEEKDAY_ORDER:
            idx = weekdays == weekday
            diff = (w.loc[idx, a] - w.loc[idx, b]).dropna()

            if len(diff) < 5:
                continue

            t_stat, p_t = stats.ttest_1samp(diff, 0.0)

            try:
                w_stat, p_w = stats.wilcoxon(diff)
            except ValueError:
                w_stat, p_w = np.nan, np.nan

            try:
                u_stat, p_u = stats.mannwhitneyu(
                    w.loc[idx, a].dropna(),
                    w.loc[idx, b].dropna(),
                    alternative="two-sided"
                )
            except ValueError:
                u_stat, p_u = np.nan, np.nan

            rows.append({
                "metric": metric,
                "pair": f"{a}-{b}",
                "weekday": weekday,
                "n": len(diff),
                "mean_diff": diff.mean(),
                "t_stat": t_stat,
                "p_t": p_t,
                "wilcoxon_stat": w_stat,
                "p_wilcoxon": p_w,
                "mannwhitney_u": u_stat,
                "p_mannwhitney": p_u,
            })

    out = pd.DataFrame(rows)

    if not out.empty:
        out["p_t_fdr"] = multipletests(out["p_t"], method="fdr_bh")[1]
        out["significant_fdr"] = out["p_t_fdr"] <= 0.05

    return out


# =========================
# STEP 6 — REGIME CONTROLS
# =========================

def add_spy_trend_regime(daily):
    spy = daily[daily["ticker"] == "SPY"][["date", "close"]].sort_values("date")
    spy["sma50"] = spy["close"].rolling(50).mean()
    spy["sma50_slope"] = spy["sma50"].diff(5)

    conditions = [
        (spy["close"] > spy["sma50"]) & (spy["sma50_slope"] > 0),
        (spy["close"] < spy["sma50"]) & (spy["sma50_slope"] < 0),
    ]
    choices = ["bull", "bear"]

    spy["spy_50d_trend"] = np.select(conditions, choices, default="chop")

    return daily.merge(spy[["date", "spy_50d_trend"]], on="date", how="left")


def add_external_regimes(daily, vix_csv=None, tsla_earnings_csv=None,
                         fomc_cpi_csv=None):
    """
    Optional CSV formats:
    vix_csv: date,vix_close
    tsla_earnings_csv: earnings_date
    fomc_cpi_csv: date,event_type where event_type is FOMC or CPI

    This avoids hallucinating event dates.
    """
    out = daily.copy()

    if vix_csv:
        vix = pd.read_csv(vix_csv, parse_dates=["date"])
        out = out.merge(vix, on="date", how="left")
        out["vix_regime"] = pd.cut(
            out["vix_close"],
            bins=[-np.inf, 15, 25, np.inf],
            labels=["low", "mid", "high"]
        )
    else:
        out["vix_regime"] = np.nan

    if tsla_earnings_csv:
        earn = pd.read_csv(tsla_earnings_csv, parse_dates=["earnings_date"])
        earnings_dates = set()
        for d in earn["earnings_date"]:
            for offset in range(-3, 4):
                earnings_dates.add((d + pd.Timedelta(days=offset)).normalize())
        out["tsla_earnings_week"] = out["date"].dt.normalize().isin(earnings_dates)
    else:
        out["tsla_earnings_week"] = False

    if fomc_cpi_csv:
        ec = pd.read_csv(fomc_cpi_csv, parse_dates=["date"])
        event_dates = set(ec["date"].dt.normalize())
        out["fomc_cpi_day"] = out["date"].dt.normalize().isin(event_dates)
    else:
        out["fomc_cpi_day"] = False

    out["weekly_options_expiry"] = out["date"].dt.day_name().eq("Friday")
    out["month_end"] = out["date"] == out["date"] + pd.offsets.MonthEnd(0)
    out["quarter_end"] = out["date"] == out["date"] + pd.offsets.QuarterEnd(0)

    return out


def regime_summary(daily, metric):
    regime_cols = [
        "spy_50d_trend",
        "vix_regime",
        "tsla_earnings_week",
        "fomc_cpi_day",
        "weekly_options_expiry",
        "month_end",
        "quarter_end",
    ]

    outputs = {}

    for col in regime_cols:
        if col not in daily.columns:
            continue

        tmp = (
            daily.groupby(["ticker", "weekday", col])[metric]
            .apply(summarize_group)
            .reset_index()
        )
        outputs[col] = tmp

    return outputs


# =========================
# STEP 7 — CORRELATION & DECOMPOSITION
# =========================

def correlation_decomposition(daily, metric):
    w = wide_returns(daily, metric)
    weekdays = pd.Series(w.index, index=w.index).dt.day_name()

    rows = []

    for weekday in WEEKDAY_ORDER:
        sub = w[weekdays == weekday].dropna()

        if len(sub) < 10:
            continue

        corr_tsla_spy = sub["TSLA"].corr(sub["SPY"])
        corr_tsla_qqq = sub["TSLA"].corr(sub["QQQ"])

        beta_tsla_qqq = sub["TSLA"].cov(sub["QQQ"]) / sub["QQQ"].var()
        beta_tsla_spy = sub["TSLA"].cov(sub["SPY"]) / sub["SPY"].var()

        slope, intercept, r, p, se = stats.linregress(sub["QQQ"], sub["TSLA"])
        r2_qqq = r ** 2

        rows.append({
            "weekday": weekday,
            "n": len(sub),
            "corr_tsla_spy": corr_tsla_spy,
            "corr_tsla_qqq": corr_tsla_qqq,
            "beta_tsla_qqq": beta_tsla_qqq,
            "beta_tsla_spy": beta_tsla_spy,
            "r2_tsla_explained_by_qqq": r2_qqq,
        })

    return pd.DataFrame(rows)


# =========================
# STEP 8 — VISUAL OUTPUT
# =========================

def create_visuals(daily, residuals, metric):
    os.makedirs(OUTDIR, exist_ok=True)

    # 1) Grouped bar chart
    mean_tbl = (
        daily.groupby(["weekday", "ticker"])[metric]
        .mean()
        .reset_index()
    )
    mean_tbl["weekday"] = pd.Categorical(mean_tbl["weekday"], WEEKDAY_ORDER, ordered=True)
    mean_tbl = mean_tbl.sort_values("weekday")

    pivot = mean_tbl.pivot(index="weekday", columns="ticker", values=metric)
    pivot = pivot[TICKERS]

    ax = pivot.plot(kind="bar", figsize=(11, 6))
    ax.set_title("Average Post-Open to Afternoon Return by Weekday")
    ax.set_ylabel("Average return (%)")
    ax.set_xlabel("Weekday")
    ax.axhline(0, color="black", linewidth=1)
    plt.tight_layout()
    plt.savefig(f"{OUTDIR}/grouped_bar_avg_return.png", dpi=150)
    plt.close()

    # 2) Heatmap
    fig, ax = plt.subplots(figsize=(9, 4))
    heat = daily.groupby(["ticker", "weekday"])[metric].mean().unstack()
    heat = heat[WEEKDAY_ORDER]
    im = ax.imshow(heat.values, aspect="auto")
    ax.set_xticks(range(len(WEEKDAY_ORDER)))
    ax.set_xticklabels(WEEKDAY_ORDER, rotation=45)
    ax.set_yticks(range(len(heat.index)))
    ax.set_yticklabels(heat.index)
    ax.set_title("Ticker x Weekday Average Return Heatmap")
    plt.colorbar(im, ax=ax, label="Average return (%)")
    plt.tight_layout()
    plt.savefig(f"{OUTDIR}/heatmap_avg_return.png", dpi=150)
    plt.close()

    # 3) Box plots
    for ticker in TICKERS:
        fig, ax = plt.subplots(figsize=(10, 5))
        data = [
            daily[
                (daily["ticker"] == ticker) &
                (daily["weekday"] == d)
            ][metric].dropna()
            for d in WEEKDAY_ORDER
        ]
        ax.boxplot(data, labels=WEEKDAY_ORDER)
        ax.axhline(0, color="black", linewidth=1)
        ax.set_title(f"{ticker} Distribution of Daily {metric} by Weekday")
        ax.set_ylabel("Return (%)")
        plt.tight_layout()
        plt.savefig(f"{OUTDIR}/boxplot_{ticker}_{metric}.png", dpi=150)
        plt.close()

    # 4) TSLA residual scatter
    fig, ax = plt.subplots(figsize=(12, 5))
    for weekday in WEEKDAY_ORDER:
        sub = residuals[residuals["weekday"] == weekday]
        ax.scatter(
            sub["date"],
            sub["tsla_resid_vs_qqq"],
            s=12,
            label=weekday,
            alpha=0.7
        )
    ax.axhline(0, color="black", linewidth=1)
    ax.set_title("TSLA Residual vs QQQ, Colored by Weekday")
    ax.set_ylabel("Residual return (%)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"{OUTDIR}/tsla_residual_scatter.png", dpi=150)
    plt.close()

    # 5) Correlation matrix per weekday
    w = wide_returns(daily, metric)
    weekdays = pd.Series(w.index, index=w.index).dt.day_name()

    for weekday in WEEKDAY_ORDER:
        sub = w[weekdays == weekday].dropna()
        corr = sub.corr()

        fig, ax = plt.subplots(figsize=(5, 4))
        im = ax.imshow(corr.values, vmin=-1, vmax=1)
        ax.set_xticks(range(len(corr.columns)))
        ax.set_xticklabels(corr.columns)
        ax.set_yticks(range(len(corr.index)))
        ax.set_yticklabels(corr.index)
        ax.set_title(f"Correlation Matrix — {weekday}")

        for i in range(len(corr.index)):
            for j in range(len(corr.columns)):
                ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center")

        plt.colorbar(im, ax=ax)
        plt.tight_layout()
        plt.savefig(f"{OUTDIR}/corr_matrix_{weekday}.png", dpi=150)
        plt.close()


# =========================
# STEP 9 — CLASSIFICATION
# =========================

def classify_weekday_bias(summary_tbl, tests_tbl, paired_tbl, corr_tbl,
                          residuals, metric=PRIMARY_METRIC):
    """
    Classification rules:
    Green: TSLA significant after FDR, TSLA-SPY and TSLA-QQQ paired differences significant,
           TSLA residual vs QQQ significant, and R2 <= 0.75.
    Yellow: TSLA and QQQ significant, SPY not significant, residual not significant or R2 high.
    Red: SPY, QQQ, TSLA all significant same direction.
    Black: otherwise.
    """

    rows = []

    for weekday in WEEKDAY_ORDER:
        t_tests = tests_tbl[
            (tests_tbl["metric"] == metric) &
            (tests_tbl["weekday"] == weekday)
        ]

        def sig(ticker):
            r = t_tests[t_tests["ticker"] == ticker]
            return bool(len(r) and r.iloc[0]["significant_fdr"])

        def mean_val(ticker):
            r = t_tests[t_tests["ticker"] == ticker]
            return r.iloc[0]["mean"] if len(r) else np.nan

        tsla_sig = sig("TSLA")
        qqq_sig = sig("QQQ")
        spy_sig = sig("SPY")

        tsla_mean = mean_val("TSLA")
        qqq_mean = mean_val("QQQ")
        spy_mean = mean_val("SPY")

        paired_tsla_spy = paired_tbl[
            (paired_tbl["metric"] == metric) &
            (paired_tbl["weekday"] == weekday) &
            (paired_tbl["pair"] == "TSLA-SPY")
        ]

        paired_tsla_qqq = paired_tbl[
            (paired_tbl["metric"] == metric) &
            (paired_tbl["weekday"] == weekday) &
            (paired_tbl["pair"] == "TSLA-QQQ")
        ]

        paired_diff_sig = (
            len(paired_tsla_spy) and bool(paired_tsla_spy.iloc[0]["significant_fdr"])
            and len(paired_tsla_qqq) and bool(paired_tsla_qqq.iloc[0]["significant_fdr"])
        )

        resid_x = residuals[
            residuals["weekday"].eq(weekday)
        ]["tsla_resid_vs_qqq"].dropna()

        if len(resid_x) >= 5:
            _, resid_p = stats.ttest_1samp(resid_x, 0.0)
            resid_mean = resid_x.mean()
        else:
            resid_p = np.nan
            resid_mean = np.nan

        corr_row = corr_tbl[corr_tbl["weekday"] == weekday]
        r2 = corr_row.iloc[0]["r2_tsla_explained_by_qqq"] if len(corr_row) else np.nan

        same_direction_all = (
            tsla_sig and qqq_sig and spy_sig and
            np.sign(tsla_mean) == np.sign(qqq_mean) == np.sign(spy_mean)
        )

        same_direction_tsla_qqq = (
            tsla_sig and qqq_sig and
            np.sign(tsla_mean) == np.sign(qqq_mean)
        )

        if (
            tsla_sig and paired_diff_sig and
            not np.isnan(resid_p) and resid_p <= 0.05 and
            not np.isnan(r2) and r2 <= 0.75
        ):
            label = "IDIOSYNCRATIC EDGE"
            action = "Trade TSLA directly"
        elif same_direction_tsla_qqq and not spy_sig:
            label = "SECTOR EFFECT"
            action = "Prefer QQQ exposure"
        elif same_direction_all:
            label = "MARKET-WIDE EFFECT"
            action = "Prefer SPY exposure"
        else:
            label = "NOISE"
            action = "Do nothing"

        rows.append({
            "weekday": weekday,
            "classification": label,
            "strategy_implication": action,
            "tsla_mean": tsla_mean,
            "qqq_mean": qqq_mean,
            "spy_mean": spy_mean,
            "tsla_residual_mean_vs_qqq": resid_mean,
            "tsla_residual_p_value": resid_p,
            "r2_tsla_explained_by_qqq": r2,
            "note": (
                "This is NOT a TSLA edge — it's market beta."
                if label == "MARKET-WIDE EFFECT"
                else ""
            )
        })

    return pd.DataFrame(rows)


# =========================
# STEP 10 — STRATEGY IMPLICATIONS
# =========================

def strategy_stats(daily, classification, metric=PRIMARY_METRIC):
    rows = []

    for _, r in classification.iterrows():
        weekday = r["weekday"]
        label = r["classification"]

        if label == "IDIOSYNCRATIC EDGE":
            instrument = "TSLA"
        elif label == "SECTOR EFFECT":
            instrument = "QQQ"
        elif label == "MARKET-WIDE EFFECT":
            instrument = "SPY"
        else:
            instrument = None

        if instrument is None:
            rows.append({
                "weekday": weekday,
                "classification": label,
                "instrument": "None",
                "expected_sharpe_like": np.nan,
                "max_drawdown_pct": np.nan,
                "capital_efficiency_note": "No trade"
            })
            continue

        x = daily[
            (daily["ticker"] == instrument) &
            (daily["weekday"] == weekday)
        ][metric].dropna()

        # simple one-trade-per-eligible-weekday equity curve
        equity = (1 + x / 100).cumprod()
        drawdown = equity / equity.cummax() - 1

        sharpe_like = x.mean() / x.std(ddof=1) if x.std(ddof=1) > 0 else np.nan
        max_dd = drawdown.min() * 100 if len(drawdown) else np.nan

        if instrument == "TSLA":
            ce_note = "Higher volatility; likely highest margin/capital load."
        elif instrument == "QQQ":
            ce_note = "Usually more liquid and cheaper spread than TSLA single-name risk."
        else:
            ce_note = "Broadest exposure; typically lowest cost among the three."

        rows.append({
            "weekday": weekday,
            "classification": label,
            "instrument": instrument,
            "expected_sharpe_like": sharpe_like,
            "max_drawdown_pct": max_dd,
            "capital_efficiency_note": ce_note
        })

    return pd.DataFrame(rows)


# =========================
# MAIN
# =========================

def main():
    full_sessions = nyse_full_sessions(START_DATE, END_DATE)

    bars = fetch_all_data()
    daily = session_features(bars, full_sessions)

    coverage, counts_match = verify_coverage(daily, full_sessions)
    print("\nSTEP 1 COVERAGE")
    print(coverage)
    print(f"Session counts match across tickers: {counts_match}")

    if not counts_match:
        raise RuntimeError("Matched-sample failure: ticker session counts do not match.")

    session_counts = coverage["sessions"].iloc[0]
    coverage_pct = coverage["coverage_pct"].iloc[0]

    if coverage_pct < 99:
        raise RuntimeError("Coverage below threshold. Do not proceed.")

    daily = add_spy_trend_regime(daily)
    daily = add_external_regimes(daily)

    summary_primary = weekday_summary(daily, PRIMARY_METRIC)
    summary_secondary = weekday_summary(daily, SECONDARY_METRIC)

    residuals = residual_analysis(daily, PRIMARY_METRIC)

    one_sample = one_sample_tests(
        daily,
        metrics=[PRIMARY_METRIC, SECONDARY_METRIC]
    )

    paired_primary = paired_cross_ticker_tests(daily, PRIMARY_METRIC)
    paired_secondary = paired_cross_ticker_tests(daily, SECONDARY_METRIC)
    paired_all = pd.concat([paired_primary, paired_secondary], ignore_index=True)

    regime_outputs = regime_summary(daily, PRIMARY_METRIC)

    corr_tbl = correlation_decomposition(daily, PRIMARY_METRIC)

    create_visuals(daily, residuals, PRIMARY_METRIC)

    classification = classify_weekday_bias(
        summary_primary,
        one_sample,
        paired_all,
        corr_tbl,
        residuals,
        metric=PRIMARY_METRIC
    )

    strat = strategy_stats(daily, classification, PRIMARY_METRIC)

    # Save outputs
    coverage.to_csv(f"{OUTDIR}/step1_coverage.csv", index=False)
    daily.to_csv(f"{OUTDIR}/daily_features.csv", index=False)
    summary_primary.to_csv(f"{OUTDIR}/weekday_summary_primary.csv", index=False)
    summary_secondary.to_csv(f"{OUTDIR}/weekday_summary_secondary.csv", index=False)
    residuals.to_csv(f"{OUTDIR}/residual_analysis.csv", index=False)
    one_sample.to_csv(f"{OUTDIR}/one_sample_tests.csv", index=False)
    paired_all.to_csv(f"{OUTDIR}/paired_cross_ticker_tests.csv", index=False)
    corr_tbl.to_csv(f"{OUTDIR}/correlation_decomposition.csv", index=False)
    classification.to_csv(f"{OUTDIR}/classification.csv", index=False)
    strat.to_csv(f"{OUTDIR}/strategy_implications.csv", index=False)

    for name, df in regime_outputs.items():
        df.to_csv(f"{OUTDIR}/regime_summary_{name}.csv", index=False)

    print("\nSTEP 3 PRIMARY WEEKDAY SUMMARY")
    print(summary_primary)

    print("\nSTEP 4 RESIDUAL SNAPSHOT")
    print(residuals.tail())

    print("\nSTEP 5 ONE-SAMPLE TESTS")
    print(one_sample)

    print("\nSTEP 7 CORRELATION / DECOMPOSITION")
    print(corr_tbl)

    print("\nSTEP 9 CLASSIFICATION")
    print(classification)

    print("\nSTEP 10 STRATEGY IMPLICATIONS")
    print(strat)

    print(f"\nOutputs saved to: {OUTDIR}")


if __name__ == "__main__":
    main()
