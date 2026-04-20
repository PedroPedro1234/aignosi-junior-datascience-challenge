# %%
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.tsa.stattools import ccf as sm_ccf
from sklearn.feature_selection import mutual_info_regression
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from collections import namedtuple
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
import seaborn as sns
import statsmodels.api as sm
from scipy import stats as scipy_stats
from statsmodels.tsa.seasonal import STL
import itertools
from scipy.stats import spearmanr
import matplotlib.patches as mpatches
from itertools import combinations
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.linear_model import Ridge
import scipy.stats as stats
from sklearn.ensemble import RandomForestRegressor
import shap
import xgboost as xgb

# %% [markdown]
# # Mining Process EDA — project.py
#
# | Phase | Description |
# |-------|-------------|
# | 1 | Helper Functions & Regime Constants |
# | 2 | Data Loading, Quality Checks & Timestamp Reconstruction |
# | 3 | Global Series Definitions |
# | 4 | EDA: Target Variable (`% Silica Concentrate`) |
# | 5 | EDA: Feature Variables |
# | 6 | Multivariate Analysis (Correlation Matrix + MI) |
# | 7 | Structural Break Analysis |
# | 8 | Multivariate Outlier Detection |
# | 9 | STL Decomposition |
# | 10 | Feature Engineering |
# | 11 | Modeling |

# %%
# Make plots easier to read
plt.rcParams["figure.figsize"] = (12, 4)

# Load data
df = pd.read_csv("MiningProcess_Flotation_Plant_Database.csv",decimal=',')
df['date'] = pd.to_datetime(df['date'])
df = df.set_index('date')
df.index.name = 'timestamp'
# Inspect columns first
df.head()


# %% [markdown]
# ---
# # Phase 1 — Helper Functions & Regime Constants
# Plotting utilities (`plot_distribution`, `plot_timeseries`, `plot_stationarity`,
# `plot_scatter_vs_target`, `seasonality_check`, `stationarity_tests`, `plot_ccf`,
# `mi_vs_target`, `group_mean_hourly`) and regime shading helpers (`_shade_regimes`,
# `_regime_segments`, `REGIME_DATES`).

# %%
# ── EDA helper functions ─────────────────────────────────────────────────
REGIME_DATES = {
    '2017-03-10': 'regime 0 start - pre-shutdown',
    '2017-03-16': 'regime 0 end / shutdown start',
    '2017-03-29': 'regime 1 start - post-shutdown',
    '2017-05-10': 'regime 1 end / regime 2 start - post ramp-up boundary (approx)',
    '2017-06-17': 'regime 2 end / regime 3 start - feed mean shift',
    '2017-07-31': 'regime 3 end / regime 4 start - flow control degradation',
    '2017-08-23': 'regime 4 end / regime 5 start - pH level shift',
    '2017-09-30': 'regime 5 end - dataset end',
}

def _unit_label(name, units):
    """Format name with optional units for axis labels."""
    return f"{name} ({units})" if units else name


def _shade_regimes(ax, series_index):
    """Shade regime bands on a time-series axis using REGIME_DATES."""
    # Colours cycle per regime (0–5)
    palette = [
        "#7fa6d6",  # 0 pre-shutdown
        "#a9a9a9",  # shutdown gap
        "#66c266",  # 1 post-shutdown
        "#f4c27a",  # 2 post ramp-up
        "#e6b800",  # 3 feed mean shift
        "#f28ea8",  # 4 flow degradation
        "#c97ac9",  # 5 pH level shift
    ]
    dates = sorted(pd.Timestamp(d) for d in REGIME_DATES)
    xmin = series_index.min()
    xmax = series_index.max()
    boundaries = [xmin] + [d for d in dates if xmin < d < xmax] + [xmax]
    labels = [
        "Regime 0: pre-shutdown",
        "Shutdown gap",
        "Regime 1: post-shutdown",
        "Regime 2: post ramp-up",
        "Regime 3: feed mean shift",
        "Regime 4: flow degradation",
        "Regime 5: pH level shift",
    ]
    ymin, ymax = ax.get_ylim()
    for i, (lo, hi) in enumerate(zip(boundaries[:-1], boundaries[1:])):
        colour = palette[i % len(palette)]
        ax.axvspan(lo, hi, alpha=0.15, color=colour, zorder=0, label=labels[i])
    # Vertical dashed lines at each boundary
    for d in boundaries[1:-1]:
        ax.axvline(d, color="grey", lw=0.7, ls=":", zorder=1)


def _regime_segments(series):
    """
    Split series into labelled regime segments using REGIME_DATES.
    Returns a list of (label, segment) tuples, excluding the shutdown gap
    (March 16 – March 29) and any segment with fewer than 2 non-NaN values.
    """
    boundaries = sorted(pd.Timestamp(d) for d in REGIME_DATES)
    shutdown_start = pd.Timestamp('2017-03-16')
    shutdown_end   = pd.Timestamp('2017-03-29')

    regime_labels = [
        'Regime 0: pre-shutdown',
        'Regime 1: post-shutdown',
        'Regime 2: post ramp-up',
        'Regime 3: feed mean shift',
        'Regime 4: flow degradation',
        'Regime 5: pH level shift',
    ]
    # Boundaries excluding the shutdown gap boundary pair
    pairs = list(zip(boundaries[:-1], boundaries[1:]))
    pairs = [(lo, hi) for lo, hi in pairs
             if not (lo == shutdown_start and hi == shutdown_end)]

    segments = []
    for label, (lo, hi) in zip(regime_labels, pairs):
        seg = series[(series.index >= lo) & (series.index < hi)].dropna()
        if len(seg) >= 2:
            segments.append((label, seg))
    return segments


def plot_distribution(series, name, units, bins=80, fmt=".2f"):
    """Global distribution: histogram + KDE (left) and box plot (right)."""
    ul = _unit_label(name, units)

    fig, (ax_hist, ax_box) = plt.subplots(1, 2, figsize=(14, 5))

    # ── Left: global histogram + KDE ──
    series.plot.hist(bins=bins, ax=ax_hist, edgecolor="white",
                     color="steelblue", density=True, alpha=0.7, label="Histogram")
    series.plot.kde(ax=ax_hist, color="navy", lw=2, label="KDE")
    ax_hist.axvline(series.mean(),   color="crimson", ls="--", lw=1.5,
                    label=f'Mean   {series.mean():{fmt}} {units}'.strip())
    ax_hist.axvline(series.median(), color="orange",  ls="--", lw=1.5,
                    label=f'Median {series.median():{fmt}} {units}'.strip())
    ax_hist.set_title("Global — Histogram + KDE")
    ax_hist.set_xlabel(ul)
    ax_hist.legend(fontsize=8)

    # ── Right: global box plot ──
    ax_box.boxplot(series.dropna(), vert=True, patch_artist=True,
                   boxprops=dict(facecolor="steelblue", alpha=0.5),
                   medianprops=dict(color="crimson", lw=2))
    ax_box.set_title("Global — Box plot")
    ax_box.set_ylabel(ul)
    ax_box.set_xticks([])

    plt.suptitle(f"{name} — Global Distribution", fontsize=13)
    plt.tight_layout()
    plt.show()
    print(f"Skewness : {series.skew():.3f}")
    print(f"Kurtosis : {series.kurtosis():.3f}")


def plot_distribution_per_regime(series, name, units):
    """
    Per-regime distribution: all regime KDEs on one axis + box plot per regime.
    Regimes 0–2: solid lines.  Regimes 3–5: dashed lines.
    Each KDE has a light fill beneath it for area separation.
    """
    ul = _unit_label(name, units)
    segments = _regime_segments(series)

    segments   = [(l, s) for l, s in segments if not l.startswith('Regime 0')]
    palette    = ["#66c266", "#f4c27a", "#e6b800", "#f28ea8", "#c97ac9"]
    linestyles = ["solid"] * 2 + ["dashed"] * 3   # 1–2 solid, 3–5 dashed

    fig, (ax_kde, ax_box) = plt.subplots(2, 1, figsize=(14, 10),
                                          gridspec_kw={"hspace": 0.35})

    # ── Top: all regime KDEs ──
    for i, (label, seg) in enumerate(segments):
        colour = palette[i]
        ls     = linestyles[i]
        kde_line = seg.plot.kde(ax=ax_kde, lw=2.0, color=colour, ls=ls,
                                label=f"{label}  (n={len(seg):,})")
        # fill under the KDE curve
        kdeline = ax_kde.get_lines()[-1]
        xs, ys  = kdeline.get_xdata(), kdeline.get_ydata()
        ax_kde.fill_between(xs, ys, alpha=0.08, color=colour)

    ax_kde.set_title("KDE per regime — Regimes 1–5  (solid = 1–2, dashed = 3–5)")
    ax_kde.set_xlabel(ul)
    ax_kde.set_ylabel("Density")
    ax_kde.legend(fontsize=8, loc='upper right')

    # ── Bottom: box plot per regime ──
    box_data   = [seg.values for _, seg in segments]
    box_labels = [label.replace('Regime ', 'R').split(':')[0] for label, _ in segments]
    bp = ax_box.boxplot(
        box_data, patch_artist=True, vert=True,
        medianprops=dict(color="crimson", lw=2),
        showfliers=True,
    )
    for patch, colour in zip(bp['boxes'], palette):
        patch.set_facecolor(colour)
        patch.set_alpha(0.6)
    ax_box.set_xticks(range(1, len(segments) + 1))
    ax_box.set_xticklabels(box_labels, fontsize=9)
    ax_box.set_title("Box plot per regime")
    ax_box.set_ylabel(ul)

    plt.suptitle(f"{name} — Distribution per Regime", fontsize=13)
    plt.show()

    # ── Summary table ──
    rows = []
    for label, seg in segments:
        q1, med, q3 = seg.quantile([0.25, 0.50, 0.75])
        rows.append({
            'Regime': label.replace('Regime ', 'R').split(':')[0],
            'n':      len(seg),
            'Mean':   round(seg.mean(), 3),
            'Std':    round(seg.std(), 3),
            'Min':    round(seg.min(), 3),
            'Q1':     round(q1, 3),
            'Median': round(med, 3),
            'Q3':     round(q3, 3),
            'IQR':    round(q3 - q1, 3),
            'Max':    round(seg.max(), 3),
        })
    summary = pd.DataFrame(rows).set_index('Regime')
    print(f"\n{name} — per-regime summary ({units})")
    print(summary.to_string())
    return summary


def plot_timeseries(series_hourly, name, units, fmt=".2f"):
    """Hourly series + mean line + ±1 std band, shaded by regime."""
    ul = _unit_label(name, units)
    mu  = series_hourly.mean()
    std = series_hourly.std()
    fig, ax = plt.subplots(figsize=(18, 4))
    ax.plot(series_hourly.index, series_hourly.values,
            lw=0.9, color="steelblue", alpha=0.85, label=name, zorder=2)
    ax.axhline(mu, color="crimson", lw=1.2, ls="--",
               label=f'Mean = {mu:{fmt}} {units}'.strip(), zorder=3)
    ax.fill_between(
        series_hourly.index, mu - std, mu + std,
        alpha=0.12, color="crimson", zorder=2,
        label=f'\u00b11 std  ({mu-std:{fmt}}\u2013{mu+std:{fmt}} {units})'.strip())
    _shade_regimes(ax, series_hourly.index)
    ax.set_title(f"{name} — Hourly time series (full dataset)", fontsize=13)
    ax.set_ylabel(ul)
    ax.legend(loc="upper right", fontsize=8, ncol=2)
    plt.tight_layout()
    plt.show()


def plot_stationarity(series_hourly, name, units):
    """Rolling mean (top) and rolling std (bottom) at 24h and 7d windows, shaded by regime."""
    ul = _unit_label(name, units)
    w24, w168 = 24, 24 * 7
    fig, axes = plt.subplots(2, 1, figsize=(18, 7), sharex=True)

    axes[0].plot(series_hourly.index, series_hourly.rolling(w24).mean(),
                 color="crimson", lw=1.2, label="24h rolling mean", zorder=2)
    axes[0].plot(series_hourly.index, series_hourly.rolling(w168).mean(),
                 color="darkgreen", lw=2.0, label="7d rolling mean", zorder=2)
    _shade_regimes(axes[0], series_hourly.index)
    axes[0].set_ylabel(ul)
    axes[0].set_title("Rolling mean — are the levels shifting over time?")
    axes[0].legend(fontsize=8, ncol=2)

    axes[1].plot(series_hourly.index, series_hourly.rolling(w24).std(),
                 color="crimson", lw=1.2, label="24h rolling std", zorder=2)
    axes[1].plot(series_hourly.index, series_hourly.rolling(w168).std(),
                 color="darkgreen", lw=2.0, label="7d rolling std", zorder=2)
    _shade_regimes(axes[1], series_hourly.index)
    axes[1].set_ylabel(f"Rolling std ({units})" if units else "Rolling std")
    axes[1].set_xlabel("Date")
    axes[1].set_title("Rolling std — is the variance stable over time?")
    axes[1].legend(fontsize=8, ncol=2)

    plt.suptitle(f"{name} — Stationarity check", fontsize=13, y=1.01)
    plt.tight_layout()
    plt.show()


def plot_scatter_vs_target(series, target, name, units,
                           include_std=True, fmt=".3f"):
    """Scatter of hourly mean (and optionally std) vs target, with trend line."""
    ul = _unit_label(name, units)
    series_mean = series.resample("h").mean()
    series_std  = series.resample("h").std()

    ncols = 2 if include_std else 1
    fig, axes = plt.subplots(1, ncols, figsize=(7 * ncols, 5))
    if ncols == 1:
        axes = [axes]

    pairs = [(series_mean, "hourly mean")]
    if include_std:
        pairs.append((series_std, "hourly std"))

    for ax, (s, label) in zip(axes, pairs):
        mask = s.notna() & target.notna()
        ax.scatter(s[mask], target[mask], alpha=0.3, s=8, color="steelblue")
        m, b = np.polyfit(s[mask], target[mask], 1)
        x_line = np.linspace(s.min(), s.max(), 100)
        ax.plot(x_line, m * x_line + b, color="crimson", lw=1.5,
                label=f"Trend  y = {m:{fmt}}x + {b:.3f}")
        corr = s.corr(target)
        ax.set_title(f"{name} ({label}) vs Target\nPearson r = {corr:.3f}")
        ax.set_xlabel(f"{name} — {label} ({units})" if units else f"{name} — {label}")
        ax.set_ylabel("% Silica Concentrate")
        ax.legend(fontsize=9)
        print(f"Pearson r ({label:12s}) : {corr:.3f}  |  R\u00b2 : {corr**2:.3f}")

    plt.suptitle(f"{name} vs % Silica Concentrate", fontsize=13, y=1.02)
    plt.tight_layout()
    plt.show()


def seasonality_check(series_hourly, name, units):
    """Box plots by hour of day and day of week for a hourly series."""
    ul = _unit_label(name, units)
    df_tmp = series_hourly.to_frame(name=name)
    df_tmp["hour"]      = df_tmp.index.hour
    df_tmp["dayofweek"] = df_tmp.index.dayofweek

    fig, axes = plt.subplots(1, 2, figsize=(14, 4))

    hour_groups = [
        df_tmp.loc[df_tmp["hour"] == h, name].dropna()
        for h in range(24)
    ]
    axes[0].boxplot(
        hour_groups, positions=range(24), patch_artist=True,
        boxprops=dict(facecolor="steelblue", alpha=0.5),
        medianprops=dict(color="crimson", lw=1.5),
        showfliers=False
    )
    axes[0].set_title(f"{name} by hour of day")
    axes[0].set_xlabel("Hour of day")
    axes[0].set_ylabel(ul)
    axes[0].set_xticks(range(24))

    day_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    dow_groups = [
        df_tmp.loc[df_tmp["dayofweek"] == d, name].dropna()
        for d in range(7)
    ]
    axes[1].boxplot(
        dow_groups, positions=range(7), patch_artist=True,
        boxprops=dict(facecolor="steelblue", alpha=0.5),
        medianprops=dict(color="crimson", lw=1.5),
        showfliers=False
    )
    axes[1].set_title(f"{name} by day of week")
    axes[1].set_xlabel("Day of week")
    axes[1].set_ylabel(ul)
    axes[1].set_xticklabels(day_names)

    plt.suptitle(f"Seasonality check — {name}", fontsize=13, y=1.02)
    plt.tight_layout()
    plt.show()


def stationarity_tests(series, name, regression='c'):
    """
    ADF + KPSS on a hourly series. Use both together — they test opposite nulls.
    ADF  H0: unit root present (non-stationary). Reject p<0.05 → evidence of stationarity.
    KPSS H0: series is level-stationary.         Reject p<0.05 → evidence of non-stationarity.
    regression: 'c' = constant only | 'ct' = constant + linear trend
    """
    s = series.dropna()
    adf_stat, adf_p, _, _, _, _ = adfuller(s, regression=regression, autolag='AIC')
    kpss_stat, kpss_p, _, _     = kpss(s,   regression=regression, nlags='auto')

    adf_reject  = adf_p  < 0.05
    kpss_reject = kpss_p < 0.05

    if adf_reject and not kpss_reject:
        verdict = "STATIONARY (both agree)"
    elif not adf_reject and kpss_reject:
        verdict = "NON-STATIONARY (both agree)"
    elif adf_reject and kpss_reject:
        verdict = "AMBIGUOUS — ADF says stationary, KPSS says non-stationary (structural break or long memory)"
    else:
        verdict = "AMBIGUOUS — neither test is decisive"

    print(f"=== Stationarity — {name} ===")
    print(f"  ADF  stat={adf_stat:+.3f}  p={adf_p:.4f}  → {'reject H0 (no unit root)'       if adf_reject  else 'fail to reject H0 (unit root present)'}")
    print(f"  KPSS stat={kpss_stat:+.3f}  p={kpss_p:.4f}  → {'reject H0 (non-stationary)'   if kpss_reject else 'fail to reject H0 (stationary)'}")
    print(f"  Verdict: {verdict}\n")

def plot_ccf(sensor_hourly, target_hourly, sensor_name, max_lag=24):
    """
    Cross-correlation of target[t] vs sensor[t-k] for k = 0..max_lag.
    A significant bar at lag k means the sensor k hours ago predicts the current target.
    Note: CCF is only meaningful when both series are stationary — run stationarity_tests first.
    """
    df = pd.concat(
        [target_hourly.rename('target'), sensor_hourly.rename('sensor')],
        axis=1
    ).dropna()

    corr_vals, confint = sm_ccf(df['target'], df['sensor'], nlags=max_lag, alpha=0.05)
    lags    = np.arange(len(corr_vals))
    ci_half = confint[0, 1] - corr_vals[0]   # constant half-width (±z/√n)

    fig, ax = plt.subplots(figsize=(13, 4))
    ax.bar(lags, corr_vals, width=0.7, color='steelblue', alpha=0.8)
    ax.axhline( ci_half, color='grey', ls='--', lw=1.0, label='95% CI')
    ax.axhline(-ci_half, color='grey', ls='--', lw=1.0)
    ax.axhline(0, color='black', lw=0.8)
    ax.set_xlabel('Lag (hours) — sensor leads target by this many hours')
    ax.set_ylabel('Cross-correlation')
    ax.set_title(f'CCF — {sensor_name} → % Silica Concentrate')
    ax.legend()
    plt.tight_layout()
    plt.show()

    peak_lag = int(np.argmax(np.abs(corr_vals)))
    print(f"Peak |CCF| at lag {peak_lag}h: r = {corr_vals[peak_lag]:+.3f}")
    return corr_vals

def mi_vs_target(feature_hourly, target_hourly, feature_name):
    """
    MI captures non-linear association that Pearson r misses.
    Both series must be at hourly frequency before calling.
    MI = 0 → independent. Higher values → stronger association (no upper bound).
    """
    df = pd.concat(
        [feature_hourly.rename('feature'), target_hourly.rename('target')],
        axis=1
    ).dropna()
    mi = mutual_info_regression(df[['feature']], df['target'], random_state=42)[0]
    r  = df['feature'].corr(df['target'])
    print(f"  {feature_name}:")
    print(f"    Pearson r   : {r:+.3f}")
    print(f"    Mutual info : {mi:.4f}")
    return mi

def group_mean_hourly(cols):
    """Hourly mean of the within-group average (equal weight per column)."""
    return df[cols].resample('h').mean().mean(axis=1)


# %% [markdown]
# ---
# # Phase 2 — Data Loading, Quality Checks & Timestamp Reconstruction
# I loaded the raw CSV (decimal=','), verified sampling rates, detected and cleaned
# duplicate rows, and reconstructed timestamps using `cumcount()` to enforce exact
# 20 s spacing within each hour.

# %%
df.info()

# %%
print("\nUnique minutes:")
print(sorted(df.index.minute.unique()))

print("\nUnique seconds:")
print(sorted(df.index.second.unique()))

# %%
print("Total rows:", len(df))
print("Unique timestamps:", df.index.nunique())

# %%
is_sorted_before = df.index.is_monotonic_increasing
print(is_sorted_before)

# %%
df.describe()

# %%
n_dup = df.duplicated().sum()
print(n_dup)


# %%
# extract hour (keeps full timestamp truncated to hour)
hour_counts = df.index.floor('H').value_counts().sort_index()

hour_counts

# %% [markdown]
# I confirmed that almost every hour contains exactly 180 rows (one row per 20-second sample). Only two irregular hours exist in the full dataset.

# %%

count_frequency = hour_counts.value_counts().sort_index()
print(count_frequency)


# %%
# find hours that deviate
bad_hours = hour_counts[hour_counts != 180]
print(bad_hours)

# extract the original rows for those problematic hours
# bad_rows = df[df['date'].dt.floor('H').isin(bad_hours.index)]

# print(bad_rows.sort_values('date'))

# %%
# define sampling frequency (example: every 20 seconds)
freq = '20S'

# create incremental offset within each hour
df['offset'] = df.groupby(df.index.floor('H')).cumcount()

# update datetime
df.index = df.index.floor('H') + pd.to_timedelta(df['offset'], unit='s') * 20

# cleanup
df = df.drop(columns='offset')

df.head()

# %%
expected_step = pd.Timedelta(seconds=20)

date_series = pd.Series(df.index, index=df.index)
date_diff = date_series.diff()

mask = (date_diff != expected_step) & (date_diff.notna())

discontinuities = pd.DataFrame({
    'timestamp': df.index[mask],
    'previous_timestamp': date_series.shift(1)[mask].values,
    'gap': date_diff[mask]
})

print(f'Total discontinuities: {len(discontinuities)}')
print(discontinuities)

# %%
#checking for duplicates
n_dup = df.duplicated().sum()
print("Total duplicated rows:", n_dup)
# %%
# Identify the duplicate rows (keep first, mark the rest)
dup_mask = df.duplicated(keep='first')
dup_rows = df[dup_mask]

# Are they clustered or scattered?
print(f"Duplicate count: {dup_mask.sum()}")
print("\nDuplicated rows timestamps:")
print(dup_rows.index.to_series().diff().describe())

# Are they adjacent to their "original"?
# Find the index positions of duplicates
dup_positions = df.index.get_indexer(dup_rows.index)
print("\nPositional differences to previous row:")
print(pd.Series(dup_positions).diff().value_counts().head(10))
# %%
dup_mask = df.duplicated(keep='first')
dup_rows = df[dup_mask].copy()

# Which hour does each duplicate fall in?
dup_rows['hour'] = dup_rows.index.floor('h')
# How many duplicates per hour?
dups_per_hour = dup_rows.groupby('hour').size().rename('n_dups')

# Which regime does each hour belong to?
# (add regime boundaries if you have them as a series/column already)
print(f"Hours affected: {len(dups_per_hour)}")
print(f"Max duplicates in a single hour: {dups_per_hour.max()}")
print(f"\nDistribution of duplicates per hour:")
print(dups_per_hour.value_counts().sort_index())

# Time distribution — are they clustered?
print(f"\nFirst duplicate: {dup_rows.index.min()}")
print(f"Last duplicate:  {dup_rows.index.max()}")
fig, ax = plt.subplots(figsize=(14, 3))
ax.scatter(dups_per_hour.index, dups_per_hour.values, s=10, color='crimson')
ax.set_xlabel('Hour')
ax.set_ylabel('Duplicate count')
ax.set_title('Duplicate rows per hour')
plt.tight_layout()
plt.show()
# %%
def inspect_freeze(start, end):
    """
    Examine a suspected freeze window.
    
    start, end : str or Timestamp — inclusive hour boundaries, e.g. '2017-07-11 06:00', '2017-07-11 10:00'
    """
    block = df[start:end].copy()
    block['hour'] = block.index.floor('h')

    # 1. Row counts per hour (should be 180 if complete)
    print("=== Row counts per hour ===")
    print(block.groupby('hour').size().to_string())

    # 2. Per-column unique values per hour — is every column frozen?
    print("\n=== Unique values per column per hour ===")
    nunique = block.groupby('hour').nunique()
    print(nunique.to_string())

    # 3. Are all values identical across the entire block for each column?
    print("\n=== Columns with a single unique value across the entire block ===")
    fully_frozen_cols = block.drop(columns='hour').columns[block.drop(columns='hour').nunique() == 1]
    print(list(fully_frozen_cols) if len(fully_frozen_cols) else "None — freeze is not total")

    # 4. For columns NOT fully frozen, show their range
    varying_cols = [c for c in block.columns if c != 'hour' and c not in fully_frozen_cols]
    if varying_cols:
        print("\n=== Varying columns (min / max across block) ===")
        print(block[varying_cols].agg(['min', 'max']).T)
# %%
inspect_freeze('2017-07-11 06:00', '2017-07-11 10:00')
inspect_freeze('2017-07-13 14:00', '2017-07-13 16:00')
# %%
# Look at the last ~10 real rows before each freeze
print("=== Jul 11 — last rows before freeze ===")
print(df['2017-07-11 06:55':'2017-07-11 07:05'][['Starch Flow','Ore Pulp Flow','Ore Pulp pH','% Silica Concentrate']])

print("\n=== Jul 13 — last rows before freeze ===")
print(df['2017-07-13 14:55':'2017-07-13 15:05'][['Starch Flow','Ore Pulp Flow','Ore Pulp pH','% Silica Concentrate']])
# %%
for h, start in [('Jul 11', '2017-07-11 06:00'), ('Jul 13', '2017-07-13 14:00')]:
    hour_block = df[start:start]
    # Find first row that equals the last row (the frozen value)
    frozen_val = hour_block.iloc[-1]
    first_frozen = (hour_block == frozen_val).all(axis=1).idxmax()
    total = len(hour_block)
    frozen_count = (hour_block.index >= first_frozen).sum()
    print(f"{h}: freeze started at {first_frozen} — {frozen_count}/{total} rows frozen in that hour")

# %%
# Check the hour immediately after the freeze ends for each event
for h, after in [('Jul 11', '2017-07-11 11:00'), ('Jul 13', '2017-07-13 17:00')]:
    after_ts = pd.Timestamp(after)
    hour_block = df[df.index.floor('h') == after_ts]
    print(f"\n{h} — hour after freeze ends ({after}):")
    print(f"  Row count: {len(hour_block)}")
    if len(hour_block) > 0:
        print(f"  Unique values per column: min={hour_block.nunique().min()}, max={hour_block.nunique().max()}")
        print(hour_block[['Starch Flow', 'Ore Pulp Flow', 'Ore Pulp pH', '% Silica Concentrate']].describe().loc[['min', 'max', 'std']])

# %%
# --- Duplicate / freeze cleanup ---

# Hours with no real data — treat as gaps (drop entirely)
gap_hours = [
    # Jul 11 fully frozen core + frozen tail
    pd.Timestamp('2017-07-11 07:00'),
    pd.Timestamp('2017-07-11 08:00'),
    pd.Timestamp('2017-07-11 09:00'),
    pd.Timestamp('2017-07-11 10:00'),
    # Jul 13 fully frozen core + frozen tail
    pd.Timestamp('2017-07-13 15:00'),
    pd.Timestamp('2017-07-13 16:00'),
]

before = len(df)

# Step 1: drop gap hours entirely
gap_mask = df.index.floor('h').isin(gap_hours)
df = df[~gap_mask]
dropped_gap = before - len(df)

# Step 2: drop remaining duplicates (keep first)
before2 = len(df)
df = df[~df.duplicated(keep='first')]
dropped_dup = before2 - len(df)

print(f"Rows dropped (gap hours):      {dropped_gap}")
print(f"Rows dropped (dup keep-first): {dropped_dup}")
print(f"Rows remaining:                {len(df)}")

# %%
# Sanity checks
print("=== Remaining duplicates ===")
print(df.duplicated().sum())

print("\n=== Rows in former gap hours ===")
still_present = df[df.index.floor('h').isin(gap_hours)]
print(len(still_present))

print("\n=== Row counts for freeze-adjacent hours ===")
check_hours = [
    '2017-07-11 06:00', '2017-07-11 11:00',
    '2017-07-13 14:00', '2017-07-13 17:00',
]
for h in check_hours:
    ts = pd.Timestamp(h)
    count = (df.index.floor('h') == ts).sum()
    print(f"  {h}: {count} rows")

print("\n=== NaNs introduced ===")
print(df.isna().sum().sum())

# %% [markdown]
# ## Duplicate & freeze cleanup — summary
#
# I identified **1,171 duplicate rows** after timestamp reconstruction, with two distinct root causes:
#
# - **Small scattered dups (≤46/hour, 11 hours):** DCS historian repeating the last known value
#   for one or two 20 s slots. I dropped these with keep-first — no meaningful data loss.
#
# - **Large freeze events (2 events):**
#   - Jul 11 06:00:40 – 10:59:40: all 24 channels frozen at held values (~4 h).
#   - Jul 13 14:00:40 – 16:59:40: all 24 channels frozen at held values (~2 h).
#   In both cases the freeze started at the second 20 s slot of the boundary hour. Most likely
#   cause: DCS/historian communication loss or a brief plant stoppage. Lab columns continued
#   updating at hour boundaries during the freeze (independent lab entry pipeline).
#
# **Treatment:**
# - I dropped the 6 fully frozen core + tail hours entirely — they contain no real sensor data.
# - Boundary partial hours (Jul 11 06:00: 99 rows; Jul 13 14:00: 58 rows) were retained — real
#   readings from before the freeze started.
# - I confirmed the recovery hours (Jul 11 11:00, Jul 13 17:00) are clean (180 rows, sensors varying normally).
#
# **Note for feature engineering:** the dropped gap hours (07–10 on Jul 11, 15–16 on Jul 13) are
# absent from the index. Lag features spanning these gaps must be masked — same treatment as the
# March shutdown gap.

# %%
#checking for nans
total_nans = df.isna().sum().sum()
print("Total NaNs:", total_nans)

# %%
# checking which variables are sampled hourly vs every 20s
# I assume that % Iron feed, % Silica Feed, % Iron Concentrate and % Silica Concentrate are the only ones sampled hourly
consecutive_same = (df.diff() == 0).mean().sort_values(ascending=False)
print(consecutive_same)

# %% [markdown]
# Hourly lab columns hold the same value for all ~180 rows of each hour, so their `diff() == 0` ratio is close to 1.0. Sensor columns update every 20 s and show much lower ratios. This confirms that `% Iron Feed`, `% Silica Feed`, `% Iron Concentrate`, and `% Silica Concentrate` are the four hourly-sampled columns.


# %% [markdown]
# ---
# # Phase 3 — Global Series Definitions
# Define all raw 20 s and hourly series in one cell.
# All downstream cells reference these globals — do not redefine elsewhere.

# %% ── Global series — defined once, referenced throughout ────────────────────
# Raw 20s series (used for initial statistics on full-resolution signal)
starch      = df['Starch Flow']
amina       = df['Amina Flow']
ore_pulp    = df['Ore Pulp Flow']
ore_ph      = df['Ore Pulp pH']
ore_density = df['Ore Pulp Density']

# Hourly lab columns
target           = df['% Silica Concentrate'].resample('h').mean()
silica_feed      = df['% Silica Feed'].resample('h').first()
iron_feed        = df['% Iron Feed'].resample('h').first()
iron_conc_hourly = df['% Iron Concentrate'].resample('h').mean()

# Hourly sensor columns
starch_hourly   = starch.resample('h').mean()
amina_hourly    = amina.resample('h').mean()
ore_pulp_hourly = ore_pulp.resample('h').mean()
ph_hourly       = ore_ph.resample('h').mean()
hourly_density  = ore_density.resample('h').mean()

# Flotation column groups
air_cols   = [c for c in df.columns if 'Air Flow' in c]
level_cols = [c for c in df.columns if 'Level' in c]
col_14     = air_cols + level_cols

air_mean_hourly   = df[air_cols].resample('1h').mean().mean(axis=1)
level_mean_hourly = df[level_cols].resample('1h').mean().mean(axis=1)

# %% [markdown]
# ---
# # Phase 4 — EDA: Target Variable (`% Silica Concentrate`)
# I analysed the distribution, time series, stationarity, and autocorrelation structure
# of the target. Key findings: right skew (0.967), regime-shift non-stationarity, no
# daily/weekly seasonality, AR(2) structure (PACF lag-1 ~0.75, cutoff after lag 2).

# %% [markdown]
# ---
# ## EDA — Target Variable: `% Silica Concentrate`
#
# `% Silica Concentrate` is measured once per hour in the lab. In the raw data the same
# value repeats for all ~180 rows of each hour. I extract one value per hour with
# `.resample('h').mean()` before any analysis.
# 

# %%
#checking if target repeats for all 180 samples within each hour
def check_hourly_constant(df, col):
    """
    For each hour in the index, verify that col takes exactly one unique value.
    Returns a DataFrame of any hours where the value changes mid-hour.
    """
    grouped = df[col].groupby(df.index.floor("h"))
    n_unique_per_hour = grouped.nunique()

    bad_hours = n_unique_per_hour[n_unique_per_hour > 1]

    print(f"Column         : '{col}'")
    print(f"Total hours    : {len(n_unique_per_hour)}")
    print(f"Constant hours : {(n_unique_per_hour == 1).sum()}")
    print(f"Varying hours  : {len(bad_hours)}")

    if len(bad_hours) > 0:
        print("Hours where value is NOT constant:")
        print(bad_hours.head())
    else:
        print("All hours constant — safe to use .resample('h').first()")

    return bad_hours

bad = check_hourly_constant(df, '% Silica Concentrate')

# %%
# there are only a few varying hours, now I will investiagate how much they deviate before moving on
# For each of the 310 varying hours, compute the spread of % Silica Concentrate
varying_hours = bad  # 'bad' is the Series returned by check_hourly_constant

hourly_stats = (
    df['% Silica Concentrate']
    .groupby(df.index.floor('h'))
    .agg(['min', 'max', 'nunique', 'count'])
)

varying_detail = hourly_stats.loc[varying_hours.index].copy()
varying_detail['range'] = varying_detail['max'] - varying_detail['min']

print(f"Varying hours: {len(varying_detail)}")
print(f"\nRange distribution (max - min within each hour):")
print(varying_detail['range'].describe().round(4))

print(f"\nBreakdown by range size:")
print(f"  < 0.10 pp : {(varying_detail['range'] < 0.10).sum()} hours  (likely logging artefact)")
print(f"  0.10–0.50 : {((varying_detail['range'] >= 0.10) & (varying_detail['range'] < 0.50)).sum()} hours")
print(f"  ≥ 0.50 pp : {(varying_detail['range'] >= 0.50).sum()} hours  (genuine mid-hour transition)")



# %% [markdown]
# The ~310 varying hours show no pattern by hour-of-day or day-of-week, but spike
# in late April, late May, and early September — likely equipment adjustments or
# mid-hour process transitions. These are not random noise, so I took the hourly mean
# rather than first() to avoid discarding real variation.
#
# ---
# **Lab measurement cadence — confirmed by visual inspection:**
#
# The dataset owner states the lab takes ~1h40min (30 min collection + 40 min analysis).
# However, inspecting the raw 20s target column shows the value steps at **exact hour
# boundaries**, with every change exactly **60 minutes** apart.
#
# These are two separate facts:
# - **Physical delay (~1h40m):** real-world time from flotation to lab result.
# - **Storage cadence (60 min):** the historian aligns one result per hour, absorbing
#   the latency — it is not visible as a change-frequency in the data.
#
# **Modelling consequence:** `lag1` of any lab column is unsafe in production — the
# t−1 result may not have been reported yet. I use **t−2** as the safe minimum lag.


# %%
print(f"Observations : {len(target)}")
print(f"Date range   : {target.index[0]}  →  {target.index[-1]}")
print(f"\n--- Descriptive statistics ---")
print(target.describe().round(3))
print(f"\nSkewness : {target.skew():.3f}")
print(f"Kurtosis : {target.kurtosis():.3f}")


# %%
plot_timeseries(target, "% Silica Concentrate", "%")


# %% [markdown]
# The series varies substantially from hour to hour. High volatility initially suggests
# that the recent past may not be strongly predictive — I tested this formally with
# ACF/PACF below.

# %%
plot_distribution(target, "% Silica Concentrate", "%", bins=60)


# %% [markdown]
# The distribution is right-skewed (0.966): the main peak is around 1.5% but the tail extends
# to 5.5%, pulling the mean (2.33%) above the median (2.0%). High-silica events are rare but
# extreme — exactly the hours that matter most to plant engineers.
#
# I also noticed a hint of bimodality: a secondary bump around 3–4% that may reflect two
# distinct operating regimes (well-controlled vs. less controlled). I investigated this further
# in the structural break analysis.
# %%

# %%
plot_stationarity(target, "% Silica Concentrate", "%")


# %% [markdown]
# The 7-day rolling mean is not constant — it shifts between operational regimes rather
# than trending continuously. April–May is the most volatile stretch (7d std ~1.2–1.4 pp):
# high silica and high unpredictability simultaneously. June is the best period (std drops
# to ~0.5–0.7 pp): low and stable. July–September recovers to moderate volatility (~0.8–1.1 pp).
#
# This heteroscedasticity (regime-dependent variance) matters for model choice: tree-based
# models handle it natively, whereas linear models would require differencing or detrending
# first — another argument in favour of H5 (non-linear models outperform linear ones).
# %%
stationarity_tests(target, '% Silica Concentrate')

# %% [markdown]
# ADF rejects the unit root (p≈0) — the series is mean-reverting within each regime.
# KPSS rejects stationarity (p<0.01) — mean and variance shift across regimes.
# Both tests are right about different things: no random walk, but structurally broken.
# **Verdict: regime-shift non-stationarity — do not difference.** I confirmed this formally
# and handle it via temporal cross-validation. STL decomposition is in Phase 9.

# %% [markdown]
# ---
# # Phase 5 — EDA: Feature Variables
# I ran univariate analysis (distribution, time series, stationarity, CCF, MI) for each
# feature. Variables covered: `% Silica Feed`, `Starch Flow`, `Amina Flow`,
# `Ore Pulp Flow`, `Ore Pulp pH`, `Ore Pulp Density`, Flotation Columns (Air Flow
# & Level ×7), `% Iron Concentrate`. Feature decisions are documented per variable.

# %% [markdown]
# ---
# ## EDA — `% Silica Feed`
#
# `% Silica Feed` is the silica content in the incoming ore feed — an input variable that
# describes the quality of raw material entering the flotation plant. Higher silica feed
# means more silica to separate. My hypothesis was that harder ore (higher feed silica)
# would produce worse concentrate, though reagent adjustments could compensate.

# %%
# Step 1 — verify hourly constancy (same check as for the target)
bad_feed = check_hourly_constant(df, '% Silica Feed')

# %%
plot_stationarity(silica_feed, "% Silica Feed", "%")


# %% — Frozen period diagnostics: % Silica Feed (revised)
# The previous approach (diff == 0 for ≥3h) returned 85.9% — false positives everywhere.
# % Silica Feed is an ore batch indicator: it legitimately stays constant for many hours
# while the same batch runs. Legitimate batch constants look identical to a frozen sensor
# at the hourly diff level. Need to look at the run-length distribution first.

# Label every contiguous run of identical values at hourly resolution
run_id = (silica_feed.diff() != 0).cumsum()

run_start = silica_feed.groupby(run_id).apply(lambda x: x.index[0])
run_end   = silica_feed.groupby(run_id).apply(lambda x: x.index[-1])
run_len   = silica_feed.groupby(run_id).count()
run_val   = silica_feed.groupby(run_id).mean()

run_stats = pd.DataFrame({
    'start': run_start.values,
    'end':   run_end.values,
    'length_h': run_len.values,
    'value': run_val.values,
})

print(f"Total hourly observations: {len(silica_feed):,}")
print(f"Unique runs (value changes): {len(run_stats):,}")
print(f"\nRun length distribution (hours):")
print(run_stats['length_h'].describe(percentiles=[.5, .75, .9, .95, .99]).to_string())
print(f"\nRuns ≥  24 h: {(run_stats['length_h'] >= 24).sum()}")
print(f"Runs ≥  72 h: {(run_stats['length_h'] >= 72).sum()}")
print(f"Runs ≥ 168 h: {(run_stats['length_h'] >= 168).sum()}  (≥1 week)")
print(f"\nAll runs ≥ 24 h (sorted by length):")
long_runs = run_stats[run_stats['length_h'] >= 24].sort_values('length_h', ascending=False)
for _, r in long_runs.iterrows():
    print(f"  {r['start']}  →  {r['end']}  ({r['length_h']:.0f} h)  value={r['value']:.2f}%")

# %% — Flag confirmed frozen periods in % Silica Feed
# Decision: NaN the three sensor-failure windows + add a binary frozen flag.
# No imputation — fabricating values over multi-week blackouts is not defensible.
# The flag lets tree models learn to down-weight % Silica Feed during these periods.
# The valid ~72% of the data still carries the ore-batch regime signal.
#
# Confirmed sensor failures (implausible constant durations):
#   792 h  2017-05-13 01:00 → 2017-06-15 00:00  value=6.26%  (33 days, below low-silica mode)
#   255 h  2017-07-24 01:00 → 2017-08-03 15:00  value=10.80% (10.6 days)
#   192 h  2017-08-07 01:00 → 2017-08-15 00:00  value=25.31% (8 days)

FROZEN_WINDOWS = [
    ('2017-05-13 01:00', '2017-06-15 00:00'),
    ('2017-07-24 01:00', '2017-08-03 15:00'),
    ('2017-08-07 01:00', '2017-08-15 00:00'),
]

silica_feed_flagged = silica_feed.copy()
frozen_flag = pd.Series(0, index=silica_feed.index, name='silica_feed_frozen')

for start, end in FROZEN_WINDOWS:
    mask = (silica_feed.index >= start) & (silica_feed.index <= end)
    silica_feed_flagged[mask] = np.nan
    frozen_flag[mask] = 1

print(f"Hours flagged as frozen: {frozen_flag.sum():,}  ({100*frozen_flag.mean():.1f}%)")
print(f"Hours with valid signal: {silica_feed_flagged.notna().sum():,}  ({100*silica_feed_flagged.notna().mean():.1f}%)")

# %% — Rerun full EDA on silica_feed_flagged (frozen periods removed)
sf = silica_feed_flagged.dropna()

plot_distribution(sf, '% Silica Feed (cleaned)', '%')
# Mean shifted up 14.65% → 16.60% — the 6.26% frozen block was pulling it down
# The low-silica mode (~7–8%) is now much less dominant; the distribution looks closer to a broad single peak centred ~15–17% with a right shoulder
# Still right-skewed, still some outliers on the high end (~33%)
plot_timeseries(sf, '% Silica Feed (cleaned)', '%')
plot_stationarity(sf, '% Silica Feed (cleaned)', '%')
stationarity_tests(sf, '% Silica Feed (cleaned)')
# Key changes from the original (KPSS stat was 1.178, now 0.745 — meaningfully lower but still rejects):
# The June flatline is gone; the 7d rolling mean now shows a clean gap instead of a frozen plateau
# Non-stationarity is reduced but not resolved — the step changes between ore batches are the remaining driver, not the sensor failures
# The July–August cluster still shows elevated rolling std (the two shorter frozen windows left visible gaps there)
# Verdict stays ambiguous: do not difference, treat as regime indicator
seasonality_check(sf, '% Silica Feed (cleaned)', '%')
mi_vs_target(sf, target, '% Silica Feed (cleaned)')
plot_ccf(sf, target, '% Silica Feed (cleaned)')
# Key changes from the original (r=0.073, MI=0.395):

# r dropped slightly (0.073 → 0.054) — the frozen 6.26% block was accidentally inflating the linear correlation
# MI increased meaningfully (0.395 → 0.472) — the frozen period was suppressing the non-linear regime signal; cleaned data reveals stronger association
# CCF: all bars are within or near the 95% CI band; no dominant lag structure. Sign flip around lag 14–15 is likely an artefact of the non-stationarity. No lag features for % Silica Feed — confirmed
# The MI increase actually strengthens the case for keeping this variable.
# 
# EDA for % Iron feed was done and the key findings are:
# **Iron Feed vs Silica Feed: r = -0.972** — near-perfect inverse correlation. They are the same variable observed from two angles. Keeping both provides zero additional information.
# 
# **Feature decision:** drop `% Iron Feed`, retain `% Silica Feed` as the single feed quality descriptor — or derive a Fe/Si ratio. Either way, only one feed variable enters the model. This must be documented explicitly in the feature selection rationale.
# %% [markdown]
# ---
# ## EDA — Starch Flow
#
# `Starch Flow` (m³/h) is the flow rate of starch reagent injected into the flotation process.
# Starch is a **depressant** — it adsorbs onto iron oxide surfaces making iron hydrophilic so
# it sinks and stays in the slurry (underflow = product). Higher starch → more iron retained →
# potentially lower silica in concentrate.
#
# Unlike the feed columns, starch is:
# - **Sampled every 20 s** — a continuous control signal, not a batch descriptor
# - Actively adjusted by the plant operator
#
# I aggregate it to hourly means before analysis and modelling.

# %%
# Step 1 — basic statistics on the raw 20s signal
print(f"Observations : {len(starch):,}")
print(f"Date range   : {starch.index[0]}  ->  {starch.index[-1]}")
print(f"--- Descriptive statistics ---")
print(starch.describe().round(3))
print(f"Skewness : {starch.skew():.3f}")
print(f"Kurtosis : {starch.kurtosis():.3f}")
print(f"Zero-flow rows : {(starch == 0).sum():,}  ({(starch == 0).mean()*100:.2f}%)")

# %% [markdown]
# No true zeros — the minimum is 0.002, confirming the starch pump runs continuously with
# no "pump off" operating state. The 0.002 value is a glitch; the median is 3,018 m³/h, a
# 1.5-million-fold difference — too extreme to be a real operating point.
#
# The shape is near-normal (skewness -0.243, kurtosis -0.327), which contrasts sharply with
# the bimodal, batch-driven feed variables. IQR of ~1,652 m³/h (2,076–3,728) against a max
# of 6,300 suggests occasional high-dosing events alongside a typical operating band.

# %%
# How many rows sit suspiciously close to zero?
for threshold in [0.01, 0.1, 1, 10, 100]:
    n = (starch < threshold).sum()
    print(f"< {threshold:>6.2f} m³/h : {n:>6,} rows  ({n/len(starch)*100:.3f}%)")

# %% [markdown]
# No cluster or step at any threshold — the decay is smooth. A genuine "pump off" state
# would produce a sharp jump (e.g. thousands of rows below 1 m³/h). I confirmed these
# near-zero values are isolated glitches, not a real operating mode.

# %%
plot_distribution(starch, "Starch Flow", "m\u00b3/h", fmt=".0f")


# %% [markdown]
# The distribution is trimodal — not the near-normal shape the summary statistics implied.
# The three peaks (~2,200 / ~3,000 / ~3,500 m³/h) represent discrete operator setpoints,
# not continuous tuning. Starch Flow behaves more like a regime indicator than a continuously
# adjusted control variable.

# %%
plot_timeseries(starch_hourly, "Starch Flow (hourly mean)", "m\u00b3/h")

# %% [markdown]
# Two clear regimes separated by a sharp transition in early May. Before: ~2,000 m³/h
# for ~5 weeks. After: jumps to ~3,000–3,500 m³/h and stays there. The transition is
# abrupt — a deliberate operational decision, not drift.
#
# The spike events visible in raw hourly data don't sustain in the 7d mean — brief
# interventions, not a new operating mode. March started at ~3,000–4,000 m³/h before
# the shutdown and came out of it at ~2,000 m³/h in April.
#
# I noted a key confounding question: does the May starch regime shift coincide with
# the feed regime shift? If so, starch and silica feed will be correlated, which I
# investigated in the multivariate analysis (Phase 6).

# %%
plot_stationarity(starch_hourly, "Starch Flow", "m\u00b3/h")


# %% [markdown]
# April variance is ~300–400 m³/h (tight, fixed setpoint). From May onwards it jumps
# to ~800–1,100 m³/h — the operator actively tunes starch in the high-flow regime.
# This is heteroscedasticity: regime-dependent variance. It is distinct from the feed
# variable freezes (near-zero std = sensor failure). April Starch std is genuine tight
# control, not a data quality issue.
#
# A brief July dip to ~1,400 m³/h (24h mean) is worth noting — a short low-dosing
# intervention. The non-stationarity here comes from deliberate operator decisions,
# not external ore batch changes as with the feed variables.

# %%
stationarity_tests(starch.resample('h').mean(), 'Starch Flow')
# %% [markdown]
# ADF rejects unit root; KPSS rejects stationarity (stat = 3.281 — the highest I saw
# across all variables). Expected: the deliberate May step change plus doubling variance
# is the most dramatic structural break in the dataset. No new data quality concern —
# the non-stationarity has a documented operational cause.


# %%
plot_ccf(starch.resample('h').mean(), target, 'Starch Flow')
# %% [markdown]
# **CCF — Starch Flow → % Silica Concentrate**
# Peak r = -0.085, flat across all lags — no exploitable lag structure. The result is
# unreliable due to non-stationarity, but lag features are still warranted on domain
# grounds (starch chemistry takes time to act).

# %%
mi_vs_target(starch.resample('h').mean(), target, 'Starch Flow')
# %% [markdown]
# MI = 0.026 — very weak non-linear association at hourly level, likely masked by the
# shared regime shift. Instantaneous starch adds little; lag features are the priority.

# %%
plot_scatter_vs_target(starch, target, "Starch Flow", "m\u00b3/h")


# %% [markdown]
# The negative direction is physically correct — starch depresses iron, keeping it in the
# slurry and reducing silica in concentrate. But the effect is barely detectable at the
# contemporaneous hourly level: the process has memory, and the chemical effect of starch
# dosing at hour t is most visible at t+1 or later. Within-hour variability (std) carries
# no predictive signal. **Decision: hourly mean only, t−1 lag.**

# %%
seasonality_check(starch.resample("h").mean(),       "Starch Flow",    "m³/h") #no trend

# %% [markdown]
# ---
# ## EDA — Amina Flow
#
# `Amina Flow` (m³/h) is the flow rate of amine collector reagent, sampled every 20 s.
# Amine is a **collector** — it adsorbs onto silica surfaces making them hydrophobic so
# silica attaches to air bubbles and rises into the froth (tailings). It acts in
# opposition to starch: starch retains iron in the slurry, amine extracts silica via froth.
#
# My key question: does Amina Flow mirror Starch Flow over time, or are the two reagents
# adjusted independently?

# %%
print(f"Observations : {len(amina):,}")
print(f"Date range   : {amina.index[0]}  ->  {amina.index[-1]}")
print(f"--- Descriptive statistics ---")
print(amina.describe().round(3))
print(f"Skewness : {amina.skew():.3f}")
print(f"Kurtosis : {amina.kurtosis():.3f}")
print(f"Zero-flow rows : {(amina == 0).sum():,}  ({(amina == 0).mean()*100:.2f}%)")

# Near-zero threshold check
print()
for threshold in [0.01, 0.1, 1, 10, 100]:
    n = (amina < threshold).sum()
    print(f"< {threshold:>6.2f} m³/h : {n:>6,} rows  ({n/len(amina)*100:.3f}%)")

# %% [markdown]
# Amine is dosed at 488 m³/h mean vs Starch's 2,869 m³/h — a much more potent reagent
# used in far smaller quantities. Control is tighter (CV 18.6% vs Starch's 42%, IQR only
# 122 m³/h). The minimum is 241.7 m³/h — no near-zero glitches, no pump-off state.
# Left skew (-0.568): the operator occasionally dips below the typical setpoint but rarely
# pushes high. I expected either unimodal (continuous adjustment) or multimodal (discrete
# setpoints) — the histogram settled this.

# %%
plot_distribution(amina, "Amina Flow", "m\u00b3/h", fmt=".0f")


# %% [markdown]
# One dominant peak at ~510–520 m³/h. The bumps at ~430–450 m³/h and the sparse cluster
# at ~240 m³/h are real but minor — unimodal with a left-skewed tail, not bimodal.
# The contrast with Starch is clear: Starch has three modes of broadly equal height
# (discrete setpoints); Amina has one dominant mode (continuous tuning around a setpoint).

# %%
plot_stationarity(amina_hourly, "Amina Flow", "m\u00b3/h")


# %% [markdown]
# The rolling mean wanders between ~420–550 m³/h with no sustained directional shift; the
# June dip to ~415 m³/h recovers. Rolling std mostly 60–100 m³/h, with brief spikes in
# early July that also recover. In contrast to Starch (definitive step change + variance
# doubling), Amina shows neither. I anticipated stationary results from the formal tests.

# %%
stationarity_tests(amina.resample('h').mean(), 'Amina Flow')

# %% [markdown]
# ADF strongly rejects unit root; KPSS fails to reject stationarity — **both agree: stationary.**
# The rolling mean looked non-stationary visually, but wandering around a stable level
# is not the same as a structural break. This is a reminder that eyes over-detect trends
# in time series; formal tests are more reliable. Amina is the only confirmed stationary
# variable so far — its CCF results are more trustworthy than those of non-stationary series.

# %%
plot_ccf(amina.resample('h').mean(), target, 'Amina Flow')

# %% [markdown]
# **CCF — Amina Flow → % Silica Concentrate**
# Peak r = +0.171 at lag 0, decaying to a floor by lag 5–6. Secondary plateau at lags
# 13–18 (~0.07) is driven by Amina's own autocorrelation, not a true delayed effect.
# Since Amina is stationary, these results are the most trustworthy CCF I obtained.
# The positive sign is already suspicious (more amine → higher silica?) — I investigated
# this in the scatter and multivariate sections.
# %%
# --- Plot 2: Lag sweep for process sensors ---
# r(sensor[t-k], target[t]) for k = -4 to +6
# If sensor affects process and lab reports 2h later:
#   → sensor[t] should best predict target[t+2], i.e., peak at k=2 when we shift target back

lags = range(-4, 7)   # negative = sensor leads target (sensor earlier than target)
sensors = {
    'Starch Flow':    starch_hourly,
    'Amina Flow':     amina_hourly,
}

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

for ax, (name, sensor) in zip(axes, sensors.items()):
    aligned = pd.concat([sensor.rename('sensor'), target.rename('target')], axis=1).dropna()
    corrs = []
    for k in lags:
        # shift sensor forward k hours = sensor at t-k predicts target at t
        r = aligned['sensor'].shift(k).corr(aligned['target'])
        corrs.append(r)
    bars = ax.bar(list(lags), corrs, color='steelblue', edgecolor='white', alpha=0.8)
    # highlight lag 2 (the physically predicted peak)
    bars[list(lags).index(2)].set_color('crimson')
    ax.axhline(0, color='black', lw=0.8)
    ax.set_xlabel('Lag k  (sensor[t−k] vs target[t])\nNegative = sensor leads target')
    ax.set_ylabel('Pearson r')
    ax.set_title(f'{name}\nvs % Silica Concentrate\n(red bar = k=2, the expected physical peak)')
    ax.set_xticks(list(lags))

plt.suptitle(
    'Lag sweep — does the sensor 2 hours ago best predict the current lab result?',
    fontsize=12, y=1.01
)
plt.tight_layout()
plt.show()
# %%
mi_vs_target(amina.resample('h').mean(), target, 'Amina Flow')

# %% [markdown]
# MI = 0.058 — low, slightly higher than Starch (0.026) but no meaningful non-linear association beyond what r already captures.
# %%
plot_scatter_vs_target(amina, target, "Amina Flow", "m\u00b3/h")
print(f"Pearson r  (Amina mean vs Starch mean) : {amina.resample('h').mean().corr(starch.resample('h').mean()):.3f}")


# %% [markdown]
# The sign is wrong: r = +0.171 (more amine → higher silica in concentrate). Amine should
# make silica more hydrophobic and float it away, so a negative correlation was expected.
# I attributed this to confounding: operators increase amine *because* silica is rising,
# creating a positive residual correlation that masks the true causal effect. This was later
# confirmed by the wider lag-sweep (Amina peaks at k=−3 — operator response direction).
#
# Std: r = 0.008, R² ≈ 0 — drop hourly std for both reagents.
#
# Amina vs Starch: r = 0.348 — they co-move partially but are not adjusted in lockstep.
# Both are retained; multicollinearity is moderate, not severe (unlike Iron/Silica Feed at r = -0.972).

# %%
seasonality_check(amina.resample("h").mean(),        "Amina Flow",     "m³/h") #no trend


# %% [markdown]
# ---
# ## EDA — Ore Pulp Flow
#
# `Ore Pulp Flow` (t/h) is the mass flow rate of the ore-water slurry fed into the flotation
# circuit, sampled every 20 s. The key process consequence is **residence time**: higher flow
# → shorter residence → less time for silica to attach to bubbles. Lower flow → longer
# residence → more separation.
#
# I assumed this refers to the overall circuit feed (not individual columns), inferred from
# context since the dataset documentation doesn't state it explicitly.
# 

# %%
print(f"Observations : {len(ore_pulp):,}")
print(f"Date range   : {ore_pulp.index[0]}  ->  {ore_pulp.index[-1]}")
print(f"\n--- Descriptive statistics ---")
print(ore_pulp.describe().round(3))
print(f"\nSkewness : {ore_pulp.skew():.3f}")
print(f"Kurtosis : {ore_pulp.kurtosis():.3f}")
print(f"\nZero-flow rows : {(ore_pulp == 0).sum():,}  ({(ore_pulp == 0).mean()*100:.2f}%)")

for threshold in [0.01, 0.1, 1, 10, 100]:
    n = (ore_pulp < threshold).sum()
    print(f"< {threshold:>6.2f} : {n:>6,} rows  ({n/len(ore_pulp)*100:.3f}%)")

# %% [markdown]
# CV of just 2.4% — the most tightly controlled variable in the dataset. The entire 6-month
# range is only 42 t/h (376–418), ~10% of the mean. A variable with almost no variance
# carries almost no information, so I expected a very weak correlation with the target.
# Near-normal shape (skewness -0.471) — I checked the distribution for multimodality
# before concluding it operated at a single setpoint.

# %%
plot_distribution(ore_pulp, "Ore Pulp Flow", "t/h", fmt=".1f")


# %% [markdown]
# Three distinct peaks within a 42 t/h window (~378 / ~400 / ~418 t/h, spaced ~20 t/h).
# The operator switches between discrete throughput setpoints — same behaviour as Starch
# Flow, but compressed into a much narrower range. This revised my earlier assessment:
# "almost no variance" was based on std alone. The trimodal structure means this variable
# encodes discrete regime information that a tree-based model can exploit, even if the
# variance is narrow.

# %%

# %%
plot_stationarity(ore_pulp_hourly, "Ore Pulp Flow", "t/h")


# %% [markdown]
# Two distinct operating periods separated by a break in late July. Before: locked at
# ~400 t/h (7d std ~1–3 t/h). After: mean drops to ~385–390 t/h and variance jumps to
# ~10–15 t/h — frequent switching between the three setpoints identified in the histogram.
# The variance change is more telling than the level shift: this is a fundamental change
# in how the variable is operated, not just a setpoint move.
#
# This break defines Regime 4 in my structural break analysis. Despite the narrow absolute
# range, the non-stationarity is real and carries regime information.

# %%
stationarity_tests(ore_pulp.resample('h').mean(), 'Ore Pulp Flow')

# %% [markdown]
# ADF rejects unit root; KPSS stat = 4.935 — the highest I saw across all variables.
# Driven by the late July structural break (level drop + variance jump). Known cause,
# no new concern.

# %%
plot_ccf(ore_pulp.resample('h').mean(), target, 'Ore Pulp Flow')

# %% [markdown]
# Peak r = -0.023 at lag 7h — essentially zero. Mixed signs across lags, no real structure.
# Ore Pulp Flow carries no predictive power for the target at any lag.

# %%
mi_vs_target(ore_pulp.resample('h').mean(), target, 'Ore Pulp Flow')

# %% [markdown]
# MI = 0.009 — lowest in the dataset, essentially zero even for non-linear association.
# I retained it as a regime indicator (the late July break is real) but added no lag features.

# %%
plot_scatter_vs_target(ore_pulp, target, "Ore Pulp Flow", "t/h")


# %% [markdown]
# Effectively no linear relationship. **Decision: keep hourly mean only** (encodes the
# late-July regime), drop std (R² = 0.000), no lag features.

# %%
seasonality_check(ore_pulp.resample("h").mean(),     "Ore Pulp Flow",  "t/h") #no trend



# %% [markdown]
# ---
# ## EDA — Ore Pulp pH
#
# `Ore Pulp pH` measures the acidity/alkalinity of the slurry, sampled every 20 s. pH is
# critical because the effectiveness of both starch (iron depressant) and amine (silica
# collector) is strongly pH-dependent. The process runs alkaline (pH > 7); pH is controlled
# by lime addition. I expected weak direct correlation with the target but meaningful
# interaction effects with reagent dosing.
# 

# %%
print(f"Observations : {len(ore_ph):,}")
print(f"Date range   : {ore_ph.index[0]}  ->  {ore_ph.index[-1]}")
print(f"\n--- Descriptive statistics ---")
print(ore_ph.describe().round(3))
print(f"\nSkewness : {ore_ph.skew():.3f}")
print(f"Kurtosis : {ore_ph.kurtosis():.3f}")

# %% [markdown]
# Operating range entirely alkaline (8.75–10.81) with mean 9.77. Very tight control
# (CV only 4%, IQR 0.511 pH units) — lime addition keeps pH stable. Near-normal shape
# (skewness -0.351), slight left skew from occasional dips. The minimum (8.75) is a
# meaningful excursion on the logarithmic pH scale — brief acid dips can impair reagent
# effectiveness. I checked whether low-pH events are isolated or clustered.

# %%
plot_distribution(ore_ph, "Ore Pulp pH", "")


# %% [markdown]
# Bimodal: dominant peak at ~9.8–10.0 and a secondary mode at ~8.9. The ~0.9 pH unit
# separation between modes is meaningful — reagent effectiveness differs substantially
# between these operating states. I identified this as a structurally distinct operating
# period rather than noise. The late-August time series confirmed it was a sustained shift,
# not scattered acid dips.




# %%
plot_timeseries(ore_ph, "Ore Pulp pH", "")

# looks like the lower-pH events are clustered in two main periods: late August. Worth cross-checking these against the target and reagent flows to see if they align with any performance dips or reagent adjustments.
# %%
# %%
window_start = '2017-08-15'
window_end   = '2017-09-15'

control_vars = {
    'Target': target,
    'Ore Pulp pH'      : ore_ph,
    'Ore Pulp Flow'    : ore_pulp,
    'Starch Flow'      : starch,
    'Amina Flow'       : amina,
    'Ore Pulp Density' : df['Ore Pulp Density'],
}

fig, axes = plt.subplots(len(control_vars), 1, figsize=(14, 12), sharex=True)

for ax, (name, series) in zip(axes, control_vars.items()):
    hourly = series.resample('h').mean()
    windowed = hourly.loc[window_start:window_end]
    ax.plot(windowed.index, windowed.values, lw=0.9)
    ax.set_ylabel(name, fontsize=9)
    ax.axvline(pd.Timestamp('2017-08-21'), color='red', ls='--', lw=1.0, label='ref line')

plt.suptitle('Control variables(and target) — late August window', fontsize=11)
plt.tight_layout()
plt.show()

# %% [markdown]
# After ~2017-08-21, pH drops from ~10.0–10.5 to ~9.3–9.7. I confirmed no corresponding
# step change in Starch, Amina, or Density at the same date — the pH drop is pH-specific,
# not a system-wide operational change. Most likely cause: lime dosing reduction or a shift
# in incoming ore acidity. This confirms pH carries independent signal and is not redundant
# with other control variables.

# %%
plot_stationarity(ore_ph.resample('h').mean(), 'Ore Pulp pH', "")

# %% [markdown]
# Rolling mean drifts upward from ~9.5 (March) to ~10.0–10.2 (July–August), then
# collapses in late August. Rolling std spikes to ~0.6 in July and ~0.55 in late August —
# heteroscedastic, variance is highest exactly when the mean is disrupted.

# %%
stationarity_tests(ore_ph.resample('h').mean(), 'Ore Pulp pH')

# %% [markdown]
# ADF rejects unit root; KPSS rejects stationarity (stat = 1.072) — same ambiguous pattern
# as Starch and Ore Pulp Flow. Cause: slow upward drift + late-August structural break.
# I did not difference the series. CCF results should be interpreted with caution.

# %%
plot_ccf(ore_ph.resample('h').mean(), target, 'Ore Pulp pH')

# %% [markdown]
# All lags negative — domain-consistent (higher pH → reagents more effective → less silica).
# Peak at lag 3h (r = -0.164) but the curve is nearly flat from lag 0 to lag 6. Since pH
# is non-stationary I treated these values with caution. **Decision: lag 0–3 defensible,
# hourly mean only.**

# %%
mi_vs_target(ore_ph.resample('h').mean(), target, 'Ore Pulp pH')

# %% [markdown]
# MI = 0.034 — weak, consistent with r ≈ -0.15. Both linear and non-linear signal are
# modest. I retained pH on domain grounds: it controls the chemical environment for both
# reagents, and interaction terms (pH × starch, pH × amine) may reveal signal that pH
# alone cannot.

# %%
plot_scatter_vs_target(ore_ph, target, 'Ore Pulp pH', '% Silica Concentrate')

# %% [markdown]
# r = -0.151, R² = 0.023 — directionally correct but explains only 2.3% of variance.
# Hourly std: r = 0.028, R² ≈ 0. **Decision: hourly mean only. Drop std.**

# %% [markdown]
# ---
# ## EDA — Ore Pulp Density
#
# `Ore Pulp Density` (kg/cm³) is the density of the ore-water slurry fed into the flotation
# columns, sampled every 20 s. Higher density means more solid ore per unit volume, affecting
# bubble-particle collision rates and silica flotation efficiency. It is controlled via water
# addition and was expected to show weak but positive correlation with the target.

# %%
print(f"Observations : {len(ore_density):,}")
print(f"Date range   : {ore_density.index[0]}  ->  {ore_density.index[-1]}")
print(f"\n--- Descriptive statistics ---")
print(ore_density.describe().round(4))
print(f"\nSkewness : {ore_density.skew():.3f}")
print(f"Kurtosis : {ore_density.kurtosis():.3f}")


# %%
plot_distribution(ore_density, "Ore Pulp Density", "kg/cm³")

# %% [markdown]
# Bimodal: dominant peak at ~1.70–1.72 kg/cm³ and a sharp narrow spike at ~1.50–1.52.
# The spike is too narrow to be a real operating mode — I identified it as a sensor floor
# (brief recurring clips). Left skew (-0.875) driven by this spike. CV ~4.1% confirms
# tight active regulation. I checked the time series to confirm the clipping is scattered
# and not a sustained sensor freeze.

# %%
plot_timeseries(ore_density, "Ore Pulp Density", "kg/cm³")

# %% [markdown]
# The time series shows the ~1.50 clipping events are brief and scattered (~once/day),
# not sustained sensor freezes. They are averaged away at hourly resolution.

# %%
plot_stationarity(ore_density.resample('h').mean(), 'Ore Pulp Density', 'kg/cm³')

# %%
stationarity_tests(ore_density.resample('h').mean(), 'Ore Pulp Density')

# %% [markdown]
# 7d rolling mean undulates slowly (~1.65–1.72) with no dramatic step change. Std spikes
# coincide with clipping events — heteroscedastic. ADF rejects unit root (stat = -9.299);
# KPSS rejects stationarity. Same ambiguous verdict as the other control variables.
# I did not difference the series.

# %%
plot_ccf(ore_density.resample('h').mean(), target, 'Ore Pulp Density')

# %%
mi_vs_target(ore_density.resample('h').mean(), target, 'Ore Pulp Density')

# %% [markdown]
# All CCF lags positive — domain-consistent (denser pulp reduces bubble-particle contact →
# less silica floated → more in concentrate). Flat across all lags (~0.026–0.060), no lag
# structure. MI = 0.087 — the highest among control variables, confirming non-linear signal
# that the linear CCF underestimates. **Decision: hourly mean only, no lag features.**

# %%
plot_scatter_vs_target(ore_density, target, 'Ore Pulp Density', '% Silica Concentrate')

# %% [markdown]
# Wide dispersion with weak linear trend — consistent with CCF (r ≈ +0.05) and MI (0.087).
# Decision unchanged.


# %%
# %% [markdown]
# ---
# ## EDA — Flotation Columns: Air Flow & Level
#
# **Air Flow** (Nm³/h): rate of air injected at the base of each column. Silica particles
# (made hydrophobic by amine) attach to rising bubbles and float to the froth. More air →
# more bubble surface area → more silica removed. The relationship is non-linear: too much
# air causes turbulence and breaks aggregates.
#
# **Level** (mm): height of the pulp/froth interface. Higher level → longer residence time
# → more silica floated, but also more iron entrained in froth.
#
# The dataset owner claims cols 1–3 run in parallel (rougher), cols 4–6 parallel (cleaner),
# col 7 final. I verified this via correlation structure and time series before treating
# them as circuit groups.

# %%
# --- Helper functions ---

def plot_col_heatmap(cols, title):
    """Pearson correlation heatmap + column means for a set of flotation columns."""
    print(f"Mean per column:\n{df[cols].mean().round(1).to_string()}\n")
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(df[cols].corr(), annot=True, fmt='.2f', cmap='coolwarm',
                center=0, vmin=-1, vmax=1, ax=ax, square=True)
    ax.set_title(title)
    plt.tight_layout()
    plt.show()


def plot_col_timeseries(cols, var_type, interval=1):
    """
    Scatter time series for each column with overall mean ± 1.5 std band.

    interval: 0 = raw 20 s, 1 = 15 min mean, 2 = 1 h mean
    var_type: 'Air Flow' or 'Level' (used for y-axis labels and title)
    """
    resample_rule = {0: None, 1: '15min', 2: 'h'}[interval]
    interval_label = {0: '20 s', 1: '15 min', 2: '1 h'}[interval]

    fig, axes = plt.subplots(len(cols), 1, figsize=(14, 2.5 * len(cols)), sharex=True)
    if len(cols) == 1:
        axes = [axes]

    for ax, col in zip(axes, cols):
        series = df[col] if resample_rule is None else df[col].resample(resample_rule).mean()
        overall_mean = df[col].mean()
        overall_std  = df[col].std()
        ax.scatter(series.index, series.values, s=1, alpha=0.3)
        ax.axhline(overall_mean, color='red', lw=1.0)
        ax.axhspan(overall_mean - 1.5 * overall_std,
                   overall_mean + 1.5 * overall_std,
                   alpha=0.15, color='red')
        label = col.replace('Flotation Column ', 'Col ').replace(f' {var_type}', '')
        ax.set_ylabel(label, fontsize=9)

    plt.suptitle(f'{var_type} — all cols ({interval_label})', fontsize=11)
    plt.tight_layout()
    plt.show()


# %%
# --- Air Flow ---
plot_col_heatmap(air_cols, 'Pearson correlation — Flotation Column Air Flow (20 s samples)')

# %%
plot_col_timeseries(air_cols, 'Air Flow', interval=1)


# %%
# --- Level ---
plot_col_heatmap(level_cols, 'Pearson correlation — Flotation Column Level (20 s samples)')

# %%
plot_col_timeseries(level_cols, 'Level', interval=1)
# %%
plot_distribution(group_mean_hourly(air_cols), "Air Flow", "Nm³/h", bins=30)
plot_distribution(group_mean_hourly(level_cols), "Level", "mm",bins=30)

# %% [markdown]
# **Air Flow — circuit verification findings:**
# Cols 1–3 parallel claim confirmed (r = 0.85–0.95, near-identical setpoints). Cols 4–6
# partially confirmed — col 5 showed negative r with cols 4 and 6, but I traced this to a
# startup artifact: col 5 ramped down from ~305 Nm³/h while 4 and 6 ramped up, all
# converging to ~300 Nm³/h by May. Col 7 "independent" claim not confirmed — r = 0.85 with
# col 6, follows it closely. Dominant variation is discrete operator setpoints (250/300/350).
# Within-group variance structure differs by column — std must be evaluated per column.
#
# **Level — circuit verification findings:**
# Cols 1–3 confirmed (r = 0.65–0.73, higher means ~500–550 mm vs cols 4–7 at ~430–460 mm).
# Cols 4–7 group confirmed (r = 0.51–0.71 within vs 0.19–0.33 between). Level is
# continuously variable (not setpoint-locked) — within-hour std likely carries real signal.

# %% [markdown]
# ---
# ## Air Flow — MI vs target (per column)

# %%
for col in air_cols:
    label = col.replace('Flotation Column ', 'Col ').replace(' Air Flow', 'Air Flow')
    print(f"\n{label}")
    mi_vs_target(df[col].resample('h').mean(), target, 'mean')
    mi_vs_target(df[col].resample('h').std(),  target, 'std')
    #plot_timeseries(df[col].resample('h').mean(), label, 'Nm³/h')

# %% [markdown]
# r is weak across all columns (max −0.22); MI reveals meaningful non-linear signal. Cols 04
# and 05 have the highest MI I observed for this group (mean ~0.15, std ~0.16). For these two,
# MI(std) > MI(mean) — within-hour variability is more informative than the setpoint average,
# so I retained std for cols 04 and 05 only. Cols 01–03 moderate MI (~0.10–0.13); std
# borderline. I did not collapse cols 04–05 with 06 — they are clearly stronger predictors.

# %%
plot_ccf(group_mean_hourly(air_cols), target, 'Air Flow (group mean)')
# %% [markdown]
# ---
# ## Level — MI vs target (per column)

# %%
for col in level_cols:
    label = col.replace('Flotation Column ', 'Col ').replace(' Level', ' Level')
    print(f"\n{label}")
    mi_vs_target(df[col].resample('h').mean(), target, 'mean')
    mi_vs_target(df[col].resample('h').std(),  target, 'std')
    #plot_timeseries(df[col].resample('h').mean(), label, 'mm')

# %%
plot_ccf(group_mean_hourly(level_cols), target, 'Level (group mean)')
# %% [markdown]
# r ≈ 0 for all columns, but MI reveals consistent non-linear signal across all 7.
# Rougher cols 1–3 have higher MI (0.135–0.150) than cleaner cols 4–7 (0.102–0.113) —
# counterintuitive, but the rougher stage level encodes process state that propagates to
# final quality. Std carries strong signal across all 7 columns (MI 0.102–0.173). I
# retained hourly mean + std for all Level columns. Cols 4–7 show weak negative r
# (−0.12 to −0.19, domain-consistent); cols 1–3 r ≈ 0 despite meaningful MI — purely
# non-linear, invisible to a linear model.

# %% [markdown]
# I checked within-column Air Flow vs Level correlation to test for redundancy.

# %%
print(f"{'Column':<12} {'r(Air Flow mean, Level mean)':>30}")
print('-' * 44)
for i in range(1, 8):
    af_col  = f'Flotation Column 0{i} Air Flow'
    lv_col  = f'Flotation Column 0{i} Level'
    af_h    = df[af_col].resample('h').mean()
    lv_h    = df[lv_col].resample('h').mean()
    idx     = af_h.dropna().index.intersection(lv_h.dropna().index)
    r       = af_h.loc[idx].corr(lv_h.loc[idx])
    print(f"  Col {i:02d}       {r:>+.3f}")

# %% [markdown]
# Within-column correlations are moderate negative (max −0.477 for cols 1–3) and weak to
# near-zero for cols 4–7. Shared variance never exceeds 23% — Air Flow and Level carry
# largely independent information. I kept both.

# %% [markdown]
# I ran PCA on the 14 flotation columns (7 Air Flow + 7 Level) to quantify how many
# independent dimensions exist given the high within-group correlations.

# %%
hourly_14 = df[col_14].resample('h').mean().dropna()

scaler = StandardScaler()
X_scaled = scaler.fit_transform(hourly_14)

pca = PCA()
pca.fit(X_scaled)

ev  = pca.explained_variance_ratio_
cev = ev.cumsum()

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].bar(range(1, 15), ev * 100, color='steelblue')
axes[0].set_xlabel('Principal Component')
axes[0].set_ylabel('Explained variance (%)')
axes[0].set_title('Scree plot')
axes[0].set_xticks(range(1, 15))

axes[1].plot(range(1, 15), cev * 100, marker='o', color='steelblue')
axes[1].axhline(90, color='red', ls='--', lw=1.0, label='90%')
axes[1].axhline(95, color='orange', ls='--', lw=1.0, label='95%')
axes[1].set_xlabel('Number of components')
axes[1].set_ylabel('Cumulative explained variance (%)')
axes[1].set_title('Cumulative explained variance')
axes[1].set_xticks(range(1, 15))
axes[1].legend()

plt.suptitle('PCA — 14 flotation columns (Air Flow + Level, hourly mean)', fontsize=11)
plt.tight_layout()
plt.show()

print("\nExplained variance per component:")
for i, (e, c) in enumerate(zip(ev, cev), 1):
    print(f"  PC{i:02d}: {e*100:5.1f}%   cumulative: {c*100:5.1f}%")

# %% [markdown]
# 14 columns reduce to 6 meaningful dimensions (90% variance), 9 for 95%. PC1 captures
# 44.7% — the dominant shared signal is the global setpoint regime (250 → 300 → 350 Nm³/h
# transitions). Elbow after PC2 (65.5% cumulative) confirms strong redundancy.
#
# PCA supports dimensionality reduction but doesn't directly validate the 1–3 / 4–6 / 7
# grouping — that was established by the correlation heatmaps and circuit topology.
# I deferred PCA loading analysis to feature engineering, where the full feature set is
# known. Tree-based models handle correlated features natively so PCA is not required.

# %% [markdown]
# ---
# ## EDA — `% Iron Concentrate`
#
# `% Iron Concentrate` is co-measured with the target in the same hourly lab batch. Using
# it at time t is data leakage — it can only enter a model as a lagged feature. I checked:
# (1) how strong the correlation with the target is, (2) whether its time series mirrors
# the target or shows independent variation, and (3) ACF to determine whether a lagged
# version is useful.

# %% Step 1 — correlation with target + scatter
col = '% Iron Concentrate'

mi_vs_target(iron_conc_hourly, target, col)
plot_scatter_vs_target(df[col], target, col, '%', include_std=False)

# %% [markdown]
# Strongest association in the dataset: r = −0.801, MI = 0.806 — strong and largely linear.
# The scatter confirms a tight negative relationship across the full range (62–68% iron).
# Confirmed data leakage at time t — cannot use contemporaneously. As a lagged feature (t−2)
# it is potentially the most powerful predictor in the model.

# %% [markdown]
# ## Step 2 — time series

# %%
plot_timeseries(iron_conc_hourly, col, '%')
plot_timeseries(target, "% Silica Concentrate", "%") #for comparison

# %%
for name, s in [('% Iron Concentrate', iron_conc_hourly), ('% Silica Concentrate', target)]:
    mu, std = s.mean(), s.std()
    print(f"{name}: mean={mu:.3f}  std={std:.3f}  CV={std/mu*100:.1f}%")

# %% [markdown]
# The two series are visually mirrored throughout — consistent with r = −0.801. Both have
# the same absolute std (~1.12 pp), but around very different means: iron CV = 1.7%,
# silica CV = 48.3%. A 1 pp silica move is nearly half its average value — this explains
# why prediction is difficult even with a strong lagged predictor.

# %% [markdown]
# ## Step 3 — ACF on `% Iron Concentrate`

# %%

fig, ax = plt.subplots(figsize=(13, 4))
plot_acf(iron_conc_hourly.dropna(), lags=48, ax=ax, alpha=0.05)
ax.set_title('ACF — % Iron Concentrate (hourly, lags 0–48 h)')
ax.set_xlabel('Lag (hours)')
plt.tight_layout()
plt.show()

# %% [markdown]
# Strong persistence: lag 1 r ≈ 0.75, decaying monotonically, still above CI at lag 48.
# No periodicity. Confirms a lagged version will be highly informative.


# %%

fig, ax = plt.subplots(figsize=(13, 4))
plot_pacf(iron_conc_hourly.dropna(), lags=48, ax=ax, alpha=0.05)
ax.set_title('PACF — % Iron Concentrate (hourly, lags 0–48 h)')
ax.set_xlabel('Lag (hours)')
plt.tight_layout()
plt.show()
# %% [markdown]
# Sharp cutoff after lag 2 — AR(2) structure. Lags 3+ are inside the CI band. Combined
# with the 1h40min lab latency, I chose **t−2 only** as the safe production lag.



# %% [markdown]
# ---
# ## ACF and PACF — `% Silica Concentrate` (target)

# %%
fig, axes = plt.subplots(2, 1, figsize=(13, 7))
plot_acf( target.dropna(), lags=48, ax=axes[0], alpha=0.05)
plot_pacf(target.dropna(), lags=48, ax=axes[1], alpha=0.05)
axes[0].set_title('ACF — % Silica Concentrate (hourly, lags 0–48 h)')
axes[1].set_title('PACF — % Silica Concentrate (hourly, lags 0–48 h)')
axes[1].set_xlabel('Lag (hours)')
plt.tight_layout()
plt.show()

# %% [markdown]
# Same structure as Iron Concentrate: strong ACF persistence, sharp PACF cutoff after lag 2.
# Lag 2 is the viable lagged feature (lag 1 unsafe — production latency); lags 3+ are not
# independent signal.

# %% [markdown]
# ## ACF and PACF — `Starch Flow` and `Amina Flow`

# %%
for name, series in [('Starch Flow', starch_hourly), ('Amina Flow', amina_hourly)]:
    fig, axes = plt.subplots(2, 1, figsize=(13, 7))
    plot_acf( series.dropna(), lags=48, ax=axes[0], alpha=0.05)
    plot_pacf(series.dropna(), lags=48, ax=axes[1], alpha=0.05)
    axes[0].set_title(f'ACF — {name} (hourly, lags 0–48 h)')
    axes[1].set_title(f'PACF — {name} (hourly, lags 0–48 h)')
    axes[1].set_xlabel('Lag (hours)')
    plt.tight_layout()
    plt.show()

# %% [markdown]
# Both series: ACF decays slowly, PACF dominant spike at lag 1 (~0.75), lag 2 borderline.
# Non-stationarity makes longer-lag estimates unreliable. **Decision: t−1 only for both.**


# %%
# --- Lag sweep: sensor vs target ---
# r(sensor[t-k], target[t]) for k = -6 to +6
# Under retroactive alignment (target[t] ↔ sensors[t]), the 2h lab reporting
# delay is absorbed into the dataset — so for a truly causal sensor the
# expected peak is k=0 (contemporaneous), possibly k=+1 from plant residence
# time. Red bar marks k=0 as the contemporaneous baseline. A peak on the
# negative-k side = operator response (sensor adjusted in reaction to silica).

lags = range(-6, 7)
sensors = {
    'Starch Flow':     starch_hourly,
    'Amina Flow':      amina_hourly,
    'Ore Pulp pH':       ph_hourly,
    'Ore Pulp Density':  hourly_density,
    'Ore Pulp Flow':     ore_pulp_hourly,
    'Air Flow (mean)':   air_mean_hourly,
    'Column Level (mean)': level_mean_hourly,
}

n = len(sensors)
ncols = 3
nrows = int(np.ceil(n / ncols))
fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4.5 * nrows))
axes = axes.flatten()

for ax, (name, sensor) in zip(axes, sensors.items()):
    aligned = pd.concat(
        [sensor.rename('sensor'), target.rename('target')], axis=1
    ).dropna()
    corrs = [aligned['sensor'].shift(k).corr(aligned['target']) for k in lags]

    bars = ax.bar(list(lags), corrs, color='steelblue', edgecolor='white', alpha=0.8)
    bars[list(lags).index(0)].set_color('crimson')
    ax.axhline(0, color='black', lw=0.8)
    ax.set_xlabel('Lag k  (sensor[t−k] vs target[t])\nPositive = sensor leads target')
    ax.set_ylabel('Pearson r')
    ax.set_title(f'{name}\nvs % Silica Concentrate\n(red = k=0, contemporaneous baseline)')
    ax.set_xticks(list(lags))

# hide unused axes
for ax in axes[n:]:
    ax.axis('off')

plt.suptitle(
    'Lag sweep — sensor vs target (k=0 = contemporaneous under retroactive alignment)',
    fontsize=12, y=1.01
)
plt.tight_layout()
plt.show()

# %%
# --- Lag sweep: does the operator respond to feed quality? ---
# r(silica_feed[t-k], control[t]) for k = -4 to +6
# If operators react to feed quality:
#   → feed at t-k (k > 0) should predict control[t]
#   → expected peak at k ≈ +2 or later (feed is also a lab measurement with ~1h40m latency,
#     so it takes ~2h before an operator can even see it and act)
# Peak at k ≤ 0 = no operator response (feed can't cause a control change before it's reported).

lags = range(-6, 7)
controls = {
    'Starch Flow':         starch_hourly,
    'Amina Flow':           amina_hourly,
    'Ore Pulp pH':          ph_hourly,
    'Ore Pulp Density':     hourly_density,
    'Ore Pulp Flow':        ore_pulp_hourly,
    'Air Flow (mean)':      air_mean_hourly,
    'Column Level (mean)':  level_mean_hourly,
}

n = len(controls)
ncols = 3
nrows = int(np.ceil(n / ncols))
fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4.5 * nrows))
axes = axes.flatten()

for ax, (name, control) in zip(axes, controls.items()):
    aligned = pd.concat(
        [silica_feed.rename('feed'), control.rename('control')], axis=1
    ).dropna()
    corrs = [aligned['feed'].shift(k).corr(aligned['control']) for k in lags]

    bars = ax.bar(list(lags), corrs, color='seagreen', edgecolor='white', alpha=0.8)
    bars[list(lags).index(2)].set_color('crimson')
    ax.axhline(0, color='black', lw=0.8)
    ax.set_xlabel('Lag k  (feed[t−k] vs control[t])\nPositive k = feed leads control (response direction)')
    ax.set_ylabel('Pearson r')
    ax.set_title(f'Silica Feed → {name}\n(red = k=2, earliest physical response)')
    ax.set_xticks(list(lags))

for ax in axes[n:]:
    ax.axis('off')

plt.suptitle(
    'Do operators respond to feed quality? Lag sweep of silica feed vs each control variable',
    fontsize=12, y=1.01
)
plt.tight_layout()
plt.show()
# %% [markdown]
# ### Lag-sweep findings
#
# I ran this after completing the modelling phase to confirm the alignment assumption.
# Positive k = the shifted variable leads the target (causal direction); negative k = it
# lags (operator response direction).
#
# | Variable | Peak | Reading |
# |---|---|---|
# | Starch, Amina, Level (mean) | negative k | Operators adjusting in response to silica, not driving it |
# | pH, Air Flow (mean) | flat across all k (≈ −0.16) | Contemporaneous regime signal; consistent with retroactive alignment |
# | Ore Pulp Density | mild k=+2 (r ≈ 0.06) | Small positive lead; too weak to rely on |
# | Ore Pulp Flow | ~0 everywhere | No signal |
#
# No sensor shows a strong positive-k peak. The flatness of pH and Air Flow is itself
# evidence the dataset is retroactively aligned — an unabsorbed 2h offset would produce a
# hump at k=+2, which is absent everywhere. The only asymmetric peaks are on the negative-k
# side (amina, starch, level): operator responses to silica, not causal drivers.
#
# I kept t−1 lags for starch and amina for regime/persistence, not as causal leads.
# This confirmed the modelling insight: the dominant signal is autoregressive
# (target_t2), not a hidden multi-hour leading-indicator problem.

# %% [markdown]
# ---
# # Phase 6 — Multivariate Analysis
# Pearson correlation matrix and Mutual Information matrix across all hourly-mean
# features. Identifies redundant pairs and confounding relationships before
# feature engineering.

# %% [markdown]
# ---
# ## Correlation matrix — all variables (hourly mean)
# Pearson r between every pair of variables at hourly resolution.
# Useful for spotting redundant features and unexpected associations before feature engineering.
# Note: r only captures linear relationships — variables with near-zero r may still carry
# non-linear signal (as seen with Level columns).

# %%
feature_cols = [
    '% Silica Feed',
    'Starch Flow', 'Amina Flow', 'Ore Pulp Flow', 'Ore Pulp pH', 'Ore Pulp Density',
] + air_cols + level_cols + ['% Iron Concentrate', '% Silica Concentrate']

hourly_all = df[feature_cols].resample('h').mean()

fig, ax = plt.subplots(figsize=(18, 15))
sns.heatmap(
    hourly_all.corr(),
    annot=True, fmt='.2f', cmap='coolwarm',
    center=0, vmin=-1, vmax=1,
    ax=ax, square=True, annot_kws={'size': 7}
)
ax.set_title('Pearson correlation matrix — all variables (hourly mean)', fontsize=13)
plt.tight_layout()
plt.show()
# %%
std_all = df[feature_cols].resample('h').std()
med_all = df[feature_cols].resample('h').median()
# %%
fig, ax = plt.subplots(figsize=(18, 15))
sns.heatmap(
    std_all.corr(),
    annot=True, fmt='.2f', cmap='coolwarm',
    center=0, vmin=-1, vmax=1,
    ax=ax, square=True, annot_kws={'size': 7}
)
ax.set_title('Pearson correlation matrix — all variables (hourly std)', fontsize=13)
plt.tight_layout()
plt.show()
# %%
fig, ax = plt.subplots(figsize=(18, 15))
sns.heatmap(
    med_all.corr(),
    annot=True, fmt='.2f', cmap='coolwarm',
    center=0, vmin=-1, vmax=1,
    ax=ax, square=True, annot_kws={'size': 7}
)
ax.set_title('Pearson correlation matrix — all variables (hourly median)', fontsize=13)
plt.tight_layout()
plt.show()
# %% [markdown]
# ## Mutual Information matrix
# MI captures any type of dependency (linear, monotonic, or arbitrary non-linear).
# No sign, no fixed upper bound — read as intensity only. Diagonal (self-MI) is masked.

# %%
def plot_mi_matrix(source_df, agg='mean', freq='h', label=None):
    """
    Compute and plot a Mutual Information matrix.

    Parameters
    ----------
    source_df : DataFrame
        Raw (20s) or already-resampled DataFrame. If the index is not a
        DatetimIndex, resampling is skipped and the frame is used as-is.
    agg : {'mean', 'median', 'std'}
        Aggregation to apply when resampling.
    freq : str
        Pandas offset alias for resampling (e.g. 'h', '30min', 'D').
        Ignored if source_df is not time-indexed.
    label : str or None
        Override for the plot subtitle. Defaults to "<freq> <agg>".
    """
    if isinstance(source_df.index, pd.DatetimeIndex):
        data = getattr(source_df.resample(freq), agg)().dropna()
    else:
        data = source_df.dropna()

    subtitle = label or f'{freq} {agg}'
    cols = data.columns.tolist()
    n = len(cols)
    mi_matrix = np.zeros((n, n))

    for i, col_i in enumerate(cols):
        mi_vals = mutual_info_regression(data[cols], data[col_i], random_state=42)
        mi_matrix[i, :] = mi_vals

    mi_df = pd.DataFrame(mi_matrix, index=cols, columns=cols)
    np.fill_diagonal(mi_df.values, np.nan)

    fig, ax = plt.subplots(figsize=(18, 15))
    sns.heatmap(
        mi_df,
        annot=True, fmt='.2f', cmap='Oranges',
        ax=ax, square=True, annot_kws={'size': 7}
    )
    ax.set_title(f'Mutual Information matrix — all variables ({subtitle})', fontsize=13)
    plt.tight_layout()
    plt.show()
    return mi_df


plot_mi_matrix(df[feature_cols], agg='mean',   freq='h')
plot_mi_matrix(df[feature_cols], agg='median', freq='h')
plot_mi_matrix(df[feature_cols], agg='std',    freq='h')

# %%
# ── Air flow vs Level grouped means/std — linear + non-linear association ─────────

# Align to common index (drop NaN from resampling gaps)
_tmp = pd.concat([air_mean_hourly, level_mean_hourly], axis=1).dropna()
_tmp.columns = ['air_mean', 'level_mean']

pearson_r = _tmp['air_mean'].corr(_tmp['level_mean'])
spearman_r, spearman_p = spearmanr(_tmp['air_mean'], _tmp['level_mean'])
mi = mutual_info_regression(
    _tmp[['air_mean']], _tmp['level_mean'], discrete_features=False, random_state=42
)[0]

print("Corr between air mean and level mean (hourly):")
print(f"Pearson r  : {pearson_r:+.3f}")
print(f"Spearman r : {spearman_r:+.3f}  (p={spearman_p:.3e})")
print(f"MI         : {mi:.3f}")

print("Corr between air mean and target(hourly):")
print(mi_vs_target(air_mean_hourly, target, 'Air Flow mean'))
print("Corr between level mean and target(hourly):")
print(mi_vs_target(level_mean_hourly, target, 'Level Flow mean'))

air_std_hourly   = df[air_cols].resample('1h').std().mean(axis=1)
level_std_hourly = df[level_cols].resample('1h').std().mean(axis=1)

_tmp_std = pd.concat([air_std_hourly, level_std_hourly], axis=1).dropna()
_tmp_std.columns = ['air_std', 'level_std']

pearson_r  = _tmp_std['air_std'].corr(_tmp_std['level_std'])
spearman_r, spearman_p = spearmanr(_tmp_std['air_std'], _tmp_std['level_std'])
mi = mutual_info_regression(
    _tmp_std[['air_std']], _tmp_std['level_std'], discrete_features=False, random_state=42
)[0]
print()
print("Corr between air std and level std(hourly):  intra-hour variability per column, then averaged")
print(f"Pearson r  : {pearson_r:+.3f}")
print(f"Spearman r : {spearman_r:+.3f}  (p={spearman_p:.3e})")
print(f"MI         : {mi:.3f}")

print("Corr between level std and target(hourly):")
print(mi_vs_target(air_std_hourly, target, 'Air Flow std'))
print("Corr between level std and target(hourly):")
print(mi_vs_target(level_std_hourly, target, 'Level Flow std'))

print(mi_vs_target(air_mean_hourly, silica_feed, 'Air Flow mean')) #Pearson r   : +0.107 ; MI : 1.2885
print(mi_vs_target(level_mean_hourly, silica_feed, 'Air Flow mean')) #Pearson r   : -0.05 ; MI : 0.9758

# %% [markdown]
# **Correlation matrix — findings**
#
# Pearson heatmap (control variables only):
# - All control variables have near-zero r vs target — consistent with individual EDA.
# - Amina Flow vs Ore Pulp Density: r = 0.66 — strongest inter-feature association; both
#   likely respond to the same operational regime (ore batch changes).
# - Spearman was also run; results nearly identical — no non-linear monotonic structure missed.
#
# Mutual Information matrix (all 22 variables):
# - Target vs control variables: MI ≤ 0.09 — no hidden non-linear signal beyond what individual
#   EDA found.
# - Target vs % Iron Concentrate: MI = 0.81 — confirms individual EDA.
# - Target vs % Silica Feed: MI = 0.40 (vs Pearson 0.07) — regime structure carries non-linear
#   signal invisible to linear models; reinforces treating it as a regime indicator.
# - % Silica Feed vs flotation columns: MI 0.46–0.89 — when ore batch changes, operators adjust
#   flotation setpoints. Confounding relationship to keep in mind during feature engineering.


# %% [markdown]
# ---
# # Phase 7 — Structural Break Analysis
# CUSUM plots + HAC-corrected dummy regressions (Newey-West SEs, Bonferroni α=0.00625)
# to formally test the regime boundaries identified visually. Defines the 6 regimes
# used throughout the project.

# %%
# ── Structural break analysis ─────────────────────────────────────────────────

air = air_cols
lvl = level_cols

# local aliases for structural break analysis — all derived from global series
density_h     = hourly_density
silica_feed_h = silica_feed
iron_conc_h   = iron_conc_hourly
iron_feed_h   = iron_feed
starch_h      = starch_hourly
amina_h       = amina_hourly
flow_h        = ore_pulp_hourly
ph_h          = ph_hourly
# %%
# possible break dates to mark on every panel
POSSIBLE_BREAKS = {
    '2017-03-16': 'shutdown start',
    '2017-03-29': 'shutdown end',
    '2017-05-04': 'Starch break',
    '2017-05-13': 'feed change 1',
    '2017-06-09': 'Amina break',
    '2017-06-17': 'feed change 2',
    '2017-07-31': 'Flow break',
    '2017-08-23': 'pH break',
}

# %%
# ── CUSUM grid — all non-flotation variables on a shared time axis ─────────────

def plot_cusum_grid(series_list, break_dates_dict=None):
    """
    Plot CUSUM of each series in series_list on a shared x-axis.

    Parameters
    ----------
    series_list      : list of (series_hourly, name, units) tuples
    break_dates_dict : dict of {date_str: label} to mark on every panel
    """
    n = len(series_list)
    fig, axes = plt.subplots(n, 1, figsize=(18, 2.5 * n), sharex=True)
    if n == 1:
        axes = [axes]

    colors = itertools.cycle(plt.cm.tab10.colors)

    for ax, (s_raw, name, units), color in zip(axes, series_list, colors):
        s     = s_raw.dropna()
        cusum = (s - s.mean()).cumsum()

        ax.plot(cusum.index, cusum.values, lw=1.0, color=color)
        ax.axhline(0, color='black', lw=0.6, ls='--')
        ax.set_ylabel(name, fontsize=8, labelpad=4)
        ax.tick_params(axis='y', labelsize=7)

        # Mark known breaks
        if break_dates_dict:
            for bd_str, label in break_dates_dict.items():
                bd_ts = pd.Timestamp(bd_str)
                ax.axvline(bd_ts, color='crimson', lw=1.2, ls='--', alpha=0.7)
                # Label only on the top panel to avoid clutter
                if ax is axes[0]:
                    ax.text(bd_ts, ax.get_ylim()[1], f' {label}',
                            color='crimson', fontsize=12, va='top', rotation=90)

    axes[-1].set_xlabel('Date')
    plt.suptitle('CUSUM — all non-flotation variables (shared time axis)', fontsize=13, y=1.01)
    plt.tight_layout()
    plt.show()

# %%
series_list = [
    (target,        '% Silica Conc',  '%'),
    #(iron_conc_h,   '% Iron Conc',    '%'),
    (silica_feed_flagged, '% Silica Feed',  '%'),
    #(iron_feed_h,   '% Iron Feed',    '%'), # iron feed/conc mirror silica, so for simplicity I have excluded them
    (starch_h,      'Starch Flow',    'm³/h'),
    (amina_h,       'Amina Flow',     'm³/h'),
    (flow_h,        'Ore Pulp Flow',  't/h'),
    (ph_h,          'Ore Pulp pH',    ''),
    (density_h,     'Ore Pulp Dens.', 'kg/cm³'),
    (group_mean_hourly(air),             'Air All (1–7)',     'Nm³/h'),
    (group_mean_hourly(air_cols[:3]),   'Air Rough. (1–3)', 'Nm³/h'),
    (group_mean_hourly(air_cols[3:]),   'Air Clean. (4–7)', 'Nm³/h'),
    (group_mean_hourly(lvl),              'Level All (1–7)',    'mm'),
    (group_mean_hourly(level_cols[:3]),  'Level Rough. (1–3)', 'mm'),
    (group_mean_hourly(level_cols[3:]),  'Level Clean. (4–7)', 'mm'),
]

plot_cusum_grid(series_list, break_dates_dict=POSSIBLE_BREAKS)


# %%
# ── Structural break test — HAC-corrected dummy regression ───────────────────
#
# Why not raw Chow F:
#   All series here have autocorrelated errors (PACF lag-1 ~0.75). The Chow
#   F-test assumes i.i.d. errors, so its p-value is spuriously small at large n
#   (effective df << n-2). We replace it with a dummy variable regression that
#   uses Newey-West (HAC) standard errors, which correct for both autocorrelation
#   and heteroscedasticity without assuming a specific error model.
#
# Model: y_t = β₀ + β₁·D_t + ε_t,  D_t = 1 if t >= break_date, else 0
#   β₁ = estimated mean shift; test H0: β₁ = 0 via HAC t-test.
#
# Levene's test (variance break) is kept as a directional signal.
#   Limitation: Levene also assumes i.i.d. — its p-value should not be read as
#   a formal significance level here, only as supporting evidence alongside Δ std.
#
# Multiple testing: 8 pairs tested → Bonferroni threshold = 0.05/8 = 0.00625.
#   The break dates were pre-specified from CUSUM + domain knowledge (not
#   selected by minimising p), so inflation is lower than pure data dredging,
#   but the correction is still applied.

N_TESTS    = 8
BONF_ALPHA = 0.05 / N_TESTS   # 0.00625

def break_test_hac(series_hourly, break_date, name, min_n=50):
    """
    HAC-corrected mean-break test at a single candidate date.

    Returns a dict of results, or None if a segment is too short.
    """
    s  = series_hourly.dropna()
    bd = pd.Timestamp(break_date)

    seg1 = s[s.index <  bd]
    seg2 = s[s.index >= bd]

    if len(seg1) < min_n or len(seg2) < min_n:
        print(f"  {name} @ {break_date}: too few obs (n1={len(seg1)}, n2={len(seg2)})")
        return None

    n = len(seg1) + len(seg2)

    # Newey-West lag: standard rule of thumb (Newey & West 1994)
    nw_lags = int(np.floor(4 * (n / 100) ** 0.25))

    # Dummy variable regression with HAC standard errors
    D   = (s.index >= bd).astype(float)
    X   = sm.add_constant(D)
    res = sm.OLS(s.values, X).fit(
        cov_type='HAC',
        cov_kwds={'maxlags': nw_lags, 'use_correction': True}
    )
    beta1  = res.params[1]        # estimated mean shift
    t_stat = res.tvalues[1]
    t_p    = res.pvalues[1]

    # Variance break — Levene (directional signal only, not HAC-corrected)
    lev_stat, lev_p = scipy_stats.levene(seg1.values, seg2.values, center='median')
    delta_std = seg2.std() - seg1.std()

    sig_mean = t_p   < BONF_ALPHA
    sig_var  = lev_p < 0.05        # no Bonferroni here — Levene is supporting evidence only

    print(f"{'='*65}")
    print(f"  {name}  |  break at {break_date}  (HAC lags={nw_lags}, Bonf. α={BONF_ALPHA:.4f})")
    print(f"  Before : n={len(seg1):,}  mean={seg1.mean():.3f}  std={seg1.std():.3f}")
    print(f"  After  : n={len(seg2):,}  mean={seg2.mean():.3f}  std={seg2.std():.3f}")
    print(f"  Δ mean = {beta1:+.3f}  |  Δ std = {delta_std:+.3f}")
    print(f"  Mean break (HAC t) : t={t_stat:+.2f}  p={t_p:.2e}  {'*** sig (Bonf.)' if sig_mean else '(not sig at Bonf. threshold)'}")
    print(f"  Var  break (Levene): F={lev_stat:.2f}   p={lev_p:.2e}  {'*** sig' if sig_var else '(not sig)'}  [directional — not HAC-corrected]")
    print()

    return dict(name=name, break_date=break_date,
                n1=len(seg1), n2=len(seg2),
                mean_1=seg1.mean(), mean_2=seg2.mean(), delta_mean=float(beta1),
                std_1=seg1.std(),   std_2=seg2.std(),   delta_std=delta_std,
                hac_t=t_stat, hac_p=t_p, sig_mean=sig_mean,
                levene_f=lev_stat, levene_p=lev_p, sig_var=sig_var)

# %%
# Apply to specific (variable, candidate date) pairs — chosen from CUSUM evidence

test_pairs = [
    (target,        '% Silica Conc',  '2017-05-10'),  
    (silica_feed_h, '% Silica Feed',  '2017-05-13'),   # feed change 1
    (silica_feed_h, '% Silica Feed',  '2017-06-17'),   # feed change 2
    (starch_h,      'Starch Flow',    '2017-05-04'),   # clearest CUSUM break
    (amina_h,       'Amina Flow',     '2017-06-09'),   # candidate — CUSUM showed no obvious kink
    (flow_h,        'Ore Pulp Flow',  '2017-07-31'),   # second clearest CUSUM break
    (ph_h,          'Ore Pulp pH',    '2017-08-23'),   # confirmed CUSUM inflection
    (density_h,     'Ore Pulp Dens.', '2017-05-04'),   # most ambiguous
]

print(f"Bonferroni threshold: α = {BONF_ALPHA:.4f}  ({N_TESTS} tests)\n")
chow_results = [break_test_hac(s, bd, name) for s, name, bd in test_pairs]
# %%
plot_distribution_per_regime(target, "% Silica Concentrate", "%")
plot_distribution_per_regime(silica_feed_flagged, "% Silica Feed", "%")
plot_distribution_per_regime(starch, "starch flow", "m³/h")
plot_distribution_per_regime(amina, "amina flow", "m³/h")
plot_distribution_per_regime(ore_pulp, "ore pulp flow", "t/h")
plot_distribution_per_regime(ore_ph, "ore pH", "pH")
plot_distribution_per_regime(ore_density, "ore density", "kg/cm³")
plot_distribution_per_regime(group_mean_hourly(air_cols), "air_cols", "Nm3/h" )
plot_distribution_per_regime(group_mean_hourly(level_cols), "level_cols", "mm")




# %% [markdown]
# ---
# # Phase 8 — Multivariate Outlier Detection
# Three-layer pipeline: per-regime MAD flagging on hourly sensor panel,
# with ±24 h boundary buffer and coherence scoring. Produces `outlier_df` with
# `outlier_class` and `n_flags` columns retained as candidate features.

# %%
# ══════════════════════════════════════════════════════════════════════════════
# MULTIVARIATE OUTLIER DETECTION — hourly resolution, per-regime MAD + coherence
# ══════════════════════════════════════════════════════════════════════════════
#
# Design
# ------
# Layer 1  — Boundary buffer: rows within ±24h of any regime boundary are
#             excluded from MAD computation and classification (boundary_zone).
# Layer 2  — Per-regime MAD flagging: for each sensor column, flag rows outside
#             [median - k×MAD, median + k×MAD] computed within that regime on
#             non-boundary rows.
#
#             MAD (Median Absolute Deviation) = median(|x − median(x)|)
#
#             Why MAD instead of IQR:
#             IQR measures spread between Q1 and Q3. For a bimodal variable
#             those quartiles land on opposite modes, inflating the spread
#             estimate and producing fences that are too wide. MAD anchors on
#             the median (which sits on the dominant mode) and measures typical
#             deviation from it — a value in the sparse gap between two modes
#             will have a large deviation from the median and get flagged.
#
#             k=3 is the starting point. MAD ≤ IQR/2 for most distributions,
#             so k=3 on MAD is more conservative than k=3 on IQR (flags less).
#             Tighten k if too few flags are produced after inspection.
#
#             Limitation: if two modes are equally populated, the median can
#             sit between them and MAD degrades similarly to IQR. Check this
#             for Level (R1) and Air Flow (R1–R3) after running.
#
# Layer 3  — Coherence score: n_flags = number of sensor columns flagged
#             simultaneously. Higher count → more consistent with a real process
#             event; single flag → sensor glitch candidate.
# ### Outlier Classification Labels

# | Label | n_flags | Meaning |
# |-------|---------|---------|
# | `boundary_zone` | — | Within ±24h of a regime transition. MAD bounds not applied. |
# | `normal` | 0 | No variables flagged. |
# | `sensor_glitch` | 1 | Single variable outside MAD bounds. Likely noise or brief sensor artefact. |
# | `ambiguous` | 2 | Two independent variables co-flagged. Inconclusive — may or may not be a real event. |
# | `process_event` | ≥ 3 | Three or more independent variables co-flagged simultaneously. Real process disturbance. |

# **Coherence rules:**
# - `silica_conc` + `iron_conc` count as **1** (co-measured in the same lab batch — not independent).
# - `ore_flow` and `density` excluded from the count (MAD artefacts, not real process signals).

# Sensor columns used (all independent after grouping)
# ─────────────────────────────────────────────────────
#   starch_hourly, amina_hourly, ore_pulp_hourly, ph_hourly, hourly_density,
#   air_mean_hourly  (mean of all 7 air flow cols),
#   level_mean_hourly (mean of all 7 level cols)
#
# Air flow and level are each collapsed to a single mean — this eliminates the
# correlated-column inflation problem (air cols 1–3 r>0.9, cols 4–6 r>0.85)
# that would otherwise cause one group-level event to count as 3–6 flags.
#
# Lab columns — partial inclusion:
#   % Iron Feed, % Silica Feed: excluded (frozen-period handling already done)
#   % Silica Concentrate (target) + % Iron Concentrate: included as a "lab group"
#     - Both scanned individually for MAD flags
#     - Contribute only 1 to n_flags between them (one lab batch = one signal)
#     - lab_mismatch = True when exactly one of the two is flagged: a silica
#       spike with no corresponding iron drop (or vice versa) suggests a bad
#       lab reading, not a real process event. Physics predicts they move
#       inversely (r = -0.801); a mismatch violates that expectation.
#
# Known limitations
# -----------------
# 1. MAD anchors on the dominant mode. For equally-weighted bimodal variables
#    (Level R1, Air Flow R1–R3) it may still underperform. Inspect flag plots.
# 2. Coherence threshold (n_flags >= 3 = process event) is heuristic.
# 3. Boundary buffer (±24h × 5 boundaries ≈ 240h) removes ~10 days from
#    MAD estimation; shorter regimes are most affected.
# 4. No temporal structure — consecutive flagged rows treated independently;
#    slow drifts will not be caught.

# ── Step 1: Build sensor panel + boundary mask ────────────────────────────────

air_mean_hourly   = df[air_cols].resample('1H').mean().mean(axis=1)
level_mean_hourly = df[level_cols].resample('1H').mean().mean(axis=1)

sensor_panel = pd.DataFrame({
    'starch':      starch_hourly,
    'amina':       amina_hourly,
    'ore_flow':    ore_pulp_hourly,
    'ore_ph':      ph_hourly,
    'density':     hourly_density,
    'air_mean':    air_mean_hourly,
    'level_mean':  level_mean_hourly,
    'silica_conc': target,
    'iron_conc':   iron_conc_hourly,
})

BOUNDARY_TIMESTAMPS = [
    pd.Timestamp('2017-03-29 12:00:00'),
    pd.Timestamp('2017-05-10 00:00:00'),
    pd.Timestamp('2017-06-17 00:00:00'),
    pd.Timestamp('2017-07-31 00:00:00'),
    pd.Timestamp('2017-08-23 00:00:00'),
]
BUFFER = pd.Timedelta('24h')

boundary_zone = pd.Series(False, index=sensor_panel.index)
for bt in BOUNDARY_TIMESTAMPS:
    boundary_zone |= (sensor_panel.index >= bt - BUFFER) & \
                     (sensor_panel.index <= bt + BUFFER)

n_boundary = boundary_zone.sum()
n_total    = len(sensor_panel)
print(f"Total hourly rows : {n_total}")
print(f"Boundary-zone rows: {n_boundary}  ({100*n_boundary/n_total:.1f}% of total)")
print(f"Rows available for MAD computation: {(~boundary_zone).sum()}")

# %%
# ── Step 2: Per-regime MAD bounds ─────────────────────────────────────────────

MAD_MULTIPLIER = 4.5

REGIME_SPANS = [
    ('0', '2017-03-10', '2017-03-16'),
    ('1', '2017-03-29', '2017-05-10'),
    ('2', '2017-05-10', '2017-06-17'),
    ('3', '2017-06-17', '2017-07-31'),
    ('4', '2017-07-31', '2017-08-23'),
    ('5', '2017-08-23', '2017-10-01'),
]

regime_lbl_panel = pd.Series('none', index=sensor_panel.index)
for lbl, start, end in REGIME_SPANS:
    mask = (sensor_panel.index >= start) & (sensor_panel.index < end)
    regime_lbl_panel[mask] = lbl

bounds_records = []
for col in sensor_panel.columns:
    for lbl, start, end in REGIME_SPANS:
        mask = (regime_lbl_panel == lbl) & (~boundary_zone)
        seg  = sensor_panel.loc[mask, col].dropna()
        if len(seg) < 10:
            continue
        med = seg.median()
        mad = (seg - med).abs().median()
        bounds_records.append({
            'variable':     col,
            'regime':       lbl,
            'median':       round(med, 3),
            'MAD':          round(mad, 3),
            'lower_bound':  round(med - MAD_MULTIPLIER * mad, 3),
            'upper_bound':  round(med + MAD_MULTIPLIER * mad, 3),
            'n_rows_used':  len(seg),
        })

bounds_df = pd.DataFrame(bounds_records)
print(bounds_df.to_string(index=False))

# %%
# ── Step 3: Apply per-regime MAD flags ────────────────────────────────────────
# For each sensor column, flag rows outside the per-regime [median-k×MAD, median+k×MAD]
# bounds. Boundary-zone rows are always set to False (not assessed).

outlier_df = sensor_panel.copy()
outlier_df['regime']        = regime_lbl_panel
outlier_df['boundary_zone'] = boundary_zone

for col in sensor_panel.columns:
    flag_col = f'{col}_flag'
    outlier_df[flag_col] = False
    for lbl in outlier_df['regime'].unique():
        row = bounds_df[(bounds_df['variable'] == col) & (bounds_df['regime'] == lbl)]
        if row.empty:
            continue
        lb = row['lower_bound'].values[0]
        ub = row['upper_bound'].values[0]
        mask = (outlier_df['regime'] == lbl) & (~boundary_zone)
        outlier_df.loc[mask, flag_col] = (
            (outlier_df.loc[mask, col] < lb) | (outlier_df.loc[mask, col] > ub)
        )

flag_cols = [f'{c}_flag' for c in sensor_panel.columns]
for col in flag_cols:
    n = outlier_df[col].sum()
    print(f"{col:<22} flagged: {n:>5}  ({100*n/n_total:.2f}%)")

# %%
# ── Step 4: Coherence score + outlier classification ─────────────────────────
# ore_flow excluded from n_flags: its MAD is pathologically tight in regimes
# 0–3 (~0.5 t/h on a mean of 400 t/h), producing artefactual flags that
# would inflate coherence and make single-variable events look multi-variable.
#
# density excluded from n_flags: CV of only 4% produces a very small MAD,
# making the fence narrow enough to flag legitimate operating variation rather
# than genuine anomalies. Its floor clips at ~1.52 kg/cm³ are a known artefact
# (documented in EDA) and are averaged away at hourly resolution — not real
# process events. Density flags are retained in outlier_df for inspection but
# do not contribute to the coherence score.
#
# Lab group (silica_conc + iron_conc) contributes max 1 to n_flags.
# They are co-measured in the same lab batch — one batch failure is one event.
# lab_mismatch = True when exactly one of the two is flagged: expected inverse
# movement (r = -0.801) violated, suggesting a bad reading rather than a real
# process event.

COHERENCE_COLS = [c for c in sensor_panel.columns
                  if c not in ('ore_flow', 'density', 'silica_conc', 'iron_conc')]

outlier_df['n_flags'] = (
    outlier_df[[f'{c}_flag' for c in COHERENCE_COLS]].sum(axis=1)
    + (outlier_df['silica_conc_flag'] | outlier_df['iron_conc_flag']).astype(int)
)

outlier_df['lab_mismatch'] = (
    outlier_df['silica_conc_flag'] ^ outlier_df['iron_conc_flag']
)

def classify(row):
    if row['boundary_zone']:
        return 'boundary_zone'
    if row['n_flags'] == 0:
        return 'normal'
    if row['n_flags'] == 1:
        return 'sensor_glitch'
    if row['n_flags'] == 2:
        return 'ambiguous'
    return 'process_event'

outlier_df['outlier_class'] = outlier_df.apply(classify, axis=1)

print(outlier_df['outlier_class'].value_counts())
print(f"\nLab mismatches: {outlier_df['lab_mismatch'].sum()}")

# %%
# ── Ambiguous hours: which variable pairs co-flag? ───────────────────────────

ambiguous = outlier_df[outlier_df['outlier_class'] == 'ambiguous']

coherence_flag_cols = [f'{c}_flag' for c in COHERENCE_COLS] + \
                      ['silica_conc_flag', 'iron_conc_flag']

pair_counts = {}
for _, row in ambiguous.iterrows():
    active = [c for c in coherence_flag_cols if row[c]]
    # lab group: collapse silica_conc_flag + iron_conc_flag into one label
    active_clean = []
    lab_added = False
    for c in active:
        if c in ('silica_conc_flag', 'iron_conc_flag'):
            if not lab_added:
                active_clean.append('lab_group')
                lab_added = True
        else:
            active_clean.append(c.replace('_flag', ''))
    for a, b in combinations(sorted(active_clean), 2):
        pair = (a, b)
        pair_counts[pair] = pair_counts.get(pair, 0) + 1

print("Variable pairs in ambiguous hours:")
for pair, count in sorted(pair_counts.items(), key=lambda x: -x[1]):
    print(f"  {pair[0]:15} + {pair[1]:15} : {count}")

# %%
# ── Process event hours: which variable combinations co-flag? ────────────────
# For each process_event hour, list every active flag (collapsed to lab_group).
# Shows which combinations of ≥3 variables are driving the highest-severity class.

process_events = outlier_df[outlier_df['outlier_class'] == 'process_event']

combo_counts = {}
for _, row in process_events.iterrows():
    active = [c for c in coherence_flag_cols if row[c]]
    active_clean = []
    lab_added = False
    for c in active:
        if c in ('silica_conc_flag', 'iron_conc_flag'):
            if not lab_added:
                active_clean.append('lab_group')
                lab_added = True
        else:
            active_clean.append(c.replace('_flag', ''))
    combo = tuple(sorted(active_clean))
    combo_counts[combo] = combo_counts.get(combo, 0) + 1

print(f"Process event hours: {len(process_events)}")
print("\nVariable combinations (sorted by frequency):")
for combo, count in sorted(combo_counts.items(), key=lambda x: -x[1]):
    print(f"  {count:>3}x  {' + '.join(combo)}")

# %%
# ── Step 5: Summary statistics by regime ─────────────────────────────────────

classes = ['normal', 'sensor_glitch', 'ambiguous', 'process_event', 'boundary_zone']
regimes_ordered = ['0', '1', '2', '3', '4', '5', 'none']

rows = []
for regime in regimes_ordered:
    seg = outlier_df[outlier_df['regime'] == regime]
    if len(seg) == 0:
        continue
    row = {'regime': regime, 'total': len(seg)}
    for cls in classes:
        n = (seg['outlier_class'] == cls).sum()
        row[cls]          = n
        row[f'{cls}_%']   = round(100 * n / len(seg), 1)
    rows.append(row)

# totals row
total_row = {'regime': 'ALL', 'total': len(outlier_df)}
for cls in classes:
    n = (outlier_df['outlier_class'] == cls).sum()
    total_row[cls]        = n
    total_row[f'{cls}_%'] = round(100 * n / len(outlier_df), 1)
rows.append(total_row)

summary_df = pd.DataFrame(rows).set_index('regime')

# Print counts table
count_cols = ['total'] + classes
print("=== Counts ===")
print(summary_df[count_cols].to_string())

print("\n=== % of regime rows ===")
pct_cols = ['total'] + [f'{c}_%' for c in classes]
print(summary_df[pct_cols].to_string())

# %%
# ── Step 6: Per-variable flag rate table ─────────────────────────────────────
# For each sensor column: total flags, flag rate, and how those flags break
# down by outlier_class. High solo-flag rate (flags mostly in sensor_glitch)
# identifies columns where anomalies are likely single-variable artefacts.

all_flag_cols = [f'{c}_flag' for c in sensor_panel.columns]

per_var_rows = []
for flag_col in all_flag_cols:
    col_name = flag_col.replace('_flag', '')
    flagged  = outlier_df[outlier_df[flag_col]]
    n_total_flags = len(flagged)
    if n_total_flags == 0:
        per_var_rows.append({
            'variable': col_name, 'n_flags': 0, 'flag_rate_%': 0.0,
            'solo_(sensor_glitch)': 0, 'ambiguous': 0, 'process_event': 0,
        })
        continue
    solo  = (flagged['outlier_class'] == 'sensor_glitch').sum()
    ambig = (flagged['outlier_class'] == 'ambiguous').sum()
    proc  = (flagged['outlier_class'] == 'process_event').sum()
    per_var_rows.append({
        'variable':             col_name,
        'n_flags':              n_total_flags,
        'flag_rate_%':          round(100 * n_total_flags / n_total, 2),
        'solo_(sensor_glitch)': solo,
        'ambiguous':            ambig,
        'process_event':        proc,
    })

per_var_df = pd.DataFrame(per_var_rows).set_index('variable')
print(per_var_df.to_string())

# %%
# ── Step 7: Time series visualisation of process-relevant flagged variables ───
# Plotting the five variables that drive process_event and ambiguous hours:
#   air_mean, amina, level_mean, starch, silica_conc.
# density and ore_flow are excluded from coherence and do not appear in any
# meaningful flag combination — omitted here.
# Flagged points overlaid in red. Regime shading for context.

_STEP7_REGIME_COLORS = ['#fff3cd', '#d4edda', '#cce5ff', '#f8d7da', '#e2d9f3', '#d0e8e8']

PLOT_VARS = [
    ('air_mean',    'Air Flow Mean',         'Nm³/h'),
    ('amina',       'Amina Flow',            'm³/h'),
    ('level_mean',  'Column Level Mean',     'mm'),
    ('starch',      'Starch Flow',           'm³/h'),
    ('silica_conc', '% Silica Concentrate',  '%'),
]

for col, label, units in PLOT_VARS:
    series_h    = sensor_panel[col]   # already hourly — no resampling needed
    flagged_hrs = outlier_df.index[outlier_df[f'{col}_flag']]

    fig, ax = plt.subplots(figsize=(16, 4))

    for (lbl, start, end), color in zip(REGIME_SPANS, _STEP7_REGIME_COLORS):
        ax.axvspan(pd.Timestamp(start), pd.Timestamp(end),
                   color=color, alpha=0.6, zorder=0, label=f'Regime {lbl}')

    ax.plot(series_h.index, series_h.values,
            lw=0.6, color='steelblue', zorder=1, label=label)

    flagged_vals = sensor_panel.loc[sensor_panel.index.isin(flagged_hrs), col]
    ax.scatter(flagged_vals.index, flagged_vals.values,
               color='red', s=25, zorder=5,
               label=f'Flagged  n={len(flagged_vals)}')

    ax.set_ylabel(f'{label} ({units})')
    ax.set_title(f'Step 7 — {label}: flagged hours')
    ax.legend(fontsize=8, ncol=4)
    plt.tight_layout()
    plt.show()

# %% [markdown]
# ### Findings
#
# **Method:** Per-regime MAD flagging, k=4.5. `ore_flow` and `density` excluded
# from coherence (pathologically tight MAD → artefactual flags). Lab columns
# treated as one signal; `lab_mismatch` flagged when silica and iron diverge.
#
# **Results:**
# - **28 process_event hours (0.6%)** — two physically distinct patterns:
#   - Pattern A (19): `air_mean + amina + level_mean` core; lab_group present in
#     11 of these (disturbance reached the silica measurement). Highest-confidence
#     real process events.
#   - Pattern B (9): `air_mean + level_mean + starch` without amina. Depressant
#     + air + froth response; likely starch dosing intervention.
# - **942 sensor_glitch hours (21.3%)** — dominated by air_mean solo flags (601).
#   air_mean MAD fails in both directions for a setpoint variable: near-zero MAD
#   in stable regimes flags small deviations; inflated MAD in R1 ramp-up misses
#   genuine spikes. Solo air_mean flags are unreliable; do not affect process_event.
# - **119 ambiguous hours (2.7%)** — 63 are air_mean + lab_group; 15 amina + starch.
# - **176 lab mismatch flags** — MAD sensitivity asymmetry between silica_conc
#   (176 flags) and iron_conc (52 flags). Method artefact, not bad lab readings.
#
# **Regime breakdown:**
# - R2: 55% flagged — air transitioning 250→300 Nm³/h throughout; within-regime
#   bimodality inflates air_mean flags. Fewer usable normal hours than other regimes.
# - R3: 31% sensor_glitch — widest starch operating range (IQR 1,442 m³/h).
# - R4, R5: 15% and 3.5% — clean by comparison.
#
# **Variable flag character:**
# - `air_mean`: unreliable solo flags; meaningful only when co-flagging with
#   level_mean and amina (i.e. in process_event context).
# - `level_mean`: brief sharp spikes to 700+ mm across R2–R5. Most diagnostically
#   reliable variable — when it flags, a real froth interface excursion occurred.
# - `amina`: all flags at the low tail — genuine low-dosing events.
# - `silica_conc`: all 176 flags at high tail (3.5–5.5%), concentrated in R2–R3.
#   These are the worst quality output hours in the dataset.
#
# ### Decision
# **No rows removed.** Flagged hours are explainable by known single-variable
# behaviour or physically interpretable multi-variable co-occurrences. `outlier_df`
# with `outlier_class`, `n_flags`, and `lab_mismatch` columns retained as candidate
# feature sources for modelling.
#
# ### Modelling implications
# - `outlier_class` and `n_flags` are candidate features — process_event hours
#   may carry a distinct signal worth exposing to the model.
# - `silica_conc_flag` identifies the worst quality hours (3.5–5.5%). Use it to
#   stratify or weight model evaluation — getting these hours right matters most.
# - R2 has fewer usable normal hours due to air_mean inflation; consider this when
#   evaluating per-regime model performance.
# - The 11 Pattern A events where lab_group co-flags are the highest-priority hours
#   for error analysis after modelling — if the model misses these, it is missing
#   the largest real process disturbances in the dataset.


# %%
# %% [markdown]
# ---
# # Phase 9 — STL Decomposition
# Seasonal-Trend decomposition (LOESS) at daily (24 h) and weekly (168 h) periods.
# Confirms absence of calendar seasonality; residual ACFs show short-range AR memory
# is the dominant temporal structure.

# %% [markdown]
# ---
# ## STL Decomposition
#
# **Purpose:** Decompose each series into trend, seasonal, and residual components
# to formally check whether daily or weekly cyclical structure exists — and to
# quantify what fraction of variance is explained by each component.
# This directly addresses Hypothesis H1 (daily/shift-based seasonality) and the
# spec requirement to characterise trend and seasonality per variable.
#
# **Variables:** `% Silica Concentrate` (target), `Starch Flow`, `Amina Flow`,
# `Ore Pulp pH`. `% Silica Feed` excluded due to NaN windows from frozen sensor
# periods (STL requires a complete series).
#
# **Sample window:** From 2017-03-29 12:00 onward (post-shutdown restart only).
# The 13-day plant-downtime gap (Mar 16 → Mar 29) sits inside the series;
# STL has no mechanism for gaps and would silently interpolate across it,
# distorting trend and seasonal estimates near that window. The pre-shutdown
# period (regime 0, ~6 days) is too short to be useful regardless.
#
# **Periods tested:** 24 h (daily) and 168 h (weekly) for all variables.
#
# **Parameter decisions:**
# - `seasonal=7` — minimum allowed odd integer (statsmodels default). Allows
#   the seasonal component to evolve slowly over time. A larger value (e.g. 25)
#   would approximate a fixed/periodic seasonal but requires a newer statsmodels.
# - `trend`: auto-selected by statsmodels for period=24 (uses the standard
#   formula based on period and seasonal window). Explicitly set to `trend=241`
#   for period=168 — the auto value would be too tight (≈250), risking the trend
#   absorbing seasonal variation; 241 is odd and slightly narrower than 1.5×168,
#   giving the trend component room to breathe.
# - `robust=True` — LOESS fits down-weight large residuals. Reduces distortion
#   from regime step changes and sensor glitch hours.
# - **Additive model** (Y = Trend + Seasonal + Residual). Could argue for a
#   log transform on the target (heteroscedastic: April–May more volatile) but
#   raw is used first; if residuals show clear amplitude-level scaling, log will
#   be noted as a follow-up.
#
# **Limitations:**
# - **Regime step changes violate LOESS local-linearity**: LOESS produces
#   ringing artifacts around structural breaks (e.g., Starch May shift, pH
#   August shift). The trend component near those dates should be interpreted
#   cautiously.
# - **Additive assumption strained for target**: heteroscedasticity means
#   seasonal amplitude may scale with level in high-variance regimes.
# - **Residuals may retain autocorrelation**: if the decomposition is
#   incomplete, residuals will not be white noise. ACF of residuals checked
#   after decomposition.
# - **Weekly decomposition (period=168) uses ~21 full cycles** on the
#   post-gap series (~3,600 h / 168 ≈ 21). Seasonal estimate is reasonable
#   but not highly stable with so few cycles.

# %%
_STL_REGIME_COLORS = ['#fff3cd', '#d4edda', '#cce5ff', '#f8d7da', '#e2d9f3', '#d0e8e8']
_POST_GAP          = '2017-03-29 12:00'   # start of regime 1; regime 0 too short


def plot_stl(series, name, units, period, trend_window=None):
    """
    Fit STL on `series` (post-gap slice) for one period.
    Plots the 4-component decomposition with regime shading,
    prints variance shares, and shows ACF of residuals.

    Parameters
    ----------
    series       : pd.Series  hourly, DatetimeIndex
    name         : str        display label
    units        : str        y-axis units
    period       : int        24 (daily) or 168 (weekly)
    trend_window : int|None   passed to STL; auto if None
    """
    _END_DATE = '2017-09-09 23:59:40'
    s = series.loc[_POST_GAP:_END_DATE].dropna()

    stl = STL(s, period=period, seasonal=7,
              trend=trend_window, robust=True)
    res = stl.fit()

    # ── Variance shares ──────────────────────────────────────────────────────
    total_var    = s.var()
    trend_var    = res.trend.var()
    seasonal_var = res.seasonal.var()
    resid_var    = res.resid.var()
    print(f"\n{'─'*60}")
    print(f"STL  {name}  |  period={period}h")
    print(f"  Trend   : {trend_var/total_var*100:5.1f}% of total variance")
    print(f"  Seasonal: {seasonal_var/total_var*100:5.1f}%")
    print(f"  Residual: {resid_var/total_var*100:5.1f}%")

    # ── Decomposition plot ───────────────────────────────────────────────────
    component_labels = [
        (s,            f'{name} ({units})',    'steelblue'),
        (res.trend,    'Trend',                '#e07b39'),
        (res.seasonal, f'Seasonal (p={period}h)', '#4a8c4f'),
        (res.resid,    'Residual',             '#888888'),
    ]

    fig, axes = plt.subplots(4, 1, figsize=(16, 10), sharex=True)
    fig.suptitle(f'STL decomposition — {name}  |  period={period}h', fontsize=12)

    for ax, (comp, label, color) in zip(axes, component_labels):
        for (lbl, start, end), bg in zip(REGIME_SPANS, _STL_REGIME_COLORS):
            ax.axvspan(pd.Timestamp(start), pd.Timestamp(end),
                       color=bg, alpha=0.5, zorder=0)
        ax.plot(comp.index, comp.values, lw=0.6, color=color)
        ax.set_ylabel(label, fontsize=8)
        ax.yaxis.set_label_position('right')

    axes[-1].set_xlabel('Date')
    axes[-1].set_xlim(pd.Timestamp(_POST_GAP), pd.Timestamp(_END_DATE))
    plt.tight_layout()
    plt.show()

    # ── ACF of residuals ─────────────────────────────────────────────────────
    fig2, ax2 = plt.subplots(figsize=(10, 3))
    plot_acf(res.resid.dropna(), lags=48, ax=ax2, title=f'ACF of residuals — {name}  period={period}h')
    plt.tight_layout()
    plt.show()


# %%
_STL_VARS = [
    (target,         '% Silica Concentrate', '%'),
    (starch_hourly,  'Starch Flow',          'm³/h'),
    (amina_hourly,   'Amina Flow',           'm³/h'),
    (ph_hourly,      'Ore Pulp pH',          ''),
]

for _series, _name, _units in _STL_VARS:
    for _period, _trend in [(24, None), (168, 241)]:
        plot_stl(_series, _name, _units, period=_period, trend_window=_trend)
    seasonality_check(_series, _name, _units)
# %%
plot_stl(air_mean_hourly.loc[_POST_GAP:], "Air Flow Mean", "Nm³/h", period=24, trend_window=None)
plot_stl(air_mean_hourly.loc[_POST_GAP:], "Air Flow Mean", "Nm³/h", period=168, trend_window=241)
seasonality_check(air_mean_hourly.loc[_POST_GAP:], "Air Flow Mean", "Nm³/h")
plot_stl(level_mean_hourly.loc[_POST_GAP:], "Level Mean", "mm", period=24, trend_window=None)
plot_stl(level_mean_hourly.loc[_POST_GAP:], "Level Mean", "mm", period=168, trend_window=241)
seasonality_check(level_mean_hourly.loc[_POST_GAP:], "Level Mean", "mm")
# %% [markdown]
# ### STL — Summary
#
# **Seasonality:** Box plots (hour-of-day and day-of-week) show flat medians
# and fully overlapping IQRs for all variables tested. No meaningful daily or
# weekly cyclical pattern exists in the raw data. The seasonal variance shares
# reported by STL (12–27%) are likely partly artefacts of LOESS ringing around
# regime step changes — the smoother cannot cleanly separate a hard level shift
# from a periodic oscillation, inflating the seasonal component.
#
# **Trend components:** Confirm regime shifts for target and Starch (step-shaped).
# Air Flow trend is a pure setpoint step function (78% of variance at 24h) —
# no new information. Level trend shows genuine slow seasonal drift (~350→500mm
# through May–June), not a step — the only variable with a truly smooth trend.
#
# **Residual ACFs:** All variables show significant autocorrelation at lags 1–~10
# after decomposition. The dominant temporal structure is short-range AR memory
# (hour-to-hour persistence), not calendar-driven seasonality. Exception: Air
# Flow at period=168h shows residual ACF persisting to lag ~40 — an artefact of
# LOESS ringing around setpoint steps, not genuine AR structure.
# Level residual ACF is genuine: operators continuously adjust column levels,
# creating real hour-to-hour correlation.
#
# **Feature engineering implication:** `hour_of_day` and `day_of_week` are
# dropped from the candidate feature list. Lag features are where the
# exploitable temporal signal sits.

# %%

# %% [markdown]
# ---
# # Phase 10 — Feature Engineering
#
# **Goal:** Build the hourly feature matrix that will be fed to all models.
#
# **Scope:** Regime 1 onwards (`2017-03-29 12:00`). Regime 0 (6 days, pre-shutdown)
# is too short to use and shares no temporal overlap with the modelling window.
#
# **Index gaps handled:** Three known windows where lag features spanning the gap
# must be set to NaN — the March shutdown (absorbed by starting at R1), and the
# two historian freeze events (Jul 11 07–10, Jul 13 15–16).
#
# **Two flotation variants will be compared:**
# - v1 (explicit): collapsed air/level means + selected per-column stds
# - v2 (PCA): 6 principal components of the 14 original flotation columns
#   (90% variance, per Phase 5 PCA analysis)
#
# **Steps:**
# 1. Base hourly panel (this cell)
# 2. Lag features + gap masking
# 3. Regime one-hot encoding
# 4. Interaction terms
# 5. PCA flotation variant (v2)
# 6. Final train/test split

# %% ── Step 1: Base hourly panel ───────────────────────────────────────────────
# All features at their contemporary (t=0) values. Lags added in Step 2.

_P10_START = '2017-03-29 12:00'
_P10_END   = '2017-09-09 23:00'

# Known index gaps — rows immediately after each gap must have their lag
# features NaN'd (no valid t−1/t−2 exists across the discontinuity)
_GAP_HOURS = [
    pd.Timestamp('2017-07-11 07:00'), pd.Timestamp('2017-07-11 08:00'),
    pd.Timestamp('2017-07-11 09:00'), pd.Timestamp('2017-07-11 10:00'),
    pd.Timestamp('2017-07-13 15:00'), pd.Timestamp('2017-07-13 16:00'),
]

# ── New aggregations not yet in global series ─────────────────────────────────
# Col 04 and 05 air stds: within-hour variability (MI(std) > MI(mean) for these)
col04_air_std = df[air_cols[3]].resample('h').std()  # Flotation Column 04 Air Flow
col05_air_std = df[air_cols[4]].resample('h').std()  # Flotation Column 05 Air Flow

# Per-column level stds: within-hour variability informative across all 7 cols
level_stds = df[level_cols].resample('h').std()
level_stds.columns = [f'level_std_{c.split()[-2]}' for c in level_cols]  # e.g. level_std_01

# ── Assemble base panel ───────────────────────────────────────────────────────
feat = pd.DataFrame(index=target.loc[_P10_START:_P10_END].index)

# Lab columns — stored at t for now; will be shifted to t−2 in Step 2
feat['iron_conc']  = iron_conc_hourly   # strongest predictor; lag t−2 only (leakage risk)
feat['target_raw'] = target             # own lag; AR(2) structure confirmed

# Feed quality
feat['silica_feed'] = silica_feed_flagged   # NaN during frozen windows
feat['sf_frozen']   = frozen_flag           # binary: 1 = sensor failure

# Reagents (hourly mean; t−1 lag added in Step 2)
feat['starch'] = starch_hourly
feat['amina']  = amina_hourly

# Pulp control (hourly mean; no lag features per EDA)
feat['ore_flow'] = ore_pulp_hourly
feat['ph']       = ph_hourly
feat['density']  = hourly_density

# Flotation — v1 collapsed means + selected stds
feat['air_mean']      = air_mean_hourly
feat['level_mean']    = level_mean_hourly
feat['col04_air_std'] = col04_air_std
feat['col05_air_std'] = col05_air_std
feat = feat.join(level_stds)

# Anomaly features
feat['n_flags']          = outlier_df['n_flags']
feat['is_process_event'] = (outlier_df['outlier_class'] == 'process_event').astype(int)

print(f"Base panel: {feat.shape[0]} hours × {feat.shape[1]} columns")
print(f"Date range: {feat.index[0]}  →  {feat.index[-1]}")
print(f"\nMissing values (contemporary features):")
missing = feat.isnull().sum()
print(missing[missing > 0].to_string())

# %% ── Step 2: Lag features + gap masking ──────────────────────────────────────
# Positional .shift() does not know about real-time gaps in the index.
# After any discontinuity, shift(n) silently returns a value from the wrong hour.
# Fix: identify the first row(s) after each gap and NaN out the affected lags.

# ── Detect gap boundaries ─────────────────────────────────────────────────────
time_diff = pd.Series(feat.index, index=feat.index).diff()
gap_first_rows = time_diff[time_diff > pd.Timedelta('1h')].index   # first row after each gap

lag1_invalid = set(gap_first_rows)                  # shift(1) is wrong at these rows
lag2_invalid = set()
for t in gap_first_rows:
    pos = feat.index.get_loc(t)
    lag2_invalid.add(t)                             # wrong for shift(2) as well
    if pos + 1 < len(feat.index):
        lag2_invalid.add(feat.index[pos + 1])       # shift(2) also wrong one step further

print(f"Gap boundaries detected: {len(gap_first_rows)}")
for t in gap_first_rows:
    print(f"  gap at {t}  →  lag1 NaN'd: {sorted(lag1_invalid & {t})}"
          f"  lag2 NaN'd: {sorted(lag2_invalid & {t, feat.index[feat.index.get_loc(t)+1] if feat.index.get_loc(t)+1 < len(feat.index) else t})}")

# ── Create lag features ───────────────────────────────────────────────────────
# Lab lags: t−2 only (t−1 unsafe — 1h40min lab pipeline latency)
feat['iron_conc_t2'] = feat['iron_conc'].shift(2)
feat['target_t2']    = feat['target_raw'].shift(2)

# Sensor lags: t−1 (no lab pipeline latency; PACF confirms AR(1) sufficient)
feat['starch_lag1']  = feat['starch'].shift(1)
feat['amina_lag1']   = feat['amina'].shift(1)

# ── Apply gap masks ───────────────────────────────────────────────────────────
lag1_cols = ['starch_lag1', 'amina_lag1']
lag2_cols  = ['iron_conc_t2', 'target_t2']

feat.loc[feat.index.isin(lag1_invalid), lag1_cols] = np.nan
feat.loc[feat.index.isin(lag2_invalid), lag2_cols] = np.nan

# ── Drop contemporary lab columns (leakage at t) ─────────────────────────────
feat.drop(columns=['iron_conc', 'target_raw'], inplace=True)

print(f"\nAfter Step 2: {feat.shape[0]} hours × {feat.shape[1]} columns")
print(f"\nMissing values (lag features):")
lag_missing = feat[lag1_cols + lag2_cols].isnull().sum()
print(lag_missing.to_string())

# %% ── Step 3: Regime one-hot encoding + interaction terms ─────────────────────
# Regime one-hot (R1 as reference; 4 binary columns for R2–R5).
# Ridge regression benefits from a defined reference level — R1 chosen because
# it is the post-shutdown ramp-up period and the natural baseline.
#
# Interaction terms:
#   ph × starch, ph × amina  — R5 empirically shows same doses → worse outcomes
#                               at lower pH; these terms capture that dependency.
#   silica_feed × air_mean,
#   silica_feed × level_mean — MI matrix showed sf vs flotation cols MI 0.46–0.89;
#                               operators adjust setpoints when ore batch changes.

def _assign_regime(ts):
    """Return regime label (1–5) for a timestamp. 0 = pre-shutdown (excluded)."""
    for lbl, start, end in REGIME_SPANS:
        if pd.Timestamp(start) <= ts < pd.Timestamp(end):
            return int(lbl)
    return 0

regime_labels = feat.index.map(_assign_regime)

# One-hot: R1 is reference (dropped), dummies for R2–R5
for r in [2, 3, 4, 5]:
    feat[f'regime_{r}'] = (regime_labels == r).astype(int)

# Interaction terms
feat['ph_x_starch']  = feat['ph']          * feat['starch']
feat['ph_x_amina']   = feat['ph']          * feat['amina']
feat['sf_x_air']     = feat['silica_feed'] * feat['air_mean']    # NaN where sf frozen
feat['sf_x_level']   = feat['silica_feed'] * feat['level_mean']  # NaN where sf frozen

print(f"After Step 3: {feat.shape[0]} hours × {feat.shape[1]} columns")
print(f"\nRegime distribution:")
print(pd.Series(regime_labels, index=feat.index).value_counts().sort_index().to_string())
print(f"\nNew columns: {[c for c in feat.columns if c.startswith('regime_') or '_x_' in c]}")

# %% [markdown]
# ---
# ## Step 4 — Validation strategy
#
# **R5 hard holdout** (2017-08-23 → Sep end, ~432 h): sealed until final
# evaluation. R5 contains a pH structural break (−0.648 units) the model has
# never seen — it provides an honest out-of-distribution test.
#
# **Walk-forward expanding-window CV on R1–R4** — 4 folds:
#
# | Fold | Train | Validate |
# |------|-------|----------|
# | 1 | R1 | R2 first half |
# | 2 | R1 + R2 | R3 first half |
# | 3 | R1 + R2 + R3 | R4 first half |
# | 4 | R1 + R2 + R3 + R4 (75%) | R4 last 25% |
#
# Folds 1–3 test **out-of-regime** generalisation — each validation regime is
# entirely unseen during training. Fold 4 tests **within-regime** stability —
# the model has seen R4's flow-degradation context; this fold answers whether
# predictions remain consistent as the regime matures.
#
# Using only the first half of each regime as validation avoids the validation
# window overlapping with the regime data that subsequently enters training in
# later folds.
#
# **±24h boundary buffer** — rows within 24h of a structural regime break are
# excluded from scoring only (not from training). Applies to the 4 structural
# breaks (R1/R2, R2/R3, R3/R4, R4/R5), not to CV midpoints.
#
# **Metrics** reported per fold and per regime:
# RMSE (primary), MAE, R², exceedance recall (true > 3.5%), within ±0.5 pp.

# %% ── Step 4: Holdout + CV fold definitions ───────────────────────────────────
y = target.loc[_P10_START:_P10_END]

# ── Per-regime index arrays ───────────────────────────────────────────────────
_r = {}
for lbl, start, end in REGIME_SPANS:
    if lbl in ('1', '2', '3', '4', '5'):
        mask = (feat.index >= pd.Timestamp(start)) & (feat.index < pd.Timestamp(end))
        _r[lbl] = feat.index[mask]

# ── R5 hard holdout (sealed) ──────────────────────────────────────────────────
feat_holdout = feat.loc[_r['5']]
y_holdout    = y.loc[_r['5']]

# ── Structural break timestamps → boundary buffer ─────────────────────────────
_STRUCTURAL_BREAKS = [pd.Timestamp(end)
                      for lbl, _, end in REGIME_SPANS if lbl in ('1', '2', '3', '4')]

def _boundary_mask(index, breaks=_STRUCTURAL_BREAKS, hours=24):
    """Boolean array: True where index is within ±hours of a structural break."""
    delta = pd.Timedelta(hours=hours)
    arr = np.zeros(len(index), dtype=bool)
    for brk in breaks:
        arr |= (index >= brk - delta) & (index <= brk + delta)
    return arr

# ── CV fold boundary timestamps ───────────────────────────────────────────────
def _mid(idx):  return idx[len(idx) // 2]        # first ts of second half
def _q75(idx):  return idx[int(len(idx) * 0.75)] # first ts of last 25%

CV_FOLDS = [
    {'fold': 1,
     'train_end': _r['2'][0],
     'val_start': _r['2'][0],    'val_end': _mid(_r['2'])},
    {'fold': 2,
     'train_end': _r['3'][0],
     'val_start': _r['3'][0],    'val_end': _mid(_r['3'])},
    {'fold': 3,
     'train_end': _r['4'][0],
     'val_start': _r['4'][0],    'val_end': _mid(_r['4'])},
    {'fold': 4,
     'train_end': _q75(_r['4']),
     'val_start': _q75(_r['4']), 'val_end': pd.Timestamp('2017-08-23')},
]

# Build train/val index arrays; apply boundary buffer to val only
for fold in CV_FOLDS:
    fold['train_idx'] = feat.index[feat.index < fold['train_end']]
    val_raw = feat.index[(feat.index >= fold['val_start']) &
                         (feat.index <  fold['val_end'])]
    fold['val_idx'] = val_raw[~_boundary_mask(val_raw)]

# ── Summary ───────────────────────────────────────────────────────────────────
print(f"Hard holdout (R5): {len(feat_holdout):,} hours  "
      f"({feat_holdout.index[0].date()} → {feat_holdout.index[-1].date()})\n")
print(f"{'Fold':<5} {'Train h':>9} {'Train ends':>12} "
      f"{'Val (raw)':>10} {'Val (buffered)':>15}")
print("─" * 57)
for fold in CV_FOLDS:
    val_raw_n = len(feat.index[(feat.index >= fold['val_start']) &
                               (feat.index <  fold['val_end'])])
    print(f"  {fold['fold']}    {len(fold['train_idx']):>8,}   "
          f"{str(fold['train_end'].date()):>12}   "
          f"{val_raw_n:>8,}   {len(fold['val_idx']):>13,}")

# %% [markdown]
# ---
# Phase 10 — Step 5: Feature column sets for v1 and v2
# Two flotation feature variants will be compared in Phase 11:
#
#   v1 — explicit flotation features (11 columns):
#        grouped air mean, grouped level mean, col04/05 air stds, 7 level stds
#        → already stored in feat
#
#   v2 — 6 PCA scores only (no stds):
#        PCA on 14 individual column hourly means (7 air + 7 level), retaining
#        6 components (≈90% variance). Stds are dropped entirely — the PC scores
#        stand alone as the flotation representation.
#        → 11 flotation features (v1) replaced by 6 PC scores (v2): net −5 cols
#
# PCA is FIT on each fold's training rows only, then APPLIED to train+val
# to avoid leakage.  Individual column hourly means are NOT stored in feat;
# at model time v2 re-joins df[air_cols + level_cols].resample('h').mean()
# as the 14-column PCA input.
#
# This cell declares the column lists only.  PCA fitting happens in Phase 11. FEATURE_COLS_V2 is built at model time once PC score column names are known:FEATURE_COLS_V2 = BASE_COLS + ['pc_1', ..., 'pc_6']
#
# %%
# ── v1 explicit flotation features (already in feat) ─────────────────────────
FLOTATION_V1_COLS = (
    ['air_mean', 'level_mean',
     'col04_air_std', 'col05_air_std']
    + [f'level_std_{c.split()[-2]}' for c in level_cols]   # level_std_01..07
)

# ── Non-flotation feature columns (shared by both variants) ──────────────────
BASE_COLS = [
    'silica_feed', 'sf_frozen',
    'starch', 'amina', 'ore_flow', 'ph', 'density',
    'n_flags', 'is_process_event',
    'iron_conc_t2', 'target_t2',
    'starch_lag1', 'amina_lag1',
    'regime_2', 'regime_3', 'regime_4', 'regime_5',
    'ph_x_starch', 'ph_x_amina', 'sf_x_air', 'sf_x_level',
]

# ── v1 full column list ───────────────────────────────────────────────────────
FEATURE_COLS_V1 = BASE_COLS + FLOTATION_V1_COLS

print("v1 feature count (excl. target):", len(FEATURE_COLS_V1))
print("v2 feature count (excl. target):", len(BASE_COLS) + 6, " (BASE + 6 PC scores)")
print(f"\nDimensionality reduction: {len(FLOTATION_V1_COLS)} flotation features (v1)"
      f" → 6 PC scores (v2), net −{len(FLOTATION_V1_COLS) - 6} cols")
print("\nv1 flotation cols:", FLOTATION_V1_COLS)

# %% [markdown]
# ---
# # Phase 11 — Modelling
# Walk-forward expanding-window CV (4 folds, R1–R4) with R5 sealed as the
# out-of-distribution holdout. I compared Ridge, EBM, RF, and XGBoost; selected
# RF without regime dummies or `iron_conc_t2` as the production-valid model.
# Final evaluation on R5 and soft-sensor deployment at 1-minute resolution.

# %% [markdown]
# ---
# ## Phase 11 — Step 1: Imputation
# Two NaN sources in feat:
#   (a) silica_feed — 1,245 NaN hours from frozen sensor periods (flagged by
#       sf_frozen=1). Cannot forward-fill (frozen value is exactly what we masked).
#       Strategy: per-regime median impute. sf_frozen flag stays in the feature
#       matrix so the model knows these rows were imputed.
#   (b) sf_x_air, sf_x_level — same 1,245 rows (derived from silica_feed).
#       Imputed after silica_feed is filled.
#   (c) Lag features (starch_lag1, amina_lag1: 7 NaN; iron_conc_t2, target_t2:
#       8 NaN) — boundary rows at study-window start and gap edges.
#       Strategy: per-regime median impute.
#
# Imputation is fit on training rows only inside each fold to avoid leakage.
# Here we build feat_imputed as the base for Ridge (which cannot handle NaN).

# %%
def impute_per_regime(df_in, regime_labels_series, cols):
    """Return a copy of df_in with NaN in cols filled by per-regime median.
    Imputation stats are derived from df_in itself (call only on training data
    or on the full feat when building a static imputed copy for inspection).
    """
    df_out = df_in.copy()
    for col in cols:
        for r in df_in.index.map(regime_labels_series.__getitem__).unique() if hasattr(regime_labels_series, '__getitem__') else []:
            pass
    # Simpler: use the regime_labels array aligned to feat.index
    df_out = df_in.copy()
    rl = regime_labels_series
    for col in cols:
        for r in rl.unique():
            mask_r = rl == r
            med = df_in.loc[mask_r, col].median()
            nan_mask = mask_r & df_in[col].isna()
            df_out.loc[nan_mask, col] = med
    return df_out

# Regime labels aligned to feat.index (reuse _assign_regime from Step 3)
regime_labels_feat = pd.Series(
    feat.index.map(_assign_regime), index=feat.index, name='regime'
)

IMPUTE_COLS = ['silica_feed', 'sf_x_air', 'sf_x_level',
               'starch_lag1', 'amina_lag1', 'iron_conc_t2', 'target_t2']

# feat_base: same row set as feat_imputed (6 fully-NaN gap rows dropped) but
# IMPUTE_COLS left as NaN. _fold_xy / _train_holdout_xy compute per-regime
# medians from training rows only and apply them to val/holdout (per-fold,
# leakage-free imputation — matches documented intent).
_NON_IMPUTE_COLS = [c for c in feat.columns if c not in IMPUTE_COLS]
feat_base = feat.dropna(subset=_NON_IMPUTE_COLS).copy()

# feat_imputed: globally imputed copy kept for non-CV paths (Step 18
# interpretation Ridge, PCA step). CV / holdout paths do NOT read from it.
feat_imputed = impute_per_regime(feat_base, regime_labels_feat, IMPUTE_COLS)
feat_imputed.dropna(inplace=True)

print("NaN counts before imputation:")
print(feat[IMPUTE_COLS].isna().sum().to_string())
print("\nNaN counts after imputation (feat_imputed, global — used for interpretation only):")
print(feat_imputed[IMPUTE_COLS].isna().sum().to_string())
print(f"\nfeat_base shape:    {feat_base.shape}  (6 gap rows dropped, IMPUTE_COLS still NaN)")
print(f"feat_imputed shape: {feat_imputed.shape}  (globally imputed, non-CV use only)")

# %% [markdown]
# ---
# ## Phase 11 — Step 2: Evaluation helper

# %%
EXCEEDANCE_THRESHOLD = 3.5   # pp — business-critical upper limit

def evaluate(y_true, y_pred, label=''):
    """Return dict of metrics; print a formatted summary row."""
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae  = mean_absolute_error(y_true, y_pred)
    r2   = r2_score(y_true, y_pred)

    exceed_mask = y_true > EXCEEDANCE_THRESHOLD
    if exceed_mask.sum() > 0:
        exc_recall = (y_pred[exceed_mask] > EXCEEDANCE_THRESHOLD).mean()
    else:
        exc_recall = np.nan

    within_half = (np.abs(y_true - y_pred) <= 0.5).mean()

    if label:
        print(f"{label:<30}  RMSE={rmse:.4f}  MAE={mae:.4f}  "
              f"R²={r2:.4f}  Exc.recall={exc_recall:.2%}  "
              f"Within±0.5pp={within_half:.2%}  n={len(y_true)}")

    return dict(rmse=rmse, mae=mae, r2=r2,
                exc_recall=exc_recall, within_half=within_half, n=len(y_true))


def evaluate_by_regime(y_true, y_pred, regime_labels, model_label=''):
    """Print per-regime metrics for a given prediction set."""
    print(f"\n── Per-regime breakdown: {model_label} ──")
    results = {}
    for r in sorted(regime_labels.unique()):
        mask = regime_labels == r
        if mask.sum() == 0:
            continue
        res = evaluate(y_true[mask], y_pred[mask], label=f'  R{r}')
        results[r] = res
    return results

print("Evaluation helpers defined.")

# %% [markdown]
# ---
# ## Phase 11 — Step 2b: Modelling helpers + train/holdout split
# Shared utilities used across Steps 3–22. The CV-fold unpacking and
# Ridge fit/scale/predict boilerplate used to be duplicated ~15 times; these
# helpers collapse that down to a single call per step. Behaviour is identical.

# %%
# Target + train/holdout indices (used by every modelling step)
y_full            = target.loc[_P10_START:_P10_END]
holdout_idx       = feat_base.index.intersection(feat_holdout.index)
train_r1r4_idx    = feat_base.index.difference(holdout_idx)
y_holdout_aligned = y_full.loc[holdout_idx]

fold_colors = {1: '#1f77b4', 2: '#ff7f0e', 3: '#2ca02c', 4: '#d62728'}


def _impute_train_apply(df_tr, df_val, cols):
    """Fit per-regime median imputer on df_tr; apply to df_tr and df_val.
    Val rows in a regime absent from training fall back to the train-global
    median for that column (leakage-free; matches Step 1 documented intent)."""
    df_tr  = df_tr.copy()
    df_val = df_val.copy()
    rl_tr  = regime_labels_feat.loc[df_tr.index]
    rl_vl  = regime_labels_feat.loc[df_val.index]
    for col in cols:
        global_med = df_tr[col].median()
        regime_meds = df_tr.groupby(rl_tr)[col].median()
        for r, med in regime_meds.items():
            if pd.isna(med):
                med = global_med
            df_tr.loc[(rl_tr == r) & df_tr[col].isna(),  col] = med
            df_val.loc[(rl_vl == r) & df_val[col].isna(), col] = med
        # Any val rows in regimes not seen in training → train-global median
        df_val.loc[df_val[col].isna(), col] = global_med
    return df_tr, df_val


def _fold_xy(fold, feature_cols):
    """Unpack a CV fold into (train_idx, val_idx, X_tr, y_tr, X_val, y_val).
    Imputation is fit on the fold's training rows only — no leakage."""
    tr = fold['train_idx'].intersection(feat_base.index)
    vl = fold['val_idx'].intersection(feat_base.index)
    df_tr, df_vl = _impute_train_apply(
        feat_base.loc[tr], feat_base.loc[vl], IMPUTE_COLS
    )
    X_tr  = df_tr[feature_cols].values
    y_tr  = y_full.loc[tr].values
    X_val = df_vl[feature_cols].values
    y_val = y_full.loc[vl].values
    return tr, vl, X_tr, y_tr, X_val, y_val


def _train_holdout_xy(feature_cols):
    """Unpack R1–R4 / R5 split into (X_train, y_train, X_holdout).
    Imputation is fit on R1–R4 rows only."""
    df_tr, df_ho = _impute_train_apply(
        feat_base.loc[train_r1r4_idx], feat_base.loc[holdout_idx], IMPUTE_COLS
    )
    X_tr = df_tr[feature_cols].values
    y_tr = y_full.loc[train_r1r4_idx].values
    X_ho = df_ho[feature_cols].values
    return X_tr, y_tr, X_ho


def _fit_ridge(X_tr, y_tr, X_val, alpha, transform=None):
    """Scale → Ridge(alpha) → predict; predictions returned in original y-space.
    For transform='log', back-transform applies Duan's smearing estimator:
        E[y] ≈ (expm1(pred_log) + 1) · mean(exp(train_residuals_log)) − 1
    This corrects the Jensen's-inequality bias of naïve expm1 (which targets
    the median of y, not the mean), without assuming normal log-residuals."""
    sc = StandardScaler()
    X_tr_s  = sc.fit_transform(X_tr)
    X_val_s = sc.transform(X_val)
    if transform == 'log':
        y_tr_log = np.log1p(y_tr)
        model = Ridge(alpha=alpha).fit(X_tr_s, y_tr_log)
        train_resid = y_tr_log - model.predict(X_tr_s)
        smear = float(np.mean(np.exp(train_resid)))
        preds_log = model.predict(X_val_s)
        preds = (np.expm1(preds_log) + 1.0) * smear - 1.0
    else:
        preds = Ridge(alpha=alpha).fit(X_tr_s, y_tr).predict(X_val_s)
    return preds


def make_sample_weights(y, threshold, multiplier):
    """Weight=multiplier for y > threshold, weight=1 otherwise."""
    return np.where(y > threshold, multiplier, 1.0)


def ridge_alpha_search(feature_cols, alphas, transform=None, label='Ridge'):
    """CV alpha grid search. Prints table, returns best alpha."""
    alpha_rmse = {}
    for alpha in alphas:
        fold_rmses = []
        for fold in CV_FOLDS:
            *_, X_tr, y_tr, X_val, y_val = _fold_xy(fold, feature_cols)
            preds = _fit_ridge(X_tr, y_tr, X_val, alpha, transform)
            fold_rmses.append(np.sqrt(mean_squared_error(y_val, preds)))
        alpha_rmse[alpha] = np.mean(fold_rmses)
    best = min(alpha_rmse, key=alpha_rmse.get)
    print(f"{label} — alpha search:")
    for a, rmse in alpha_rmse.items():
        marker = " <-- best" if a == best else ""
        print(f"  alpha={a:>8}  mean_val_RMSE={rmse:.4f}{marker}")
    return best


def ridge_per_fold(feature_cols, alpha, transform=None, label='Ridge'):
    """Print per-fold Ridge evaluation at a fixed alpha."""
    print(f"\n{label} — per-fold results (alpha={alpha}):")
    for fold in CV_FOLDS:
        *_, X_tr, y_tr, X_val, y_val = _fold_xy(fold, feature_cols)
        preds = _fit_ridge(X_tr, y_tr, X_val, alpha, transform)
        evaluate(pd.Series(y_val), pd.Series(preds),
                 label=f"  Fold {fold['fold']} val")


def ridge_holdout(feature_cols, alpha, transform=None, label='Ridge holdout'):
    """Fit Ridge on R1–R4, predict on R5 holdout; evaluate; return predictions."""
    X_tr, y_tr, X_ho = _train_holdout_xy(feature_cols)
    preds = _fit_ridge(X_tr, y_tr, X_ho, alpha, transform)
    evaluate(y_holdout_aligned, pd.Series(preds, index=holdout_idx),
             label=f"  {label}")
    return preds


def collect_cv_predictions(feature_cols, alpha, transform=None):
    """Walk-forward CV Ridge predictions — (actual, pred, fold_labels, cv_idx)."""
    cv_a, cv_p, cv_f, cv_i = [], [], [], []
    for fold in CV_FOLDS:
        _, vl, X_tr, y_tr, X_val, y_val = _fold_xy(fold, feature_cols)
        preds = _fit_ridge(X_tr, y_tr, X_val, alpha, transform)
        cv_a.extend(y_val);  cv_p.extend(preds)
        cv_f.extend([fold['fold']] * len(y_val))
        cv_i.extend(vl.tolist())
    return (np.array(cv_a), np.array(cv_p),
            np.array(cv_f), pd.DatetimeIndex(cv_i))


def tree_cv_per_fold(feature_cols, model_factory, weight=None, header=''):
    """Per-fold CV for a tree/boosting model; prints per-fold evaluate().
    model_factory() must return a fresh, unfit model. Returns arrays."""
    if header:
        print(f"\n{header}")
    cv_a, cv_p, cv_f, cv_i = [], [], [], []
    for fold in CV_FOLDS:
        _, vl, X_tr, y_tr, X_val, y_val = _fold_xy(fold, feature_cols)
        mdl = model_factory()
        if weight is not None:
            sw = make_sample_weights(y_tr, EXCEEDANCE_THRESHOLD, weight)
            mdl.fit(X_tr, y_tr, sample_weight=sw)
        else:
            mdl.fit(X_tr, y_tr)
        preds = mdl.predict(X_val)
        evaluate(pd.Series(y_val), pd.Series(preds),
                 label=f"  Fold {fold['fold']} val")
        cv_a.extend(y_val);  cv_p.extend(preds)
        cv_f.extend([fold['fold']] * len(y_val))
        cv_i.extend(vl.tolist())
    return (np.array(cv_a), np.array(cv_p),
            np.array(cv_f), pd.DatetimeIndex(cv_i))


def fit_predict_holdout(model, feature_cols, sample_weight=None):
    """Fit a pre-configured model on R1–R4, predict on R5 holdout."""
    X_tr, y_tr, X_ho = _train_holdout_xy(feature_cols)
    if sample_weight is not None:
        model.fit(X_tr, y_tr, sample_weight=sample_weight)
    else:
        model.fit(X_tr, y_tr)
    return model.predict(X_ho)


def plot_diagnostics(cv_actual, cv_pred, cv_folds, cv_idx,
                     h_actual, h_pred, title=''):
    """Four-panel residual diagnostic plot."""
    cv_resid = cv_actual - cv_pred
    h_resid  = h_actual  - h_pred

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(title, fontsize=13)

    # 1. Residuals vs fitted
    ax = axes[0, 0]
    for f in [1, 2, 3, 4]:
        mask = cv_folds == f
        ax.scatter(cv_pred[mask], cv_resid[mask], s=6, alpha=0.4,
                   color=fold_colors[f], label=f'Fold {f}')
    ax.scatter(h_pred, h_resid, s=6, alpha=0.4, color='purple', label='Holdout R5')
    ax.axhline(0, color='black', lw=0.8, ls='--')
    ax.set_xlabel('Fitted value (pp)');  ax.set_ylabel('Residual (pp)')
    ax.set_title('Residuals vs Fitted')
    ax.legend(markerscale=2, fontsize=8)

    # 2. QQ plot
    ax = axes[0, 1]
    (osm, osr), (slope, intercept, r) = stats.probplot(cv_resid, dist='norm')
    ax.scatter(osm, osr, s=6, alpha=0.5, color='steelblue')
    ax.plot(osm, slope * np.array(osm) + intercept, color='red', lw=1)
    ax.set_xlabel('Theoretical quantiles');  ax.set_ylabel('Sample quantiles')
    ax.set_title(f'QQ plot — CV residuals  (r={r:.3f})')

    # 3. Residuals over time
    ax = axes[1, 0]
    ax.scatter(cv_idx, cv_resid, s=4, alpha=0.3, color='steelblue', label='CV folds')
    ax.scatter(holdout_idx, h_resid, s=4, alpha=0.4, color='purple', label='Holdout R5')
    ax.axhline(0, color='black', lw=0.8, ls='--')
    for brk in _STRUCTURAL_BREAKS:
        ax.axvline(brk, color='grey', lw=0.8, ls=':')
    ax.set_xlabel('Date');  ax.set_ylabel('Residual (pp)')
    ax.set_title('Residuals over time')
    ax.legend(markerscale=2, fontsize=8)

    # 4. Actual vs predicted
    ax = axes[1, 1]
    ax.scatter(cv_actual, cv_pred, s=6, alpha=0.3, color='steelblue', label='CV folds')
    ax.scatter(h_actual,  h_pred,  s=6, alpha=0.4, color='purple',    label='Holdout R5')
    lims = [min(cv_actual.min(), h_actual.min()) - 0.1,
            max(cv_actual.max(), h_actual.max()) + 0.1]
    ax.plot(lims, lims, 'k--', lw=0.8)
    ax.axvline(EXCEEDANCE_THRESHOLD, color='red', lw=0.8, ls='--', alpha=0.6)
    ax.axhline(EXCEEDANCE_THRESHOLD, color='red', lw=0.8, ls='--', alpha=0.6)
    ax.set_xlabel('Actual (pp)');  ax.set_ylabel('Predicted (pp)')
    ax.set_title('Actual vs Predicted  (red dashes = 3.5% threshold)')
    ax.legend(markerscale=2, fontsize=8)

    plt.tight_layout();  plt.show()


print("Modelling helpers defined.")

# %% [markdown]
# ---
# ## Phase 11 — Step 3: Ridge regression — v1
# Walk-forward CV on FEATURE_COLS_V1. Pipeline per fold:
#   StandardScaler (fit on train) → Ridge(alpha) → predict on val.
# Alpha grid search; best by mean val RMSE across folds.

# %%
ALPHA_GRID = [0.01, 0.1, 1, 10, 100, 1_000, 10_000]

best_alpha_v1 = ridge_alpha_search(FEATURE_COLS_V1, ALPHA_GRID, label='Ridge v1')
ridge_per_fold(FEATURE_COLS_V1, best_alpha_v1, label='Ridge v1')

# %% [markdown]
# ---
# ## Phase 11 — Step 4: Ridge regression — v2 (PCA flotation)
# PCA on 14 individual column hourly means (7 air + 7 level), 6 components.
# PCA is fit on training rows only per fold; applied to train+val.
# Feature matrix: BASE_COLS (from feat_imputed) + 6 PC scores. No stds.

# %%
N_PCA_COMPONENTS = 6

# Pre-compute 14 individual column hourly means (not stored in feat)
flotation_means_hourly = df[air_cols + level_cols].resample('h').mean()
flotation_means_hourly = flotation_means_hourly.loc[_P10_START:_P10_END]
# Align to clean row set (drops the 6 gap rows automatically)
flotation_means_hourly = flotation_means_hourly.reindex(feat_base.index)

print(f"flotation_means_hourly shape: {flotation_means_hourly.shape}")
print(f"NaN in flotation means: {flotation_means_hourly.isna().sum().sum()}")


def _v2_fold_matrices(tr, vl, alpha):
    """Per-fold v2 pipeline: train-only imputation + train-only PCA + Ridge."""
    df_tr, df_vl = _impute_train_apply(
        feat_base.loc[tr], feat_base.loc[vl], IMPUTE_COLS
    )
    base_tr  = df_tr[BASE_COLS].values
    base_val = df_vl[BASE_COLS].values

    pca = PCA(n_components=N_PCA_COMPONENTS, random_state=42)
    pc_tr  = pca.fit_transform(flotation_means_hourly.loc[tr].values)
    pc_val = pca.transform(flotation_means_hourly.loc[vl].values)

    X_tr  = np.hstack([base_tr,  pc_tr])
    X_val = np.hstack([base_val, pc_val])

    y_tr  = y_full.loc[tr].values
    y_val = y_full.loc[vl].values

    scaler = StandardScaler()
    X_tr_s  = scaler.fit_transform(X_tr)
    X_val_s = scaler.transform(X_val)

    preds = Ridge(alpha=alpha).fit(X_tr_s, y_tr).predict(X_val_s)
    return y_val, preds


# ── Alpha selection via CV ────────────────────────────────────────────────────
alpha_rmse_v2 = {}
for alpha in ALPHA_GRID:
    fold_rmses = []
    for fold in CV_FOLDS:
        tr = fold['train_idx'].intersection(feat_base.index)
        vl = fold['val_idx'].intersection(feat_base.index)
        y_val, preds = _v2_fold_matrices(tr, vl, alpha)
        fold_rmses.append(np.sqrt(mean_squared_error(y_val, preds)))
    alpha_rmse_v2[alpha] = np.mean(fold_rmses)

best_alpha_v2 = min(alpha_rmse_v2, key=alpha_rmse_v2.get)
print("Ridge v2 — alpha search:")
for a, rmse in alpha_rmse_v2.items():
    marker = " <-- best" if a == best_alpha_v2 else ""
    print(f"  alpha={a:>8}  mean_val_RMSE={rmse:.4f}{marker}")

# ── Per-fold evaluation at best alpha ────────────────────────────────────────
print(f"\nRidge v2 — per-fold results (alpha={best_alpha_v2}):")
for fold in CV_FOLDS:
    tr = fold['train_idx'].intersection(feat_base.index)
    vl = fold['val_idx'].intersection(feat_base.index)
    y_val, preds = _v2_fold_matrices(tr, vl, best_alpha_v2)
    evaluate(pd.Series(y_val), pd.Series(preds),
             label=f"  Fold {fold['fold']} val")

# %% [markdown]
# ---
# ## Phase 11 — Step 5: Ridge holdout evaluation (R5)
# Train on all R1–R4 rows in feat_imputed; evaluate on R5.
# R5 rows from feat_imputed (imputation already applied; gap rows already dropped).
# Best alpha from CV used for each variant.

# %%
# ── v1 holdout ────────────────────────────────────────────────────────────────
print("── Ridge holdout results (R5: Aug 23 – Sep end) ──")
preds_v1_holdout = ridge_holdout(FEATURE_COLS_V1, best_alpha_v1, label='Ridge v1 (holdout)')

# ── v2 holdout ────────────────────────────────────────────────────────────────
# Imputation fit on R1–R4 rows only; PCA fit on R1–R4 rows only.
df_tr_h, df_tst_h = _impute_train_apply(
    feat_base.loc[train_r1r4_idx], feat_base.loc[holdout_idx], IMPUTE_COLS
)
base_tr_h  = df_tr_h[BASE_COLS].values
y_tr_h     = y_full.loc[train_r1r4_idx].values
base_tst_h = df_tst_h[BASE_COLS].values

flot_tr_h  = flotation_means_hourly.loc[train_r1r4_idx].values
flot_tst_h = flotation_means_hourly.loc[holdout_idx].values

pca_final = PCA(n_components=N_PCA_COMPONENTS, random_state=42)
pc_tr_h   = pca_final.fit_transform(flot_tr_h)
pc_tst_h  = pca_final.transform(flot_tst_h)

X_tr_h2  = np.hstack([base_tr_h,  pc_tr_h])
X_tst_h2 = np.hstack([base_tst_h, pc_tst_h])

scaler_h2 = StandardScaler()
X_tr_h2_s  = scaler_h2.fit_transform(X_tr_h2)
X_tst_h2_s = scaler_h2.transform(X_tst_h2)

ridge_v2_final = Ridge(alpha=best_alpha_v2)
ridge_v2_final.fit(X_tr_h2_s, y_tr_h)
preds_v2_holdout = ridge_v2_final.predict(X_tst_h2_s)

evaluate(y_holdout_aligned, pd.Series(preds_v2_holdout, index=holdout_idx),
         label="  Ridge v2 (holdout)")

# %% [markdown]
# ---
# ## Phase 11 — Step 6: Ridge v1 — residual diagnostics
# Helpers (collect_cv_predictions, plot_diagnostics) defined in Step 2b.

# %%
cv_a, cv_p, cv_f, cv_i = collect_cv_predictions(FEATURE_COLS_V1, best_alpha_v1)
plot_diagnostics(cv_a, cv_p, cv_f, cv_i,
                 y_holdout_aligned.values, preds_v1_holdout,
                 title='Ridge v1 — Residual diagnostics')

# %% [markdown]
# ---
# ## Phase 11 — Step 7: Ridge v1 + log-transform target
# Fit on log1p(y), predict, then back-transform with expm1.
# Addresses heteroscedasticity and right skew seen in Step 6 diagnostics.
# Re-run alpha search with the same grid; compare CV metrics to untransformed v1.

# %%
ALPHA_GRID_LOG = [0.01, 0.1, 1, 10, 100, 1_000, 10_000]

best_alpha_log = ridge_alpha_search(FEATURE_COLS_V1, ALPHA_GRID_LOG,
                                    transform='log', label='Ridge v1 log-transform')
ridge_per_fold(FEATURE_COLS_V1, best_alpha_log, transform='log', label='Ridge v1 log')

print("\n── Holdout ──")
preds_log_holdout = ridge_holdout(FEATURE_COLS_V1, best_alpha_log,
                                  transform='log', label='Ridge v1 log (holdout)')

# ── Diagnostics ───────────────────────────────────────────────────────────────
cv_a_log, cv_p_log, cv_f_log, cv_i_log = collect_cv_predictions(
    FEATURE_COLS_V1, best_alpha_log, transform='log'
)
plot_diagnostics(cv_a_log, cv_p_log, cv_f_log, cv_i_log,
                 y_holdout_aligned.values, preds_log_holdout,
                 title='Ridge v1 (log-transform) — Residual diagnostics')

# %% [markdown]
# ---
# ## Phase 11 — Step 8: Feature importance from Ridge coefficients
# Fit Ridge v1 (no transform, best alpha) on the full R1–R4 training set.
# Coefficients are on standardised features → magnitudes are directly comparable.
# Top predictors will inform which variables get quadratic / spline terms.

# %%
sc_imp = StandardScaler()
ridge_imp = Ridge(alpha=best_alpha_v1)
ridge_imp.fit(
    sc_imp.fit_transform(feat_imputed.loc[train_r1r4_idx, FEATURE_COLS_V1].values),
    y_full.loc[train_r1r4_idx].values
)

coef_series = pd.Series(ridge_imp.coef_, index=FEATURE_COLS_V1).sort_values(key=abs, ascending=False)

print("Ridge v1 — standardised coefficients, ranked by |coef|:")
print(coef_series.to_string())

fig, ax = plt.subplots(figsize=(9, 7))
colors = ['#d62728' if c > 0 else '#1f77b4' for c in coef_series.values]
ax.barh(coef_series.index[::-1], coef_series.values[::-1], color=colors[::-1])
ax.axvline(0, color='k', linewidth=0.8)
ax.set_xlabel('Standardised coefficient')
ax.set_title('Ridge v1 feature importance — |coef| ranked')
plt.tight_layout()
plt.show()

# NOTE — Step 9 (quadratic terms: target_t2², iron_conc_t2², n_flags², ph²) was
# tested but did not improve CV RMSE or holdout metrics over the log-transform
# baseline. Code removed; Ridge v1 remains the best Ridge variant.

# %% [markdown]
# ---
# ## Phase 11 — Steps 10–11: EBM (Explainable Boosting Machine) — tested, removed
# EBM (GAM with cyclic gradient boosting, interactions grid [0,5,10,15,20,25])
# was evaluated on FEATURE_COLS_V1 using the same walk-forward CV setup.
# Results: CV RMSE 0.918, holdout RMSE 0.880, R²=0.433, exceedance recall 53.7%
# — underperformed Ridge v1 on recall and RF on average RMSE.
# Root cause: regime non-stationarity + dominant autoregressive signal are nearly
# linear; EBM's shape functions add capacity where the data does not require it.
# Code removed; results documented in CLAUDE.md model comparison table.

# %% [markdown]
# ---
# ## Phase 11 — Step 12: Random Forest
# Tree ensemble — handles non-linearity and interactions natively.
# No scaling needed. Key hyperparameters: max_features (diversity between trees)
# and min_samples_leaf (smoothness / overfitting control).
# Grid: max_features × min_samples_leaf. n_estimators=300 for search, 500 final.

# %%
# ── Hyperparameter grid search ────────────────────────────────────────────────
param_grid_rf = {
    'max_features':      [0.33, 0.5, 'sqrt'],
    'min_samples_leaf':  [1, 3, 5],
}

print("RF — hyperparameter grid search:")
best_rf_rmse   = np.inf
best_rf_params = {}
rf_results     = []

for mf in param_grid_rf['max_features']:
    for msl in param_grid_rf['min_samples_leaf']:
        fold_rmses = []
        for fold in CV_FOLDS:
            *_, X_tr, y_tr, X_val, y_val = _fold_xy(fold, FEATURE_COLS_V1)
            rf = RandomForestRegressor(
                n_estimators=300, max_features=mf,
                min_samples_leaf=msl, n_jobs=-1, random_state=42
            )
            rf.fit(X_tr, y_tr)
            fold_rmses.append(np.sqrt(mean_squared_error(y_val, rf.predict(X_val))))

        mean_rmse = np.mean(fold_rmses)
        rf_results.append((mf, msl, mean_rmse))
        marker = ' <-- best' if mean_rmse < best_rf_rmse else ''
        if mean_rmse < best_rf_rmse:
            best_rf_rmse   = mean_rmse
            best_rf_params = dict(max_features=mf, min_samples_leaf=msl)
        print(f"  max_features={str(mf):<6}  min_samples_leaf={msl}  "
              f"mean_val_RMSE={mean_rmse:.4f}{marker}")

print(f"\nBest params: {best_rf_params}")

# ── Per-fold evaluation ───────────────────────────────────────────────────────
rf_cv_actual, rf_cv_pred, rf_cv_folds, rf_cv_idx = tree_cv_per_fold(
    FEATURE_COLS_V1,
    lambda: RandomForestRegressor(n_estimators=300, n_jobs=-1, random_state=42, **best_rf_params),
    header=f'RF — per-fold results {best_rf_params}:',
)

# ── Holdout ───────────────────────────────────────────────────────────────────
rf_final = RandomForestRegressor(n_estimators=500, n_jobs=-1, random_state=42, **best_rf_params)
preds_rf_holdout = fit_predict_holdout(rf_final, FEATURE_COLS_V1)
print("\n── Holdout ──")
evaluate(y_holdout_aligned, pd.Series(preds_rf_holdout, index=holdout_idx),
         label="  RF (holdout)")

# ── Residual diagnostics ──────────────────────────────────────────────────────
plot_diagnostics(rf_cv_actual, rf_cv_pred, rf_cv_folds, rf_cv_idx,
                 y_holdout_aligned.values, preds_rf_holdout,
                 title='RF — Residual diagnostics')

# ── Feature importances ───────────────────────────────────────────────────────
imp_rf = pd.Series(rf_final.feature_importances_, index=FEATURE_COLS_V1).sort_values(ascending=False)
print("\nRF — feature importances (mean decrease impurity, ranked):")
print(imp_rf.to_string())

fig, ax = plt.subplots(figsize=(9, 7))
imp_rf[::-1].plot.barh(ax=ax, color='#2ca02c')
ax.set_xlabel('Mean decrease impurity')
ax.set_title('RF feature importances')
plt.tight_layout()
plt.show()

# %% [markdown]
# ---
# ## Phase 11 — Step 13: RF + sample weighting — tested, removed
# Exceedance weight grid [2, 3, 5, 8] applied to hours where target > 3.5%.
# Result: marginal +2–3 pp recall improvement at a small RMSE cost.
# Not a structural fix — RF leaf averaging is the root cause of poor tail recall,
# and upweighting alone cannot overcome it. Results in CLAUDE.md comparison table.
# Code removed; max_depth search (Step 14) is the more productive axis to explore.

# %% [markdown]
# ---
# ## Phase 11 — Step 14: RF — joint grid over max_depth × exceedance weight
# max_depth is the one dimension not yet explored. Fully grown trees can
# memorise training-regime patterns that don't generalise forward.
# Joint grid: max_depth=[10, 15, 20, None] × weight=[1, 2, 3, 5, 8].
# max_features=0.5, min_samples_leaf=5 fixed from Step 12.
# 12 combinations × 4 folds = 48 fits (300 trees each).

# %%
depth_grid  = [10, 15, 20, None]
weight_grid2 = [1, 2, 3, 5, 8]

print("RF — joint max_depth × weight grid search:")
best_dw_rmse   = np.inf
best_dw_params = {}
dw_results     = []

for md in depth_grid:
    for w in weight_grid2:
        fold_rmses = []
        for fold in CV_FOLDS:
            *_, X_tr, y_tr, X_val, y_val = _fold_xy(fold, FEATURE_COLS_V1)
            sw = make_sample_weights(y_tr, EXCEEDANCE_THRESHOLD, w)
            rf = RandomForestRegressor(
                n_estimators=300, max_features=0.5, min_samples_leaf=5,
                max_depth=md, n_jobs=-1, random_state=42
            )
            rf.fit(X_tr, y_tr, sample_weight=sw)
            fold_rmses.append(np.sqrt(mean_squared_error(y_val, rf.predict(X_val))))

        mean_rmse = np.mean(fold_rmses)
        dw_results.append((md, w, mean_rmse))
        marker = ' <-- best' if mean_rmse < best_dw_rmse else ''
        if mean_rmse < best_dw_rmse:
            best_dw_rmse   = mean_rmse
            best_dw_params = dict(max_depth=md, weight=w)
        print(f"  max_depth={str(md):<5}  weight={w}  mean_val_RMSE={mean_rmse:.4f}{marker}")

print(f"\nBest: {best_dw_params}  CV RMSE={best_dw_rmse:.4f}")

# ── Per-fold evaluation ───────────────────────────────────────────────────────
best_md = best_dw_params['max_depth']
best_w2 = best_dw_params['weight']

rfdw_cv_actual, rfdw_cv_pred, rfdw_cv_folds, rfdw_cv_idx = tree_cv_per_fold(
    FEATURE_COLS_V1,
    lambda: RandomForestRegressor(
        n_estimators=300, max_features=0.5, min_samples_leaf=5,
        max_depth=best_md, n_jobs=-1, random_state=42
    ),
    weight=best_w2,
    header=f'RF (max_depth={best_md}, weight={best_w2}) — per-fold results:',
)

# ── Holdout ───────────────────────────────────────────────────────────────────
sw_train_dw = make_sample_weights(y_full.loc[train_r1r4_idx].values, EXCEEDANCE_THRESHOLD, best_w2)
rf_final_dw = RandomForestRegressor(
    n_estimators=500, max_features=0.5, min_samples_leaf=5,
    max_depth=best_md, n_jobs=-1, random_state=42
)
preds_rfdw_holdout = fit_predict_holdout(rf_final_dw, FEATURE_COLS_V1, sample_weight=sw_train_dw)
print("\n── Holdout ──")
evaluate(y_holdout_aligned, pd.Series(preds_rfdw_holdout, index=holdout_idx),
         label="  RF depth+weight (holdout)")

# %% [markdown]
# ---
# ## Phase 11 — Step 15: SHAP values for best RF model (rf_final_dw)
# TreeExplainer computes exact SHAP values for tree ensembles.
# Computed on training set (R1–R4). Sample of 1,000 rows used for speed.
# Output 1: beeswarm summary — direction (red=high feature value) + magnitude.
# Output 2: mean |SHAP| bar chart — comparable to MDI but bias-corrected.
# Together these answer: does each variable push silica up or down, and by how
# much, consistent with domain expectations?

# %%
X_train_shap = feat_imputed.loc[train_r1r4_idx, FEATURE_COLS_V1]

# Sample for speed — 1,000 rows is enough for stable SHAP estimates
rng = np.random.default_rng(42)
sample_idx = rng.choice(len(X_train_shap), size=min(1000, len(X_train_shap)), replace=False)
X_shap_sample = X_train_shap.iloc[sample_idx]

explainer   = shap.TreeExplainer(rf_final_dw)
shap_values = explainer.shap_values(X_shap_sample)   # shape: (n_samples, n_features)

shap_df = pd.DataFrame(shap_values, columns=FEATURE_COLS_V1)

# ── Mean |SHAP| ranking ───────────────────────────────────────────────────────
mean_abs_shap = shap_df.abs().mean().sort_values(ascending=False)
print("RF — mean |SHAP| ranking (training sample):")
print(mean_abs_shap.to_string())

# ── Beeswarm summary plot ─────────────────────────────────────────────────────
# Each dot = one sample. x-axis = SHAP value (+ pushes silica up, − pushes down).
# Colour = feature value (red = high, blue = low).
shap.summary_plot(
    shap_values, X_shap_sample,
    feature_names=FEATURE_COLS_V1,
    show=True
)

# ── Mean |SHAP| bar chart ─────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(9, 7))
mean_abs_shap[::-1].plot.barh(ax=ax, color='#2ca02c')
ax.set_xlabel('Mean |SHAP value|')
ax.set_title('RF — SHAP feature importance (mean |SHAP|)')
plt.tight_layout()
plt.show()

# %% [markdown]
# ---
# ## Phase 11 — Step 16: XGBoost
# Motivation: RF leaf-averaging suppresses tail predictions — the p50 of a leaf
# dominates, so genuine high-silica hours get pulled toward the leaf mean.
# XGBoost's sequential residual boosting fits a new tree on each remaining
# error, so rare high-silica hours (which leave large residuals) receive
# proportionally more attention in every round.  Expected result: higher
# exceedance recall at comparable or better RMSE versus the best RF.
#
# Grid search: coarse pass over learning_rate, max_depth, min_child_weight,
# subsample, colsample_bytree.  Early stopping on the last CV fold prevents
# overfitting the number of trees.  Best params then re-run across all 4 folds
# for a reliable RMSE estimate, then evaluated on the R5 holdout.
# Same feature set (FEATURE_COLS_V1) and sample weights as RF.

# %%
# ── Coarse grid ───────────────────────────────────────────────────────────────
XGB_GRID = {
    'learning_rate':    [0.05, 0.10],
    'max_depth':        [3, 4, 6],
    'min_child_weight': [1, 3, 5],
    'subsample':        [0.7, 0.8],
    'colsample_bytree': [0.8, 1.0],
}

best_xgb_rmse   = np.inf
best_xgb_params = {}
best_xgb_ntrees = 0

print("XGBoost coarse grid search (all 4 folds, mean CV RMSE):")
for lr in XGB_GRID['learning_rate']:
    for md in XGB_GRID['max_depth']:
        for mcw in XGB_GRID['min_child_weight']:
            for subs in XGB_GRID['subsample']:
                for cs in XGB_GRID['colsample_bytree']:
                    fold_rmses  = []
                    fold_ntrees = []
                    for fold in CV_FOLDS:
                        _, _, X_tr_f, y_tr_f, X_vl_f, y_vl_f = _fold_xy(fold, FEATURE_COLS_V1)
                        sw_f = make_sample_weights(y_tr_f, EXCEEDANCE_THRESHOLD, 2)
                        m = xgb.XGBRegressor(
                            n_estimators=2000,
                            learning_rate=lr,
                            max_depth=md,
                            min_child_weight=mcw,
                            subsample=subs,
                            colsample_bytree=cs,
                            tree_method='hist',
                            random_state=42,
                            n_jobs=-1,
                            early_stopping_rounds=50,
                            eval_metric='rmse',
                        )
                        m.fit(X_tr_f, y_tr_f, sample_weight=sw_f,
                              eval_set=[(X_vl_f, y_vl_f)], verbose=False)
                        fold_rmses.append(np.sqrt(mean_squared_error(y_vl_f, m.predict(X_vl_f))))
                        fold_ntrees.append(m.best_iteration + 1)
                    mean_rmse   = float(np.mean(fold_rmses))
                    mean_ntrees = int(np.mean(fold_ntrees))
                    marker = ' <-- best' if mean_rmse < best_xgb_rmse else ''
                    if mean_rmse < best_xgb_rmse:
                        best_xgb_rmse   = mean_rmse
                        best_xgb_params = dict(
                            learning_rate=lr, max_depth=md, min_child_weight=mcw,
                            subsample=subs, colsample_bytree=cs,
                        )
                        best_xgb_ntrees = mean_ntrees
                    print(f"  lr={lr} depth={md} mcw={mcw} subs={subs} cs={cs}  "
                          f"n_trees={mean_ntrees:>4}  mean_RMSE={mean_rmse:.4f}{marker}")

print(f"\nBest params: {best_xgb_params}  n_trees={best_xgb_ntrees}  RMSE={best_xgb_rmse:.4f}")
# Best params: {'learning_rate': 0.1, 'max_depth': 4, 'min_child_weight': 3, 'subsample': 0.7, 'colsample_bytree': 1.0}  n_trees=152  RMSE=0.8473
# %%
# Hardcode best params from grid search above so this cell can run independently
best_xgb_params = {'learning_rate': 0.1, 'max_depth': 4, 'min_child_weight': 3, 'subsample': 0.7, 'colsample_bytree': 1.0}
best_xgb_ntrees = 152

# ── Per-fold evaluation ───────────────────────────────────────────────────────
xgb_cv_actual, xgb_cv_pred, xgb_cv_folds, xgb_cv_idx = tree_cv_per_fold(
    FEATURE_COLS_V1,
    lambda: xgb.XGBRegressor(
        n_estimators=best_xgb_ntrees, **best_xgb_params,
        tree_method='hist', random_state=42, n_jobs=-1,
    ),
    weight=2,
    header='XGBoost (best params) — per-fold results:',
)
print(f"\nXGBoost CV pooled RMSE: {np.sqrt(mean_squared_error(xgb_cv_actual, xgb_cv_pred)):.4f}")

# ── Holdout ───────────────────────────────────────────────────────────────────
sw_train_xgb = make_sample_weights(y_full.loc[train_r1r4_idx].values, EXCEEDANCE_THRESHOLD, 2)
xgb_final = xgb.XGBRegressor(
    n_estimators=best_xgb_ntrees, **best_xgb_params,
    tree_method='hist', random_state=42, n_jobs=-1,
)
preds_xgb_holdout = fit_predict_holdout(xgb_final, FEATURE_COLS_V1, sample_weight=sw_train_xgb)
print("\n── Holdout ──")
evaluate(y_holdout_aligned, pd.Series(preds_xgb_holdout, index=holdout_idx),
         label="  XGBoost (holdout)")

# ── Diagnostics ───────────────────────────────────────────────────────────────
plot_diagnostics(
    xgb_cv_actual, xgb_cv_pred, xgb_cv_folds, xgb_cv_idx,
    h_actual=y_holdout_aligned.values,
    h_pred=preds_xgb_holdout,
    title='XGBoost CV',
)

# %% [markdown]
# ---
# ## Phase 11 — Step 17: RF vs XGBoost — with vs without regime dummies
# Isolates the contribution of explicit regime encoding.
# Both models use identical hyperparameters and weighting to their with-dummy
# counterparts — only the feature set changes.
# RF:  max_features=0.5, min_samples_leaf=5, max_depth=best_md, weight=best_w2
# XGB: best_xgb_params, n_trees=best_xgb_ntrees, weight=2

# %%
REGIME_DUMMY_COLS   = ['regime_2', 'regime_3', 'regime_4', 'regime_5']
FEATURE_COLS_TREE   = [c for c in FEATURE_COLS_V1 if c not in REGIME_DUMMY_COLS]

print(f"FEATURE_COLS_TREE: {len(FEATURE_COLS_TREE)} features "
      f"(FEATURE_COLS_V1 minus {len(REGIME_DUMMY_COLS)} regime dummies)\n")

# ── RF without dummies ────────────────────────────────────────────────────────
sw_train_nd = make_sample_weights(y_full.loc[train_r1r4_idx].values, EXCEEDANCE_THRESHOLD, best_w2)
rf_nd = RandomForestRegressor(
    n_estimators=500, max_features=0.5, min_samples_leaf=5,
    max_depth=best_md, n_jobs=-1, random_state=42
)
preds_rf_nd_holdout = fit_predict_holdout(rf_nd, FEATURE_COLS_TREE, sample_weight=sw_train_nd)

# ── XGBoost without dummies ───────────────────────────────────────────────────
sw_train_xgb_nd = make_sample_weights(y_full.loc[train_r1r4_idx].values, EXCEEDANCE_THRESHOLD, 2)
xgb_nd = xgb.XGBRegressor(
    n_estimators=best_xgb_ntrees, **best_xgb_params,
    tree_method='hist', random_state=42, n_jobs=-1,
)
preds_xgb_nd_holdout = fit_predict_holdout(xgb_nd, FEATURE_COLS_TREE, sample_weight=sw_train_xgb_nd)

# ── Comparison table ──────────────────────────────────────────────────────────
print("── Holdout comparison: with vs without regime dummies ──")
evaluate(y_holdout_aligned, pd.Series(preds_rfdw_holdout,    index=holdout_idx), label="  RF  + dummies")
evaluate(y_holdout_aligned, pd.Series(preds_rf_nd_holdout,   index=holdout_idx), label="  RF  - dummies")
evaluate(y_holdout_aligned, pd.Series(preds_xgb_holdout,     index=holdout_idx), label="  XGB + dummies")
evaluate(y_holdout_aligned, pd.Series(preds_xgb_nd_holdout,  index=holdout_idx), label="  XGB - dummies")

# %% [markdown]
# ---
# ## Model selection for Q1–Q3: why RF is the primary production-valid model
# Ridge (FEATURE_COLS_V1) includes four regime dummy variables (regime_2–5)
# derived from known date boundaries identified during EDA. In production, those
# boundaries are not known in advance — assigning a new observation to the
# correct regime requires either a calendar (implausible for a live system) or
# an online changepoint detector (a separate engineering component not built
# here). This makes Ridge with regime dummies unsuitable as a standalone
# production model.
#
# RF (FEATURE_COLS_TREE) explicitly excludes regime dummies and learns regime
# structure implicitly from continuous features: starch setpoint transitions,
# air flow step changes, and pH level shifts. These are all observable in real
# time. RF is therefore the production-valid primary model for Q1–Q3.
#
# Ridge is retained as a controlled experiment (Steps 8, 18, 19) to show what
# is achievable with explicit regime knowledge. It represents an upper-bound
# reference, not a deployable baseline. Ridge could become production-valid if
# paired with an online regime detector that classifies each hour into the
# correct operating regime in real time — but that is out of scope here.

# %% [markdown]
# ---
# ## Phase 11 — Step 18: Q3 — predict without % Iron Concentrate (RF primary)
# iron_conc_t2 is the second strongest predictor (SHAP ~14% of total signal).
# This step quantifies how much performance is lost without it.
# Primary comparison: RF with vs without iron_conc_t2 (both use FEATURE_COLS_TREE
# — no regime dummies, production-valid feature set).

# %%
# RF drops both iron_conc_t2 and regime dummies (production-valid)
FEATURE_COLS_RF_NO_IRON = [c for c in FEATURE_COLS_TREE if c != 'iron_conc_t2']

print(f"FEATURE_COLS_RF_NO_IRON: {len(FEATURE_COLS_RF_NO_IRON)} features "
      f"(FEATURE_COLS_TREE minus iron_conc_t2)\n")

# ── RF without iron_conc_t2 ───────────────────────────────────────────────────
rf_no_iron = RandomForestRegressor(
    n_estimators=500, max_features=0.5, min_samples_leaf=5,
    max_depth=best_md, n_jobs=-1, random_state=42
)
preds_rf_no_iron = fit_predict_holdout(rf_no_iron, FEATURE_COLS_RF_NO_IRON, sample_weight=sw_train_dw)

# ── Comparison: RF with vs without iron_conc_t2 ───────────────────────────────
print("── Q3: impact of removing iron_conc_t2 — RF (holdout R5) ──")
evaluate(y_holdout_aligned, pd.Series(preds_rf_nd_holdout, index=holdout_idx), label="  RF + iron_conc_t2")
evaluate(y_holdout_aligned, pd.Series(preds_rf_no_iron,    index=holdout_idx), label="  RF - iron_conc_t2")

# %% [markdown]
# ---
# ## Phase 11 — Step 19: Q2 — multi-step-ahead horizon sweep (RF, production-valid)
# Current setup predicts target[t] using features at t (sensors + t-2 lags).
# This step asks: how far ahead can we predict while retaining useful accuracy?
# For horizon h, we predict target[t+h] from the same features at t.
# Lag features (target_t2, iron_conc_t2) represent what is known at t — they
# do not change with h. As h grows, the AR signal weakens and RMSE rises.
# RF only (FEATURE_COLS_TREE, no regime dummies) — the production-valid model.
# Sweep h=0..6. h=0 must match existing holdout results (sanity check).
# Reuses: _impute_train_apply, make_sample_weights.

# %%
def horizon_holdout(h, feature_cols, train_predict_fn):
    """Train on R1-R4, evaluate on R5 for h-step-ahead prediction.
    train_predict_fn(X_tr, y_tr, X_ho) → predictions array."""
    y_lead   = y_full.shift(-h)
    valid_tr = train_r1r4_idx[y_lead.loc[train_r1r4_idx].notna()]
    valid_ho = holdout_idx[y_lead.loc[holdout_idx].notna()]
    df_tr, df_ho = _impute_train_apply(
        feat_base.loc[valid_tr], feat_base.loc[valid_ho], IMPUTE_COLS
    )
    X_tr = df_tr[feature_cols].values
    y_tr = y_lead.loc[valid_tr].values
    X_ho = df_ho[feature_cols].values
    y_ho = y_lead.loc[valid_ho].values
    preds = train_predict_fn(X_tr, y_tr, X_ho)
    return y_ho, preds, valid_ho


def _rf_tp(X_tr, y_tr, X_ho):
    sw = make_sample_weights(y_tr, EXCEEDANCE_THRESHOLD, best_w2)
    m  = RandomForestRegressor(
        n_estimators=500, max_features=0.5, min_samples_leaf=5,
        max_depth=best_md, n_jobs=-1, random_state=42
    )
    m.fit(X_tr, y_tr, sample_weight=sw)
    return m.predict(X_ho)


HORIZONS = list(range(7))   # h = 0 … 6
horizon_rows = []

print(f"{'h':>3}  {'RF RMSE':>9}  {'RF R²':>7}  {'RF Exc%':>9}")
print("-" * 35)

for h in HORIZONS:
    y_rf, p_rf, idx_rf = horizon_holdout(h, FEATURE_COLS_TREE, _rf_tp)

    rmse_rf = np.sqrt(mean_squared_error(y_rf, p_rf))
    r2_rf   = 1 - np.sum((y_rf - p_rf)**2) / np.sum((y_rf - np.mean(y_rf))**2)
    exc_rf  = np.mean((p_rf > EXCEEDANCE_THRESHOLD) & (y_rf > EXCEEDANCE_THRESHOLD)) \
              / max(np.mean(y_rf > EXCEEDANCE_THRESHOLD), 1e-9)

    print(f"{h:>3}  {rmse_rf:>9.4f}  {r2_rf:>7.4f}  {exc_rf*100:>8.2f}%")
    horizon_rows.append(dict(h=h, rmse_rf=rmse_rf, r2_rf=r2_rf, exc_rf=exc_rf))

horizon_df = pd.DataFrame(horizon_rows).set_index('h')

# ── Plot ──────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(10, 4))

axes[0].plot(horizon_df.index, horizon_df['rmse_rf'], marker='s', color='tab:orange', label='RF')
axes[0].set_xlabel('Prediction horizon (hours ahead)')
axes[0].set_ylabel('Holdout RMSE')
axes[0].set_title('RMSE vs horizon')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].plot(horizon_df.index, horizon_df['exc_rf'] * 100, marker='s', color='tab:orange', label='RF')
axes[1].set_xlabel('Prediction horizon (hours ahead)')
axes[1].set_ylabel('Exceedance recall (%)')
axes[1].set_title('Exceedance recall vs horizon')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.suptitle('Q2 — RF multi-step-ahead performance (production-valid)', fontsize=12)
plt.tight_layout()
plt.show()

# %% [markdown]
# ---
# ## Phase 11 — Step 20: Q1 — can we predict % Silica every minute?
# Ground truth is measured hourly only. "Every minute" means the soft sensor
# outputs an updated prediction as new 20s sensor readings arrive, without
# waiting for the hour to close.
#
# Approach: rolling-window deployment (no retraining).
# At each minute t: trailing 60-min mean/std for all sensor features;
# hourly-only features (lab lags, anomaly flags, silica_feed) forward-filled
# from the last closed hour. The existing RF sees an hourly-style feature
# vector at every minute — no architecture change required.
#
# Feature set: FEATURE_COLS_RF_NO_IRON (no iron_conc_t2, no regime dummies).
# This is the production-valid set established in Step 18.
#
# target_t2 leakage check: feat['target_t2'] = target.shift(2), i.e. the lab
# result from 2 hours ago. Forward-filling to the 1-min index gives every
# minute within hour H the value target[H-2], which is always available in
# real time (2h old, well past the 1h40min lab pipeline). No leakage.
#
# Option B (5-min rolling window, retrained) was tested and discarded.
# Root cause: the target is an hourly lab measurement — one value per 60 rows.
# A 5-min window produces features with much shorter temporal support than
# the label they are trying to predict; the features become too noisy and too
# local relative to a target that is already smoothed and aggregated over an
# hour. Hourly-aggregated RMSE degraded from 0.853 to 0.884 vs Option A.
#
# Evaluation:
#   Minute-level : each minute's prediction vs the hourly target repeated 60×
#   Hourly-agg'd : mean of 60 per-minute predictions vs hourly target

# %%
# ── 1. Resample raw data to 1-min ─────────────────────────────────────────────
df_1min     = df.resample('1min').mean().loc[_P10_START:_P10_END]
target_1min = target.reindex(df_1min.index, method='ffill')

print(f"1-min grid: {len(df_1min):,} rows  "
      f"({df_1min.index[0].date()} → {df_1min.index[-1].date()})")
ho_start = feat_holdout.index[0]
print(f"Holdout (R5) rows: {(df_1min.index >= ho_start).sum():,}")

# ── 2. Feature construction helper ────────────────────────────────────────────
# iron_conc_t2 excluded (not in FEATURE_COLS_RF_NO_IRON)
_HOURLY_FFILL = ['silica_feed', 'sf_frozen', 'n_flags', 'is_process_event',
                 'target_t2', 'starch_lag1', 'amina_lag1']


def _build_1min_feat(win_std='60min'):
    """Build 1-min feature matrix matching FEATURE_COLS_RF_NO_IRON.
    Sensor means use a trailing 60-min window (same temporal support as the
    hourly model). Stds also use 60-min (need a meaningful sample size).
    Hourly-only features are forward-filled from the last closed hour."""
    f = pd.DataFrame(index=df_1min.index)

    # Sensor means — trailing 60-min window
    f['starch']    = df_1min['Starch Flow'].rolling('60min').mean()
    f['amina']     = df_1min['Amina Flow'].rolling('60min').mean()
    f['ore_flow']  = df_1min['Ore Pulp Flow'].rolling('60min').mean()
    f['ph']        = df_1min['Ore Pulp pH'].rolling('60min').mean()
    f['density']   = df_1min['Ore Pulp Density'].rolling('60min').mean()
    f['air_mean']  = df_1min[air_cols].rolling('60min').mean().mean(axis=1)
    f['level_mean']= df_1min[level_cols].rolling('60min').mean().mean(axis=1)

    # Sensor stds
    f['col04_air_std'] = df_1min[air_cols[3]].rolling(win_std).std()
    f['col05_air_std'] = df_1min[air_cols[4]].rolling(win_std).std()
    for col in level_cols:
        cname = f'level_std_{col.split()[-2]}'
        f[cname] = df_1min[col].rolling(win_std).std()

    # Hourly-only features: forward-fill from last closed hour
    h_joined = feat[_HOURLY_FFILL].reindex(f.index, method='ffill')
    for col in _HOURLY_FFILL:
        f[col] = h_joined[col]

    # Interaction terms
    f['ph_x_starch'] = f['ph']          * f['starch']
    f['ph_x_amina']  = f['ph']          * f['amina']
    f['sf_x_air']    = f['silica_feed'] * f['air_mean']
    f['sf_x_level']  = f['silica_feed'] * f['level_mean']

    return f


# ── 3. Build features and restrict to R5 holdout ──────────────────────────────
feat_1min_A = _build_1min_feat()

feat_A_ho   = feat_1min_A.loc[ho_start:, FEATURE_COLS_RF_NO_IRON].dropna()
target_A_ho = target_1min.reindex(feat_A_ho.index)

# ── 4. Retrain RF (no iron_conc_t2, no regime dummies) on R1-R4 ───────────────
_df_tr_A, _ = _impute_train_apply(
    feat_base.loc[train_r1r4_idx], feat_base.loc[holdout_idx], IMPUTE_COLS
)
_sw_A = make_sample_weights(y_full.loc[train_r1r4_idx].values, EXCEEDANCE_THRESHOLD, best_w2)
_rf_A = RandomForestRegressor(
    n_estimators=500, max_features=0.5, min_samples_leaf=5,
    max_depth=best_md, n_jobs=-1, random_state=42
)
_rf_A.fit(_df_tr_A[FEATURE_COLS_RF_NO_IRON].values, y_full.loc[train_r1r4_idx].values,
          sample_weight=_sw_A)

preds_A = _rf_A.predict(feat_A_ho.values)

# ── 5. Evaluate ───────────────────────────────────────────────────────────────
# Minute-level metrics
rmse_A_min = np.sqrt(mean_squared_error(target_A_ho, preds_A))
r2_A_min   = r2_score(target_A_ho, preds_A)
exc_A_min  = (np.mean((preds_A > EXCEEDANCE_THRESHOLD) & (target_A_ho > EXCEEDANCE_THRESHOLD))
              / max(np.mean(target_A_ho > EXCEEDANCE_THRESHOLD), 1e-9))

# Hourly-aggregated: mean of 60 per-minute predictions vs hourly target
preds_A_hr  = pd.Series(preds_A, index=feat_A_ho.index).resample('h').mean()
target_A_hr = target_1min.reindex(feat_A_ho.index).resample('h').first()
idx_A       = preds_A_hr.index.intersection(target_A_hr.dropna().index)
rmse_A_hr   = np.sqrt(mean_squared_error(target_A_hr.loc[idx_A], preds_A_hr.loc[idx_A]))
r2_A_hr     = r2_score(target_A_hr.loc[idx_A], preds_A_hr.loc[idx_A])
exc_A_hr    = (np.mean((preds_A_hr.loc[idx_A] > EXCEEDANCE_THRESHOLD)
                       & (target_A_hr.loc[idx_A] > EXCEEDANCE_THRESHOLD))
               / max(np.mean(target_A_hr.loc[idx_A] > EXCEEDANCE_THRESHOLD), 1e-9))

print("\n── Q1: rolling 60-min soft sensor, RF (no iron_conc_t2) ──")
print(f"  Minute-level : RMSE={rmse_A_min:.4f}  R²={r2_A_min:.4f}  "
      f"Exc.recall={exc_A_min:.2%}  n={len(preds_A):,}")
print(f"  Hourly-agg'd : RMSE={rmse_A_hr:.4f}  R²={r2_A_hr:.4f}  "
      f"Exc.recall={exc_A_hr:.2%}  n={len(idx_A)}")
print(f"  Baseline h=0 : RMSE=0.8729 R²=0.4424  Exc.recall=40.74%  Within±0.5pp=49.77%  n=432")

# ── 6. Plot: per-minute predictions vs hourly ground truth ────────────────────
_plot_start = pd.Timestamp('2017-08-23')
_plot_end   = pd.Timestamp('2017-09-06')

fig, ax = plt.subplots(figsize=(14, 4))

preds_s = pd.Series(preds_A, index=feat_A_ho.index)
mask    = (preds_s.index >= _plot_start) & (preds_s.index <= _plot_end)
ax.plot(preds_s.index[mask], preds_s[mask],
        alpha=0.4, lw=0.6, color='tab:orange',
        label='Soft sensor (per-minute, RF no iron_conc_t2)')
tgt_mask = (target.index >= _plot_start) & (target.index <= _plot_end)
ax.step(target.index[tgt_mask], target.loc[tgt_mask], where='post',
        color='black', lw=1.3, label='Hourly ground truth')
ax.axhline(EXCEEDANCE_THRESHOLD, color='red', lw=0.8, ls='--', alpha=0.6,
           label=f'Threshold ({EXCEEDANCE_THRESHOLD}%)')
ax.set_ylabel('% Silica Concentrate')
ax.set_xlabel('Date')
ax.set_title('Q1 — per-minute soft sensor vs hourly ground truth (R5 holdout)')
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
# %% [markdown]
'''
# Option A — Summary

## How it works

- The model is still the hourly-trained RF.
- Raw sensor data arrives every 20 seconds, but it is first collapsed to 1-minute values.
- At each minute, the system looks back over the last 60 minutes and computes hourly-style features such as rolling means and selected stds.
- Hourly-only features, like safe lagged lab values and flags, are forward-filled from the last closed hour.
- That gives one feature vector per minute, which is fed into the RF to produce one prediction per minute.

So Option A is:

> **rolling 60-minute summary → 1 prediction each minute**

Not:

> 1 prediction per 20-second row → then average later

---

## How the metrics are computed

There are two score types:

- **Minute-level:** each minute prediction is compared with the hourly target repeated across that hour.
- **Hourly-aggregated:** the 60 minute predictions inside each hour are averaged, then compared with the true hourly target.

The hourly-aggregated metrics are the fairest comparison with the original hourly RF.

---

## Main strengths

- Very simple and deployable.
- Reuses the hourly model.
- Keeps the input representation close to what the model saw in training.
- Gives engineers a live estimate every minute instead of waiting for the lab cycle.

---

## Main weaknesses / limitations

- It does not create a true minute-resolution target; it gives a minute-updated estimate of the hourly-aligned target.
- Minute-level metrics are based on the same hourly truth repeated many times.
- The 60-minute window makes predictions smoother, but also slower to react.
- RF still tends to under-hit spikes.

---

## Potential improvements

- Evaluate early-warning value, not just RMSE: time to detect bad hours, first threshold crossing, false alarms.
- Compare with simpler baselines like last known lab value or previous hour prediction.
- Try other rolling windows like 30, 45, or 90 minutes.
- Try models that handle extremes better than RF, weighted/quantile approaches.

---

## Bottom line

Option A is a credible minute-updated soft sensor for the hourly silica target. Its value is **faster feedback**, not true minute-level ground truth prediction.
'''
# %% [markdown]
# ── Step 21 — Model interpretation: SHAP on RF (no iron_conc_t2, R5 holdout) ──
# Goal: confirm/challenge the causal story from EDA using SHAP values
#   - beeswarm: ranked feature importance + direction
#   - dependence plots: target_t2 (AR persistence), ph (R5 structural break),
#     amina (check sign confusion from operator-response artifact)
# %%
# Build holdout feature matrix (same imputation as training)
_, feat_ho_imp = _impute_train_apply(
    feat_base.loc[train_r1r4_idx], feat_base.loc[holdout_idx], IMPUTE_COLS
)
X_ho = feat_ho_imp[FEATURE_COLS_RF_NO_IRON].values
feat_names = FEATURE_COLS_RF_NO_IRON

# SHAP TreeExplainer — use the rf trained without iron_conc_t2
explainer  = shap.TreeExplainer(_rf_A)
shap_vals  = explainer.shap_values(X_ho)          # shape (n_holdout, n_features)
shap_df    = pd.DataFrame(shap_vals, columns=feat_names, index=feat_ho_imp.index)

# ── Plot 1: beeswarm (mean |SHAP| ranking + direction) ─────────────────────
shap.summary_plot(
    shap_vals, X_ho,
    feature_names=feat_names,
    max_display=20,
    show=False
)
plt.title('SHAP beeswarm — RF (no iron_conc_t2), R5 holdout', fontsize=12)
plt.tight_layout()
plt.show()

# ── Plot 2: dependence plots — 7 features, 2-row layout ───────────────────
_dep_feats = ['target_t2', 'ph', 'amina', 'air_mean', 'level_mean', 'ore_flow', 'starch']
fig, axes = plt.subplots(2, 4, figsize=(20, 8))
axes_flat = axes.flatten()

for ax, feat in zip(axes_flat, _dep_feats):
    idx = feat_names.index(feat)
    ax.scatter(X_ho[:, idx], shap_vals[:, idx], alpha=0.3, s=8, color='steelblue')
    ax.axhline(0, color='black', linewidth=0.8, linestyle='--')
    ax.set_xlabel(feat)
    ax.set_ylabel('SHAP value')
    ax.set_title(f'SHAP dependence: {feat}')

axes_flat[-1].set_visible(False)  # hide empty 8th panel

plt.suptitle('SHAP dependence plots — RF (no iron_conc_t2), R5 holdout', fontsize=13)
plt.tight_layout()
plt.show()

# ── Mean |SHAP| table (top 15) ─────────────────────────────────────────────
mean_abs_shap = pd.Series(
    np.abs(shap_vals).mean(axis=0), index=feat_names
).sort_values(ascending=False)
print("\nTop 15 features by mean |SHAP|:")
print(mean_abs_shap.head(15).to_string())
# %% [markdown]
#The SHAP results show that the RF is mainly an autoregressive model: `target_t2` overwhelmingly drives predictions, with smaller contextual corrections from the remaining features. 
# Its dependence plot is nearly linear and strongly positive, confirming that recent silica is the model’s main anchor. `n_flags` behaves like an abnormal-state indicator, while `air_mean` 
# looks more like an implicit regime proxy than a clean process lever: rare lower-air setpoints push predictions up, whereas the dense 300–310 band is mostly slightly negative. 
# `ph` shows a clear monotone negative association with predicted silica in R5, which is directionally consistent with process intuition, but not causal proof. 
# `amina` shows the opposite of the simple expected intervention direction, with a threshold-like positive effect above roughly 500, consistent with operator-response confounding. 
# `level_mean` also shows a threshold pattern, with very low levels pushing predictions up and typical or higher levels being mostly neutral to negative.
#  `ore_flow` is weak and non-monotonic, so it is better interpreted as operating-context information than a stable directional driver, and `starch` is similarly nonlinear and likely confounded, with low-to-moderate values pushing up and mid-range values pushing down. 
# Overall, the model behaves more like a state-tracking forecaster with regime-sensitive corrections than a process-causal model.


# %%
# ============================================================
# PRESENTATION PLOTS — DARK STYLE
# Saves 7 PNG files to the project root directory.
# ============================================================

import matplotlib.dates    as mdates
import matplotlib.gridspec as gridspec
from matplotlib.patches    import Patch
import warnings
warnings.filterwarnings('ignore', category=UserWarning)

# ── Palette ─────────────────────────────────────────────────
_BG     = '#0f0f1e'
_AX_BG  = '#141428'
_GRID_C = '#252545'
_TEXT   = '#d0d0e8'
_SPINE  = '#3a3a60'
_BLUE   = '#5bc8f5'
_WHITE  = '#f0f0ff'
_ORANGE = '#ff6b35'
_GREEN  = '#6edd8a'
_AMINA  = '#ffab40'
_PURPLE = '#b388ff'
_YELLOW = '#ffd54f'

_RC = {
    'R1': '#e05252', 'R2': '#f5a623',
    'R3': '#4caf50', 'R4': '#ff9800', 'R5': '#c678dd',
}
_RM = {'R1': 2.595, 'R2': 1.740, 'R3': 1.735, 'R4': 2.080, 'R5': 2.260}
_RB = [
    ('R1', pd.Timestamp('2017-03-29'), pd.Timestamp('2017-05-10')),
    ('R2', pd.Timestamp('2017-05-10'), pd.Timestamp('2017-06-17')),
    ('R3', pd.Timestamp('2017-06-17'), pd.Timestamp('2017-07-31')),
    ('R4', pd.Timestamp('2017-07-31'), pd.Timestamp('2017-08-23')),
    ('R5', pd.Timestamp('2017-08-23'), pd.Timestamp('2017-09-30')),
]
_RD = {'R1': 996, 'R2': 912, 'R3': 1050, 'R4': 552, 'R5': 432}

# ── Style helpers ────────────────────────────────────────────
def _fig(w=14, h=5):
    f = plt.figure(figsize=(w, h), facecolor=_BG)
    f.patch.set_facecolor(_BG)
    return f

def _ax_style(ax, xlabel='', ylabel='', grid=True, datefmt=False):
    ax.set_facecolor(_AX_BG)
    ax.tick_params(colors=_TEXT, labelsize=11, which='both', length=4)
    for s in ax.spines.values():
        s.set_edgecolor(_SPINE)
        s.set_linewidth(0.8)
    if grid:
        ax.grid(color=_GRID_C, linewidth=0.5, alpha=0.8, zorder=0)
    if xlabel:
        ax.set_xlabel(xlabel, color=_TEXT, fontsize=12, labelpad=6)
    if ylabel:
        ax.set_ylabel(ylabel, color=_TEXT, fontsize=12, labelpad=6)
    if datefmt:
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%b'))
        ax.xaxis.set_major_locator(mdates.MonthLocator())
        plt.setp(ax.get_xticklabels(), color=_TEXT)

def _leg(ax, **kw):
    return ax.legend(facecolor=_AX_BG, edgecolor=_SPINE,
                     labelcolor=_TEXT, fontsize=11, **kw)

def _save(fig, name):
    fig.savefig(f'{name}.png', dpi=200, bbox_inches='tight', facecolor=_BG)
    plt.close(fig)
    print(f'  saved  {name}.png')

print('\n── Generating presentation plots ───────────────────────')

# ── Shared series ────────────────────────────────────────────
_roll = target.rolling(168, min_periods=24).mean()
_ymax = float(target.quantile(0.9997)) * 1.18


# ════════════════════════════════════════════════════════════
# PLOT 1 — Target time series + rolling mean
# ════════════════════════════════════════════════════════════
fig = _fig(16, 5)
ax  = fig.add_subplot(111)
fig.subplots_adjust(left=0.06, right=0.97, top=0.88, bottom=0.12)

ax.fill_between(target.index, target.values, alpha=0.07, color=_BLUE, zorder=1)
ax.plot(target.index, target.values,
        color=_BLUE, alpha=0.20, linewidth=0.5, zorder=2)
ax.plot(_roll.index, _roll.values,
        color=_WHITE, linewidth=2.5, zorder=3, label='Média móvel 7 dias')
ax.axhline(3.5, color=_ORANGE, linewidth=1.5, linestyle='--',
           zorder=4, alpha=0.85, label='Limiar de crise (3.5%)')

ax.annotate(
    'Período mais volátil\n(Abril – Maio)',
    xy=(pd.Timestamp('2017-04-28'), 3.9),
    xytext=(pd.Timestamp('2017-04-08'), 5.5),
    color=_TEXT, fontsize=11, ha='center',
    arrowprops=dict(arrowstyle='->', color=_ORANGE, lw=1.5,
                    connectionstyle='arc3,rad=0.25'),
)
ax.annotate(
    'Período mais estável\n(Junho)',
    xy=(pd.Timestamp('2017-06-22'), 1.8),
    xytext=(pd.Timestamp('2017-07-06'), 0.45),
    color=_TEXT, fontsize=11, ha='center',
    arrowprops=dict(arrowstyle='->', color=_GREEN, lw=1.5,
                    connectionstyle='arc3,rad=-0.25'),
)

_ax_style(ax, ylabel='% Sílica no Concentrado', datefmt=True)
ax.set_ylim(0, _ymax)
_leg(ax, loc='upper right')
fig.suptitle('Variável Alvo — % Sílica no Concentrado  (Mar–Set 2017)',
             color=_TEXT, fontsize=14, y=0.98)
_save(fig, 'plot_01_target_series')


# ════════════════════════════════════════════════════════════
# PLOT 2 — Regime bands + medians + event annotations
# ════════════════════════════════════════════════════════════
_EVENTS = {
    'R1': 'Pós-parada\nSílica mediana: 2.60%',
    'R2': 'Amido +56%\nMediana: 1.74%',
    'R3': 'Melhor período\nMediana: 1.74%',
    'R4': 'Fluxo instável\nMediana: 2.08%',
    'R5': 'pH cai −0.65\nMediana: 2.26%',
}

fig = _fig(18, 6)
ax  = fig.add_subplot(111)
fig.subplots_adjust(left=0.05, right=0.97, top=0.85, bottom=0.10)

ax.fill_between(target.index, target.values, alpha=0.07, color=_BLUE, zorder=1)
ax.plot(target.index, target.values,
        color=_BLUE, alpha=0.18, linewidth=0.5, zorder=2)
ax.plot(_roll.index, _roll.values,
        color=_WHITE, linewidth=2.5, zorder=3)
ax.axhline(3.5, color=_ORANGE, linewidth=1.0, linestyle='--',
           zorder=4, alpha=0.65)

for rname, r_start, r_end in _RB:
    col = _RC[rname]
    med = _RM[rname]
    ax.axvspan(r_start, r_end, alpha=0.18, color=col, zorder=0)
    ax.plot([r_start, r_end], [med, med],
            color=col, linewidth=2.0, linestyle=':', alpha=0.95, zorder=5)
    mid_x = r_start + (r_end - r_start) / 2
    ax.text(mid_x, _ymax * 0.97, rname,
            color=col, fontsize=11, ha='center', va='top',
            fontweight='bold', zorder=6)
    ax.text(mid_x, _ymax * 0.87, _EVENTS[rname],
            color=col, fontsize=8.5, ha='center', va='top',
            alpha=0.92, zorder=6, linespacing=1.4)

_ax_style(ax, ylabel='% Sílica no Concentrado', datefmt=True)
ax.set_ylim(0, _ymax)
fig.suptitle('Os 5 Regimes Operacionais — A História da Planta nos Dados',
             color=_TEXT, fontsize=14, y=0.98)
_save(fig, 'plot_02_regimes')


# ════════════════════════════════════════════════════════════
# PLOT 3 — Scatter target(t-2h) vs target(t)
# ════════════════════════════════════════════════════════════
_sc = pd.concat([target.shift(2).rename('lag2'), target.rename('now')],
                axis=1).dropna()

fig = _fig(8, 7)
ax  = fig.add_subplot(111)
fig.subplots_adjust(left=0.12, right=0.95, top=0.88, bottom=0.11)

ax.scatter(_sc['lag2'], _sc['now'],
           color=_BLUE, alpha=0.12, s=5, zorder=2)

_m, _b = np.polyfit(_sc['lag2'], _sc['now'], 1)
_xline = np.linspace(_sc['lag2'].min(), _sc['lag2'].max(), 300)
ax.plot(_xline, _m * _xline + _b,
        color=_PURPLE, linewidth=2.5, zorder=3, label='Regressão linear')

_r_val = _sc['lag2'].corr(_sc['now'])
ax.text(0.06, 0.91,
        f'r = {_r_val:.3f}',
        transform=ax.transAxes, color=_PURPLE,
        fontsize=15, fontweight='bold')

_ax_style(ax,
          xlabel='% Sílica no Concentrado — 2 horas atrás',
          ylabel='% Sílica no Concentrado — hora atual')
_leg(ax, loc='lower right')
fig.suptitle('Memória do Processo: Sílica (t−2h) prediz Sílica (t)',
             color=_TEXT, fontsize=14, y=0.97)
_save(fig, 'plot_03_memory_scatter')


# ════════════════════════════════════════════════════════════
# PLOT 4 — CCF: amina vs silica across lags k = -6…+6
#   Convention: corr(silica[t], amina[t-k])
#   k < 0 → amina changes AFTER silica (operator response)
#   k > 0 → amina changes BEFORE silica (proactive control)
# ════════════════════════════════════════════════════════════
_lags  = list(range(-6, 7))
_corrs = [target.corr(amina_hourly.shift(k)) for k in _lags]
_peak_idx = int(np.argmax(_corrs))
_peak_k   = _lags[_peak_idx]
_peak_r   = _corrs[_peak_idx]

fig = _fig(13, 6)
ax  = fig.add_subplot(111)
fig.subplots_adjust(left=0.09, right=0.96, top=0.82, bottom=0.16)

# Background zone shading
ax.axvspan(-6.5, -0.5, color=_AMINA,  alpha=0.06, zorder=0)
ax.axvspan(-0.5,  0.5, color=_WHITE,  alpha=0.04, zorder=0)
ax.axvspan( 0.5,  6.5, color=_BLUE,   alpha=0.04, zorder=0)

# Bars
_bar_colors = [
    _ORANGE if k == _peak_k else (_AMINA if k < 0 else (_BLUE if k > 0 else _WHITE))
    for k in _lags
]
ax.bar(_lags, _corrs, color=_bar_colors, width=0.65, zorder=3, alpha=0.92,
       edgecolor=_BG, linewidth=0.5)

# Zero baseline + k=0 divider
ax.axhline(0, color=_SPINE, linewidth=1.2, zorder=2)
ax.axvline(0, color=_TEXT,  linewidth=1.0, linestyle='--', alpha=0.35, zorder=2)

# Peak annotation
ax.annotate(
    f'Pico: k = {_peak_k}h\nr = {_peak_r:.2f}',
    xy=(_peak_k, _peak_r),
    xytext=(_peak_k - 2.2, _peak_r + 0.04),
    color=_ORANGE, fontsize=13, fontweight='bold', ha='center',
    arrowprops=dict(arrowstyle='->', color=_ORANGE, lw=1.8),
)

# Zone labels (inside axes)
ax.text(0.03, 0.98,
        'Amina reage DEPOIS\n(resposta do operador)',
        transform=ax.transAxes,
        color=_AMINA, fontsize=11,
        ha='left', va='top',
        fontweight='bold', alpha=0.9)

ax.text(0.97, 0.98,
        'Amina muda ANTES\n(controle proativo)',
        transform=ax.transAxes,
        color=_BLUE, fontsize=10,
        ha='right', va='top',
        alpha=0.50)

# x-axis ticks
ax.set_xticks(_lags)
ax.set_xticklabels([str(k) for k in _lags])
ax.set_xlim(-7, 7)

# Subtitle note below x-axis
fig.text(0.5, 0.02,
         'k < 0: amina muda depois da sílica subir  |  k = 0: simultâneo  |  k > 0: amina muda antes (sinal causal)',
         color=_TEXT, fontsize=9, ha='center', alpha=0.55)

_ax_style(ax, xlabel='Defasagem k (horas)', ylabel='Correlação de Pearson  r')
fig.suptitle(
    'Operadores Reagem — Não Previnem\n'
    'A amina aumenta ~3h depois da sílica subir, não antes',
    color=_TEXT, fontsize=14, y=0.97)
_save(fig, 'plot_04_operator_response')


# ════════════════════════════════════════════════════════════
# PLOT 5 — Walk-forward CV schematic
# ════════════════════════════════════════════════════════════

# Cumulative x-positions (hours)
_cum = [0]
for _r in ['R1', 'R2', 'R3', 'R4', 'R5']:
    _cum.append(_cum[-1] + _RD[_r])
_rspan = {r: (_cum[i], _cum[i+1]) for i, r in
          enumerate(['R1', 'R2', 'R3', 'R4', 'R5'])}

# Each row: (y, label, [(regime, frac_start, frac_end, is_val), ...])
_fold_rows = [
    (4, 'Fold 1',  [('R1',0,1,False), ('R2',0,0.5,True)]),
    (3, 'Fold 2',  [('R1',0,1,False), ('R2',0,1,False), ('R3',0,0.5,True)]),
    (2, 'Fold 3',  [('R1',0,1,False), ('R2',0,1,False),
                    ('R3',0,1,False), ('R4',0,0.5,True)]),
    (1, 'Fold 4',  [('R1',0,1,False), ('R2',0,1,False),
                    ('R3',0,1,False), ('R4',0,0.75,False), ('R4',0.75,1,True)]),
    (0, 'Holdout', [('R5',0,1,'hold')]),
]

fig = _fig(16, 5)
ax  = fig.add_subplot(111)
fig.subplots_adjust(left=0.09, right=0.97, top=0.88, bottom=0.12)

_H = 0.55  # bar height

for y, lbl, segs in _fold_rows:
    for r, f0, f1, val in segs:
        rs, re = _rspan[r]
        dur    = re - rs
        x0, x1 = rs + dur * f0, rs + dur * f1
        col    = _RC[r]
        if val == 'hold':
            ax.barh(y, x1 - x0, left=x0, height=_H,
                    color=col, alpha=0.90, zorder=2)
        elif val:
            ax.barh(y, x1 - x0, left=x0, height=_H,
                    color=col, alpha=0.38, hatch='///',
                    edgecolor=_TEXT, linewidth=0.4, zorder=2)
        else:
            ax.barh(y, x1 - x0, left=x0, height=_H,
                    color=col, alpha=0.85, zorder=2)

    _lbl_col = _RC['R5'] if lbl == 'Holdout' else _TEXT
    ax.text(-60, y, lbl, color=_lbl_col, fontsize=11,
            ha='right', va='center',
            fontweight='bold' if lbl == 'Holdout' else 'normal')

# Regime labels on top
for rname in ['R1', 'R2', 'R3', 'R4', 'R5']:
    rs_x, re_x = _rspan[rname]
    ax.text((rs_x + re_x) / 2, 4.65, rname,
            color=_RC[rname], fontsize=12, ha='center', fontweight='bold')

legend_els = [
    Patch(facecolor='#7090a0', alpha=0.85,           label='Treino'),
    Patch(facecolor='#7090a0', alpha=0.38, hatch='///', label='Validação'),
    Patch(facecolor=_RC['R5'], alpha=0.90,            label='Holdout selado (R5)'),
]
ax.legend(handles=legend_els, loc='upper left',
          facecolor=_AX_BG, edgecolor=_SPINE,
          labelcolor=_TEXT, fontsize=7)

_ax_style(ax, grid=False)
ax.set_xlim(-300, _cum[-1] + 80)
ax.set_ylim(-0.55, 5.15)
ax.set_yticks([])
ax.set_xlabel('Tempo de operação (horas acumuladas — R1 a R5)',
              color=_TEXT, fontsize=11, labelpad=6)
for _s in ['left', 'right', 'top']:
    ax.spines[_s].set_visible(False)

fig.suptitle('Estratégia de Validação — Walk-Forward com Holdout Selado',
             color=_TEXT, fontsize=14, y=0.97)
_save(fig, 'plot_05_cv_diagram')


# ════════════════════════════════════════════════════════════
# PLOT 6 — SHAP importance bar chart (production model)
# ════════════════════════════════════════════════════════════

_FEAT_PT = {
    'target_t2':        'Sílica  (t−2h)',
    'n_flags':          'Anomalias simultâneas',
    'air_mean':         'Fluxo de ar médio',
    'amina':            'Amina',
    'ph':               'pH da polpa',
    'col04_air_std':    'Variação ar  Col.04',
    'level_mean':       'Nível médio colunas',
    'ore_flow':         'Vazão de polpa',
    'starch_lag1':      'Amido  (t−1h)',
    'silica_feed':      'Sílica da alimentação',
    'starch':           'Amido',
    'amina_lag1':       'Amina  (t−1h)',
    'density':          'Densidade',
    'ph_x_amina':       'pH × Amina',
    'ph_x_starch':      'pH × Amido',
    'sf_x_air':         'SF × Fluxo de ar',
    'sf_x_level':       'SF × Nível',
    'sf_frozen':        'Sensor SF congelado',
    'is_process_event': 'Evento de processo',
    'col05_air_std':    'Variação ar  Col.05',
}
_SHAP_COL = {
    'target_t2':  _BLUE,
    'n_flags':    _ORANGE,
    'ph':         _GREEN,
    'level_mean': _GREEN,
    'air_mean':   '#7ec8e3',
    'amina':      _YELLOW,
    'amina_lag1': _YELLOW,
    'starch':     _YELLOW,
    'starch_lag1': _YELLOW,
}
_DEF_COL = '#7986cb'

_top = mean_abs_shap.head(10)
_labels = [_FEAT_PT.get(f, f) for f in _top.index]
_colors = [_SHAP_COL.get(f, _DEF_COL) for f in _top.index]

fig = _fig(11, 7)
ax  = fig.add_subplot(111)
fig.subplots_adjust(left=0.32, right=0.95, top=0.88, bottom=0.10)

_bars = ax.barh(range(len(_top)), _top.values[::-1],
                color=_colors[::-1], alpha=0.88,
                height=0.62, zorder=2)

# Value labels at end of each bar
for _i, (_bar, _v) in enumerate(zip(_bars, _top.values[::-1])):
    ax.text(_v + 0.002, _i, f'{_v:.3f}',
            color=_TEXT, fontsize=10, va='center')

ax.set_yticks(range(len(_top)))
ax.set_yticklabels(_labels[::-1], color=_TEXT, fontsize=11)
ax.set_xlabel('Importância média  |SHAP|', color=_TEXT, fontsize=12, labelpad=6)

# Legend for signal types
leg_els = [
    Patch(color=_BLUE,   alpha=0.88, label='Memória do processo'),
    Patch(color=_GREEN,  alpha=0.88, label='Sinal causal limpo'),
    Patch(color=_ORANGE, alpha=0.88, label='Distúrbio do processo'),
    Patch(color=_YELLOW, alpha=0.88, label='Confundido (feedback)'),
    Patch(color=_DEF_COL,alpha=0.88, label='Outras variáveis'),
]
ax.legend(handles=leg_els, loc='lower right',
          facecolor=_AX_BG, edgecolor=_SPINE,
          labelcolor=_TEXT, fontsize=9.5)

_ax_style(ax)
ax.set_xlim(0, _top.values.max() * 1.18)
fig.suptitle('O Que o Modelo Aprendeu — Importância das Variáveis (SHAP)',
             color=_TEXT, fontsize=14, y=0.97)
_save(fig, 'plot_06_shap')


# ════════════════════════════════════════════════════════════
# PLOT 7 — Horizon sweep: RMSE + exceedance recall by h
# ════════════════════════════════════════════════════════════

_hdf = horizon_df.loc[0:3].copy()  # h = 0..3

fig = _fig(11, 5)
ax1 = fig.add_subplot(111)
fig.subplots_adjust(left=0.09, right=0.88, top=0.88, bottom=0.13)
ax2 = ax1.twinx()

_l1, = ax1.plot(_hdf.index, _hdf['rmse_rf'],
                color=_ORANGE, linewidth=2.5, marker='o',
                markersize=8, markerfacecolor=_ORANGE,
                zorder=3, label='Erro médio (RMSE)')
_l2, = ax2.plot(_hdf.index, _hdf['exc_rf'] * 100,
                color=_GREEN, linewidth=2.5, marker='s',
                markersize=8, markerfacecolor=_GREEN,
                zorder=3, label='Crises detectadas (%)')

# Shade h > 2 as "unreliable zone"
ax1.axvspan(2.5, 3.5, alpha=0.12, color=_ORANGE, zorder=0)
ax1.text(3.0, _hdf['rmse_rf'].max() * 0.98,
         'Precisão\ninsuficiente',
         color=_ORANGE, fontsize=9.5, ha='center', va='top', alpha=0.8)

# Mark h=2 as practical horizon
ax1.axvline(2, color=_WHITE, linewidth=1.2, linestyle='--', alpha=0.6, zorder=4)
ax1.text(2.03, 0.1, 'Horizonte\nprático',
         transform=ax1.get_xaxis_transform(),
         color=_TEXT, fontsize=12,
         ha='left', va='top',
         fontweight='bold',
         bbox=dict(boxstyle='round,pad=0.2', fc=_BG, ec='none', alpha=0.85),
         zorder=10)

# Value labels
for _h, _row in _hdf.iterrows():
    ax1.text(_h, _row['rmse_rf'] + 0.008, f'{_row["rmse_rf"]:.2f}',
             color=_ORANGE, fontsize=9.5, ha='center', va='bottom')
    ax2.text(_h, _row['exc_rf'] * 100 + 0.8, f'{_row["exc_rf"]*100:.0f}%',
             color=_GREEN, fontsize=9.5, ha='center', va='bottom')

ax1.set_xlabel('Horas de antecedência (horizonte de previsão)',
               color=_WHITE, fontsize=12, labelpad=6)
ax1.set_ylabel('Erro médio — RMSE (pp)', color=_ORANGE, fontsize=12, labelpad=6)
ax2.set_ylabel('Crises detectadas antecipadamente (%)',
               color=_GREEN, fontsize=12, labelpad=8)

ax1.tick_params(colors=_TEXT, labelsize=11)
ax2.tick_params(colors=_TEXT, labelsize=11)
ax2.yaxis.label.set_color(_GREEN)
ax2.tick_params(axis='y', colors=_GREEN)
ax1.set_xticks([0, 1, 2, 3])
ax1.set_xticklabels(['0h\n(atual)', '1h', '2h', '3h'], color=_TEXT)

for _ax in [ax1, ax2]:
    _ax.set_facecolor(_AX_BG)
    for s in _ax.spines.values():
        s.set_edgecolor(_SPINE)
        s.set_linewidth(0.8)
ax1.grid(color=_GRID_C, linewidth=0.5, alpha=0.8, zorder=0)
ax2.set_facecolor('none')

lines = [_l1, _l2]
ax1.legend(lines, [l.get_label() for l in lines],
           facecolor=_AX_BG, edgecolor=_SPINE,
           labelcolor=_TEXT, fontsize=11, loc='center right')

fig.suptitle('Com Quanto de Antecedência Podemos Prever? — Horizonte Prático: 2 horas',
             color=_TEXT, fontsize=13, y=0.97)
_save(fig, 'plot_07_horizon')

print('\n── All presentation plots saved ────────────────────────')

# %%
