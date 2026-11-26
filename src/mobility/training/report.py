"""Turn artifacts/metrics/*.json into reports/results.md and reports/figures/*.png."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from mobility.config import Config

INK, MUTED, ACCENT, ACCENT2, BAND = "#1f2933", "#7b8794", "#2563eb", "#d97706", "#bfdbfe"


def _load(cfg: Config, name: str) -> dict | None:
    p = cfg.artifacts_dir / "metrics" / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


def _style(ax, title: str) -> None:
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=10)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(MUTED)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="y", color="#e4e7eb", linewidth=0.8)
    ax.set_axisbelow(True)


def _demand_figure(cfg: Config, out: Path) -> Path | None:
    p = cfg.artifacts_dir / "demand_test_predictions.parquet"
    if not p.exists():
        return None
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = pd.read_parquet(p)
    zones = pd.read_parquet(cfg.processed_dir / "zones.parquet").set_index("zone_id")
    zone = int(df.groupby("zone_id")["target"].sum().idxmax())
    z = df[df["zone_id"] == zone].sort_values("ts")
    start = z["ts"].min() + pd.Timedelta(days=7)
    z = z[(z["ts"] >= start) & (z["ts"] < start + pd.Timedelta(days=7))]
    x = z["ts"] + pd.Timedelta(hours=1)

    fig, ax = plt.subplots(figsize=(10, 3.6), dpi=150)
    ax.fill_between(x, z["p10"], z["p90"], color=BAND, alpha=0.7, linewidth=0, label="80% band (p10–p90)")
    ax.plot(x, z["target"], color=INK, linewidth=1.3, label="actual pickups")
    ax.plot(x, z["pred"], color=ACCENT, linewidth=1.3, label="LightGBM forecast")
    ax.plot(x, z["naive"], color=ACCENT2, linewidth=1, linestyle="--", alpha=0.8, label="seasonal naive")
    _style(ax, f"Next-hour pickups, {zones.at[zone, 'zone']} (test week, Dec 2024)")
    ax.legend(frameon=False, fontsize=8, ncol=4, loc="upper left", bbox_to_anchor=(0, -0.12))
    fig.tight_layout()
    path = out / "demand_forecast.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def _eta_figure(eta: dict, out: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    buckets = eta["test_mae_by_duration_bucket"]
    names = {
        "historical_od_median": "historical median",
        "lightgbm": "LightGBM",
        "transformer": "Transformer",
    }
    colors = {"historical_od_median": "#cbd2d9", "lightgbm": ACCENT2, "transformer": ACCENT}
    labels = list(next(iter(buckets.values())).keys())
    fig, ax = plt.subplots(figsize=(8, 3.4), dpi=150)
    w = 0.26
    for i, (k, d) in enumerate(buckets.items()):
        xs = [j + (i - 1) * w for j in range(len(labels))]
        ax.bar(xs, [d[b] for b in labels], width=w, color=colors[k], label=names[k])
    ax.set_xticks(range(len(labels)), [f"{b} min" for b in labels])
    ax.set_ylabel("MAE (minutes)", color=MUTED, fontsize=9)
    _style(ax, "ETA error by actual trip length (test, Dec 2024)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    path = out / "eta_by_bucket.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def _fmt(v: float, nd: int = 2) -> str:
    return f"{v:.{nd}f}"


def write_report(cfg: Config) -> str:
    out_dir = cfg.root / "reports"
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    demand, eta, abl = _load(cfg, "demand"), _load(cfg, "eta"), _load(cfg, "ablation")
    val_report = json.loads((cfg.processed_dir / "validation_report.json").read_text())

    lines = [f"# Results ({cfg['name']} config)", ""]
    lines += [
        "All numbers are on held-out data that the model never saw during training or model selection.",
        f"Data: NYC TLC Yellow Taxi, {', '.join(cfg['data']['months'])}. "
        f"{val_report['rows_out']:,} of {val_report['rows_in']:,} trips kept after validation ({val_report['kept_pct']}%).",
        f"Split: train < {cfg['split']['train_end']} ≤ validation < {cfg['split']['val_end']} ≤ test < {cfg['split']['test_end']}.",
        "",
        "## Data validation",
        "",
        "| Rule | Rows removed |",
        "|---|---:|",
    ]
    lines += [f"| `{k}` | {v:,} |" for k, v in val_report["dropped_by_rule"].items()]

    if demand:
        r = demand["results"]
        lines += [
            "",
            f"## Demand: next-hour pickups per zone ({demand['n_zones']} zones)",
            "",
            "| Model | MAE | RMSE | WAPE | 80% band coverage |",
            "|---|---:|---:|---:|---:|",
        ]
        for name, label in (
            ("seasonal_naive", "Seasonal naive (same hour last week)"),
            ("lightgbm", "LightGBM (Poisson)"),
        ):
            t = r[f"test/{name}"]
            cov = f"{100 * t['coverage_80']:.1f}%" if "coverage_80" in t else "–"
            lines.append(
                f"| {label} | {_fmt(t['mae'])} | {_fmt(t['rmse'])} | {100 * t['wape']:.1f}% | {cov} |"
            )
        imp = list(demand["feature_importance"].items())[:5]
        lines += ["", "Top features by gain: " + ", ".join(f"`{k}` ({100 * v:.0f}%)" for k, v in imp) + "."]
        if _demand_figure(cfg, fig_dir):
            lines += ["", "![demand forecast](figures/demand_forecast.png)"]

    if eta:
        r = eta["results"]
        lines += [
            "",
            "## ETA: trip duration",
            "",
            "| Model | MAE (min) | MAPE | p50 abs err | p90 abs err | Latency p50, 1 request |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        labels = {
            "global_median": "Global median",
            "historical_od_median": "Historical median by OD pair + time",
            "lightgbm": "LightGBM",
            "transformer": f"Transformer ({eta['transformer_params']:,} params)",
        }
        for name, label in labels.items():
            t = r[f"test/{name}"]
            lat = eta["latency_p50_ms"].get(name)
            lat_s = f"{lat:.2f} ms" if lat is not None else "–"
            sel = " **(served)**" if name == eta["selected"] else ""
            lines.append(
                f"| {label}{sel} | {_fmt(t['mae'])} | {100 * t['mape']:.1f}% | {_fmt(t['p50_abs_err'])} | {_fmt(t['p90_abs_err'])} | {lat_s} |"
            )
        lines += [
            "",
            f"Training time on a laptop CPU: LightGBM {eta['fit_seconds']['lightgbm']:.0f}s, "
            f"Transformer {eta['fit_seconds']['transformer']:.0f}s.",
        ]
        _eta_figure(eta, fig_dir)
        lines += ["", "![eta by bucket](figures/eta_by_bucket.png)"]

    if abl:
        lines += [
            "",
            f"## Transformer ablation ({abl['epochs']} epochs, {abl.get('train_rows', 0):,} training trips per variant)",
            "",
            "| Variant | Test MAE (min) | Δ vs full | Params | Train time |",
            "|---|---:|---:|---:|---:|",
        ]
        for name, v in abl["results"].items():
            lines.append(
                f"| `{name}` | {_fmt(v['test_mae'], 3)} | {v['delta_vs_full_pct']:+.2f}% | {v['params']:,} | {v['fit_seconds']:.0f}s |"
            )

    text = "\n".join(lines) + "\n"
    (out_dir / "results.md").write_text(text)
    return text
