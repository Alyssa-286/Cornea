"""Altair charts for display and matplotlib PNG renderers for download. Data always comes from artifacts."""

from __future__ import annotations

import io
from typing import Any

import altair as alt
import pandas as pd

# Same categorical slots/order as the exported PNGs (blue, orange, aqua) at their dark-mode steps.
FAMILY_COLORS = {"handcrafted": "#3987e5", "dinov2": "#d95926", "hybrid": "#199e70", "baseline": "#8a8985"}
FAMILY_NAMES = {"handcrafted": "Handcrafted", "dinov2": "DINOv2", "hybrid": "Hybrid", "baseline": "Baseline"}
SEQ_BLUE = ["#1b2a3f", "#184f95", "#3987e5", "#9ec5f4"]
TEXT = "#e6edf3"
MUTED = "#9aa7b6"
GRID = "#2a3646"


def _style(chart: alt.Chart) -> alt.Chart:
    return chart.configure_view(strokeWidth=0).configure_axis(
        labelColor=MUTED, titleColor=TEXT, gridColor=GRID, domainColor=GRID, tickColor=GRID, labelFontSize=12, titleFontSize=12
    ).configure_legend(labelColor=TEXT, titleColor=TEXT, labelFontSize=12, titleFontSize=12, orient="bottom")


def comparison_frame(ranked: list[dict[str, Any]]) -> pd.DataFrame:
    df = pd.DataFrame(ranked)
    df["family_name"] = df["family"].map(FAMILY_NAMES)
    df["low"] = df["outer_fold_macro_f1_mean"] - df["outer_fold_macro_f1_sd"]
    df["high"] = df["outer_fold_macro_f1_mean"] + df["outer_fold_macro_f1_sd"]
    df["label"] = df.apply(lambda r: ("★ " if r["selected"] else "") + r["model"], axis=1)
    return df


def comparison_chart(df: pd.DataFrame) -> alt.LayerChart:
    order = df.sort_values("outer_fold_macro_f1_mean", ascending=False)["label"].tolist()
    domain = [FAMILY_NAMES[k] for k in FAMILY_COLORS]
    base = alt.Chart(df).encode(y=alt.Y("label:N", sort=order, title=None, axis=alt.Axis(labelLimit=260)))
    tooltip = [alt.Tooltip("model:N", title="Model"), alt.Tooltip("family_name:N", title="Inputs"),
               alt.Tooltip("outer_fold_macro_f1_mean:Q", title="Mean outer-fold macro-F1", format=".3f"),
               alt.Tooltip("outer_fold_macro_f1_sd:Q", title="SD across folds", format=".3f"),
               alt.Tooltip("oof_macro_f1:Q", title="Pooled OOF macro-F1", format=".3f"),
               alt.Tooltip("oof_balanced_accuracy:Q", title="Balanced accuracy", format=".3f")]
    bars = base.mark_bar(cornerRadiusEnd=4, height=16).encode(
        x=alt.X("outer_fold_macro_f1_mean:Q", title="Mean outer-fold macro-F1 (bar) ± SD (whisker); ◆ pooled OOF macro-F1", scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("family_name:N", title="Inputs", scale=alt.Scale(domain=domain, range=list(FAMILY_COLORS.values()))),
        tooltip=tooltip)
    whiskers = base.mark_rule(color=TEXT, strokeWidth=1.5).encode(x="low:Q", x2="high:Q", tooltip=tooltip)
    points = base.mark_point(shape="diamond", filled=True, size=70, color=TEXT).encode(x="oof_macro_f1:Q", tooltip=tooltip)
    return _style(alt.layer(bars, whiskers, points).properties(height=max(260, 28 * len(df))))


def confusion_chart(matrix: list[list[int]], labels: list[str], title: str) -> alt.LayerChart:
    rows = [{"true": labels[i], "predicted": labels[j], "count": int(v), "row_total": int(sum(matrix[i])),
             "share": (v / sum(matrix[i])) if sum(matrix[i]) else 0.0}
            for i, row in enumerate(matrix) for j, v in enumerate(row)]
    df = pd.DataFrame(rows)
    vmax = int(df["row_total"].max())
    base = alt.Chart(df).encode(x=alt.X("predicted:N", sort=labels, title="Predicted group", axis=alt.Axis(labelAngle=0, orient="top")),
                                y=alt.Y("true:N", sort=labels, title="True group"))
    tooltip = [alt.Tooltip("true:N", title="True"), alt.Tooltip("predicted:N", title="Predicted"),
               alt.Tooltip("count:Q", title="Images"), alt.Tooltip("share:Q", title="Share of true row", format=".0%")]
    heat = base.mark_rect(stroke="#0f1724", strokeWidth=2).encode(
        color=alt.Color("count:Q", scale=alt.Scale(domain=[0, vmax], range=SEQ_BLUE), legend=None), tooltip=tooltip)
    text = base.mark_text(fontSize=18, fontWeight=600).encode(
        text="count:Q", color=alt.condition(alt.datum.count > vmax * 0.55, alt.value("#0b1220"), alt.value(TEXT)), tooltip=tooltip)
    return _style(alt.layer(heat, text).properties(title=title, height=300))


def fold_chart(df: pd.DataFrame) -> alt.Chart:
    """df columns: model, fold, macro_f1, family_name."""
    domain = [FAMILY_NAMES[k] for k in FAMILY_COLORS]
    lines = alt.Chart(df).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=80, filled=True)).encode(
        x=alt.X("fold:O", title="Outer fold"), y=alt.Y("macro_f1:Q", title="Macro-F1 on held-out fold", scale=alt.Scale(domain=[0, 1])),
        detail="model:N", color=alt.Color("family_name:N", title="Inputs", scale=alt.Scale(domain=domain, range=list(FAMILY_COLORS.values()))),
        strokeDash=alt.StrokeDash("model:N", title="Model"),
        tooltip=[alt.Tooltip("model:N", title="Model"), alt.Tooltip("fold:O", title="Fold"), alt.Tooltip("macro_f1:Q", title="Macro-F1", format=".3f")])
    return _style(lines.properties(height=320))


def per_class_chart(df: pd.DataFrame) -> alt.Chart:
    """df columns: class, metric, value."""
    return _style(alt.Chart(df).mark_bar(cornerRadiusEnd=4).encode(
        x=alt.X("value:Q", title="Score (pooled out-of-fold)", scale=alt.Scale(domain=[0, 1])),
        y=alt.Y("metric:N", title=None, sort=["precision", "recall", "f1"]),
        row=alt.Row("class:N", title=None, header=alt.Header(labelColor=TEXT, labelFontSize=13, labelAngle=0, labelAlign="left")),
        color=alt.Color("metric:N", title="Metric", scale=alt.Scale(domain=["precision", "recall", "f1"], range=["#3987e5", "#d95926", "#199e70"])),
        tooltip=[alt.Tooltip("class:N", title="Group"), alt.Tooltip("metric:N", title="Metric"), alt.Tooltip("value:Q", title="Value", format=".3f")],
    ).properties(height=70, width=420))


def probability_chart(probabilities: dict[str, float], predicted: str) -> alt.Chart:
    df = pd.DataFrame({"group": list(probabilities), "probability": list(probabilities.values())})
    df["role"] = df["group"].map(lambda g: "Predicted group" if g == predicted else "Other groups")
    return _style(alt.Chart(df).mark_bar(cornerRadiusEnd=4, height=26).encode(
        x=alt.X("probability:Q", title="Model probability estimate (uncalibrated)", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format=".0%")),
        y=alt.Y("group:N", title="Experimental source group", sort=["h7", "hm7", "m7"]),
        color=alt.Color("role:N", title=None, scale=alt.Scale(domain=["Predicted group", "Other groups"], range=["#2ab5a5", "#4b5a6c"])),
        tooltip=[alt.Tooltip("group:N", title="Group"), alt.Tooltip("probability:Q", title="Probability estimate", format=".3f")],
    ).properties(height=150))


# ------------------------------------------------------------------ PNG downloads (light background for slides/print)

def _png(fig) -> bytes:
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=170, bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)
    return buffer.getvalue()


def confusion_png(matrix: list[list[int]], labels: list[str], title: str) -> bytes:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    vmax = max(sum(r) for r in matrix)
    ax.imshow(matrix, cmap=LinearSegmentedColormap.from_list("b", ["#f4f8fd", "#86b6ef", "#2a78d6", "#0d366b"]), vmin=0, vmax=vmax)
    for i, row in enumerate(matrix):
        for j, v in enumerate(row):
            ax.text(j, i, str(v), ha="center", va="center", fontsize=13, color="white" if v > vmax * 0.55 else "#0b0b0b")
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted group")
    ax.set_ylabel("True group")
    ax.set_title(title, fontsize=10, loc="left")
    return _png(fig)


def probability_png(probabilities: dict[str, float], predicted: str, model_id: str) -> bytes:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 2.4))
    groups = list(probabilities)
    ax.barh(groups, [probabilities[g] for g in groups], color=["#2a78d6" if g == predicted else "#b8c2cc" for g in groups])
    ax.set_xlim(0, 1)
    ax.invert_yaxis()
    ax.set_xlabel("Model probability estimate (uncalibrated)")
    ax.set_title(f"Experimental source-group prediction — not severity\n{model_id}", fontsize=8, loc="left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    return _png(fig)
