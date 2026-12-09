"""Pitcher's-eye release point graphics.

Draws release points the way you would see them standing behind the mound:
a pitcher silhouette on a to-scale mound, with every pitch plotted where the
ball left the hand (TrackMan RelSide / RelHeight, in feet) and colored by pitch
type. Also a side-view extension graphic ("how far down the mound he lets go").

TrackMan RelSide is positive toward the pitcher's right (third-base side), so a
right-hander's release sits at positive x. From behind the mound that is on the
right of the picture; from the hitter's side it is mirrored.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Polygon, Circle, FancyBboxPatch, Rectangle
from matplotlib.lines import Line2D

# Same pitch colors the Pitch Break Plot uses, so a pitch keeps its color across graphics.
RELEASE_PITCH_COLORS = {
    "FB": "#1f77b4",
    "SI": "#17becf",
    "FC": "#ff9f1c",
    "SL": "#e63946",
    "CU": "#9d5bd6",
    "CH": "#2a9d8f",
    "SW": "#b56576",
    "SP": "#f4d35e",
}
PITCH_NAMES = {
    "FB": "Four-Seam", "SI": "Sinker", "FC": "Cutter", "SL": "Slider",
    "CU": "Curveball", "CH": "Changeup", "SW": "Sweeper", "SP": "Splitter",
}

BG = "#100D0C"
PANEL = "#181412"
CARD = "#211C1A"
CARD_EDGE = "#4E4036"
INK = "#FFF7E8"
INK_MUTED = "#CDBFAF"
GOLD = "#C7A45D"
SKY_TOP = "#0E1420"
SKY_BOTTOM = "#1B2232"
GRASS = "#1E3A22"
GRASS_DARK = "#16301B"
DIRT = "#8A5A3B"
DIRT_DARK = "#6E4630"
SILHOUETTE = "#2A2523"
SILHOUETTE_EDGE = "#5A4C42"

MOUND_HEIGHT_FT = 10 / 12      # 10 inches above home plate
MOUND_RADIUS_FT = 9.0          # 18 ft diameter
RUBBER_HALF_WIDTH_FT = 1.0     # 24 inch rubber


def _pitch_color(pitch: str) -> str:
    return RELEASE_PITCH_COLORS.get(str(pitch), "#CDBFAF")


def _ft_in(value_ft: float) -> str:
    if value_ft is None or not np.isfinite(value_ft):
        return "--"
    total_in = int(round(value_ft * 12))
    sign = "-" if total_in < 0 else ""
    total_in = abs(total_in)
    return f"{sign}{total_in // 12}'{total_in % 12}\""


def _throws(df: pd.DataFrame) -> str:
    if "PitcherThrows" in df.columns and df["PitcherThrows"].notna().any():
        val = str(df["PitcherThrows"].dropna().mode().iloc[0]).upper()
        if val.startswith("L"):
            return "L"
        if val.startswith("R"):
            return "R"
    # Fall back on the data: right-handers release on the positive side.
    return "R" if pd.to_numeric(df["RelS"], errors="coerce").mean() >= 0 else "L"


def _clean_release_df(pitcher_df: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in ["pitch_abbr", "RelS", "RelH", "Ext", "PitcherThrows"] if c in pitcher_df.columns]
    if "RelS" not in cols or "RelH" not in cols:
        return pd.DataFrame(columns=["pitch_abbr", "RelS", "RelH"])
    df = pitcher_df[cols].copy()
    if "pitch_abbr" not in df.columns:
        df["pitch_abbr"] = "P"
    df["pitch_abbr"] = df["pitch_abbr"].fillna("UN").astype(str)
    df["RelS"] = pd.to_numeric(df["RelS"], errors="coerce")
    df["RelH"] = pd.to_numeric(df["RelH"], errors="coerce")
    if "Ext" in df.columns:
        df["Ext"] = pd.to_numeric(df["Ext"], errors="coerce")
    df = df.dropna(subset=["RelS", "RelH"])
    # Drop obvious tracking glitches (a release 10 ft off the rubber is not a release).
    df = df[df["RelS"].between(-6, 6) & df["RelH"].between(1, 8.5)]
    return df


def estimate_arm_slot(rel_side: float, rel_height: float, throws: str) -> tuple[float, str]:
    """Rough arm angle from an assumed shoulder spot to the average release point.

    The shoulder is placed where an average college pitcher's throwing shoulder
    sits at release (about 4.75 ft up, a foot off the rubber center toward
    the arm side). 90 degrees is straight over the top, 0 is sidearm.
    """
    sign = 1 if throws == "R" else -1
    shoulder_x, shoulder_y = sign * 1.0, 4.75
    dx = abs(rel_side - shoulder_x)
    dy = rel_height - shoulder_y
    angle = float(np.degrees(np.arctan2(dy, max(dx, 1e-6))))
    if angle >= 60:
        slot = "Over the top"
    elif angle >= 45:
        slot = "High three-quarter"
    elif angle >= 30:
        slot = "Three-quarter"
    elif angle >= 15:
        slot = "Low three-quarter"
    elif angle >= -5:
        slot = "Sidearm"
    else:
        slot = "Submarine"
    return angle, slot


def release_summary(pitcher_df: pd.DataFrame) -> pd.DataFrame:
    """Per-pitch release averages and spread (inches) for the graphic's side panel."""
    df = _clean_release_df(pitcher_df)
    if df.empty:
        return pd.DataFrame()
    agg = {"N": ("RelS", "size"), "RelS": ("RelS", "mean"), "RelH": ("RelH", "mean"),
           "RelS_sd": ("RelS", "std"), "RelH_sd": ("RelH", "std")}
    if "Ext" in df.columns:
        agg["Ext"] = ("Ext", "mean")
    out = df.groupby("pitch_abbr").agg(**agg).reset_index().sort_values("N", ascending=False)
    out["Spread_in"] = np.sqrt(out["RelS_sd"].fillna(0) ** 2 + out["RelH_sd"].fillna(0) ** 2) * 12
    return out


def _draw_backdrop(ax, x_lim: float, y_top: float):
    # Sky gradient behind everything, then outfield grass, then the mound.
    grad = np.linspace(0, 1, 256).reshape(-1, 1)
    from matplotlib.colors import LinearSegmentedColormap
    sky = LinearSegmentedColormap.from_list("sky", [SKY_BOTTOM, SKY_TOP])
    ax.imshow(grad, extent=(-x_lim, x_lim, 0.4, y_top), origin="lower", cmap=sky,
              aspect="auto", zorder=0)
    ax.add_patch(Rectangle((-x_lim, -0.6), 2 * x_lim, 1.0, facecolor=GRASS, edgecolor="none", zorder=1))
    for i, x0 in enumerate(np.arange(-x_lim, x_lim, 1.5)):
        if i % 2:
            ax.add_patch(Rectangle((x0, -0.6), 1.5, 1.0, facecolor=GRASS_DARK, edgecolor="none", zorder=1))

    # Mound as a low dome: 18 ft across, 10 in high at the rubber.
    xs = np.linspace(-MOUND_RADIUS_FT, MOUND_RADIUS_FT, 200)
    ys = MOUND_HEIGHT_FT * np.clip(1 - (xs / MOUND_RADIUS_FT) ** 2, 0, None) ** 0.6
    mound = np.column_stack([np.r_[xs, xs[::-1]], np.r_[ys, np.full_like(xs, -0.6)]])
    ax.add_patch(Polygon(mound, closed=True, facecolor=DIRT, edgecolor=DIRT_DARK, linewidth=1.2, zorder=2))
    ax.add_patch(Rectangle((-RUBBER_HALF_WIDTH_FT, MOUND_HEIGHT_FT - 0.03), 2 * RUBBER_HALF_WIDTH_FT, 0.09,
                           facecolor="#F4EFE6", edgecolor="#B9AFA2", linewidth=0.8, zorder=3))


def _draw_pitcher(ax, rel_x: float, rel_y: float, arm_sign: int):
    """A flat, stylized pitcher seen from behind, throwing arm reaching the average release."""
    ground = MOUND_HEIGHT_FT
    body_x = arm_sign * 0.35
    hip_y = ground + 2.85
    shoulder_y = 4.75
    sh_half = 0.72
    kw = dict(facecolor=SILHOUETTE, edgecolor=SILHOUETTE_EDGE, linewidth=1.0, zorder=4, alpha=0.95)

    # Legs: back (pivot) leg on the rubber, stride leg reaching toward home (into the picture).
    ax.add_patch(Polygon([[body_x + arm_sign * 0.05, hip_y], [body_x + arm_sign * 0.45, hip_y - 0.1],
                          [body_x + arm_sign * 0.75, ground + 0.05], [body_x + arm_sign * 0.40, ground + 0.05]], **kw))
    ax.add_patch(Polygon([[body_x - arm_sign * 0.05, hip_y], [body_x - arm_sign * 0.40, hip_y - 0.05],
                          [body_x - arm_sign * 1.05, ground + 0.05], [body_x - arm_sign * 0.70, ground + 0.05]], **kw))
    # Torso, leaning a touch toward the glove side as he drives through.
    lean = -arm_sign * 0.12
    ax.add_patch(Polygon([[body_x - 0.36, hip_y], [body_x + 0.36, hip_y],
                          [body_x + sh_half + lean, shoulder_y], [body_x - sh_half + lean, shoulder_y]], **kw))
    # Head + cap brim.
    head_x, head_y = body_x + lean * 1.4, shoulder_y + 0.55
    ax.add_patch(Circle((head_x, head_y), 0.33, **kw))
    ax.add_patch(Polygon([[head_x - 0.34, head_y + 0.05], [head_x + 0.34, head_y + 0.05],
                          [head_x + 0.30, head_y + 0.30], [head_x - 0.30, head_y + 0.30]],
                         facecolor="#3B1414", edgecolor=SILHOUETTE_EDGE, linewidth=1.0, zorder=4))

    # Glove arm tucked on the glove side.
    g_sh = np.array([body_x - arm_sign * sh_half + lean, shoulder_y - 0.1])
    g_el = g_sh + np.array([-arm_sign * 0.45, -0.75])
    g_hd = g_el + np.array([arm_sign * 0.45, 0.25])
    ax.plot(*np.c_[g_sh, g_el, g_hd], color=SILHOUETTE, linewidth=11, solid_capstyle="round", zorder=4)
    ax.add_patch(Ellipse(g_hd, 0.42, 0.34, facecolor="#5C3A22", edgecolor=SILHOUETTE_EDGE, zorder=4))

    # Throwing arm: shoulder -> elbow -> hand at the average release point.
    t_sh = np.array([body_x + arm_sign * sh_half + lean, shoulder_y - 0.05])
    hand = np.array([rel_x, rel_y])
    mid = (t_sh + hand) / 2
    v = hand - t_sh
    perp = np.array([-v[1], v[0]]) / max(np.linalg.norm(v), 1e-6)
    if perp[1] < 0:
        perp = -perp
    elbow = mid - perp * 0.18 * np.linalg.norm(v)
    ax.plot(*np.c_[t_sh, elbow, hand], color=SILHOUETTE, linewidth=10, solid_capstyle="round", zorder=4)
    ax.plot(*np.c_[t_sh, elbow, hand], color=SILHOUETTE_EDGE, linewidth=1.0, alpha=0.6, zorder=4)
    return t_sh


def build_pitchers_eye_release_figure(pitcher_df: pd.DataFrame, pitcher_name: str = "",
                                      view: str = "mound", subtitle: str = ""):
    """Release points drawn on a to-scale pitcher and mound.

    view="mound": standing behind the pitcher (his arm side is his arm side).
    view="hitter": standing in the box looking out (mirrored).
    """
    df = _clean_release_df(pitcher_df)
    fig = plt.figure(figsize=(13.2, 8.4))
    fig.patch.set_facecolor(BG)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.75, 1.0], height_ratios=[1.0, 1.0], left=0.035, right=0.975,
                          top=0.87, bottom=0.05, wspace=0.06, hspace=0.12)
    ax = fig.add_subplot(gs[:, 0])
    axz = fig.add_subplot(gs[0, 1])
    ax_key = fig.add_subplot(gs[1, 1])
    ax_key.set_facecolor(BG)
    ax_key.axis("off")

    if df.empty:
        ax.set_facecolor(PANEL)
        ax.text(0.5, 0.5, "No release data", ha="center", va="center", color=INK,
                fontsize=14, transform=ax.transAxes)
        ax.set_axis_off()
        axz.set_axis_off()
        return fig

    throws = _throws(df)
    flip = -1.0 if view == "hitter" else 1.0
    df = df.copy()
    df["x"] = df["RelS"] * flip
    arm_sign = int(np.sign(df["x"].mean()) or 1)

    summary = release_summary(pitcher_df)
    summary["x"] = summary["RelS"] * flip
    mean_x, mean_y = float(df["x"].mean()), float(df["RelH"].mean())
    angle, slot = estimate_arm_slot(float(df["RelS"].mean()), mean_y, throws)

    x_lim = max(4.6, float(df["x"].abs().quantile(0.99)) + 1.2)
    y_top = max(7.6, float(df["RelH"].quantile(0.99)) + 1.0)
    _draw_backdrop(ax, x_lim, y_top)
    shoulder = _draw_pitcher(ax, mean_x, mean_y, arm_sign)

    # Arm slot guide: a dashed arc from the shoulder showing the angle.
    ax.plot([shoulder[0], shoulder[0] + arm_sign * 1.6], [shoulder[1], shoulder[1]],
            color=GOLD, linewidth=1.0, linestyle=(0, (3, 3)), alpha=0.55, zorder=5)
    theta = np.radians(np.linspace(0, angle, 40))
    r = 1.05
    ax.plot(shoulder[0] + arm_sign * r * np.cos(theta), shoulder[1] + r * np.sin(theta),
            color=GOLD, linewidth=1.4, alpha=0.85, zorder=5)
    mid_t = np.radians(angle / 2)
    ax.text(shoulder[0] + arm_sign * (r + 0.28) * np.cos(mid_t), shoulder[1] + (r + 0.28) * np.sin(mid_t) - 0.05,
            f"{angle:.0f}°", color=GOLD, fontsize=10, fontweight="bold", ha="center", va="center", zorder=6)

    # Every pitch, then a 1-SD consistency ellipse, then the labeled average per pitch type.
    order = summary["pitch_abbr"].tolist()
    for pitch in order:
        sub = df[df["pitch_abbr"] == pitch]
        ax.scatter(sub["x"], sub["RelH"], s=30, color=_pitch_color(pitch), alpha=0.55,
                   edgecolor=BG, linewidth=0.4, zorder=7)
    for _, row in summary.iterrows():
        if row["N"] >= 5 and np.isfinite(row["RelS_sd"]) and np.isfinite(row["RelH_sd"]):
            ax.add_patch(Ellipse((row["x"], row["RelH"]), 2 * row["RelS_sd"], 2 * row["RelH_sd"],
                                 facecolor="none", edgecolor=_pitch_color(row["pitch_abbr"]),
                                 linewidth=1.4, alpha=0.9, zorder=8))
    for _, row in summary.iterrows():
        ax.scatter(row["x"], row["RelH"], s=110, color=_pitch_color(row["pitch_abbr"]), edgecolor=INK,
                   linewidth=1.2, zorder=9)

    # Release window: a gold box on the full view, blown up in an inset on the glove side.
    qx = df["x"].quantile([0.01, 0.99]).to_numpy(dtype=float)
    qy = df["RelH"].quantile([0.01, 0.99]).to_numpy(dtype=float)
    half = max(0.35, (qx[1] - qx[0]) / 2 + 0.12, (qy[1] - qy[0]) / 2 + 0.12)
    cx = float(qx.mean())
    cy = float(qy.mean())
    ax.add_patch(Rectangle((cx - half, cy - half), 2 * half, 2 * half, facecolor="none", edgecolor=GOLD,
                           linewidth=1.3, linestyle=(0, (4, 2)), zorder=11))
    axz.set_facecolor("#0B0F18")
    for pitch in order:
        sub = df[df["pitch_abbr"] == pitch]
        axz.scatter(sub["x"], sub["RelH"], s=14, color=_pitch_color(pitch), alpha=0.55, edgecolor="none", zorder=3)
    for _, row in summary.iterrows():
        c = _pitch_color(row["pitch_abbr"])
        if row["N"] >= 5 and np.isfinite(row["RelS_sd"]) and np.isfinite(row["RelH_sd"]):
            axz.add_patch(Ellipse((row["x"], row["RelH"]), 2 * row["RelS_sd"], 2 * row["RelH_sd"],
                                  facecolor="none", edgecolor=c, linewidth=1.6, zorder=4))
        axz.scatter(row["x"], row["RelH"], s=120, color=c, edgecolor=INK, linewidth=1.3, zorder=5)
    # Labels in a tidy column beside the cloud, with leader lines, ordered by height.
    lab = summary.sort_values("RelH", ascending=False).reset_index(drop=True)
    n_lab = len(lab)
    lab_x = cx - arm_sign * half * 0.80
    ys_lab = np.linspace(cy + half * 0.75, cy - half * 0.75, n_lab) if n_lab > 1 else np.array([cy])
    for (_, row), ly in zip(lab.iterrows(), ys_lab):
        c = _pitch_color(row["pitch_abbr"])
        axz.plot([row["x"], lab_x], [row["RelH"], ly], color=c, linewidth=0.9, alpha=0.8, zorder=4)
        axz.text(lab_x, ly, row["pitch_abbr"], color=INK, fontsize=10, fontweight="bold",
                 ha="right" if arm_sign > 0 else "left", va="center", zorder=6,
                 bbox=dict(boxstyle="round,pad=0.2", facecolor=BG, edgecolor=c, linewidth=1.1))
    axz.set_xlim(cx - half, cx + half)
    axz.set_ylim(cy - half, cy + half)
    axz.set_aspect("equal", adjustable="box")
    ticks = np.arange(-24, 25, 6) / 12.0
    axz.set_xticks(cx + ticks[np.abs(ticks) < half])
    axz.set_yticks(cy + ticks[np.abs(ticks) < half])
    axz.set_xticklabels([])
    axz.set_yticklabels([])
    axz.tick_params(length=0)
    axz.grid(True, color=GOLD, alpha=0.14, linewidth=0.7)
    for spine in axz.spines.values():
        spine.set_color(GOLD)
        spine.set_linewidth(1.3)
    axz.set_title("Release window, zoomed in  (grid lines every 6 in)", color=INK, fontsize=10, fontweight="bold", pad=6, loc="left")
    # Connector from the box to the inset.
    from matplotlib.patches import ConnectionPatch
    for (xa, ya) in [(cx + half, cy + half), (cx + half, cy - half)]:
        xb = 0.0
        yb = 1.0 if ya > cy else 0.0
        ax.add_artist(ConnectionPatch(xyA=(xa, ya), coordsA=ax.transData, xyB=(xb, yb), coordsB=axz.transAxes,
                                      color=GOLD, linewidth=0.8, alpha=0.5, zorder=10))

    # Height ruler on the glove side.
    ruler_x = arm_sign * (x_lim - 0.35)
    for h in range(1, int(y_top) + 1):
        ax.plot([ruler_x - 0.12, ruler_x + 0.12], [h, h], color=INK_MUTED, linewidth=1.0, alpha=0.7, zorder=5)
        ax.text(ruler_x - arm_sign * 0.22, h, f"{h}'", color=INK_MUTED, fontsize=8.5,
                ha="right" if arm_sign > 0 else "left", va="center", zorder=5)
    ax.plot([ruler_x, ruler_x], [0, int(y_top)], color=INK_MUTED, linewidth=1.0, alpha=0.5, zorder=5)

    ax.text(0, y_top - 0.25, "home plate  ▲  60' 6\" away" if view == "mound" else "▼  you are the hitter",
            color=INK_MUTED, fontsize=9, ha="center", va="top", alpha=0.8, zorder=5)
    side_word = "3B side" if throws == "R" else "1B side"
    other_word = "1B side" if throws == "R" else "3B side"
    ax.text(arm_sign * (x_lim - 0.2), -0.35, f"{side_word} →" if arm_sign > 0 else f"← {side_word}",
            color=INK, fontsize=8.5, ha="right" if arm_sign > 0 else "left", va="center", zorder=5, alpha=0.8)
    ax.text(-arm_sign * (x_lim - 0.2), -0.35, f"← {other_word}" if arm_sign > 0 else f"{other_word} →",
            color=INK, fontsize=8.5, ha="left" if arm_sign > 0 else "right", va="center", zorder=5, alpha=0.8)

    ax.set_xlim(-x_lim, x_lim)
    ax.set_ylim(-0.6, y_top)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color(GOLD)
        spine.set_linewidth(1.0)

    # Title block.
    view_label = "Pitcher's-eye view (behind the mound)" if view == "mound" else "Hitter's-eye view (from the box)"
    hand_word = "RHP" if throws == "R" else "LHP"
    title = f"{pitcher_name}  ·  Release Point" if pitcher_name else "Release Point"
    fig.text(0.04, 0.955, title, color=INK, fontsize=18, fontweight="bold", ha="left", va="center")
    fig.text(0.04, 0.905, f"{view_label}  ·  {hand_word}  ·  {len(df)} pitches, drawn to scale in feet"
             + (f"  ·  {subtitle}" if subtitle else ""),
             color=INK_MUTED, fontsize=10, ha="left", va="center")

    # Side panel: arm slot + per-pitch cards.
    ax_key.set_xlim(0, 1)
    ax_key.set_ylim(0, 1)
    ax_key.add_patch(FancyBboxPatch((0.02, 0.76), 0.96, 0.23, boxstyle="round,pad=0.005,rounding_size=0.02",
                                    facecolor=CARD, edgecolor=GOLD, linewidth=1.0))
    ax_key.text(0.06, 0.945, "EST. ARM SLOT", color=INK_MUTED, fontsize=8, fontweight="bold", va="center")
    ax_key.text(0.06, 0.87, f"{slot}", color=INK, fontsize=13, fontweight="bold", va="center")
    ax_key.text(0.94, 0.87, f"~{angle:.0f}°", color=GOLD, fontsize=13, fontweight="bold", va="center", ha="right")
    ax_key.text(0.06, 0.795, f"Avg release {_ft_in(mean_y)} high, {_ft_in(abs(df['RelS'].mean()))} off center",
                color=INK_MUTED, fontsize=7.8, va="center")

    # How tightly the different pitches come out of the same window (lower hides pitch type better).
    sep_in = np.nan
    if len(summary) >= 2:
        pts = summary[["RelS", "RelH"]].to_numpy()
        d = np.sqrt(((pts[:, None, :] - pts[None, :, :]) ** 2).sum(-1))
        sep_in = float(d.max() * 12)
    y = 0.70
    if np.isfinite(sep_in):
        tag = "tight tunnel" if sep_in <= 3 else ("average" if sep_in <= 6 else "tipping risk")
        ax_key.text(0.04, y, f"Pitch-to-pitch release gap: {sep_in:.1f} in  ({tag})",
                    color=INK, fontsize=8.6, fontweight="bold", va="center")
        y -= 0.075

    ax_key.text(0.04, y, "Pitch      N    Height   Side    Ext    Spread", color=INK_MUTED, fontsize=7.8,
                fontweight="bold", va="center", family="monospace")
    y -= 0.075
    n_rows = max(len(summary), 1)
    row_h = min(0.095, (y - 0.17) / n_rows)
    for _, row in summary.iterrows():
        if y < 0.15:
            break
        pitch = row["pitch_abbr"]
        ax_key.add_patch(FancyBboxPatch((0.02, y - row_h / 2 + 0.006), 0.96, row_h - 0.012,
                                        boxstyle="round,pad=0.004,rounding_size=0.015",
                                        facecolor=CARD, edgecolor=CARD_EDGE, linewidth=0.7))
        ax_key.scatter(0.065, y, s=110, color=_pitch_color(pitch), edgecolor=INK, linewidth=0.8, zorder=3)
        spread = row["Spread_in"]
        ext = row["Ext"] if "Ext" in row and np.isfinite(row.get("Ext", np.nan)) else np.nan
        ax_key.text(0.11, y, f"{pitch:<4}{int(row['N']):>4}   {_ft_in(row['RelH']):>6}  {_ft_in(abs(row['RelS'])):>6} "
                             f" {(f'{ext:.1f}' if np.isfinite(ext) else '--'):>4}  {spread:>4.1f}\"",
                    color=INK, fontsize=8.3, va="center", family="monospace")
        y -= row_h

    ax_key.text(0.02, 0.0,
                "Rings = 1 SD of release (smaller = more repeatable).  Spread = typical miss\n"
                "from his own average, in inches.  Arm slot is estimated from an average shoulder spot.",
                color=INK_MUTED, fontsize=7.2, va="bottom", linespacing=1.35)
    return fig


def build_extension_side_view_figure(pitcher_df: pd.DataFrame, pitcher_name: str = ""):
    """Side view of the mound: where each pitch type is let go relative to the rubber,
    plus pitch-by-pitch extension so fatigue drift is visible."""
    fig = plt.figure(figsize=(12.4, 5.6))
    fig.patch.set_facecolor(BG)
    if "Ext" not in pitcher_df.columns:
        ax = fig.add_subplot(111)
        ax.set_facecolor(PANEL)
        ax.text(0.5, 0.5, "No release extension data", ha="center", va="center", color=INK, transform=ax.transAxes)
        ax.set_axis_off()
        return fig

    df = pitcher_df.copy()
    df["Ext"] = pd.to_numeric(df["Ext"], errors="coerce")
    if "pitch_abbr" not in df.columns:
        df["pitch_abbr"] = "P"
    df = df.dropna(subset=["Ext"])
    df = df[df["Ext"].between(2, 9)]
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.15], left=0.06, right=0.975, top=0.86, bottom=0.10, hspace=0.42)
    ax_top = fig.add_subplot(gs[0, 0])
    ax = fig.add_subplot(gs[1, 0])
    for a in (ax_top, ax):
        a.set_facecolor(PANEL)
        for spine in a.spines.values():
            spine.set_color(CARD_EDGE)
        a.tick_params(colors=INK_MUTED, labelsize=8.5)

    if df.empty:
        ax_top.set_axis_off()
        ax.text(0.5, 0.5, "No release extension data", ha="center", va="center", color=INK, transform=ax.transAxes)
        ax.set_axis_off()
        return fig

    title = f"{pitcher_name}  ·  Release Extension" if pitcher_name else "Release Extension"
    fig.text(0.06, 0.955, title, color=INK, fontsize=17, fontweight="bold", ha="left", va="center")
    fig.text(0.06, 0.905, "Side view of the mound: how far in front of the rubber each pitch is let go. "
             "More extension = less time for the hitter.", color=INK_MUTED, fontsize=9.5, ha="left", va="center")

    # --- Top: side-view mound strip ---
    summary = df.groupby("pitch_abbr").agg(N=("Ext", "size"), Ext=("Ext", "mean"), sd=("Ext", "std")).reset_index()
    summary = summary.sort_values("N", ascending=False)
    x_max = max(8.0, float(df["Ext"].max()) + 0.6)
    xs = np.linspace(-1.5, x_max, 200)
    # Mound falls 1 inch per foot starting 6 in in front of the rubber.
    ys = np.where(xs < 0.5, MOUND_HEIGHT_FT, MOUND_HEIGHT_FT - (xs - 0.5) / 12)
    ax_top.fill_between(xs, -0.2, ys, color=DIRT, zorder=1)
    ax_top.plot(xs, ys, color=DIRT_DARK, linewidth=1.2, zorder=2)
    ax_top.add_patch(Rectangle((-0.25, MOUND_HEIGHT_FT - 0.02), 0.5, 0.12, facecolor="#F4EFE6", edgecolor="#B9AFA2", zorder=3))
    ax_top.text(0, MOUND_HEIGHT_FT + 0.22, "rubber", color=INK_MUTED, fontsize=8, ha="center", va="bottom")
    lane_y = np.linspace(1.35, 1.35 + 0.42 * (len(summary) - 1), len(summary)) if len(summary) else []
    for (_, row), ly in zip(summary.iterrows(), lane_y):
        c = _pitch_color(row["pitch_abbr"])
        ax_top.plot([0, row["Ext"]], [ly, ly], color=c, linewidth=2, alpha=0.55, zorder=4)
        if np.isfinite(row["sd"]):
            ax_top.plot([row["Ext"] - row["sd"], row["Ext"] + row["sd"]], [ly, ly], color=c, linewidth=6,
                        alpha=0.35, solid_capstyle="round", zorder=4)
        ax_top.scatter(row["Ext"], ly, s=140, color=c, edgecolor=INK, linewidth=1.2, zorder=5)
        ax_top.text(row["Ext"] + 0.18, ly, f"{row['pitch_abbr']}  {row['Ext']:.2f} ft", color=INK, fontsize=9,
                    fontweight="bold", va="center", zorder=6)
    ax_top.text(x_max - 0.05, 0.25, "toward home plate →", color=INK_MUTED, fontsize=8.5, ha="right", va="center")
    ax_top.set_xlim(-1.5, x_max + 1.6)
    ax_top.set_ylim(-0.2, 1.35 + 0.42 * max(len(summary) - 1, 0) + 0.35)
    ax_top.set_yticks([])
    ax_top.set_xlabel("Feet in front of the rubber", color=INK_MUTED, fontsize=9)

    # --- Bottom: pitch-by-pitch trend ---
    sort_cols = [c for c in ["GameDate", "Date", "Inning", "PAofInning", "PitchofPA", "PitchNo", "PitchNumber"] if c in df.columns]
    if sort_cols:
        df = df.sort_values(sort_cols)
    df["PitchIndex"] = np.arange(1, len(df) + 1)
    for pitch in summary["pitch_abbr"]:
        sub = df[df["pitch_abbr"] == pitch]
        ax.scatter(sub["PitchIndex"], sub["Ext"], s=16, color=_pitch_color(pitch), alpha=0.6, edgecolor="none", zorder=3, label=pitch)
    if len(df) >= 5:
        win = max(5, len(df) // 25)
        ax.plot(df["PitchIndex"], df["Ext"].rolling(win, min_periods=1, center=True).mean(), color=GOLD,
                linewidth=2.0, zorder=4, label=f"Rolling avg ({win})")
    mean_ext = float(df["Ext"].mean())
    ax.axhline(mean_ext, color=INK_MUTED, linestyle=(0, (3, 3)), linewidth=1.0, zorder=2)
    ax.text(df["PitchIndex"].min(), mean_ext, f"avg {mean_ext:.2f} ", color=INK_MUTED, fontsize=8, va="bottom", ha="left")
    ax.grid(True, axis="y", color=GOLD, alpha=0.10)
    ax.set_xlabel("Pitch # (in order thrown)", color=INK_MUTED, fontsize=9)
    ax.set_ylabel("Extension (ft)", color=INK_MUTED, fontsize=9)
    pad = 0.3
    ax.set_ylim(float(df["Ext"].quantile(0.005)) - pad, float(df["Ext"].quantile(0.995)) + pad)
    ax.legend(loc="lower right", ncol=min(len(summary) + 1, 8), fontsize=8, frameon=True, facecolor=CARD,
              edgecolor=CARD_EDGE, labelcolor=INK, handletextpad=0.3, columnspacing=1.2, markerscale=1.6)
    return fig


def build_perceived_velo_figure(df: pd.DataFrame, gold: str = GOLD, maroon: str = "#C0392B"):
    """Dark-theme actual vs perceived fastball velocity, pitch by pitch.
    `df` must already have Velo, PerceivedVelo and PitchIndex."""
    fig, ax = plt.subplots(figsize=(12.4, 4.8))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(PANEL)
    for spine in ax.spines.values():
        spine.set_color(CARD_EDGE)
    ax.tick_params(colors=INK_MUTED, labelsize=8.5)
    ax.vlines(df["PitchIndex"], df["Velo"], df["PerceivedVelo"], color=INK_MUTED, alpha=0.25, linewidth=1, zorder=2)
    ax.scatter(df["PitchIndex"], df["Velo"], s=22, color="#5B8FD1", alpha=0.85, edgecolor="none", zorder=3, label="Radar velo")
    ax.scatter(df["PitchIndex"], df["PerceivedVelo"], s=28, color=maroon, alpha=0.95, edgecolor=INK, linewidth=0.4,
               zorder=4, label="Perceived velo (what the hitter feels)")
    if len(df) >= 3:
        ax.plot(df["PitchIndex"], df["PerceivedVelo"].rolling(5, min_periods=1).mean(), color=gold, linewidth=2,
                zorder=5, label="Perceived, 5-pitch avg")
    diff = float((df["PerceivedVelo"] - df["Velo"]).mean())
    sign = "+" if diff >= 0 else ""
    fig.text(0.06, 0.94, "Fastball Perceived Velocity", color=INK, fontsize=16, fontweight="bold", ha="left", va="center")
    fig.text(0.06, 0.875, f"Plays {sign}{diff:.1f} mph vs the radar on average "
             f"({df['Velo'].mean():.1f} radar → {df['PerceivedVelo'].mean():.1f} perceived)",
             color=INK_MUTED, fontsize=9.5, ha="left", va="center")
    ax.grid(True, axis="y", color=GOLD, alpha=0.10)
    ax.set_xlabel("Fastball # (in order thrown)", color=INK_MUTED, fontsize=9)
    ax.set_ylabel("MPH", color=INK_MUTED, fontsize=9)
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.01), ncol=3, fontsize=8, frameon=False, labelcolor=INK)
    fig.subplots_adjust(left=0.06, right=0.975, top=0.80, bottom=0.13)
    return fig
