#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stuff+ / Location+ v2.

Follows the FanGraphs Stuff+ / Location+ / Pitching+ design (library.fangraphs.com, "Stuff+,
Location+, and Pitching+ Primer"), fit to college TrackMan data, with modeling choices from the
CISC 6000 deep learning study ("Can a Neural Network Grade a Pitch?"):
  * Stuff+    = physical traits only: velocity, movement, spin, release point, extension, and
                velocity/movement differences from the pitcher's primary fastball. No plate
                location and no approach angles (they let a model rebuild location).
                Average of a 5-network MLP ensemble and an early-stopped LightGBM.
  * Location+ = plate location only, adjusted for count and pitch type, centered at 100 for
                each pitch type. No velocity, movement or batter handedness.
  * Pitching+ = its own model on physical traits + location + count + batter handedness.
  * All three: target = count-based pitch run value; higher = better for the pitcher;
    100 = D1 average; 10 points = one pitch-level standard deviation (FanGraphs scale).

Everything here works on the app's cleaned frame (after utils.shared.basic_clean, i.e. the
renamed columns Velo / IVB / HB / Spin / RelH / RelS / Ext / VAA / HAA).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

PITCH_TYPES = ["FB", "SI", "FC", "SL", "SW", "CU", "CH", "SP"]
FASTBALLS = ("FB", "SI")

STUFF_RAW = ["Velo", "IVB", "HB", "Spin", "RelH", "RelS", "Ext"]
STUFF_V2_FEATURES = [
    "Velo", "IVB", "HB_n", "Spin", "RelH", "RelS_n", "Ext",
    "velo_diff", "ivb_diff", "hb_diff",
]
LOC_V2_FEATURES = ["px_p", "PlateLocHeight", "Balls", "Strikes", "ptype"]
PITCHING_V2_FEATURES = STUFF_V2_FEATURES + ["px_b", "PlateLocHeight", "Balls", "Strikes", "same_side", "ptype"]

# ------------------------------------------------------------
# Run values (batter's perspective, runs). Count values are learned
# from data in training and stored in the model's meta file.
# ------------------------------------------------------------
EVENT_RV = {
    "Out": -0.27, "Sacrifice": -0.10, "FieldersChoice": -0.27, "Error": 0.48,
    "Single": 0.47, "Double": 0.77, "Triple": 1.04, "HomeRun": 1.40,
    "Walk": 0.32, "HitByPitch": 0.34, "Strikeout": -0.28,
}

BALL_CALLS = {"BallCalled", "BallinDirt", "BallIntentional", "AutomaticBall"}
STRIKE_CALLS = {"StrikeCalled", "StrikeSwinging", "AutomaticStrike", "StirkeCalled"}
FOUL_CALLS = {"FoulBall", "FoulBallNotFieldable", "FoulBallFieldable", "foulBallNotFieldable"}


def _num(s):
    return pd.to_numeric(s, errors="coerce")


def _side(s):
    return s.astype(str).str.strip().str.capitalize()


# ------------------------------------------------------------
# Feature engineering (shared by training and the app)
# ------------------------------------------------------------
def add_features(df: pd.DataFrame, vaa_coef=None, haa_coef=None,
                 group_cols=("Pitcher", "PitcherTeam")) -> pd.DataFrame:
    # vaa_coef / haa_coef are accepted for backward compatibility and ignored.
    """Adds STUFF_V2_FEATURES and LOC_V2_FEATURES columns. Returns a copy."""
    d = df.copy()
    for c in ["Velo", "IVB", "HB", "Spin", "RelH", "RelS", "Ext", "VAA", "HAA",
              "PlateLocSide", "PlateLocHeight"]:
        d[c] = _num(d[c]) if c in d.columns else np.nan
    for c in ["Balls", "Strikes"]:
        d[c] = _num(d.get(c, 0)).fillna(0).clip(0, 3 if c == "Balls" else 2)

    throws = _side(d["PitcherThrows"]) if "PitcherThrows" in d.columns else pd.Series("Right", index=d.index)
    bats = _side(d["BatterSide"]) if "BatterSide" in d.columns else pd.Series("Right", index=d.index)
    lhp = throws.eq("Left")
    sign = np.where(lhp, -1.0, 1.0)       # arm side positive for both hands

    d["is_lhp"] = lhp.astype(float)
    d["same_side"] = (throws == bats).astype(float)
    d["HB_n"] = d["HB"] * sign
    d["RelS_n"] = d["RelS"] * sign
    # Location relative to the batter (positive = inside) and to the pitcher (positive = arm side).
    d["px_b"] = d["PlateLocSide"] * np.where(bats.eq("Left"), 1.0, -1.0)
    d["px_p"] = d["PlateLocSide"] * sign

    # No approach angles: with release point and movement they let a model rebuild plate
    # location (tested: R^2 0.99 for plate side), so Stuff+ would grade command. FanGraphs
    # leaves them out too; release point x movement carries the "flat fastball" signal.

    # Arsenal context: difference from this pitcher's primary fastball.
    pt = d["pitch_abbr"].astype(str) if "pitch_abbr" in d.columns else pd.Series("FB", index=d.index)
    gcols = [c for c in group_cols if c in d.columns] or None
    key = pd.Series("all", index=d.index)
    for i, c in enumerate(gcols or []):
        col = d[c]
        if isinstance(col, pd.DataFrame):          # duplicate column names in some practice files
            col = col.iloc[:, 0]
        key = col.astype(str) if i == 0 else key + "|" + col.astype(str)
    fb_ref = _primary_fastball(d.assign(_key=key, _pt=pt))
    ref_tab = pd.DataFrame.from_dict(fb_ref, orient="index", columns=["_rv", "_ri", "_rh"])
    ref = ref_tab.reindex(key.to_numpy())
    ref.index = d.index
    d["velo_diff"] = (d["Velo"] - ref["_rv"]).fillna(0.0)
    d["ivb_diff"] = (d["IVB"] - ref["_ri"]).fillna(0.0)
    d["hb_diff"] = (d["HB_n"] - ref["_rh"]).fillna(0.0)

    d["ptype"] = pt.map({p: i for i, p in enumerate(PITCH_TYPES)}).fillna(len(PITCH_TYPES)).astype(int)
    return d


def _primary_fastball(d: pd.DataFrame) -> dict:
    """pitcher key -> (velo, ivb, hb_n) of the most-thrown FB/SI, else the hardest pitch type."""
    out = {}
    g = d.dropna(subset=["Velo"]).groupby(["_key", "_pt"]).agg(
        n=("Velo", "size"), v=("Velo", "mean"), i=("IVB", "mean"), h=("HB_n", "mean")).reset_index()
    for k, sub in g.groupby("_key"):
        fb = sub[sub["_pt"].isin(FASTBALLS)]
        row = fb.loc[fb["n"].idxmax()] if len(fb) else sub.loc[sub["v"].idxmax()]
        out[k] = (row["v"], row["i"], row["h"])
    return out


# ------------------------------------------------------------
# Pitch run value (training target)
# ------------------------------------------------------------
def terminal_value(call, korbb, play):
    if korbb in ("Strikeout", "Walk"):
        return EVENT_RV[korbb]
    if call == "HitByPitch":
        return EVENT_RV["HitByPitch"]
    if call == "InPlay":
        return EVENT_RV.get(play, EVENT_RV["Out"])
    return None


def pitch_run_values(d: pd.DataFrame) -> tuple[pd.Series, dict]:
    """Count-based run value of every pitch (batter's perspective).

    V(count) = mean final value of plate appearances that pass through that count.
    RV(pitch) = V(next state) - V(count), where next state is the next count or the PA's end.
    """
    call = d["PitchCall"].astype(str).str.strip()
    korbb = d["KorBB"].astype(str).str.strip()
    play = d["PlayResult"].astype(str).str.strip()
    b = d["Balls"].astype(int).to_numpy()
    s = d["Strikes"].astype(int).to_numpy()

    term = np.array([terminal_value(c, k, p) for c, k, p in zip(call, korbb, play)], dtype=object)
    is_term = np.array([t is not None for t in term])
    term_val = np.where(is_term, term, np.nan).astype(float)

    pa = d["_pa"]
    pa_val = pd.Series(term_val, index=d.index).groupby(pa).transform("max")  # one terminal per PA
    ok = pa_val.notna()
    counts = pd.DataFrame({"b": b, "s": s, "v": pa_val})[ok]
    V = counts.groupby(["b", "s"])["v"].mean().to_dict()

    nb, ns = b.copy(), s.copy()
    is_ball = call.isin(BALL_CALLS).to_numpy()
    is_str = call.isin(STRIKE_CALLS).to_numpy()
    is_foul = call.isin(FOUL_CALLS).to_numpy()
    nb = np.where(is_ball, b + 1, nb)
    ns = np.where(is_str, s + 1, np.where(is_foul, np.minimum(s + 1, 2), ns))

    cur = np.array([V.get((i, j), np.nan) for i, j in zip(b, s)])
    nxt = np.array([V.get((i, j), np.nan) for i, j in zip(np.minimum(nb, 3), np.minimum(ns, 2))])
    # ball four / strike three without a KorBB tag
    nxt = np.where(is_ball & (b == 3), EVENT_RV["Walk"], nxt)
    nxt = np.where(is_str & (s == 2), EVENT_RV["Strikeout"], nxt)
    nxt = np.where(is_term, term_val, nxt)
    known = is_ball | is_str | is_foul | is_term
    rv = np.where(known, nxt - cur, np.nan)
    return pd.Series(rv, index=d.index), {f"{k[0]}-{k[1]}": float(v) for k, v in V.items()}


# ------------------------------------------------------------
# Numpy MLP ensemble (inference)
# ------------------------------------------------------------
class MLPEnsemble:
    def __init__(self, npz_path: Path, meta: dict):
        z = np.load(npz_path)
        self.n = int(z["n_members"])
        self.layers = [[(z[f"m{m}_W{l}"], z[f"m{m}_b{l}"]) for l in range(int(z["n_layers"]))]
                       for m in range(self.n)]
        self.lo, self.hi = z["clip_lo"], z["clip_hi"]
        self.mu, self.sd = z["x_mean"], z["x_std"]
        self.meta = meta
        self.lgb = None

    def predict_members(self, X: np.ndarray, chunk: int = 100_000) -> np.ndarray:
        X = ((np.clip(X, self.lo, self.hi) - self.mu) / self.sd).astype(np.float32)
        out = np.empty((len(X), self.n), dtype=np.float64)
        for start in range(0, len(X), chunk):
            xb = X[start:start + chunk]
            for m, layers in enumerate(self.layers):
                h = xb
                for i, (W, b) in enumerate(layers):
                    h = h @ W + b
                    if i < len(layers) - 1:
                        h = np.maximum(h, 0.0)
                out[start:start + chunk, m] = h[:, 0]
        return out


def load_v2(models_dir: Path):
    """Returns (stuff_model, loc_model, meta) or None when v2 files are absent."""
    models_dir = Path(models_dir)
    meta_p = models_dir / "pitch_models_v2.json"
    if not meta_p.exists():
        return None
    import joblib
    meta = json.loads(meta_p.read_text())
    stuff = MLPEnsemble(models_dir / "stuff_mlp_v2.npz", meta)
    loc = joblib.load(models_dir / "location_lgbm_v2.pkl")
    loc.pitching = joblib.load(models_dir / "pitching_lgbm_v2.pkl")
    if meta.get("stuff_model", "mlp") != "mlp":
        stuff.lgb = joblib.load(models_dir / "stuff_lgbm_v2.pkl")
    return stuff, loc, meta


def _plus(rv, mean, sd):
    """FanGraphs scale: 100 = average, 10 points = one pitch-level SD, higher = fewer runs."""
    return 100 - 10.0 * (rv - mean) / sd


def compute_stuff_v2(df: pd.DataFrame, stuff: "MLPEnsemble", meta: dict) -> pd.DataFrame:
    """Adds stuff_rv, Stuff+ and Stuff+_sd (spread across the 5 networks) in place."""
    f = add_features(df)
    ok = f[STUFF_RAW].notna().all(axis=1).to_numpy()
    Xs = np.nan_to_num(f[STUFF_V2_FEATURES].to_numpy(dtype=float), nan=0.0)
    members = stuff.predict_members(Xs)
    rv = members.mean(axis=1)
    kind = meta.get("stuff_model", "mlp")
    if kind != "mlp":
        rv_lgb = stuff.lgb.predict(pd.DataFrame(Xs, columns=STUFF_V2_FEATURES))
        rv = rv_lgb if kind == "lgb" else 0.5 * (rv + rv_lgb)
    s = meta["stuff"]
    df["stuff_rv"] = np.where(ok, rv, np.nan)
    df["Stuff+"] = np.where(ok, _plus(rv, s["mean"], s["std"]), np.nan)
    df["Stuff+_sd"] = np.where(ok, (10.0 * members / s["std"]).std(axis=1), np.nan)
    return df


def compute_loc_v2(df: pd.DataFrame, loc, meta: dict) -> pd.DataFrame:
    """Adds loc_rv and Loc+ (centered at 100 for each pitch type), and Pitching+ when available."""
    f = add_features(df)
    ok = f[["px_p", "PlateLocHeight"]].notna().all(axis=1).to_numpy()
    pred = loc.predict(f[LOC_V2_FEATURES])
    L = meta["loc"]
    pt_mean = f["ptype"].map({int(k): v for k, v in L["mean_by_ptype"].items()}).fillna(L["mean"]).to_numpy()
    df["loc_rv"] = np.where(ok, pred, np.nan)
    df["Loc+"] = np.where(ok, _plus(pred, pt_mean, L["std"]), np.nan)
    if getattr(loc, "pitching", None) is not None:
        okp = ok & f[STUFF_RAW].notna().all(axis=1).to_numpy()
        pp = loc.pitching.predict(f[PITCHING_V2_FEATURES])
        P = meta["pitching"]
        df["Pitching+"] = np.where(okp, _plus(pp, P["mean"], P["std"]), np.nan)
    return df
