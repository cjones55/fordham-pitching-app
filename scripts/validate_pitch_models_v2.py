#!/usr/bin/env python3
"""
Deeper validation of Stuff+/Loc+ v2 against v1.

    python3 scripts/validate_pitch_models_v2.py time      # out-of-time: train before Apr 1, test after
    python3 scripts/validate_pitch_models_v2.py holdout   # bootstrap CIs, small samples, sanity checks

Writes models/pitch_models_v2_validation_<test>.json
"""
import gc
import json
import sys
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import train_pitch_models_v2 as T  # noqa: E402
from utils import pitch_models as pm  # noqa: E402
from utils.shared import load_models, compute_stuffplus, compute_locationplus  # noqa: E402

OUT = ROOT / "models"
NEED = ["Velo", "IVB", "HB", "Spin", "RelH", "RelS", "Ext", "VAA", "HAA", "PlateLocSide", "PlateLocHeight",
        "Balls", "Strikes", "PitcherThrows", "BatterSide", "pitch_abbr", "Pitcher", "PitcherTeam"]


def base():
    d = T.load()
    d["rv"], _ = pm.pitch_run_values(d)
    d = d[d["rv"].notna()].reset_index(drop=True)
    d["whiff"] = d["PitchCall"].eq("StrikeSwinging").astype(float)
    d["csw"] = d["PitchCall"].isin(["StrikeSwinging", "StrikeCalled"]).astype(float)
    d["swing"] = d["PitchCall"].isin(["StrikeSwinging", "FoulBallNotFieldable", "FoulBallFieldable", "FoulBall",
                                      "InPlay"]).astype(float)
    d["split"] = T.split_pitchers(d)
    keep = NEED + ["rv", "whiff", "csw", "swing", "split", "Date", "pkey", "PitchCall"]
    return d[keep]


def v1_grades(d):
    sm, sl, lm, ll = load_models(OUT, version=1)
    old = d[["Velo", "IVB", "HB", "Spin", "RelH", "RelS", "Ext", "VAA", "HAA", "PlateLocSide", "PlateLocHeight",
             "Balls", "Strikes", "pitch_abbr"]].copy()
    old["zone"] = 0
    old = compute_locationplus(compute_stuffplus(old, sm, sl), lm, ll)
    return old["Stuff+"].to_numpy(), old["Loc+"].to_numpy()


def corr(a, b):
    return float(pd.Series(a).corr(pd.Series(b)))


# ------------------------------------------------------------
def test_time():
    """Train v2 only on games before Apr 1 2026; forecast each pitcher's results after Apr 1."""
    d = base()
    d = d[d["split"] != "fordham"].reset_index(drop=True)
    cut = pd.Timestamp("2026-04-01")
    early = (d["Date"] < cut).to_numpy()
    late = ~early
    print(f"early {early.sum():,} pitches, late {late.sum():,}", flush=True)

    rng = np.random.default_rng(1)
    keys = d.loc[early, "pkey"].unique()
    va_keys = set(rng.choice(keys, size=len(keys) // 10, replace=False))
    va = early & d["pkey"].isin(va_keys).to_numpy()
    tr = early & ~va

    sign = np.where(d["PitcherThrows"].eq("Left"), -1.0, 1.0)
    vaa = T.fit_lin(d.loc[tr, "VAA"].to_numpy(), np.column_stack([d.loc[tr, "PlateLocHeight"], d.loc[tr, "Velo"]]))
    haa = T.fit_lin((d["HAA"] * sign)[tr].to_numpy(),
                    np.column_stack([(d["PlateLocSide"] * sign)[tr], (d["RelS"] * sign)[tr]]))
    f = pm.add_features(d[NEED], vaa, haa)
    X = f[pm.STUFF_V2_FEATURES].to_numpy(dtype=np.float32)
    lo, hi = np.percentile(X[tr], 0.5, axis=0), np.percentile(X[tr], 99.5, axis=0)
    Xc = np.clip(X, lo, hi)
    mu, sd = Xc[tr].mean(0), Xc[tr].std(0) + 1e-6
    Xn = (Xc - mu) / sd
    y_mu, y_sd = float(d.loc[tr, "rv"].mean()), float(d.loc[tr, "rv"].std())
    called = d["PitchCall"].eq("StrikeCalled").astype(float)
    Y = np.column_stack([(d["rv"] - y_mu) / y_sd, d["whiff"], called]).astype(np.float32)
    nets = [T.train_mlp(Xn[tr], Y[tr], Xn[va], Y[va], s, epochs=12, patience=2) for s in (0, 1, 2)]
    npz = OUT / "_time_stuff.npz"
    T.export_ensemble(nets, lo, hi, mu, sd, y_mu, y_sd, npz)
    mlp = pm.MLPEnsemble(npz, {}).predict_members(X.astype(float)).mean(1)
    npz.unlink()
    del Xn, Xc, Y
    gc.collect()

    params = dict(n_estimators=1500, learning_rate=0.1, max_bin=127, num_leaves=63, min_child_samples=200,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)
    gs = lgb.LGBMRegressor(**params).fit(f.loc[tr, pm.STUFF_V2_FEATURES], d.loc[tr, "rv"],
                                         eval_set=[(f.loc[va, pm.STUFF_V2_FEATURES], d.loc[va, "rv"])],
                                         callbacks=[lgb.early_stopping(30, verbose=False)])
    gl = lgb.LGBMRegressor(**params).fit(f.loc[tr, pm.LOC_V2_FEATURES], d.loc[tr, "rv"],
                                         eval_set=[(f.loc[va, pm.LOC_V2_FEATURES], d.loc[va, "rv"])],
                                         categorical_feature=["ptype"],
                                         callbacks=[lgb.early_stopping(30, verbose=False)])
    g = pd.DataFrame({"pkey": d["pkey"], "pitch_abbr": d["pitch_abbr"], "late": late,
                      "rv": d["rv"], "whiff": d["whiff"], "csw": d["csw"]})
    g["new_stuff"] = -(0.5 * (mlp + gs.predict(f[pm.STUFF_V2_FEATURES])))
    g["new_loc"] = -gl.predict(f[pm.LOC_V2_FEATURES])
    g["old_stuff"], g["old_loc"] = v1_grades(d)
    g["past_rv"] = -g["rv"]

    res = {"cut": str(cut.date()), "early_pitches": int(early.sum()), "late_pitches": int(late.sum())}
    # pitch level on late games (never seen in training by v2)
    L = g[late]
    res["pitch_level_late"] = {c: {"corr_with_-rv": round(corr(L[c], -L["rv"]), 4),
                                   "corr_with_whiff": round(corr(L[c], L["whiff"]), 4)}
                               for c in ["old_stuff", "new_stuff", "old_loc", "new_loc"]}
    # forecasting: early-season mean grade -> late-season results
    for level, keys_ in [("pitcher", ["pkey"]), ("pitch_type", ["pkey", "pitch_abbr"])]:
        e = g[~g["late"]].groupby(keys_).agg(n=("rv", "size"), **{c: (c, "mean") for c in
                                             ["old_stuff", "new_stuff", "old_loc", "new_loc", "past_rv"]})
        l = g[g["late"]].groupby(keys_).agg(n2=("rv", "size"), rv2=("rv", "mean"), whiff2=("whiff", "mean"),
                                            csw2=("csw", "mean"))
        m = e.join(l, how="inner")
        m = m[(m["n"] >= 100) & (m["n2"] >= 100)] if level == "pitcher" else m[(m["n"] >= 50) & (m["n2"] >= 50)]
        res[f"forecast_{level}"] = {"groups": len(m)}
        for c in ["old_stuff", "new_stuff", "old_loc", "new_loc", "past_rv"]:
            boot = []
            rng = np.random.default_rng(0)
            for _ in range(500):
                s = m.sample(len(m), replace=True, random_state=int(rng.integers(1e9)))
                boot.append(corr(s[c], -s["rv2"]))
            res[f"forecast_{level}"][c] = {
                "future_rv": round(corr(m[c], -m["rv2"]), 3),
                "future_rv_ci95": [round(float(np.percentile(boot, 2.5)), 3), round(float(np.percentile(boot, 97.5)), 3)],
                "future_whiff": round(corr(m[c], m["whiff2"]), 3),
                "future_csw": round(corr(m[c], m["csw2"]), 3)}
        # paired bootstrap: new minus old Stuff+
        rng = np.random.default_rng(0)
        diffs = []
        for _ in range(1000):
            s = m.sample(len(m), replace=True, random_state=int(rng.integers(1e9)))
            diffs.append(corr(s["new_stuff"], -s["rv2"]) - corr(s["old_stuff"], -s["rv2"]))
        res[f"forecast_{level}"]["stuff_new_minus_old"] = {
            "mean": round(float(np.mean(diffs)), 3),
            "ci95": [round(float(np.percentile(diffs, 2.5)), 3), round(float(np.percentile(diffs, 97.5)), 3)],
            "p_new_better": round(float(np.mean(np.array(diffs) > 0)), 3)}
    return res


# ------------------------------------------------------------
def test_holdout():
    """Production v2 vs v1 on held-out D1 pitchers: bootstrap CIs, small samples, sanity checks."""
    d = base()
    d = d[d["split"].isin(["test", "fordham"])].reset_index(drop=True)
    sm, sl, lm, ll = load_models(OUT)
    new = compute_locationplus(compute_stuffplus(d.copy(), sm, sl), lm, ll)
    d["new_stuff"], d["new_loc"], d["new_pitching"] = new["Stuff+"], new["Loc+"], new["Pitching+"]
    d["old_stuff"], d["old_loc"] = v1_grades(d)
    d = d.sort_values("Date", kind="stable")
    t = d[d["split"] == "test"]
    res = {}

    # 1) small samples: grade from the first k pitches -> results on the rest of the season
    grp = [g for _, g in t.groupby(["pkey", "pitch_abbr"]) if len(g) >= 200]
    res["small_samples"] = {"groups": len(grp)}
    for k in (25, 50, 100):
        rows = []
        for g in grp:
            a, b = g.iloc[:k], g.iloc[k:]
            rows.append({c: a[c].mean() for c in ["old_stuff", "new_stuff", "old_loc", "new_loc", "new_pitching"]}
                        | {"past_rv": -a["rv"].mean(), "past_whiff": a["whiff"].mean(),
                           "rv2": b["rv"].mean(), "whiff2": b["whiff"].mean()})
        m = pd.DataFrame(rows)
        res["small_samples"][f"first_{k}"] = {
            c: {"future_rv": round(corr(m[c], -m["rv2"]), 3), "future_whiff": round(corr(m[c], m["whiff2"]), 3)}
            for c in ["old_stuff", "new_stuff", "old_loc", "new_loc", "new_pitching", "past_rv", "past_whiff"]}

    # 2) sanity checks
    s = {}
    fb = t[t["pitch_abbr"].eq("FB")].copy()
    fb["velo_bin"] = pd.cut(fb["Velo"], [0, 84, 87, 90, 93, 120]).astype(str)
    s["fastball_stuff_by_velo"] = fb.groupby("velo_bin", observed=True)["new_stuff"].mean().round(1).astype(str).to_dict()
    fb["ivb_bin"] = pd.cut(fb["IVB"], [-50, 12, 15, 18, 21, 50]).astype(str)
    s["fastball_stuff_by_ivb"] = fb.groupby("ivb_bin", observed=True)["new_stuff"].mean().round(1).astype(str).to_dict()
    s["mean_by_pitch_type"] = t.groupby("pitch_abbr").agg(stuff=("new_stuff", "mean"), loc=("new_loc", "mean"),
                                                          n=("new_stuff", "size")).round(1).to_dict("index")
    s["mean_by_hand"] = t.groupby("PitcherThrows")[["new_stuff", "new_loc"]].mean().round(1).to_dict("index")
    zone = t["PlateLocSide"].abs().lt(0.83) & t["PlateLocHeight"].between(1.5, 3.5)
    s["loc_in_zone_by_count"] = t.assign(z=np.where(zone, "in", "out"), c=t["Balls"].astype(int).astype(str) + "-"
                                         + t["Strikes"].astype(int).astype(str)).pivot_table(
        index="c", columns="z", values="new_loc", aggfunc="mean").round(1).to_dict("index")
    s["per_pitch_range"] = {c: [round(float(t[c].quantile(q)), 1) for q in (0.01, 0.5, 0.99)]
                            for c in ["new_stuff", "new_loc", "new_pitching", "old_stuff", "old_loc"]}
    s["missing_share"] = {c: round(float(t[c].isna().mean()), 4) for c in ["new_stuff", "new_loc"]}
    res["sanity"] = s
    return res


if __name__ == "__main__":
    which = sys.argv[1]
    r = test_time() if which == "time" else test_holdout()
    (OUT / f"pitch_models_v2_validation_{which}.json").write_text(json.dumps(r, indent=1, default=str))
    print(json.dumps(r, indent=1, default=str))
