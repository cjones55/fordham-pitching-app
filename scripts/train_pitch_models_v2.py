#!/usr/bin/env python3
"""
Train Stuff+ / Location+ v2 on the compiled D1 scouting data and compare with v1.

    python3 scripts/train_pitch_models_v2.py            # train + evaluate + write models/
    python3 scripts/train_pitch_models_v2.py --quick    # 300k-pitch smoke run, writes nothing

Inputs : scouting_data_1.parquet + scouting_data_2.parquet (2026 D1 TrackMan, ~2.5M pitches)
Outputs: models/stuff_mlp_v2.npz, models/location_lgbm_v2.pkl, models/pitch_models_v2.json,
         models/pitch_models_v2_report.json

Validation follows the deep learning study: whole pitchers are held out (never trained on),
and Fordham pitchers are never in training at all.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from utils.shared import RENAME_MAP, PITCH_MAP, load_models, compute_stuffplus, compute_locationplus  # noqa: E402
from utils import pitch_models as pm  # noqa: E402

FORDHAM = "FOR_RAM"
SEEDS = [0, 1, 2, 3, 4]
MODELS = ROOT / "models"


# ------------------------------------------------------------
def load(quick=False):
    d = pd.concat([pd.read_parquet(ROOT / f) for f in ("scouting_data_1.parquet", "scouting_data_2.parquet")],
                  ignore_index=True)
    for c in d.columns:
        if d[c].dtype == object:
            d[c] = d[c].astype(str).str.strip()
    d = d.rename(columns=RENAME_MAP)
    num = ["Velo", "IVB", "HB", "Spin", "RelH", "RelS", "Ext", "VAA", "HAA", "PlateLocSide", "PlateLocHeight",
           "Balls", "Strikes", "Inning", "PAofInning", "PitchofPA"]
    for c in num:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d["pitch_abbr"] = d["TaggedPitchType"].map(PITCH_MAP)
    d.loc[d["TaggedPitchType"].isin(["TwoSeamFastBall", "OneSeamFastBall"]), "pitch_abbr"] = "SI"
    d = d[d["pitch_abbr"].isin(pm.PITCH_TYPES)]
    d = d[d["PitchCall"].ne("BallIntentional")]
    d = d[d["Balls"].between(0, 3) & d["Strikes"].between(0, 2)]
    d = d[d["Velo"].between(55, 105) & d["PitcherThrows"].isin(["Right", "Left"])
          & d["BatterSide"].isin(["Right", "Left"])]
    d = d.dropna(subset=["Velo", "IVB", "HB", "Spin", "RelH", "RelS", "Ext", "VAA", "HAA",
                         "PlateLocSide", "PlateLocHeight"])
    d["Date"] = pd.to_datetime(d["Date"], errors="coerce", format="mixed")
    d["_pa"] = (d["GameID"] + "|" + d["Inning"].astype(str) + "|" + d["PitcherTeam"] + "|"
                + d["PAofInning"].astype(str))
    d = d.sort_values(["Date", "GameID", "Inning", "PAofInning", "PitchofPA"]).reset_index(drop=True)
    d["pkey"] = d["Pitcher"] + "|" + d["PitcherTeam"]
    if quick:
        keep = d["pkey"].drop_duplicates().sample(frac=0.12, random_state=0)
        d = d[d["pkey"].isin(keep) | d["PitcherTeam"].eq(FORDHAM)].reset_index(drop=True)
    return d


def split_pitchers(d):
    rng = np.random.default_rng(42)
    keys = np.array(sorted(d.loc[d["PitcherTeam"] != FORDHAM, "pkey"].unique()))
    rng.shuffle(keys)
    n = len(keys)
    part = {k: ("train" if i < 0.8 * n else "val" if i < 0.9 * n else "test") for i, k in enumerate(keys)}
    return np.where(d["PitcherTeam"].eq(FORDHAM), "fordham", d["pkey"].map(part))


def fit_lin(y, X):
    A = np.column_stack([np.ones(len(X))] + [X[:, i] for i in range(X.shape[1])])
    return np.linalg.lstsq(A, y, rcond=None)[0].tolist()


# ------------------------------------------------------------
class Net(nn.Module):
    def __init__(self, f, h=256, heads=3, drop=0.1):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(f, h), nn.ReLU(), nn.Dropout(drop),
                                  nn.Linear(h, h), nn.ReLU(), nn.Dropout(drop),
                                  nn.Linear(h, heads))

    def forward(self, x):
        return self.body(x)


def train_mlp(Xtr, Ytr, Xva, Yva, seed, epochs=30, patience=3, bs=4096):
    """Heads: 0 = run value (standardized, MSE), 1 = whiff (BCE), 2 = called strike (BCE)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = Net(Xtr.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=1)
    xt, yt = torch.tensor(Xtr, dtype=torch.float32), torch.tensor(Ytr, dtype=torch.float32)
    xv, yv = torch.tensor(Xva, dtype=torch.float32), torch.tensor(Yva, dtype=torch.float32)
    bce = nn.BCEWithLogitsLoss()

    def loss_fn(out, y):
        return nn.functional.mse_loss(out[:, 0], y[:, 0]) + 0.5 * (bce(out[:, 1], y[:, 1]) + bce(out[:, 2], y[:, 2]))

    best, best_state, bad = 1e9, None, 0
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(xt))
        for i in range(0, len(xt), bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            loss = loss_fn(net(xt[idx]), yt[idx])
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            vl = float(nn.functional.mse_loss(net(xv)[:, 0], yv[:, 0]))
        sched.step(vl)
        print(f"    seed {seed} epoch {ep + 1}: val RV mse {vl:.5f}", flush=True)
        if vl < best - 1e-5:
            best, bad = vl, 0
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(best_state)
    return net


def export_ensemble(nets, lo, hi, mu, sd, y_mu, y_sd, path):
    arrs = {"n_members": np.array(len(nets)), "n_layers": np.array(3),
            "clip_lo": lo, "clip_hi": hi, "x_mean": mu, "x_std": sd}
    for m, net in enumerate(nets):
        lins = [l for l in net.body if isinstance(l, nn.Linear)]
        for li, l in enumerate(lins):
            W = l.weight.detach().numpy().T.copy()
            b = l.bias.detach().numpy().copy()
            if li == len(lins) - 1:          # un-standardize the run-value head, keep it only
                W, b = W[:, :1] * y_sd, b[:1] * y_sd + y_mu
            arrs[f"m{m}_W{li}"] = W.astype(np.float32)
            arrs[f"m{m}_b{li}"] = b.astype(np.float32)
    np.savez_compressed(path, **arrs)


# ------------------------------------------------------------
def group_scale(df, col_rv, mu, sd, min_n=100):
    """Points per pitch-level SD so pitcher x pitch-type season means have an SD of 10."""
    z = -(df[col_rv] - mu) / sd
    g = df.assign(z=z).groupby(["pkey", "pitch_abbr"])["z"].agg(["mean", "size"])
    return float(10.0 / g.loc[g["size"] >= min_n, "mean"].std())


def halves_test(df, grade_cols, min_n=80, keys=("pkey", "pitch_abbr")):
    """First-half grade vs second-half results for each pitcher x pitch type (held-out pitchers)."""
    rows = []
    for _, g in df.groupby(list(keys)):
        if len(g) < min_n:
            continue
        h = len(g) // 2
        a, b = g.iloc[:h], g.iloc[h:]
        r = {"rv2": b["rv"].mean(), "whiff2": b["whiff"].mean(), "csw2": b["csw"].mean(), "rv1": a["rv"].mean()}
        for c in grade_cols:
            r[c + "_1"], r[c + "_2"] = a[c].mean(), b[c].mean()
        rows.append(r)
    t = pd.DataFrame(rows)
    out = {"groups": len(t)}
    for c in grade_cols + ["rv1"]:
        c1 = c + "_1" if c != "rv1" else "rv1"
        sgn = -1 if c == "rv1" else 1
        out[c] = {
            "predicts_future_rv": round(float(-sgn * t[c1].corr(t["rv2"])), 3),
            "predicts_future_whiff": round(float(sgn * t[c1].corr(t["whiff2"])), 3),
            "predicts_future_csw": round(float(sgn * t[c1].corr(t["csw2"])), 3),
            "half_to_half_reliability": (round(float(t[c + "_1"].corr(t[c + "_2"])), 3) if c != "rv1" else None),
        }
    return out


# ------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--reuse-mlp", action="store_true", help="skip MLP training, use models/stuff_mlp_v2.npz")
    args = ap.parse_args()
    t0 = time.time()

    print("Loading D1 data...", flush=True)
    d = load(args.quick)
    d["rv"], count_values = pm.pitch_run_values(d)
    d = d[d["rv"].notna()].reset_index(drop=True)
    d["whiff"] = d["PitchCall"].eq("StrikeSwinging").astype(float)
    d["called"] = d["PitchCall"].eq("StrikeCalled").astype(float)
    d["csw"] = d["whiff"] + d["called"]
    d["split"] = split_pitchers(d)
    print(d["split"].value_counts().to_dict(), f"{time.time() - t0:.0f}s", flush=True)

    tr = d["split"].eq("train")
    need = ["Velo", "IVB", "HB", "Spin", "RelH", "RelS", "Ext", "VAA", "HAA", "PlateLocSide", "PlateLocHeight",
            "Balls", "Strikes", "PitcherThrows", "BatterSide", "pitch_abbr", "Pitcher", "PitcherTeam"]
    f = pm.add_features(d[need])
    f = f[list(dict.fromkeys(pm.STUFF_V2_FEATURES + pm.LOC_V2_FEATURES + pm.PITCHING_V2_FEATURES))].copy()
    f["pkey"] = d["pkey"]

    # ---------------- Stuff+ MLP ensemble ----------------
    X = f[pm.STUFF_V2_FEATURES].to_numpy(dtype=np.float32)
    import gc; gc.collect()
    lo, hi = np.percentile(X[tr], 0.5, axis=0), np.percentile(X[tr], 99.5, axis=0)
    Xc = np.clip(X, lo, hi)
    mu, sd = Xc[tr].mean(0), Xc[tr].std(0) + 1e-6
    Xn = (Xc - mu) / sd
    y_mu, y_sd = float(d.loc[tr, "rv"].mean()), float(d.loc[tr, "rv"].std())
    Y = np.column_stack([(d["rv"] - y_mu) / y_sd, d["whiff"], d["called"]]).astype(np.float32)
    va = d["split"].eq("val").to_numpy()
    npz = MODELS / ("_quick_stuff.npz" if args.quick else "stuff_mlp_v2.npz")
    if not (args.reuse_mlp and npz.exists()):
        nets = []
        for s in (SEEDS[:2] if args.quick else SEEDS):
            print(f"  MLP seed {s}", flush=True)
            nets.append(train_mlp(Xn[tr], Y[tr], Xn[va], Y[va], s, epochs=6 if args.quick else 30))
        export_ensemble(nets, lo, hi, mu, sd, y_mu, y_sd, npz)
    ens = pm.MLPEnsemble(npz, {})
    members = ens.predict_members(X.astype(float))
    f["stuff_rv"] = members.mean(1)

    # LightGBM on the same features (comparison only, early-stopped)
    lgb_stuff = lgb.LGBMRegressor(n_estimators=1500, learning_rate=0.1, max_bin=127, num_leaves=63, min_child_samples=200,
                                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)
    lgb_stuff.fit(f.loc[tr, pm.STUFF_V2_FEATURES], d.loc[tr, "rv"],
                  eval_set=[(f.loc[va, pm.STUFF_V2_FEATURES], d.loc[va, "rv"])],
                  callbacks=[lgb.early_stopping(30, verbose=False), lgb.log_evaluation(100)])
    print("  stuff LightGBM done", flush=True)
    f["stuff_rv_lgb"] = lgb_stuff.predict(f[pm.STUFF_V2_FEATURES])
    f["stuff_rv_mlp"] = f["stuff_rv"]
    f["stuff_rv_hyb"] = 0.5 * (f["stuff_rv_mlp"] + f["stuff_rv_lgb"])
    if not args.quick:
        joblib.dump(lgb_stuff, MODELS / "stuff_lgbm_v2.pkl")

    # ---------------- Location+ ----------------
    lgb_loc = lgb.LGBMRegressor(n_estimators=1500, learning_rate=0.1, max_bin=127, num_leaves=63, min_child_samples=200,
                                subsample=0.8, subsample_freq=1, colsample_bytree=0.9, verbose=-1)
    Xl = f[pm.LOC_V2_FEATURES]
    lgb_loc.fit(Xl[tr], d.loc[tr, "rv"], eval_set=[(Xl[va], d.loc[va, "rv"])],
                categorical_feature=["ptype"], callbacks=[lgb.early_stopping(30, verbose=False), lgb.log_evaluation(100)])
    f["loc_rv"] = lgb_loc.predict(Xl)
    joblib.dump(lgb_loc, MODELS / ("_quick_loc.pkl" if args.quick else "location_lgbm_v2.pkl"))
    print("  location LightGBM done", flush=True)

    # ---------------- Pick the Stuff+ model on validation pitchers ----------------
    for c in ["rv", "whiff", "csw", "Date", "pitch_abbr"]:
        f[c] = d[c]
    vf = f[va].sort_values("Date", kind="stable")
    choice = {}
    for k in ["mlp", "lgb", "hyb"]:
        vf["_g"] = -vf[f"stuff_rv_{k}"]
        choice[k] = halves_test(vf, ["_g"])["_g"]["predicts_future_rv"]
    stuff_kind = max(choice, key=choice.get)
    print("  validation pick:", choice, "->", stuff_kind, flush=True)
    f["stuff_rv"] = f[f"stuff_rv_{stuff_kind}"]

    # ---------------- Pitching+ (its own model: stuff + location + count + platoon) ----------------
    lgb_pit = lgb.LGBMRegressor(n_estimators=1500, learning_rate=0.1, max_bin=127, num_leaves=63,
                                min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                verbose=-1)
    Xp = f[pm.PITCHING_V2_FEATURES]
    lgb_pit.fit(Xp[tr], d.loc[tr, "rv"], eval_set=[(Xp[va], d.loc[va, "rv"])], categorical_feature=["ptype"],
                callbacks=[lgb.early_stopping(30, verbose=False), lgb.log_evaluation(100)])
    f["pitching_rv"] = lgb_pit.predict(Xp)
    if not args.quick:
        joblib.dump(lgb_pit, MODELS / "pitching_lgbm_v2.pkl")
    print("  pitching LightGBM done", flush=True)

    # ---------------- Scales ----------------
    trv = f[tr | va]
    meta = {"version": 2, "design": "FanGraphs Stuff+/Location+/Pitching+ (10 pts = 1 pitch-level SD)",
            "trained_on": f"{int(tr.sum()):,} D1 pitches (2026), pitcher-held-out validation",
            "stuff_model": stuff_kind, "stuff_validation_pick": choice, "count_values": count_values}
    for name, col in [("stuff", "stuff_rv"), ("loc", "loc_rv"), ("pitching", "pitching_rv"),
                      ("stuff_mlp", "stuff_rv_mlp"), ("stuff_lgb", "stuff_rv_lgb"), ("stuff_hyb", "stuff_rv_hyb")]:
        m, s = float(trv[col].mean()), float(trv[col].std())
        meta[name] = {"mean": m, "std": s}
        center = m
        if name == "loc":     # Location+ is centered at 100 within each pitch type
            by = trv.groupby(f.loc[tr | va, "ptype"])[col].mean()
            meta[name]["mean_by_ptype"] = {str(int(k)): float(v) for k, v in by.items()}
            center = f["ptype"].map(by).fillna(m)
        f[name + "_plus"] = 100 - 10.0 * (f[col] - center) / s

    # ---------------- v1 grades for comparison ----------------
    sm, sl, lm, ll = load_models(MODELS, version=1)
    ev = d["split"].isin(["test", "fordham"]).to_numpy()
    old = d.loc[ev, ["Velo", "IVB", "HB", "Spin", "RelH", "RelS", "Ext", "VAA", "HAA", "PlateLocSide", "PlateLocHeight",
             "Balls", "Strikes", "pitch_abbr"]].copy()
    old["zone"] = 0
    old = compute_locationplus(compute_stuffplus(old, sm, sl), lm, ll)
    f["v1_stuff_plus"], f["v1_loc_plus"] = np.nan, np.nan
    f.loc[ev, "v1_stuff_plus"] = old["Stuff+"].to_numpy()
    f.loc[ev, "v1_loc_plus"] = old["Loc+"].to_numpy()

    # ---------------- Evaluation ----------------
    report = {"n_pitches": {k: int(v) for k, v in d["split"].value_counts().items()},
              "minutes": None, "pitch_level": {}, "halves": {}}
    grades = ["v1_stuff_plus", "v1_loc_plus", "stuff_mlp_plus", "stuff_lgb_plus", "stuff_hyb_plus", "stuff_plus",
              "loc_plus", "pitching_plus"]
    for split in ["test", "fordham"]:
        e = f[d["split"].eq(split).to_numpy()]
        pl = {}
        for g in grades:
            pl[g] = {"corr_with_pitch_rv(-)": round(float(-e[g].corr(e["rv"])), 4),
                     "whiff_auc": round(float(roc_auc_score(e["whiff"], e[g])), 4),
                     "csw_auc": round(float(roc_auc_score(e["csw"], e[g])), 4)}
        report["pitch_level"][split] = pl
        es = e.sort_values("Date", kind="stable")
        report["halves"][split] = {
            "pitch_type": halves_test(es, grades, min_n=60 if split == "fordham" else 80),
            "pitcher": halves_test(es, grades, min_n=150, keys=("pkey",)),
        }
    report["minutes"] = round((time.time() - t0) / 60, 1)
    report["stuff_model"] = stuff_kind
    report["scales"] = {k: meta[k] for k in ["stuff", "loc", "pitching", "stuff_mlp", "stuff_lgb", "stuff_hyb"]}
    print(json.dumps(report, indent=1))

    if args.quick:
        npz.unlink()
        return
    joblib.dump(lgb_loc, MODELS / "location_lgbm_v2.pkl")
    (MODELS / "pitch_models_v2.json").write_text(json.dumps(meta, indent=1))
    (MODELS / "pitch_models_v2_report.json").write_text(json.dumps(report, indent=1))
    print("wrote models/stuff_mlp_v2.npz, location_lgbm_v2.pkl, pitch_models_v2.json")


if __name__ == "__main__":
    main()
