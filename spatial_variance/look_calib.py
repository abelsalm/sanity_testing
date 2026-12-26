"""Summary of calib_bayes.py. usage: look_calib.py <files...>"""
import sys, pandas as pd; pd.set_option("display.width", 220); d = pd.concat([pd.read_parquet(f) for f in sys.argv[1:]]); inside = lambda v: ((v > .05) & (v < .95)).mean()
w = d[d["mode"] != "exact"]
if len(w): print(w.groupby("mode").agg(n=("rep", "size"), tau_in=("pit_tau", inside), tau_above=("pit_tau", lambda v: (v > .95).mean()), tau_below=("pit_tau", lambda v: (v < .05).mean()), L_in=("pit_L", inside), om_in=("pit_om", inside), om_above=("pit_om", lambda v: (v > .95).mean()), map=("cover_s", "mean"), map_se=("cover_s", "sem"), x=("cover_x", "mean"), ess_tau=("ess_tau", "median"), ess_lp=("ess_lp", "median"), lp=("lp", "mean"), sec=("seconds", "max")).round(3).to_string())
e = d[d["mode"] == "exact"]
if len(e):
    e = e.assign(eff=e[["eff_1", "eff_lo", "eff_hi"]].min(axis=1)); ok = e[e.eff > .01]; print("exact value reliable for", len(ok), "of", len(e), "genes")
    for a in ("lo", "1", "hi"): print("EP - exact,", a, (ok["ep_" + a] - ok["is_" + a]).describe(percentiles=[.05, .5, .95]).round(3).to_dict())
    D = (ok.ep_hi - ok.ep_lo) - (ok.is_hi - ok.is_lo); print("tilt of EP towards strong maps:", D.describe(percentiles=[.05, .5, .95]).round(3).to_dict()); print(e.assign(tilt=(e.ep_hi - e.ep_lo) - (e.is_hi - e.is_lo), err=e.ep_1 - e.is_1)[["rep", "realised", "tau", "L", "om", "err", "tilt", "eff"]].round(2).head(12).to_string())
