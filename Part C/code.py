"""
Part C - Segments, Spend Model and Revenue at Risk  (Python 3.12)

Run from VS Code (Run > Run Python File) or:  python part_c.py

INPUT FILES (edit the two paths below if yours live elsewhere):
    SUBSCRIBERS_PATH  -> data/clean/subscribers.csv   (Part A output)
    TEST_SCORES_PATH  -> outputs/test_scores.csv      (Part B output)
The script also falls back to files sitting next to this script, so you can
simply drop subscribers.csv and test_scores.csv in the same folder.

OUTPUT FILES (written to the 'outputs' folder next to this script):
    outputs/segments.csv, outputs/retention_priority.csv,
    outputs/kmeans_table.csv, outputs/partC_report.md  (tables + README text)
"""
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
                             silhouette_score)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)

# ----------------------------------------------------------------------------
# 0. PATHS  (edit here if needed)
# ----------------------------------------------------------------------------
BASE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()

SUBSCRIBERS_PATH = BASE / "data" / "clean" / "subscribers.csv"
TEST_SCORES_PATH = BASE / "outputs" / "test_scores.csv"
OUT_DIR = BASE / "outputs"

# Fallbacks: same folder as the script, or the upload location of this chat.
UPLOAD_DIR = Path("/mnt/user-data/uploads")


def resolve(primary: Path, filename: str) -> Path:
    for p in (primary, BASE / filename, Path.cwd() / filename, UPLOAD_DIR / filename):
        if p.exists():
            return p
    raise FileNotFoundError(
        f"Could not find {filename}. Edit SUBSCRIBERS_PATH / TEST_SCORES_PATH "
        f"at the top of the script. Tried: {primary}")


SUBSCRIBERS_PATH = resolve(SUBSCRIBERS_PATH, "subscribers.csv")
TEST_SCORES_PATH = resolve(TEST_SCORES_PATH, "test_scores.csv")
OUT_DIR.mkdir(parents=True, exist_ok=True)

FINAL_K = 4          # chosen from {3, 4, 5} - justification printed below
SEED = 42
report: list[str] = []   # collected for outputs/partC_report.md


def say(text: str = "") -> None:
    print(text)
    report.append(text)


def header(text: str) -> None:
    say("\n" + "=" * 78)
    say(text)
    say("=" * 78)


subs = pd.read_csv(SUBSCRIBERS_PATH)
tests = pd.read_csv(TEST_SCORES_PATH)
say(f"Loaded subscribers: {subs.shape}  from {SUBSCRIBERS_PATH}")
say(f"Loaded test scores: {tests.shape}  from {TEST_SCORES_PATH}")
assert len(subs) == 2400, "Expected 2,400 clean subscribers"

# ----------------------------------------------------------------------------
# TASK 1. K-MEANS  (K = 2..8)
# ----------------------------------------------------------------------------
header("TASK 1 - K-means: inertia and silhouette for K = 2..8")
CLUSTER_COLS = ["tenure_months", "hours_watched_per_week", "monthly_recharge_inr"]
X_raw = subs[CLUSTER_COLS]
scaler = StandardScaler().fit(X_raw)
X_scaled = scaler.transform(X_raw)

rows = []
for k in range(2, 9):
    km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(X_scaled)
    rows.append({"K": k, "inertia": round(km.inertia_, 1),
                 "silhouette": round(silhouette_score(X_scaled, km.labels_), 3)})
ktable = pd.DataFrame(rows)
say(ktable.to_string(index=False))
ktable.to_csv(OUT_DIR / "kmeans_table.csv", index=False)

say("""
Reading the elbow: inertia drops steeply from K=2 to K=3 and K=4 (about 3728 ->
2813 -> 2194), then the gains shrink (K=5 ~1781, K=6 ~1503, K=7 ~1293, K=8 ~1191);
the bend is around K=4. Silhouette is flat across K=3-5 (0.346 / 0.340 / 0.343),
so it does not separate them. Chosen K = 4: it sits at the elbow, its silhouette
is within 0.01 of K=3 and K=5, and four segments map to clearly different
business stories (Premium, At-Risk, Loyal and an engaged/mid group) while K=3
merges groups that need different actions and K=5 splits hairs.

Why K=8 always has lower inertia than K=2: inertia is the within-cluster sum of
squared distances, and adding clusters can only shrink (or keep) every point's
distance to its nearest centre - at K=n it would be zero - so inertia falls
monotonically and cannot pick K on its own. K=2 has the best silhouette here
because the data has one dominant coarse split (e.g. low-tenure / low-recharge vs
the rest) and there is no sharply separated finer structure, so any further
split cuts through dense regions and lowers cohesion/separation. Neither fact
alone picks K: inertia always favours more clusters and silhouette here favours
the trivially coarse K=2, so we combine the elbow, silhouette and whether the
segments are actionable for the business.""")

# ----------------------------------------------------------------------------
# TASK 2. PROFILE, NAME, ASSIGN
# ----------------------------------------------------------------------------
header(f"TASK 2 - Profile, name and assign (K = {FINAL_K})")
kmeans = KMeans(n_clusters=FINAL_K, n_init=10, random_state=SEED).fit(X_scaled)
subs["segment_id"] = kmeans.labels_

profile = (subs.groupby("segment_id")
           .agg(size=("subscriber_id", "count"),
                mean_tenure_months=("tenure_months", "mean"),
                mean_hours_per_week=("hours_watched_per_week", "mean"),
                mean_monthly_recharge_inr=("monthly_recharge_inr", "mean"),
                churn_rate=("churned", "mean"))
           .round(3))

# --- business names (rule based, so they stay correct whatever the numbering) ---
premium_id = profile["mean_monthly_recharge_inr"].idxmax()
atrisk_id = profile["churn_rate"].idxmax()
names: dict[int, str] = {premium_id: "Premium"}
if atrisk_id != premium_id:
    names[atrisk_id] = "At-Risk"
remaining = [i for i in profile.index if i not in names]
fallback = ["Loyal Veterans", "Engaged Mainstream", "Steady Casuals", "Budget Viewers"]
# Most tenured remaining -> Loyal Veterans; most hours -> Engaged Mainstream; rest by order.
if remaining:
    loyal = profile.loc[remaining, "mean_tenure_months"].idxmax()
    names[loyal] = "Loyal Veterans"
    remaining.remove(loyal)
if remaining:
    engaged = profile.loc[remaining, "mean_hours_per_week"].idxmax()
    names[engaged] = "Engaged Mainstream"
    remaining.remove(engaged)
for r, n in zip(remaining, ["Steady Casuals", "Budget Viewers"]):
    names[r] = n

actions = {
    "Premium": "Protect: VIP support line, early access to HD/sports bundles, loyalty perks - do not discount.",
    "At-Risk": "Intervene: proactive retention call, targeted win-back offer or plan downgrade option, fix support issues; onboard new joiners.",
    "Loyal Veterans": "Reward and upsell: tenure rewards, add-on and annual-plan offers, referral incentives.",
    "Engaged Mainstream": "Grow: bundle HD/sports add-ons and nudge towards a higher plan.",
    "Steady Casuals": "Nurture: content recommendations to raise viewing hours.",
    "Budget Viewers": "Retain cheaply: low-cost packs and auto-renew nudges.",
}
profile["segment_name"] = profile.index.map(names)
profile["recommended_action"] = profile["segment_name"].map(actions)
profile["flag"] = ""
profile.loc[premium_id, "flag"] = "PREMIUM (highest mean monthly recharge)"
profile.loc[atrisk_id, "flag"] += (" / " if premium_id == atrisk_id else "") + \
    "AT-RISK (highest churn rate)"
say(profile.drop(columns="recommended_action").to_string())
say("\nRecommended actions:")
for sid, row in profile.iterrows():
    say(f"  Segment {sid} - {row['segment_name']}: {row['recommended_action']}")
say("\nNote: cluster numbers (0, 1, 2, ...) are only labels with no order or ranking; "
    "they can change with the seed or K. Churn was used only to DESCRIBE segments, "
    "never to build them.")

# --- new subscriber assigned by hand ---
header("TASK 2 (cont.) - Assign a new subscriber by hand")
new_sub = pd.DataFrame([{"tenure_months": 4, "hours_watched_per_week": 15,
                         "monthly_recharge_inr": 520}])
new_scaled = scaler.transform(new_sub)                     # shape (1, 3)
centroids = kmeans.cluster_centers_                        # in scaled space
dist = np.sqrt(((centroids - new_scaled) ** 2).sum(axis=1))  # Euclidean, by hand
say(f"Scaled new subscriber: {np.round(new_scaled[0], 4)}")
for sid in np.argsort(dist):
    say(f"  distance to centroid {sid} ({names[sid]}): {dist[sid]:.3f}")
hand_pick = int(np.argmin(dist))
sk_pick = int(kmeans.predict(new_scaled)[0])
say(f"Nearest centroid by hand: {hand_pick} ({names[hand_pick]}); "
    f"kmeans.predict: {sk_pick} ({names[sk_pick]}) -> agree = {hand_pick == sk_pick}")
assert hand_pick == sk_pick, "Hand computation disagrees with kmeans.predict"

# --- segments.csv ---
subs["segment_name"] = subs["segment_id"].map(names)
seg_out = subs[["subscriber_id", "segment_id", "segment_name"]]
assert len(seg_out) == 2400
seg_out.to_csv(OUT_DIR / "segments.csv", index=False)
say(f"\nWrote {OUT_DIR / 'segments.csv'} ({len(seg_out)} rows)")

# ----------------------------------------------------------------------------
# TASK 3. COLLINEARITY, RIDGE & LASSO
# ----------------------------------------------------------------------------
header("TASK 3(a) - Correlation matrix and pairs with |r| > 0.9")
CORR_COLS = ["hours_watched_per_week", "hd_hours_per_week",
             "sports_hours_per_week", "channels_watched"]
corr = subs[CORR_COLS].corr()
say(corr.round(3).to_string())
say("\nPairs with |correlation| > 0.9:")
for i, a in enumerate(CORR_COLS):
    for b in CORR_COLS[i + 1:]:
        if abs(corr.loc[a, b]) > 0.9:
            say(f"  {a} - {b}: {corr.loc[a, b]:.3f}")

header("TASK 3(b) - Spend model (churned = 0 only): LinearRegression, Ridge, Lasso")
FEATURES = ["monthly_recharge_inr", "tenure_months", "hours_watched_per_week",
            "hd_hours_per_week", "sports_hours_per_week", "channels_watched",
            "support_calls_90d"]
TARGET = "next_cycle_recharge_inr"
active = subs[subs["churned"] == 0].dropna(subset=FEATURES + [TARGET])
X_tr, X_te, y_tr, y_te = train_test_split(active[FEATURES], active[TARGET],
                                          test_size=0.2, random_state=42)
say(f"Rows: train = {len(X_tr)}, test = {len(X_te)}")

ALPHAS = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]
models = {
    "LinearRegression": (Pipeline([("scaler", StandardScaler()),
                                   ("model", LinearRegression())]), None),
    "Ridge": (Pipeline([("scaler", StandardScaler()),
                        ("model", Ridge())]), {"model__alpha": ALPHAS}),
    "Lasso": (Pipeline([("scaler", StandardScaler()),
                        ("model", Lasso(max_iter=10000))]), {"model__alpha": ALPHAS}),
}
fitted: dict[str, Pipeline] = {}
res_rows = []
for name, (pipe, grid) in models.items():
    if grid is None:
        cv_r2 = GridSearchCV(pipe, {}, cv=5, scoring="r2").fit(X_tr, y_tr).best_score_
        best = pipe.fit(X_tr, y_tr)
        alpha = np.nan
    else:
        gs = GridSearchCV(pipe, grid, cv=5, scoring="r2").fit(X_tr, y_tr)
        best, alpha, cv_r2 = gs.best_estimator_, gs.best_params_["model__alpha"], gs.best_score_
    pred = best.predict(X_te)
    fitted[name] = best
    res_rows.append({"model": name, "best_alpha": alpha, "cv_R2": round(cv_r2, 4),
                     "test_R2": round(r2_score(y_te, pred), 4),
                     "test_MAE": round(mean_absolute_error(y_te, pred), 2),
                     "test_RMSE": round(float(np.sqrt(mean_squared_error(y_te, pred))), 2)})
say(pd.DataFrame(res_rows).to_string(index=False))

header("TASK 3(c) - Coefficients Lasso sets exactly to zero")
coefs = pd.DataFrame({"Linear": fitted["LinearRegression"].named_steps["model"].coef_,
                      "Ridge": fitted["Ridge"].named_steps["model"].coef_,
                      "Lasso": fitted["Lasso"].named_steps["model"].coef_},
                     index=FEATURES)
say(coefs.round(3).to_string())
zero = [f for f, c in zip(FEATURES, coefs["Lasso"]) if c == 0.0]
say(f"\nLasso coefficients exactly zero: {zero}")
say("""
Why: the L1 penalty charges for every unit of |coefficient|, so when several
features carry nearly the same information (hours, HD hours, sports hours and
channels are correlated above 0.9) the model can get the same fit by keeping one
and zeroing the rest, which lowers the penalty at almost no cost in error. Which
of the redundant features survives is a near-tie, so Lasso's corner solutions
drop the ones that add the least unique signal; Ridge only shrinks them.""")

header("TASK 3(d) - Stability experiment (coef of hours_watched_per_week)")
hrs_idx = FEATURES.index("hours_watched_per_week")
lin_c, rdg_c = [], []
for k in range(5):
    Xs = X_tr.sample(frac=0.8, random_state=k)
    ys = y_tr.loc[Xs.index]
    lin = Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())]).fit(Xs, ys)
    rdg = Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=30))]).fit(Xs, ys)
    lin_c.append(lin.named_steps["model"].coef_[hrs_idx])
    rdg_c.append(rdg.named_steps["model"].coef_[hrs_idx])
say("Subsample  LinearReg coef   Ridge(30) coef")
for k in range(5):
    say(f"    k={k}      {lin_c[k]:10.3f}      {rdg_c[k]:10.3f}")
say(f"\nPopulation std (np.std, ddof=0): LinearRegression = {np.std(lin_c):.3f}, "
    f"Ridge(alpha=30) = {np.std(rdg_c):.3f}")
say(f"(Sample std, ddof=1, for reference: {np.std(lin_c, ddof=1):.3f} vs {np.std(rdg_c, ddof=1):.3f})")
say("""
Interpretation: with highly correlated features, ordinary least squares can trade
weight between near-duplicate columns, so the individual coefficient of
hours_watched_per_week swings a lot between resamples while the predictions stay
equally good. Ridge shrinks and spreads weight across correlated features, so its
coefficient is much steadier. Individual coefficients of correlated features
should therefore not be read as 'the effect of that feature'; trust predictions
and the group of features together, not single coefficients.""")

# ----------------------------------------------------------------------------
# TASK 4. REVENUE AT RISK
# ----------------------------------------------------------------------------
header("TASK 4 - Revenue at risk (Part B test set)")
feat_cols = ["subscriber_id"] + FEATURES
scored = tests.merge(subs[feat_cols + ["segment_name"]].drop(
    columns=[c for c in FEATURES if c in tests.columns]),
    on="subscriber_id", how="left", validate="one_to_one")
# tenure/recharge/support_calls exist in test_scores too (identical values) - restore them
for c in FEATURES:
    if c not in scored.columns:
        scored[c] = tests[c] if c in tests.columns else np.nan
missing_feats = [c for c in FEATURES if scored[c].isna().any()]
if missing_feats:  # fall back to values from subscribers.csv for anything missing
    scored = tests[["subscriber_id", "churned", "churn_prob"]].merge(
        subs[feat_cols + ["segment_name"]], on="subscriber_id", how="left")
assert len(scored) == 480 and scored[FEATURES].notna().all().all(), "Feature merge failed"

best_ridge = fitted["Ridge"]
scored["predicted_next_recharge_inr"] = best_ridge.predict(scored[FEATURES])
scored["churn_probability"] = scored["churn_prob"]
scored["revenue_at_risk_inr"] = scored["churn_probability"] * scored["predicted_next_recharge_inr"]

top15 = (scored.sort_values("revenue_at_risk_inr", ascending=False).head(15)
         [["subscriber_id", "churn_probability", "predicted_next_recharge_inr",
           "revenue_at_risk_inr", "segment_name", "churned"]].copy())
top15[["churn_probability", "predicted_next_recharge_inr", "revenue_at_risk_inr"]] = \
    top15[["churn_probability", "predicted_next_recharge_inr", "revenue_at_risk_inr"]].round(2)
top15.to_csv(OUT_DIR / "retention_priority.csv", index=False)
say(top15.to_string(index=False))
n_churned = int(top15["churned"].sum())
say(f"\nSum of revenue at risk for the 15: INR {top15['revenue_at_risk_inr'].sum():,.2f}")
say(f"Of these 15, {n_churned} actually churned (base rate in test set = "
    f"{tests['churned'].mean():.1%}). Bar: at least 9 -> {'MET' if n_churned >= 9 else 'NOT MET'}")
say(f"\nWrote {OUT_DIR / 'retention_priority.csv'} ({len(top15)} rows)")

say("\nREADME note: This priority list is built from test-set subscribers whose outcome "
    "is already known, so it illustrates the method and is not a forward-looking evaluation.")

(OUT_DIR / "partC_report.md").write_text("```\n" + "\n".join(report) + "\n```\n", encoding="utf-8")
print(f"\nAll done. Files are in: {OUT_DIR}")
