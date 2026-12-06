# =====================================================================
# Assignment 2 | Topic 43: Effectiveness of ITMS on Pedestrian Safety
#                in Cities
# Student : Mannu | Roll No: 12413009 | Data: SYNTHETIC (generated here)
# =====================================================================

# ---------------------------------------------------------------------
# STEP 1: Import libraries and basic settings
# ---------------------------------------------------------------------
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, cross_val_score
from sklearn.feature_selection import SelectKBest, f_regression

SEED = 12413009
np.random.seed(SEED)                      # roll number as the seed
os.makedirs("figures", exist_ok=True)
sns.set_theme(style="whitegrid", font="serif",
              rc={"axes.grid.axis": "y"})
pd.set_option("display.width", 130)
pd.set_option("display.max_columns", 30)

SAVE = "figures/fig_t43_{}.png"
ORDER = ["None", "Red-Light Camera", "Speed Camera", "Alcohol Detection"]
COL = {"None": "#8c9aa5", "Red-Light Camera": "#2166ac",
       "Speed Camera": "#b2182b", "Alcohol Detection": "#e08214"}
NOTICE_TARGET = 15   # days to send an e-challan notice (assumed benchmark)


def pfmt(p):
    """Readable p-value text."""
    return "< 0.001" if p < 0.001 else f"= {p:.3f}"

# ---------------------------------------------------------------------
# STEP 2: Generate the SYNTHETIC dataset
# ---------------------------------------------------------------------
# One row = one location (junction / crossing / stretch). Crash counts
# cover 36 months BEFORE and 36 months AFTER the ITMS decision date.
N = 150
loc_types = ["Signalised Junction", "Mid-block Crossing", "Market Area",
             "School Zone", "Highway Crossing"]
# speed limit options, mean pedestrians/hour, mean vehicles ('000/day),
# average liquor outlets within 500 m
P = {"Signalised Junction": ([40, 50], 600, 45, 1.5),
     "Mid-block Crossing":  ([40, 50, 60], 300, 30, 1.0),
     "Market Area":         ([30, 40], 900, 25, 3.0),
     "School Zone":         ([30, 40], 400, 20, 0.3),
     "Highway Crossing":    ([60, 70, 80], 150, 55, 2.0)}

ltype = [str(t) for t in np.random.choice(loc_types, N,
                                          p=[.35, .20, .15, .10, .20])]
rows = []
for i, t in enumerate(ltype):
    sp, pm, tm, lq = P[t]
    speed = int(np.random.choice(sp))
    ped = max(50, np.random.normal(pm, 0.25 * pm))
    traffic = max(5, np.random.normal(tm, 0.20 * tm))
    foot = int(np.random.choice([1, 2, 3, 4, 5], p=[.10, .20, .30, .25, .15]))
    liquor = int(np.random.poisson(lq))
    zebra = int(np.random.rand() < 0.6)
    lam = 1.8 * (3 + 0.012 * ped + 0.15 * traffic + 0.06 * (speed - 30)
                 + 0.5 * liquor + (0 if zebra else 2) - 0.6 * (foot - 3))
    lam *= np.random.lognormal(0, 0.3)
    crashes = max(3, np.random.poisson(max(lam, 3)))
    pf = 0.04 + 0.0015 * (speed - 30)                # fatality chance
    fatal = int(np.random.binomial(crashes, pf))
    serious = int(np.random.binomial(crashes - fatal, 0.22))
    rows.append(dict(location_id=f"L{i+1:03d}", location_type=t,
                     speed_limit_kmph=speed, ped_volume_per_hr=round(ped),
                     traffic_volume_k=round(traffic, 1),
                     footpath_quality=foot, liquor_outlets_500m=liquor,
                     has_zebra=zebra, crashes_before=int(crashes),
                     fatalities_before=fatal, serious_before=serious))
df = pd.DataFrame(rows)
df["epdo_before"] = (10 * df.fatalities_before + 3 * df.serious_before
                     + (df.crashes_before - df.fatalities_before
                        - df.serious_before))

# 2.2 Which locations got an ITMS device? (assumed deployment criteria)
elig = {"Speed Camera": (df.speed_limit_kmph >= 50)
                        & (df.fatalities_before >= 2),
        "Alcohol Detection": df.liquor_outlets_500m >= 3,
        "Red-Light Camera": (df.location_type == "Signalised Junction")
                            & (df.ped_volume_per_hr >= 500)}
quota = {"Speed Camera": 30, "Alcohol Detection": 25, "Red-Light Camera": 30}
z_epdo = stats.zscore(df.epdo_before)
itms = np.array(["None"] * N, dtype=object)
for name in ["Speed Camera", "Alcohol Detection", "Red-Light Camera"]:
    score = (2 * elig[name].values + 0.5 * z_epdo
             + np.random.normal(0, 0.8, N))      # real life is not perfect
    score[itms != "None"] = -99
    itms[np.argsort(-score)[:quota[name]]] = name
df["itms_type"] = itms
tr = df.itms_type != "None"

# 2.3 Operational data exists only where a device is installed
up_mean = {"Red-Light Camera": 88, "Speed Camera": 82,
           "Alcohol Detection": 74}
vio_mean = {"Red-Light Camera": 220, "Speed Camera": 400,
            "Alcohol Detection": 60}
for c in ["device_uptime_pct", "violations_per_month", "fine_recovery_pct",
          "notice_delay_days", "calibration_overdue_months"]:
    df[c] = np.nan
for i in df.index[tr]:
    t = df.at[i, "itms_type"]
    df.at[i, "device_uptime_pct"] = np.clip(
        np.random.normal(up_mean[t], 9), 45, 99.5)
    df.at[i, "violations_per_month"] = np.random.poisson(vio_mean[t])
    df.at[i, "fine_recovery_pct"] = np.clip(
        np.random.normal(55, 15), 15, 95)
    df.at[i, "notice_delay_days"] = np.clip(
        np.random.gamma(4, 4.5), 2, 60)
    df.at[i, "calibration_overdue_months"] = (
        0 if np.random.rand() < 0.7 else np.random.randint(1, 11))

# 2.4 AFTER period: effect depends on device type and how well it runs
base_eff = {"Red-Light Camera": .22, "Speed Camera": .28,
            "Alcohol Detection": .18}
sev_bonus = {"Red-Light Camera": .08, "Speed Camera": .20,
             "Alcohol Detection": .12}
total = np.zeros(N); bonus = np.zeros(N)
for i in df.index:
    t = df.at[i, "itms_type"]
    if t == "None":                       # city-wide background trend only
        total[i] = np.clip(0.04 + np.random.normal(0, 0.04), 0, 0.2)
    else:
        r = df.loc[i]
        eff = (base_eff[t] + 0.006 * (r.device_uptime_pct - 80)
               + 0.004 * (r.fine_recovery_pct - 55)
               - 0.004 * (r.notice_delay_days - 18)
               - 0.008 * r.calibration_overdue_months
               + np.random.normal(0, 0.04))
        total[i] = 0.04 + np.clip(eff, 0, 0.75)
        bonus[i] = sev_bonus[t]
df["fatalities_after"] = [np.random.binomial(f, 1 - min(.9, tt + b))
                          for f, tt, b in zip(df.fatalities_before, total,
                                              bonus)]
df["serious_after"] = [np.random.binomial(s, 1 - min(.9, tt + .6 * b))
                       for s, tt, b in zip(df.serious_before, total, bonus)]
ca = [np.random.binomial(c, 1 - tt) + np.random.poisson(1.5)
      for c, tt in zip(df.crashes_before, total)]
df["crashes_after"] = np.maximum(ca, df.fatalities_after + df.serious_after)
df["epdo_after"] = (10 * df.fatalities_after + 3 * df.serious_after
                    + (df.crashes_after - df.fatalities_after
                       - df.serious_after))

# 2.5 Add realistic data problems
df.loc[np.random.choice(N, 6, replace=False), "ped_volume_per_hr"] = np.nan
df.loc[np.random.choice(N, 7, replace=False), "footpath_quality"] = np.nan
for c in ["device_uptime_pct", "fine_recovery_pct", "notice_delay_days"]:
    df.loc[np.random.choice(df.index[tr], 8, replace=False), c] = np.nan
bad = np.random.choice(df.index[df.ped_volume_per_hr.notna()], 3,
                       replace=False)
df.loc[bad, "ped_volume_per_hr"] *= 10          # data entry mistakes
df = pd.concat([df, df.sample(6, random_state=SEED)])     # 6 duplicates
df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)
df.to_csv("itms_pedestrian_synthetic.csv", index=False)

# ---------------------------------------------------------------------
# STEP 3: First look at the data
# ---------------------------------------------------------------------
print("===== 3.1 Sample of the dataset (first 8 rows) =====")
print(df.head(8).to_string())
print("\n===== 3.2 Shape and data types =====")
print("Rows, columns:", df.shape)
print(df.dtypes.to_string())

# ---------------------------------------------------------------------
# STEP 4: Data preprocessing
# ---------------------------------------------------------------------
print("\n===== 4.1 Missing values and duplicates =====")
miss = df.isna().sum()
print(miss[miss > 0].to_string())
print("Duplicate rows:", df.duplicated().sum())
df = df.drop_duplicates().reset_index(drop=True)
print("Rows after removing duplicates:", len(df))
treated = df.itms_type != "None"
print("Missing operational values are only counted for treated sites:")
print(df.loc[treated, ["device_uptime_pct", "fine_recovery_pct",
                       "notice_delay_days"]].isna().sum().to_string())

# imputation (median of the same group); *_filled keeps raw columns intact
df["ped_volume_filled"] = df["ped_volume_per_hr"].fillna(
    df.groupby("location_type")["ped_volume_per_hr"].transform("median"))
df["footpath_filled"] = df["footpath_quality"].fillna(
    df["footpath_quality"].median())
for c, new in [("device_uptime_pct", "uptime_filled"),
               ("fine_recovery_pct", "recovery_filled"),
               ("notice_delay_days", "delay_filled")]:
    df[new] = df[c].fillna(df.groupby("itms_type")[c].transform("median"))

print("\n===== 4.2 Outlier detection =====")
zp = np.abs(stats.zscore(df["ped_volume_filled"]))
print("Pedestrian volume, Z-score (|z| > 3):", int((zp > 3).sum()))
q1 = df.groupby("location_type")["ped_volume_filled"].transform(
    lambda s: s.quantile(.25))
q3 = df.groupby("location_type")["ped_volume_filled"].transform(
    lambda s: s.quantile(.75))
fence = q3 + 1.5 * (q3 - q1)
bad_ped = df["ped_volume_filled"] > fence
print("Pedestrian volume, IQR fence per location type:", int(bad_ped.sum()))
print(df.loc[bad_ped, ["location_id", "location_type",
                       "ped_volume_filled"]].to_string())
df["ped_volume_clean"] = df["ped_volume_filled"].clip(upper=fence)

# crash counts: flag unusually bad locations but KEEP them (real black spots)
qq1, qq3 = df.epdo_before.quantile([.25, .75])
epdo_fence = qq3 + 1.5 * (qq3 - qq1)
print(f"EPDO before: IQR upper fence = {epdo_fence:.0f}, locations above "
      f"it = {(df.epdo_before > epdo_fence).sum()}")

# derived columns used later
df["severe_before"] = df.fatalities_before + df.serious_before
df["severe_after"] = df.fatalities_after + df.serious_after
df["crash_pct_change"] = ((df.crashes_after - df.crashes_before)
                          / df.crashes_before * 100)
df["epdo_pct_change"] = ((df.epdo_after - df.epdo_before)
                         / df.epdo_before * 100)
df["epdo_reduction_pct"] = -df["epdo_pct_change"]
df["treated"] = (df.itms_type != "None").astype(int)

print("\n===== 4.3 Statistical summary =====")
cols = ["speed_limit_kmph", "ped_volume_clean", "traffic_volume_k",
        "liquor_outlets_500m", "crashes_before", "crashes_after",
        "epdo_before", "epdo_after"]
print(df[cols].describe().round(1).T.to_string())
print("\nLocations per ITMS group:")
print(df.itms_type.value_counts().reindex(ORDER).to_string())

print("\n===== 4.4 Correlation of crash counts with site features =====")
feat_c = ["ped_volume_clean", "traffic_volume_k", "speed_limit_kmph",
          "liquor_outlets_500m", "footpath_filled"]
print(df[feat_c + ["crashes_before"]].corr()["crashes_before"]
      .drop("crashes_before").round(2).to_string())

fig, ax = plt.subplots(1, 3, figsize=(12, 3.9))
sns.histplot(df["epdo_before"], bins=15, color="#8c9aa5", ax=ax[0])
ax[0].set_xlabel("Severity before (EPDO)"); ax[0].set_ylabel("Locations")
ax[0].set_title("Distribution of severity")
sns.boxplot(data=df, x="location_type", y="crashes_before", color="#c9d1d8",
            ax=ax[1], fliersize=2)
ax[1].set_xlabel(""); ax[1].set_ylabel("Crashes in 36 months")
ax[1].set_title("Crashes by location type")
plt.setp(ax[1].get_xticklabels(), rotation=25, ha="right", fontsize=8)
sns.scatterplot(data=df, x="ped_volume_clean", y="crashes_before",
                hue="speed_limit_kmph", palette="viridis", s=30, ax=ax[2])
ax[2].set_xlabel("Pedestrians per hour"); ax[2].set_ylabel("Crashes before")
ax[2].set_title("Footfall, speed limit and crashes")
ax[2].legend(title="Speed limit", fontsize=7, title_fontsize=8, frameon=False)
sns.despine(); plt.tight_layout()
plt.savefig(SAVE.format(1), dpi=200); plt.show()

# ---------------------------------------------------------------------
# STEP 5: Were devices placed by the criteria? (Objective 1)
# ---------------------------------------------------------------------
df["ok_speed"] = (df.speed_limit_kmph >= 50) & (df.fatalities_before >= 2)
df["ok_alcohol"] = df.liquor_outlets_500m >= 3
df["ok_redlight"] = ((df.location_type == "Signalised Junction")
                     & (df.ped_volume_clean >= 500))
flag_col = {"Speed Camera": "ok_speed", "Alcohol Detection": "ok_alcohol",
            "Red-Light Camera": "ok_redlight"}
print("\n===== 5.1 Profile of locations by ITMS group (before data) =====")
prof = df.groupby("itms_type").agg(
    locations=("location_id", "count"),
    ped_per_hr=("ped_volume_clean", "mean"),
    speed_limit=("speed_limit_kmph", "mean"),
    liquor_outlets=("liquor_outlets_500m", "mean"),
    crashes_before=("crashes_before", "mean"),
    fatalities_before=("fatalities_before", "mean"),
    epdo_before=("epdo_before", "mean")).loc[ORDER].round(1)
print(prof.to_string())

print("\n===== 5.2 Compliance with the assumed deployment criteria =====")
comp = {}
for name, c in flag_col.items():
    sub = df[df.itms_type == name]
    comp[name] = sub[c].mean() * 100
    covered = df[df[c]].treated.mean() * 100
    print(f"{name}: {comp[name]:.1f}% of installed devices meet the "
          f"criterion | {covered:.1f}% of eligible sites have any ITMS")
overall = np.mean([df.loc[df.itms_type == n, c].mean()
                   for n, c in flag_col.items()]) * 100
print(f"Average compliance across the three device types: {overall:.1f}%")

groups = [g.epdo_before.values for _, g in df.groupby("itms_type")]
f_pre, p_pre = stats.f_oneway(*groups)
chi_t, p_ct, _, _ = stats.chi2_contingency(
    pd.crosstab(df.location_type, df.itms_type))
print(f"ANOVA on EPDO before, 4 groups: F={f_pre:.2f}, "
      f"p {pfmt(p_pre)}")
print(f"Chi-square (location type vs ITMS group): chi2={chi_t:.1f}, "
      f"p {pfmt(p_ct)}")

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ax[0].bar(list(comp.keys()), list(comp.values()),
          color=[COL[k] for k in comp])
ax[0].set_ylabel("% of devices meeting the criterion")
ax[0].set_title("Criteria compliance of installed devices")
ax[0].set_ylim(0, 100)
plt.setp(ax[0].get_xticklabels(), rotation=15, ha="right")
sns.boxplot(data=df, x="itms_type", y="epdo_before", order=ORDER,
            hue="itms_type", hue_order=ORDER, palette=COL, legend=False,
            ax=ax[1], fliersize=2)
ax[1].set_xlabel(""); ax[1].set_ylabel("Severity score before (EPDO)")
ax[1].set_title("How risky were the sites before installation?")
plt.setp(ax[1].get_xticklabels(), rotation=15, ha="right")
sns.despine(); plt.tight_layout()
plt.savefig(SAVE.format(2), dpi=200); plt.show()

# ---------------------------------------------------------------------
# STEP 6: Did pedestrian crashes and casualties fall? (Objectives 2, 3)
# ---------------------------------------------------------------------
agg = df.groupby("itms_type").agg(
    locations=("location_id", "count"),
    crashes_b=("crashes_before", "sum"), crashes_a=("crashes_after", "sum"),
    fatal_b=("fatalities_before", "sum"), fatal_a=("fatalities_after", "sum"),
    serious_b=("serious_before", "sum"), serious_a=("serious_after", "sum"),
    epdo_b=("epdo_before", "sum"), epdo_a=("epdo_after", "sum")).loc[ORDER]
for m in ["crashes", "fatal", "serious", "epdo"]:
    agg[f"{m}_chg_%"] = ((agg[f"{m}_a"] - agg[f"{m}_b"])
                         / agg[f"{m}_b"] * 100).round(1)
print("\n===== 6.1 Totals before and after (36 months each) =====")
print(agg.to_string())

print("\n===== 6.2 Paired tests inside each group =====")
paired = []
for name in ORDER:
    g = df[df.itms_type == name]
    t_c, p_c = stats.ttest_rel(g.crashes_after, g.crashes_before)
    w_s, p_w = stats.wilcoxon(g.severe_after, g.severe_before)
    paired.append((name, len(g), round(t_c, 2), p_c, p_w))
    print(f"{name:18s} n={len(g):3d} | crashes paired t={t_c:6.2f}, "
          f"p {pfmt(p_c)} | severe casualties Wilcoxon p {pfmt(p_w)}")
paired = pd.DataFrame(paired, columns=["group", "n", "t_crashes",
                                       "p_crashes", "p_severe"])

# difference-in-differences against the control group, bootstrap CI
rng = np.random.default_rng(SEED)


def did_ci(a, b, n_boot=5000):
    d = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean()
         for _ in range(n_boot)]
    return a.mean() - b.mean(), np.percentile(d, [2.5, 97.5])


ctrl = df[df.itms_type == "None"]
did_rows = []
for name in ORDER[1:] + ["Any ITMS"]:
    g = df[df.treated == 1] if name == "Any ITMS" else \
        df[df.itms_type == name]
    d_c, ci_c = did_ci(g.crash_pct_change.values,
                       ctrl.crash_pct_change.values)
    d_e, ci_e = did_ci(g.epdo_pct_change.values,
                       ctrl.epdo_pct_change.values)
    tt, pp = stats.ttest_ind(g.epdo_pct_change, ctrl.epdo_pct_change,
                             equal_var=False)
    did_rows.append(dict(group=name,
                         mean_crash_chg=g.crash_pct_change.mean(),
                         did_crash=d_c, crash_lo=ci_c[0], crash_hi=ci_c[1],
                         mean_epdo_chg=g.epdo_pct_change.mean(),
                         did_epdo=d_e, epdo_lo=ci_e[0], epdo_hi=ci_e[1],
                         p_welch=pp))
did = pd.DataFrame(did_rows).set_index("group")
print("\n===== 6.3 Difference-in-differences vs control (percentage "
      "points) =====")
print(f"Control group mean change: crashes = "
      f"{ctrl.crash_pct_change.mean():.1f}%, EPDO = "
      f"{ctrl.epdo_pct_change.mean():.1f}%")
did_show = did.round(2)
did_show["p_welch"] = did["p_welch"].map(lambda p: "<0.001" if p < 0.001
                                       else f"{p:.3f}")
print(did_show.to_string())

f_ef, p_ef = stats.f_oneway(*[g.epdo_pct_change.values
                              for _, g in df.groupby("itms_type")])
print(f"\nANOVA on % change in EPDO across 4 groups: F={f_ef:.2f}, "
      f"p {pfmt(p_ef)}")
tk = stats.tukey_hsd(*[df.loc[df.itms_type == n, "epdo_pct_change"].values
                       for n in ORDER])
print("Tukey HSD p-values (rows/cols in this order):", ORDER)
print(np.round(tk.pvalue, 3))

mean_loc = df.groupby("itms_type")[["crashes_before", "crashes_after"]] \
             .mean().loc[ORDER]
fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))
xx, wd = np.arange(4), 0.38
ax[0].bar(xx - wd / 2, mean_loc.crashes_before, wd, color="#c9d1d8",
          label="Before (light bars)")
ax[0].bar(xx + wd / 2, mean_loc.crashes_after, wd,
          color=[COL[k] for k in ORDER], label="After (coloured bars)")
ax[0].set_xticks(xx)
ax[0].set_xticklabels(ORDER, rotation=15, ha="right")
ax[0].set_ylabel("Mean pedestrian crashes per location")
ax[0].set_title("Crashes before vs after")
ax[0].legend(frameon=False)
dd = did.round(1)
ax[1].bar(dd.index, dd.did_epdo, color=[COL.get(k, "#555") for k in dd.index],
          yerr=[dd.did_epdo - dd.epdo_lo, dd.epdo_hi - dd.did_epdo],
          capsize=4)
ax[1].axhline(0, c="k", lw=1)
ax[1].set_ylabel("Change vs control (percentage points)")
ax[1].set_title("Difference-in-differences, severity (EPDO)")
plt.setp(ax[1].get_xticklabels(), rotation=15, ha="right")
sns.despine(); plt.tight_layout()
plt.savefig(SAVE.format(3), dpi=200); plt.show()

# ---------------------------------------------------------------------
# STEP 7: High-risk locations (Objective 4)
# ---------------------------------------------------------------------
cut = df.epdo_before.quantile(0.80)
df["high_risk"] = df.epdo_before >= cut
hr = df[df.high_risk]
print("\n===== 7.1 High-risk locations (top 20% EPDO before) =====")
print(f"Cut-off EPDO = {cut:.0f}; high-risk locations = {len(hr)}")
print("Coverage of high-risk sites by ITMS group:")
print(hr.itms_type.value_counts().reindex(ORDER, fill_value=0).to_string())
print(f"Share of high-risk sites with any ITMS: "
      f"{hr.treated.mean() * 100:.1f}% | share of other sites: "
      f"{df[~df.high_risk].treated.mean() * 100:.1f}%")
hr_cov = hr[hr.treated == 1].epdo_pct_change
hr_unc = hr[hr.treated == 0].epdo_pct_change
t_h, p_h = stats.ttest_ind(hr_cov, hr_unc, equal_var=False)
print(f"Mean EPDO change at high-risk sites: with ITMS = "
      f"{hr_cov.mean():.1f}% (n={len(hr_cov)}), without = "
      f"{hr_unc.mean():.1f}% (n={len(hr_unc)}), Welch p {pfmt(p_h)}")
by_type = pd.crosstab(hr.location_type, hr.treated.map(
    {1: "With ITMS", 0: "No ITMS"}))
print(by_type.to_string())

cut_after = df.epdo_after.quantile(0.80)
res = df[df.epdo_after >= cut_after]
print(f"\nResidual high-risk after ITMS (top 20% EPDO after, cut-off "
      f"{cut_after:.0f}): {len(res)} locations")
print(res.itms_type.value_counts().reindex(ORDER, fill_value=0).to_string())
still = (hr.epdo_after >= cut_after).sum()
print(f"Original high-risk sites that are still high-risk: {still} of "
      f"{len(hr)}")

fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
for name in ORDER:
    d = df[df.itms_type == name]
    ax[0].scatter(d.epdo_before, d.epdo_after, s=28, c=COL[name],
                  label=name, alpha=.85)
mx = max(df.epdo_before.max(), df.epdo_after.max())
ax[0].plot([0, mx], [0, mx], "k--", lw=1)
ax[0].axvline(cut, c="grey", lw=1, ls=":")
ax[0].set_xlabel("Severity before (EPDO)"); ax[0].set_ylabel("Severity after")
ax[0].set_title("Each dot is a location; below the line = improved")
ax[0].legend(frameon=False, fontsize=8)
by_type.plot(kind="bar", stacked=True, ax=ax[1],
             color=["#b2182b", "#2166ac"], width=.65)
ax[1].set_xlabel(""); ax[1].set_ylabel("Number of high-risk locations")
ax[1].set_title("High-risk locations by type and ITMS cover")
ax[1].tick_params(axis="x", rotation=15)
ax[1].grid(False, axis="x")
ax[1].legend(frameon=False)
sns.despine(); plt.tight_layout()
plt.savefig(SAVE.format(4), dpi=200); plt.show()

# ---------------------------------------------------------------------
# STEP 8: Operational, technological and enforcement challenges
#         (Objective 5)
# ---------------------------------------------------------------------
t = df[df.treated == 1].copy()
ops = ["uptime_filled", "recovery_filled", "delay_filled",
       "calibration_overdue_months", "violations_per_month"]
print("\n===== 8.1 Operational data of installed devices =====")
print(t[ops].describe().round(1).T.to_string())
print("\n===== 8.2 Correlation of operations with EPDO reduction =====")
cor_rows = []
for c in ops:
    r, p = stats.pearsonr(t[c], t.epdo_reduction_pct)
    cor_rows.append((c, r, p))
    print(f"{c:28s} r = {r:5.2f}, p {pfmt(p)}")
cor = pd.DataFrame(cor_rows, columns=["variable", "r", "p"])

t["uptime_band"] = pd.cut(t.uptime_filled, [0, 75, 90, 100],
                          labels=["Below 75%", "75-90%", "Above 90%"])
band = t.groupby("uptime_band", observed=True).epdo_reduction_pct \
        .agg(["count", "mean"]).round(1)
f_b, p_b = stats.f_oneway(*[g.epdo_reduction_pct.values for _, g in
                            t.groupby("uptime_band", observed=True)])
print("\nMean EPDO reduction by uptime band:")
print(band.to_string())
print(f"ANOVA across uptime bands: F={f_b:.2f}, p {pfmt(p_b)}")

late = t.delay_filled > NOTICE_TARGET
print(f"\nSites with notice delay above {NOTICE_TARGET} days: "
      f"{late.mean() * 100:.1f}%")
t_d, p_d = stats.ttest_ind(t.loc[~late, "epdo_reduction_pct"],
                           t.loc[late, "epdo_reduction_pct"],
                           equal_var=False)
print(f"EPDO reduction: on-time notices = "
      f"{t.loc[~late, 'epdo_reduction_pct'].mean():.1f}%, late = "
      f"{t.loc[late, 'epdo_reduction_pct'].mean():.1f}%, "
      f"Welch p {pfmt(p_d)}")
over = t.calibration_overdue_months > 0
t_o, p_o = stats.ttest_ind(t.loc[~over, "epdo_reduction_pct"],
                           t.loc[over, "epdo_reduction_pct"],
                           equal_var=False)
print(f"Devices with overdue calibration: {over.mean() * 100:.1f}%")
print(f"EPDO reduction: calibrated = "
      f"{t.loc[~over, 'epdo_reduction_pct'].mean():.1f}%, overdue = "
      f"{t.loc[over, 'epdo_reduction_pct'].mean():.1f}%, "
      f"Welch p {pfmt(p_o)}")
print(f"Average fine recovery: {t.recovery_filled.mean():.1f}%")

fig, ax = plt.subplots(2, 2, figsize=(11, 8))
for a, c, lab in [(ax[0, 0], "uptime_filled", "Device uptime (%)"),
                  (ax[0, 1], "recovery_filled", "Fine recovery (%)")]:
    sns.regplot(data=t, x=c, y="epdo_reduction_pct", ax=a,
                scatter_kws={"s": 25, "color": "#8c9aa5"},
                line_kws={"color": "#b2182b"}, seed=SEED)
    a.set_xlabel(lab); a.set_ylabel("EPDO reduction (%)")
ax[0, 0].set_title("Uptime and effectiveness")
ax[0, 1].set_title("Fine recovery and effectiveness")
t["notice"] = np.where(late, "Notice > 15 days", "Notice <= 15 days")
sns.boxplot(data=t, x="notice", y="epdo_reduction_pct", hue="notice",
            palette=["#2166ac", "#b2182b"], legend=False, ax=ax[1, 0],
            order=["Notice <= 15 days", "Notice > 15 days"],
            hue_order=["Notice <= 15 days", "Notice > 15 days"])
ax[1, 0].set_xlabel(""); ax[1, 0].set_ylabel("EPDO reduction (%)")
ax[1, 0].set_title("Speed of e-challan notice")
t["calib"] = np.where(over, "Calibration overdue", "Calibrated")
sns.boxplot(data=t, x="calib", y="epdo_reduction_pct", hue="calib",
            palette=["#2166ac", "#b2182b"], legend=False, ax=ax[1, 1],
            order=["Calibrated", "Calibration overdue"],
            hue_order=["Calibrated", "Calibration overdue"])
ax[1, 1].set_xlabel(""); ax[1, 1].set_ylabel("EPDO reduction (%)")
ax[1, 1].set_title("Calibration status")
sns.despine(); plt.tight_layout()
plt.savefig(SAVE.format(5), dpi=200); plt.show()

fig, ax = plt.subplots(figsize=(6.5, 5))
sns.heatmap(t[ops + ["epdo_reduction_pct"]].corr(), annot=True, fmt=".2f",
            cmap="RdBu_r", vmin=-1, vmax=1, ax=ax, annot_kws={"size": 8})
ax.set_title("Operational indicators (installed devices only)")
plt.tight_layout(); plt.savefig(SAVE.format(6), dpi=200); plt.show()

# ---------------------------------------------------------------------
# STEP 9: Feature selection and a leakage-free pipeline (Objectives 5, 6)
# ---------------------------------------------------------------------
num = ["speed_limit_kmph", "ped_volume_clean", "traffic_volume_k",
       "liquor_outlets_500m", "device_uptime_pct", "fine_recovery_pct",
       "notice_delay_days", "calibration_overdue_months",
       "violations_per_month"]
cat = ["itms_type", "location_type"]
y = t.epdo_reduction_pct.values

# 9.1 filter method: univariate F-scores (uses the filled columns)
filled = {"device_uptime_pct": "uptime_filled",
          "fine_recovery_pct": "recovery_filled",
          "notice_delay_days": "delay_filled"}
Xf = t[[filled.get(c, c) for c in num]]
sk = SelectKBest(f_regression, k="all").fit(Xf, y)
fs = pd.DataFrame({"feature": num, "F_score": sk.scores_,
                   "p_value": sk.pvalues_}).sort_values(
    "F_score", ascending=False).round(4)
print("\n===== 9.1 Filter-method ranking (F-score) =====")
print(fs.to_string(index=False))

# 9.2 Ridge regression inside a pipeline: the imputer and scaler are fitted
# only on the training part of every fold, so nothing leaks.
prep = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                      ("sc", StandardScaler())]), num),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat)])
# RidgeCV picks its own penalty using only the training part of each fold
pipe = Pipeline([("prep", prep),
                 ("reg", RidgeCV(alphas=[0.1, 1, 5, 10, 50]))])
Xr = t[num + cat]
cv = KFold(5, shuffle=True, random_state=SEED)
r2 = cross_val_score(pipe, Xr, y, cv=cv, scoring="r2")
mae = -cross_val_score(pipe, Xr, y, cv=cv,
                       scoring="neg_mean_absolute_error")
print("\n===== 9.2 Ridge pipeline, 5-fold cross-validation =====")
print(f"Treated locations used: {len(t)}")
print(f"R2 per fold: {np.round(r2, 2)} | mean = {r2.mean():.2f}")
print(f"MAE per fold: {np.round(mae, 1)} | mean = {mae.mean():.1f} "
      f"percentage points")
print(f"Baseline MAE (always predict the mean): "
      f"{np.abs(y - y.mean()).mean():.1f}")
pipe.fit(Xr, y)
names = [n.split("__")[1] for n in
         pipe.named_steps["prep"].get_feature_names_out()]
coef = pd.Series(pipe.named_steps["reg"].coef_, index=names)
coef = coef.reindex(coef.abs().sort_values(ascending=False).index)
print("Penalty chosen on all treated sites:",
      pipe.named_steps["reg"].alpha_)
print("Largest coefficients (numeric ones are standardised):")
print(coef.head(10).round(2).to_string())

fig, ax = plt.subplots(figsize=(7.5, 4.2))
top = coef.head(10)[::-1]
ax.barh(top.index, top.values,
        color=np.where(top.values > 0, "#2166ac", "#b2182b"))
ax.axvline(0, c="k", lw=1)
ax.set_xlabel("Ridge coefficient (effect on % EPDO reduction)")
ax.set_title("What drives the effectiveness of an ITMS device?")
sns.despine(); plt.tight_layout()
plt.savefig(SAVE.format(7), dpi=200); plt.show()

# ---------------------------------------------------------------------
# STEP 10: Recommendations from the data (Objective 6)
# ---------------------------------------------------------------------
# 10.1 high-risk sites that still have no device
gap = df[(df.high_risk) & (df.treated == 0)].copy()
gap["suggested_device"] = np.select(
    [gap.speed_limit_kmph >= 50, gap.liquor_outlets_500m >= 3,
     gap.location_type == "Signalised Junction"],
    ["Speed Camera", "Alcohol Detection", "Red-Light Camera"],
    default="Crossing / footpath upgrade")
gap = gap.sort_values("epdo_before", ascending=False)
print("\n===== 10.1 High-risk locations with no ITMS (top 10) =====")
print(gap[["location_id", "location_type", "speed_limit_kmph",
           "liquor_outlets_500m", "epdo_before", "epdo_after",
           "suggested_device"]].head(10).to_string(index=False))
print("Suggested device mix for all", len(gap), "uncovered sites:")
print(gap.suggested_device.value_counts().to_string())


# 10.2 weakest installed devices: min-max normalised health score
def minmax(s):
    return (s - s.min()) / (s.max() - s.min())


t["health_score"] = 100 * (0.35 * minmax(t.uptime_filled)
                           + 0.25 * minmax(t.recovery_filled)
                           + 0.25 * (1 - minmax(t.delay_filled))
                           + 0.15 * (t.calibration_overdue_months == 0))
weak = t.sort_values("health_score").head(10)
print("\n===== 10.2 Ten weakest installed devices (health score) =====")
print(weak[["location_id", "itms_type", "uptime_filled", "recovery_filled",
            "delay_filled", "calibration_overdue_months", "health_score",
            "epdo_reduction_pct"]].round(1).to_string(index=False))
r_h, p_h2 = stats.pearsonr(t.health_score, t.epdo_reduction_pct)
print(f"Correlation of health score with EPDO reduction: r={r_h:.2f}, "
      f"p {pfmt(p_h2)}")
low = t.health_score < t.health_score.median()
print(f"Mean EPDO reduction: healthier half = "
      f"{t.loc[~low, 'epdo_reduction_pct'].mean():.1f}%, weaker half = "
      f"{t.loc[low, 'epdo_reduction_pct'].mean():.1f}%")
t.round(3).to_csv("treated_sites_t43.csv", index=False)

# 10.3 sites that are STILL high-risk after a device was installed
res_t = df[(df.epdo_after >= cut_after) & (df.treated == 1)]
res_t = res_t.merge(t[["location_id", "health_score"]], on="location_id")
res_t = res_t.sort_values("epdo_after", ascending=False)
print("\n===== 10.3 Still high-risk although a device exists (top 8) =====")
print(res_t[["location_id", "itms_type", "epdo_before", "epdo_after",
             "uptime_filled", "recovery_filled", "health_score"]]
      .head(8).round(1).to_string(index=False))
print("Number of such sites:", len(res_t), "| by device:",
      res_t.itms_type.value_counts().to_dict())
print("Mean health score of these sites:",
      round(res_t.health_score.mean(), 1), "vs all treated sites:",
      round(t.health_score.mean(), 1))
