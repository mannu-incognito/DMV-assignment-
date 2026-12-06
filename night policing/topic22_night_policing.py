# =====================================================================
# Assignment 1 | Topic 22: Night-Time Policing in Indian Cities:
#                Deployment, Vulnerability and Service-Delivery Gaps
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
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, roc_auc_score, roc_curve,
                             confusion_matrix, classification_report)

SEED = 12413009
np.random.seed(SEED)                      # roll number as the seed
os.makedirs("figures", exist_ok=True)
sns.set_theme(style="whitegrid", font="serif",
              rc={"axes.grid.axis": "y"})
pd.set_option("display.width", 130)
pd.set_option("display.max_columns", 30)

NIGHT_HOURS = list(range(20, 24)) + list(range(0, 6))   # 8 PM to 6 AM
TARGET_MIN = 15          # assumed response target (minutes), NOT official
SAVE = "figures/fig_t22_{}.png"

# ---------------------------------------------------------------------
# STEP 2: Generate the SYNTHETIC dataset
# ---------------------------------------------------------------------
# 2.1 Zone (police beat) level attributes: 40 zones in one imaginary city
N_ZONES, N_INCIDENTS = 40, 5000
zone_types = ["Residential", "Commercial", "Industrial",
              "Transit Hub", "Informal Settlement"]
# pop mean, pop sd, area range, lighting mean, CCTV per km2,
# distance range to station, crime factor
P = {"Residential":         (85, 20, (6, 14), 6.5, 4, (0.5, 5.0), 1.0),
     "Commercial":          (45, 12, (3, 8), 7.5, 8, (0.3, 4.0), 1.4),
     "Industrial":          (30, 8, (10, 25), 4.5, 2, (2.0, 9.0), 0.9),
     "Transit Hub":         (25, 8, (2, 6), 6.0, 7, (0.3, 3.0), 1.8),
     "Informal Settlement": (70, 18, (2, 6), 3.5, 1, (2.0, 8.0), 1.5)}

ztype = [str(t) for t in np.random.choice(zone_types, N_ZONES,
                                          p=[.35, .25, .12, .10, .18])]
rows = []
for i, t in enumerate(ztype):
    pm, ps, ar, lm, cc, dr, cf = P[t]
    pop = max(8, np.random.normal(pm, ps))                 # '000 people
    area = np.random.uniform(*ar)                          # km2
    light = float(np.clip(np.random.normal(lm, 1.2), 1, 10))
    day_u = max(2, round(pop / 6 + np.random.normal(0, 1)))
    night_u = max(1, round(day_u * np.random.uniform(0.35, 0.60)))
    rows.append(dict(zone_id=f"Z{i+1:02d}", zone_type=t,
                     population_k=round(pop, 1), area_km2=round(area, 1),
                     street_lighting=round(light, 1),
                     cctv_count=np.random.poisson(cc * area),
                     dist_station_km=round(np.random.uniform(*dr), 1),
                     day_units=day_u, night_units=night_u,
                     crime_factor=cf))
zones = pd.DataFrame(rows)

# 2.2 Incident level records (one row = one reported incident)
w = (zones.population_k ** 0.8 * zones.crime_factor
     * (1 + 0.1 * (10 - zones.street_lighting))
     * np.random.uniform(0.8, 1.2, N_ZONES))
zone_prob = (w / w.sum()).values

hour_w = np.array([9, 8, 6, 4, 3, 3, 3, 4, 5, 5, 5, 5, 5, 5, 5, 5,
                   6, 7, 8, 9, 12, 13, 13, 11], dtype=float)
crime_types = ["Theft", "Snatching/Robbery", "Assault", "Harassment",
               "Drunk & Disorderly", "Burglary", "Domestic Violence"]
p_day = [.36, .10, .12, .10, .04, .10, .18]
p_night = [.14, .20, .18, .16, .14, .12, .06]
groups = ["Women", "Children", "Elderly", "Migrant Workers", "General"]
p_vic = {"Theft":              [.12, .03, .12, .18, .55],
         "Snatching/Robbery":  [.30, .02, .15, .13, .40],
         "Assault":            [.18, .04, .05, .23, .50],
         "Harassment":         [.85, .05, .00, .02, .08],
         "Drunk & Disorderly": [.05, .01, .04, .15, .75],
         "Burglary":           [.08, .00, .20, .07, .65],
         "Domestic Violence":  [.78, .12, .05, .00, .05]}
sev_mean = {"Theft": 2.0, "Snatching/Robbery": 3.5, "Assault": 3.2,
            "Harassment": 2.8, "Drunk & Disorderly": 1.8,
            "Burglary": 2.8, "Domestic Violence": 3.3}

zid = np.random.choice(zones.zone_id, N_INCIDENTS, p=zone_prob)
hour = np.random.choice(24, N_INCIDENTS, p=hour_w / hour_w.sum())
is_night = np.isin(hour, NIGHT_HOURS)
zi = zones.set_index("zone_id")

recs = []
for k in range(N_INCIDENTS):
    z = zi.loc[zid[k]]
    probs = np.array(p_night if is_night[k] else p_day, dtype=float)
    if is_night[k] and z.street_lighting < 5:      # poorly lit at night
        probs = probs + np.array([-.08, .06, 0, .08, 0, 0, -.06])
    crime = np.random.choice(crime_types, p=probs)
    vp = np.array(p_vic[crime])
    victim = np.random.choice(groups, p=vp / vp.sum())
    sev = int(np.clip(round(np.random.normal(sev_mean[crime], 0.8)), 1, 5))
    prio = "High" if sev >= 4 else ("Medium" if sev == 3 else "Low")
    units = z.night_units if is_night[k] else z.day_units
    mu = (6 + 1.2 * z.dist_station_km + (2 if is_night[k] else 0)
          - 0.4 * units + 0.4 * (10 - z.street_lighting))
    if prio == "High":
        mu *= 0.85
    resp = max(3, mu) * np.random.lognormal(0, 0.45)
    recs.append((crime, victim, sev, prio, units, round(resp, 1)))

inc = pd.DataFrame(recs, columns=["crime_type", "victim_group", "severity",
                                  "priority", "units_on_duty",
                                  "response_time_min"])
inc.insert(0, "hour", hour)
inc.insert(0, "zone_id", zid)
inc.insert(0, "incident_id", [f"INC{n+1:05d}" for n in range(N_INCIDENTS)])
df = inc.merge(zones.drop(columns="crime_factor"), on="zone_id")
df["shift_type"] = np.where(df["hour"].isin(NIGHT_HOURS), "Night", "Day")

# 2.3 Put realistic data problems into the data (so cleaning is needed)
n = len(df)
out_idx = np.random.choice(n, 25, replace=False)          # extreme delays
df.loc[out_idx, "response_time_min"] *= np.random.uniform(4, 6, 25)
df.loc[np.random.choice(n, int(.04 * n), replace=False),
       "response_time_min"] = np.nan                      # missing times
df.loc[np.random.choice(n, int(.03 * n), replace=False),
       "victim_group"] = np.nan                           # missing victim
df.loc[np.random.choice(n, int(.03 * n), replace=False),
       "street_lighting"] = np.nan                        # missing lighting
df = pd.concat([df, df.sample(30, random_state=SEED)])    # 30 duplicates
df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)
df.to_csv("night_policing_synthetic.csv", index=False)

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

# imputation: lighting from other rows of the same zone, victim as Unknown,
# response time from the median of the same zone type and shift
df["lighting_clean"] = df.groupby("zone_id")["street_lighting"] \
                         .transform("median")
df["victim_clean"] = df["victim_group"].fillna("Unknown")
df["resp_filled"] = df["response_time_min"].fillna(
    df.groupby(["zone_type", "shift_type"])["response_time_min"]
      .transform("median"))
print("Missing after imputation:",
      int(df[["lighting_clean", "victim_clean", "resp_filled"]]
          .isna().sum().sum()))

print("\n===== 4.2 Outlier detection on response time =====")
z = np.abs(stats.zscore(df["resp_filled"]))
print("Z-score method (|z| > 3):", int((z > 3).sum()), "records")
q1 = df.groupby("shift_type")["resp_filled"].transform(lambda s: s.quantile(.25))
q3 = df.groupby("shift_type")["resp_filled"].transform(lambda s: s.quantile(.75))
upper = q3 + 1.5 * (q3 - q1)
flag_iqr = df["resp_filled"] > upper
print("IQR method (Tukey fence, per shift):", int(flag_iqr.sum()), "records")
print("Largest raw response time:", round(df["resp_filled"].max(), 1), "min")
df["resp_clean"] = df["resp_filled"].clip(upper=upper)  # cap, do not drop
print("Largest after capping:", round(df["resp_clean"].max(), 1), "min")

# discretisation of hour into time bands
df["time_band"] = pd.cut(df["hour"], [-1, 5, 11, 17, 23],
                         labels=["00-05 Late night", "06-11 Morning",
                                 "12-17 Afternoon", "18-23 Evening"])

print("\n===== 4.3 Statistical summary =====")
print(df[["hour", "severity", "units_on_duty", "resp_clean"]]
      .describe().round(2).to_string())
summ = df.groupby("shift_type")["resp_clean"].describe().round(2)
print(summ.to_string())

# ---------------------------------------------------------------------
# STEP 5: Exploratory analysis of crime patterns (Objective 2)
# ---------------------------------------------------------------------
hourly = df.groupby("hour").size()
night_share = df["shift_type"].eq("Night").mean() * 100
print("\n===== 5.1 Night share of all incidents =====")
print(f"Night hours are 10 of 24 hours but hold {night_share:.1f}% "
      "of incidents")
print("Busiest hour:", hourly.idxmax(), "| quietest hour:", hourly.idxmin())

fig, ax = plt.subplots(figsize=(9, 4))
cols = ["#b2182b" if h in NIGHT_HOURS else "#8c9aa5" for h in hourly.index]
ax.bar(hourly.index, hourly.values, color=cols)
ax.set_xlabel("Hour of day"); ax.set_ylabel("Number of incidents")
ax.set_title("Incidents by hour (night hours in red)")
ax.set_xticks(range(0, 24, 2))
sns.despine(); plt.tight_layout()
plt.savefig(SAVE.format(1), dpi=200); plt.show()

ct = pd.crosstab(df["crime_type"], df["shift_type"])
chi2, p_chi, dof, _ = stats.chi2_contingency(ct)
ct_pct = (ct.div(ct.sum(axis=1), axis=0) * 100).round(1)
ct_pct["Night count"] = ct["Night"]
print("\n===== 5.2 Crime type by shift (row %) =====")
print(ct_pct.to_string())
print(f"Chi-square test (crime type vs shift): chi2={chi2:.1f}, "
      f"dof={dof}, p={p_chi:.2e}")

heat = pd.crosstab(df["crime_type"], df["hour"])
fig, ax = plt.subplots(figsize=(10, 4.2))
sns.heatmap(heat, cmap="YlOrRd", ax=ax, cbar_kws={"label": "Incidents"})
ax.set_xlabel("Hour of day"); ax.set_ylabel("")
ax.set_title("Crime type by hour of day")
plt.tight_layout(); plt.savefig(SAVE.format(2), dpi=200); plt.show()

# ---------------------------------------------------------------------
# STEP 6: Emergency response and service-delivery gaps (Objective 3)
# ---------------------------------------------------------------------
df["within_target"] = df["resp_clean"] <= TARGET_MIN
day_r = df.loc[df.shift_type == "Day", "resp_clean"]
night_r = df.loc[df.shift_type == "Night", "resp_clean"]
t_val, p_t = stats.ttest_ind(night_r, day_r, equal_var=False)
u_val, p_u = stats.mannwhitneyu(night_r, day_r, alternative="greater")
print("\n===== 6.1 Day vs night response time =====")
print(f"Mean day = {day_r.mean():.1f} min | mean night = "
      f"{night_r.mean():.1f} min")
print(f"Median day = {day_r.median():.1f} | median night = "
      f"{night_r.median():.1f}")
print(f"Welch t-test: t={t_val:.2f}, p={p_t:.2e}")
print(f"Mann-Whitney U (night > day): p={p_u:.2e}")

hp = df[df.priority == "High"]
gap_tab = (df.groupby("shift_type")["within_target"].mean() * 100).round(1)
gap_hp = (hp.groupby("shift_type")["within_target"].mean() * 100).round(1)
print(f"\n% of calls reached within {TARGET_MIN} min (assumed target):")
print("All calls :", gap_tab.to_dict())
print("High priority:", gap_hp.to_dict())

zt = (df.groupby(["zone_type", "shift_type"])
        .agg(mean_resp=("resp_clean", "mean"),
             pct_in_target=("within_target", lambda s: s.mean() * 100))
        .round(1).unstack())
print("\n===== 6.2 Response by zone type and shift =====")
print(zt.to_string())

groups_night = [g["resp_clean"].values for _, g in
                df[df.shift_type == "Night"].groupby("zone_type")]
f_zt, p_zt = stats.f_oneway(*groups_night)
print(f"One-way ANOVA (night response across zone types): "
      f"F={f_zt:.1f}, p={p_zt:.2e}")
r_dist, p_dist = stats.pearsonr(df["dist_station_km"], df["resp_clean"])
r_unit, p_unit = stats.pearsonr(df["units_on_duty"], df["resp_clean"])
print(f"Pearson r (distance vs response) = {r_dist:.2f}")
print(f"Pearson r (units on duty vs response) = {r_unit:.2f}")

fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))
sns.boxplot(data=df, x="shift_type", y="resp_clean", hue="shift_type",
            order=["Day", "Night"], hue_order=["Day", "Night"],
            palette=["#8c9aa5", "#b2182b"], legend=False, ax=ax[0],
            fliersize=2)
ax[0].axhline(TARGET_MIN, ls="--", c="k", lw=1)
ax[0].set_xlabel(""); ax[0].set_ylabel("Response time (min)")
ax[0].set_title("Response time, day vs night")
pt = (df.groupby(["zone_type", "shift_type"])["within_target"].mean() * 100)
pt = pt.unstack()[["Day", "Night"]]
pt.plot(kind="barh", ax=ax[1], color=["#8c9aa5", "#b2182b"], width=.75)
ax[1].set_xlabel(f"% of calls within {TARGET_MIN} min"); ax[1].set_ylabel("")
ax[1].set_title("Target met, by zone type")
ax[1].legend(title="", frameon=False, loc="center right",
             bbox_to_anchor=(1.0, 0.3))
sns.despine(); plt.tight_layout()
plt.savefig(SAVE.format(3), dpi=200); plt.show()

# ---------------------------------------------------------------------
# STEP 7: Vulnerable groups at night (Objective 5)
# ---------------------------------------------------------------------
vs = (pd.crosstab(df["victim_clean"], df["shift_type"], normalize="columns")
      * 100).round(1)
print("\n===== 7.1 Victim group share (%) by shift =====")
print(vs.to_string())

nt = df[df.shift_type == "Night"]
vr = (nt.groupby("victim_clean")["resp_clean"]
        .agg(["count", "mean", "median"]).round(1))
print("\n===== 7.2 Night response time by victim group =====")
print(vr.to_string())
f_v, p_v = stats.f_oneway(*[g["resp_clean"].values for _, g in
                            nt.groupby("victim_clean")])
print(f"One-way ANOVA across victim groups: F={f_v:.2f}, p={p_v:.3f}")

nt = nt.assign(light_band=pd.cut(nt["lighting_clean"], [0, 4.99, 6.99, 10],
                                 labels=["Poor (<5)", "Moderate (5-7)",
                                         "Good (>7)"]),
               women=(nt["victim_clean"] == "Women").astype(int))
lt = pd.crosstab(nt["light_band"], nt["women"])
chi_l, p_l, _, _ = stats.chi2_contingency(lt)
women_pct = (nt.groupby("light_band", observed=True)["women"].mean() * 100)
print("\n===== 7.3 Women as victims at night by lighting band =====")
print(women_pct.round(1).to_string())
print(f"Chi-square (lighting band vs women victim): chi2={chi_l:.1f}, "
      f"p={p_l:.3f}")

# street crimes that mostly hit women, the elderly and lone travellers
nt["street_crime"] = nt["crime_type"].isin(
    ["Harassment", "Snatching/Robbery"]).astype(int)
nt["vulnerable"] = nt["victim_clean"].isin(
    ["Women", "Children", "Elderly"]).astype(int)
st_pct = nt.groupby("light_band", observed=True)["street_crime"].mean() * 100
vu_pct = nt.groupby("light_band", observed=True)["vulnerable"].mean() * 100
chi_s, p_s, _, _ = stats.chi2_contingency(
    pd.crosstab(nt["light_band"], nt["street_crime"]))
print("\n===== 7.4 Harassment/snatching share at night by lighting =====")
print(pd.DataFrame({"street_crime_%": st_pct.round(1),
                    "vulnerable_victim_%": vu_pct.round(1),
                    "incidents": nt.groupby("light_band",
                                            observed=True).size()}
                   ).to_string())
print(f"Chi-square (lighting band vs street crime): chi2={chi_s:.1f}, "
      f"p={p_s:.2e}")

fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))
vs.T.loc[["Day", "Night"]].plot(kind="bar", stacked=True, ax=ax[0],
                                colormap="Set2", width=.6)
ax[0].set_ylabel("% of incidents"); ax[0].set_xlabel("")
ax[0].set_title("Who is affected: day vs night")
ax[0].legend(frameon=False, fontsize=8, loc="upper left",
             bbox_to_anchor=(1.0, 1.0))
ax[0].tick_params(axis="x", rotation=0)
ax[0].grid(False, axis="x")
vr2 = vr.drop("Unknown", errors="ignore")
se = nt[nt.victim_clean != "Unknown"].groupby("victim_clean")["resp_clean"] \
       .sem().reindex(vr2.index)
ax[1].bar(vr2.index, vr2["mean"], yerr=1.96 * se, color="#b2182b",
          capsize=3, alpha=.85)
ax[1].axhline(TARGET_MIN, ls="--", c="k", lw=1)
ax[1].set_ylabel("Mean night response (min)")
ax[1].set_title("Night response time by victim group")
ax[1].tick_params(axis="x", rotation=25)
ax[1].grid(False, axis="x")
sns.despine(); plt.tight_layout()
plt.savefig(SAVE.format(4), dpi=200, bbox_inches="tight"); plt.show()

fig, ax = plt.subplots(figsize=(7, 4))
xx, wd = np.arange(3), 0.38
ax.bar(xx - wd / 2, st_pct.values, wd, color="#b2182b",
       label="Harassment / snatching")
ax.bar(xx + wd / 2, vu_pct.values, wd, color="#8c9aa5",
       label="Victim is woman, child or elderly")
ax.set_xticks(xx); ax.set_xticklabels(st_pct.index)
ax.set_xlabel("Street lighting band of the zone")
ax.set_ylabel("% of night incidents")
ax.set_title("Night incidents by street lighting")
ax.legend(frameon=False, fontsize=8, loc="upper right")
ax.grid(False, axis="x")
sns.despine(); plt.tight_layout()
plt.savefig(SAVE.format(5), dpi=200); plt.show()

# ---------------------------------------------------------------------
# STEP 8: Zone level table, risk index and PCA (Objective 4)
# ---------------------------------------------------------------------
g = df.groupby("zone_id")
zs = g.agg(zone_type=("zone_type", "first"),
           population_k=("population_k", "first"),
           area_km2=("area_km2", "first"),
           lighting=("lighting_clean", "first"),
           cctv_count=("cctv_count", "first"),
           dist_station_km=("dist_station_km", "first"),
           night_units=("night_units", "first"))
ng = df[df.shift_type == "Night"].groupby("zone_id")
zs["night_incidents"] = ng.size()
zs["mean_severity"] = ng["severity"].mean()
zs["night_resp"] = ng["resp_clean"].mean()
zs["vulnerable_share"] = ng["victim_clean"].apply(
    lambda s: s.isin(["Women", "Children", "Elderly"]).mean())
zs["night_rate_10k"] = zs.night_incidents / (zs.population_k / 10)
zs["crime_density"] = zs.night_incidents / zs.area_km2
zs["units_per_10k"] = zs.night_units / (zs.population_k / 10)
zs["units_per_km2"] = zs.night_units / zs.area_km2
zs["cctv_density"] = zs.cctv_count / zs.area_km2
zs["pop_density"] = zs.population_k * 1000 / zs.area_km2


def minmax(s):
    return (s - s.min()) / (s.max() - s.min())


# Risk index: weights are my own assumption (sum = 1)
zs["risk_index"] = 100 * (0.30 * minmax(zs.night_rate_10k)
                          + 0.20 * minmax(zs.mean_severity)
                          + 0.15 * minmax(10 - zs.lighting)
                          + 0.20 * minmax(zs.vulnerable_share)
                          + 0.15 * minmax(zs.crime_density))
print("\n===== 8.1 Zone table (first 8 zones) =====")
show = ["zone_type", "population_k", "night_units", "night_incidents",
        "night_rate_10k", "units_per_10k", "night_resp", "risk_index"]
print(zs[show].round(2).head(8).to_string())
print("\nZones per type:", zs.zone_type.value_counts().to_dict())

feat = ["night_rate_10k", "mean_severity", "lighting", "cctv_density",
        "dist_station_km", "units_per_10k", "night_resp",
        "vulnerable_share", "pop_density"]
fig, ax = plt.subplots(figsize=(7, 5.6))
sns.heatmap(zs[feat].corr(), annot=True, fmt=".2f", cmap="RdBu_r",
            vmin=-1, vmax=1, ax=ax, annot_kws={"size": 8})
ax.set_title("Correlation between zone-level indicators")
plt.tight_layout(); plt.savefig(SAVE.format(6), dpi=200); plt.show()
print("\n===== 8.2 Strongest correlations with risk index =====")
rc = zs[feat + ["risk_index"]].corr()["risk_index"].drop("risk_index")
print(rc.round(2).sort_values(ascending=False).to_string())

# PCA on standardised features
X = StandardScaler().fit_transform(zs[feat])
pca = PCA().fit(X)
evr = pca.explained_variance_ratio_
cum = np.cumsum(evr)
print("\n===== 8.3 PCA =====")
print("Explained variance ratio:", np.round(evr, 3))
print("Cumulative:", np.round(cum, 3))
print("Components for 80% variance:", int(np.argmax(cum >= 0.80) + 1))
print("Components for 95% variance:", int(np.argmax(cum >= 0.95) + 1))
load = pd.DataFrame(pca.components_[:2].T, index=feat,
                    columns=["PC1", "PC2"]).round(2)
print(load.to_string())
pcs = pca.transform(X)

fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))
ax[0].bar(range(1, len(evr) + 1), evr, color="#8c9aa5", label="Individual")
ax[0].plot(range(1, len(evr) + 1), cum, "o-", c="#b2182b",
           label="Cumulative")
ax[0].axhline(0.80, ls="--", c="k", lw=1)
ax[0].set_xlabel("Principal component"); ax[0].set_ylabel("Variance ratio")
ax[0].set_title("Scree plot"); ax[0].legend(frameon=False)
sns.scatterplot(x=pcs[:, 0], y=pcs[:, 1], hue=zs["zone_type"].values,
                s=60, ax=ax[1], palette="Set1")
ax[1].set_xlabel(f"PC1 ({evr[0]*100:.1f}%)")
ax[1].set_ylabel(f"PC2 ({evr[1]*100:.1f}%)")
ax[1].set_title("Zones in PC1-PC2 space")
ax[1].legend(fontsize=7, frameon=False)
sns.despine(); plt.tight_layout()
plt.savefig(SAVE.format(7), dpi=200); plt.show()

# ---------------------------------------------------------------------
# STEP 9: Is the deployment adequate? (Objectives 1, 4 and 6)
# ---------------------------------------------------------------------
print("\n===== 9.1 Current night deployment by zone type =====")
dep = zs.groupby("zone_type").agg(zones=("night_units", "size"),
                                  units=("night_units", "sum"),
                                  units_per_10k=("units_per_10k", "mean"),
                                  units_per_km2=("units_per_km2", "mean"),
                                  mean_risk=("risk_index", "mean")).round(2)
print(dep.to_string())
day_tot = zones.day_units.sum(); night_tot = zones.night_units.sum()
print(f"Total day units = {day_tot}, night units = {night_tot} "
      f"({night_tot/day_tot*100:.0f}% of day strength)")

rho, p_rho = stats.spearmanr(zs.risk_index, zs.night_units)
r_pop, _ = stats.pearsonr(zs.population_k, zs.night_units)
print(f"Spearman (risk index vs night units) = {rho:.2f}, p={p_rho:.3f}")
print(f"Pearson (population vs night units) = {r_pop:.2f}")

TOTAL = int(zs.night_units.sum())
zs["expected_units"] = TOTAL * zs.risk_index / zs.risk_index.sum()
zs["adequacy_ratio"] = zs.night_units / zs.expected_units
zs["gap_units"] = zs.night_units - zs.expected_units
zs["status"] = pd.cut(zs.adequacy_ratio, [0, .75, 1.25, np.inf],
                      labels=["Under-served", "Adequate", "Over-served"])
print("\n===== 9.2 Adequacy status of zones =====")
print(zs["status"].value_counts().to_string())
print(pd.crosstab(zs.zone_type, zs.status).to_string())
worst = zs.sort_values("gap_units").head(8)[
    ["zone_type", "risk_index", "night_units", "expected_units",
     "gap_units", "night_resp"]].round(2)
print("\nMost under-served zones:")
print(worst.to_string())

# Risk-based reallocation: every zone keeps at least 1 unit,
# the rest are shared in proportion to the risk index.
spare = TOTAL - len(zs)
raw = spare * zs.risk_index / zs.risk_index.sum()
base = np.floor(raw).astype(int)
left = int(spare - base.sum())
base.iloc[np.argsort(-(raw - base).values)[:left]] += 1
zs["recommended_units"] = 1 + base
zs["change"] = zs.recommended_units - zs.night_units
rho2, _ = stats.spearmanr(zs.risk_index, zs.recommended_units)
print("\n===== 9.3 Risk-based reallocation =====")
print(f"Units before = {zs.night_units.sum()}, after = "
      f"{zs.recommended_units.sum()}")
print(f"Zones gaining units: {(zs.change > 0).sum()}, losing: "
      f"{(zs.change < 0).sum()}, unchanged: {(zs.change == 0).sum()}")
print(f"Spearman (risk vs units): before = {rho:.2f}, after = {rho2:.2f}")
tier = pd.qcut(zs.risk_index, 4, labels=["Low", "Moderate", "High",
                                         "Critical"])
zs["risk_tier"] = tier
print(zs.groupby("risk_tier", observed=True)[
    ["night_units", "recommended_units"]].sum().to_string())

fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
colmap = {"Under-served": "#b2182b", "Adequate": "#8c9aa5",
          "Over-served": "#2166ac"}
for s, c in colmap.items():
    d = zs[zs.status == s]
    ax[0].scatter(d.risk_index, d.night_units, c=c, s=45, label=s)
ax[0].set_xlabel("Night risk index (0-100)")
ax[0].set_ylabel("Night patrol units (current)")
ax[0].set_title("Current deployment vs risk")
ax[0].legend(frameon=False, loc="upper center", ncol=3,
             bbox_to_anchor=(0.5, -0.17), fontsize=8)
ext = pd.concat([zs.sort_values("gap_units").head(8),
                 zs.sort_values("gap_units").tail(8)])
ax[1].barh(ext.index, ext.gap_units,
           color=np.where(ext.gap_units < 0, "#b2182b", "#2166ac"))
ax[1].axvline(0, c="k", lw=1)
ax[1].set_xlabel("Actual minus expected units")
ax[1].set_title("Largest gaps (8 under-, 8 over-served)")
sns.despine(); plt.tight_layout()
plt.savefig(SAVE.format(8), dpi=200); plt.show()

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
ax[0].scatter(zs.risk_index, zs.night_units, c="#8c9aa5", s=45)
ax[0].set_title(f"Current (Spearman = {rho:.2f})")
ax[1].scatter(zs.risk_index, zs.recommended_units, c="#b2182b", s=45)
ax[1].set_title(f"Risk-based plan (Spearman = {rho2:.2f})")
for a in ax:
    a.set_xlabel("Night risk index (0-100)")
ax[0].set_ylabel("Night patrol units")
sns.despine(); plt.tight_layout()
plt.savefig(SAVE.format(9), dpi=200); plt.show()
zs.round(3).to_csv("zone_summary_t22.csv")

# ---------------------------------------------------------------------
# STEP 10: Leakage-free pipeline to predict a delayed response
# ---------------------------------------------------------------------
# Only raw (unfilled) columns are used, so the imputer lives INSIDE the
# pipeline and learns its values from the training data only.
m = df.dropna(subset=["response_time_min"]).copy()
m["delayed"] = (m["response_time_min"] > TARGET_MIN).astype(int)
num_cols = ["hour", "street_lighting", "cctv_count", "dist_station_km",
            "units_on_duty", "population_k", "severity"]
cat_cols = ["zone_type", "crime_type", "victim_group", "priority"]
Xm, ym = m[num_cols + cat_cols], m["delayed"]
X_tr, X_te, y_tr, y_te = train_test_split(Xm, ym, test_size=0.25,
                                          stratify=ym, random_state=SEED)
prep = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                      ("sc", StandardScaler())]), num_cols),
    ("cat", Pipeline([("imp", SimpleImputer(strategy="constant",
                                            fill_value="Unknown")),
                      ("oh", OneHotEncoder(handle_unknown="ignore"))]),
     cat_cols)])
model = Pipeline([("prep", prep),
                  ("clf", LogisticRegression(max_iter=2000))])
model.fit(X_tr, y_tr)
pred = model.predict(X_te)
proba = model.predict_proba(X_te)[:, 1]
acc = accuracy_score(y_te, pred)
base_acc = max(y_te.mean(), 1 - y_te.mean())
auc = roc_auc_score(y_te, proba)
print("\n===== 10.1 Delay prediction pipeline =====")
print(f"Rows used = {len(m)}, delayed share = {ym.mean()*100:.1f}%")
print(f"Test accuracy = {acc:.3f} (majority-class baseline = "
      f"{base_acc:.3f})")
print(f"ROC-AUC = {auc:.3f}")
print("Confusion matrix [[TN FP] [FN TP]]:")
print(confusion_matrix(y_te, pred))
print(classification_report(y_te, pred, digits=3))

names = model.named_steps["prep"].get_feature_names_out()
coefs = pd.Series(model.named_steps["clf"].coef_[0], index=names)
coefs.index = [c.split("__")[1] for c in coefs.index]
top = coefs.reindex(coefs.abs().sort_values(ascending=False).index).head(10)
print("Top 10 coefficients (standardised / one-hot):")
print(top.round(2).to_string())

fpr, tpr, _ = roc_curve(y_te, proba)
fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))
ax[0].plot(fpr, tpr, c="#b2182b", lw=2, label=f"AUC = {auc:.2f}")
ax[0].plot([0, 1], [0, 1], "k--", lw=1)
ax[0].set_xlabel("False positive rate"); ax[0].set_ylabel("True positive rate")
ax[0].set_title("ROC curve (test set)"); ax[0].legend(frameon=False)
top[::-1].plot(kind="barh", ax=ax[1],
               color=np.where(top[::-1] > 0, "#b2182b", "#2166ac"))
ax[1].set_title("Top drivers of a delayed response")
ax[1].set_xlabel("Coefficient")
sns.despine(); plt.tight_layout()
plt.savefig(SAVE.format(10), dpi=200); plt.show()

# ---------------------------------------------------------------------
# STEP 11: Summary table for the framework
# ---------------------------------------------------------------------
print("\n===== 11.1 Summary by risk tier =====")
tier_tab = zs.groupby("risk_tier", observed=True).agg(
    zones=("risk_index", "size"),
    mean_risk=("risk_index", "mean"),
    night_incidents=("night_incidents", "sum"),
    mean_night_resp=("night_resp", "mean"),
    units_now=("night_units", "sum"),
    units_plan=("recommended_units", "sum")).round(1)
print(tier_tab.to_string())
