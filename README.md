# Data Analytics and Visualization: Mandatory Assignments

| | |
|---|---|
| **Name** | Mannu |
| **Roll number** | 12413009 |
| **Institute** | IIIT Sonepat |
| **Branch / Semester / Batch** | CSE (DSA), 4th Semester, 2024–2028 |
| **Subject** | Data Analytics and Visualization |
| **Submitted to** | Dr. Mukesh Mann (Faculty In-charge) |

This repository holds the code, data, charts and report for my two mandatory course assignments. Both topics come from Table 2 of the course manual.

| Assignment | Topic | Title (as in the course manual) |
|---|---|---|
| 1 | 22 | Night-Time Policing in Indian Cities: Deployment, Vulnerability and Service-Delivery Gaps |
| 2 | 43 | Effectiveness of ITMS on Pedestrian Safety in Cities |

## Important: the data is synthetic

I did not use real police or traffic records. Both data sets are **generated in Python** with `np.random.seed(12413009)` (my roll number), so running the code always gives the same rows, tables and charts. The patterns in the results come from rules I wrote into the generators, so they show that the analysis works, but they are **not evidence about any real city**. A few benchmarks (for example the 15-minute response target and the risk-index weights) are my own assumptions and are marked in the code and in the report.

## What is in this repository

```
DAV-Assignments-12413009/
├── README.md
├── requirements.txt
├── .gitignore
├── report/
│   └── DAV_Assignments_Topic22_Topic43_Mannu_12413009.docx   <- full written report
├── topic22_night_policing/
│   ├── topic22_night_policing.py        <- complete code (script)
│   ├── topic22_night_policing.ipynb     <- same code as a Colab/Jupyter notebook
│   ├── night_policing_synthetic.csv     <- generated data set (5,030 rows)
│   ├── zone_summary_t22.csv             <- zone-level table with risk index and plan
│   ├── console_output.txt               <- everything the script prints
│   └── figures/fig_t22_1.png ... fig_t22_10.png
└── topic43_itms_pedestrian/
    ├── topic43_itms_pedestrian.py
    ├── topic43_itms_pedestrian.ipynb
    ├── itms_pedestrian_synthetic.csv    <- generated data set (156 rows)
    ├── treated_sites_t43.csv            <- installed-device sites with health score
    ├── console_output.txt
    └── figures/fig_t43_1.png ... fig_t43_7.png
```

## How to run

**Option A: Google Colab (easiest)**

1. Open `topic22_night_policing/topic22_night_policing.ipynb` (or the Topic 43 notebook) on GitHub.
2. Click **Open in Colab** (badges below) or go to colab.research.google.com, choose *GitHub*, and paste this repository's link.
3. Choose *Runtime → Run all*. The CSV files and the `figures` folder appear in the Files panel on the left.

[![Open Topic 22 in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR_USERNAME/YOUR_REPO/blob/main/topic22_night_policing/topic22_night_policing.ipynb)
[![Open Topic 43 in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR_USERNAME/YOUR_REPO/blob/main/topic43_itms_pedestrian/topic43_itms_pedestrian.ipynb)

*(Replace `YOUR_USERNAME` and `YOUR_REPO` in the two badge links with the real GitHub username and repository name.)*

**Option B: on your own computer**

```bash
pip install -r requirements.txt

cd topic22_night_policing
python topic22_night_policing.py

cd ../topic43_itms_pedestrian
python topic43_itms_pedestrian.py
```

Each script writes its CSV files into the folder it is run from and its charts into a `figures` sub-folder. On a machine without a display, run with `MPLBACKEND=Agg python <script>.py`.

## Results at a glance (from the synthetic data)

**Topic 22: Night-time policing**

- Night hours are 10 of 24 hours but hold **50.7%** of incidents.
- Mean response time is **12.8 min at night against 8.1 min by day**. Calls reached within 15 minutes (my assumed target): 71.6% at night, 90.5% by day.
- 11 zones are under-served, 13 adequate and 16 over-served; all 7 Transit Hubs are under-served.
- Night units follow population, not risk (rank correlation between risk and units: -0.12). A risk-based reallocation with the same 187 units raises it to 0.96.

**Topic 43: ITMS and pedestrian safety**

- Compared with sites without a device, the severity score fell by **33.3 percentage points more** at ITMS sites overall (95% bootstrap CI: 29.1 to 37.4 points). By device: red-light cameras 37.2, speed cameras 43.8, alcohol detection 16.0 points.
- Devices with uptime above 90% reduced severity by 47.1% on average, against 18.9% below 75% uptime.
- 87.1% of the 31 high-risk locations had a device, but 22 of them are still in the top 20% for severity afterwards.

The full discussion, tables and limitations are in the report.

## Tested environment

The scripts were run from top to bottom with: Python 3.12.3, NumPy 2.5.4, pandas 3.0.6, SciPy 1.18.1, scikit-learn 1.9.1, Matplotlib 3.11.2, seaborn 0.13.2.
`requirements.txt` gives minimum versions that I expect to work (for example seaborn 0.13 for the `legend` option in `boxplot`, and SciPy 1.8 for `tukey_hsd`), but only the versions listed above were actually tested. With other versions, small output differences such as how data types are printed can appear.

## Reproducibility notes

- All random numbers come from `np.random.seed(12413009)`. The bootstrap uses `np.random.default_rng(12413009)` and the seaborn trend lines are seeded too.
- Running the scripts again should reproduce the CSV files, `console_output.txt` and the charts in this repository.
