import ast
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# =========================
# 读取数据
# =========================
df = pd.read_csv("change_point_results_with_info.csv")
print(df.head())

df["变点结果"] = df["变点结果"].apply(
    lambda x: ast.literal_eval(x) if isinstance(x, str) else x
)

df["变点个数"] = df["变点结果"].apply(len)

# =========================
# 描述性统计
# =========================
print("病人总数：", len(df))

print("\n不同 diagnosis 的数量：")
print(df["diagnosis"].value_counts())

print("\n整体变点个数分布：")
print("均值：", df["变点个数"].mean())
print("方差：", df["变点个数"].var())
print(df["变点个数"].describe())

diagnosis_stats = df.groupby("diagnosis")["变点个数"].agg(
    人数="count",
    均值="mean",
    方差="var",
    标准差="std",
    最小值="min",
    中位数="median",
    最大值="max"
)

print("\n按 diagnosis 分组的变点个数分布：")
print(diagnosis_stats)









import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import gaussian_kde

df["cp_count"] = df["变点个数"]

sns.set_theme(style="whitegrid", font_scale=1.15)

plt.figure(figsize=(9, 6))

x = df["cp_count"].dropna().values

# Make histogram bins centered on integers
bin_edges = np.arange(x.min() - 0.5, x.max() + 1.5, 1)

ax = sns.histplot(
    x=x,
    bins=bin_edges,
    stat="count",
    edgecolor="white",
    linewidth=1.2,
    alpha=0.8,
    color="#7EA6E0"
)

# KDE scaled to count
x_grid = np.linspace(x.min() - 0.5, x.max() + 0.5, 300)
kde = gaussian_kde(x, bw_method=0.6)
y_grid = kde(x_grid) * len(x) * 1   # bin width = 1

ax.plot(
    x_grid,
    y_grid,
    linewidth=2.8,
    color="#2F5D9F")

ax.set_xlabel("Number of Change Points", fontsize=13)
ax.set_ylabel("Count", fontsize=13)
ax.set_title("Overall Distribution of Change Point Counts", fontsize=15, pad=14)
ax.set_xticks(range(int(x.min()), int(x.max()) + 1))

sns.despine()
plt.tight_layout()
plt.show()








##########################################
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import gaussian_kde

# Use English column name for plotting
df["cp_count"] = df["变点个数"]

sns.set_theme(style="whitegrid", font_scale=1.15)

# Lighter bar colors + darker curve colors
color_map = {
    "BIPOLAR": {"fill": "#752FD2", "line": "#381764"},
    "SCHZ": {"fill": "#E7A1C3", "line": "#B24C7C"},
    "CONTROL": {"fill": "#8FD19E", "line": "#3E8E57"},
    "ADHD": {"fill": "#F2B277", "line": "#C56A1A"}
}

diagnosis_list = df["diagnosis"].dropna().unique()

for diagnosis in diagnosis_list:
    group = df[df["diagnosis"] == diagnosis]
    x = group["cp_count"].dropna().values

    plt.figure(figsize=(9, 6))

    # Make histogram bins centered on integers
    bin_edges = np.arange(x.min() - 0.5, x.max() + 1.5, 1)

    ax = sns.histplot(
        x=x,
        bins=bin_edges,
        stat="count",
        edgecolor="white",
        linewidth=1.2,
        alpha=0.8,
        color=color_map[diagnosis]["fill"]
    )

    # KDE scaled to count
    if len(np.unique(x)) > 1:
        x_grid = np.linspace(x.min() - 0.5, x.max() + 0.5, 300)
        kde = gaussian_kde(x, bw_method=0.6)
        y_grid = kde(x_grid) * len(x) * 1

        ax.plot(
            x_grid,
            y_grid,
            linewidth=3.0,
            color=color_map[diagnosis]["line"]
        )

    ax.set_xlabel("Number of Change Points", fontsize=13)
    ax.set_ylabel("Count", fontsize=13)
    ax.set_title(f"Distribution of Change Point Counts: {diagnosis}", fontsize=15, pad=14)
    ax.set_xticks(range(int(x.min()), int(x.max()) + 1))

    sns.despine()
    plt.tight_layout()
    plt.show()















import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import gaussian_kde

df["cp_count"] = df["变点个数"]

sns.set_theme(style="whitegrid", font_scale=1.15)

color_map_gender = {
    "F": {"fill": "#E7A1C3", "line": "#B24C7C"},
    "M": {"fill": "#7EA6E0", "line": "#2F5D9F"}
}

gender_list = df["性别"].dropna().unique()

for gender in gender_list:
    group = df[df["性别"] == gender]
    x = group["cp_count"].dropna().values

    plt.figure(figsize=(9, 6))

    bin_edges = np.arange(x.min() - 0.5, x.max() + 1.5, 1)

    colors = color_map_gender.get(
        gender,
        {"fill": "#AAAAAA", "line": "#444444"}
    )

    ax = sns.histplot(
        x=x,
        bins=bin_edges,
        stat="count",
        edgecolor="white",
        linewidth=1.2,
        alpha=0.8,
        color=colors["fill"]
    )

    if len(np.unique(x)) > 1:
        x_grid = np.linspace(x.min() - 0.5, x.max() + 0.5, 300)
        kde = gaussian_kde(x, bw_method=0.6)
        y_grid = kde(x_grid) * len(x) * 1

        ax.plot(
            x_grid,
            y_grid,
            linewidth=3.0,
            color=colors["line"]
        )

    ax.set_xlabel("Number of Change Points", fontsize=13)
    ax.set_ylabel("Count", fontsize=13)
    ax.set_title(
        f"Distribution of Change Point Counts: Gender {gender}",
        fontsize=15,
        pad=14
    )
    ax.set_xticks(range(int(x.min()), int(x.max()) + 1))

    sns.despine()
    plt.tight_layout()
    plt.show()