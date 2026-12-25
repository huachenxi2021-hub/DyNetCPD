import ast
import pandas as pd
import matplotlib.pyplot as plt

# 读取数据
df = pd.read_csv("change_point_results_with_info.csv")

# 把“变点结果”从字符串转成 list
df["变点结果"] = df["变点结果"].apply(
    lambda x: ast.literal_eval(x) if isinstance(x, str) else x
)

# 计算每个病人的变点个数
df["变点个数"] = df["变点结果"].apply(len)

# =========================
# 1. 病人总数
# =========================
total_n = len(df)
print("病人总数：", total_n)

# =========================
# 2. 不同 diagnosis 的数量
# =========================
diagnosis_counts = df["diagnosis"].value_counts()
print("\n不同 diagnosis 的数量：")
print(diagnosis_counts)

# =========================
# 3. 整体变点个数分布描述性统计
# =========================
overall_mean = df["变点个数"].mean()
overall_var = df["变点个数"].var()

print("\n整体变点个数分布：")
print("均值：", overall_mean)
print("方差：", overall_var)

print("\n整体变点个数详细统计：")
print(df["变点个数"].describe())

# =========================
# 4. 按 diagnosis 分组统计变点个数分布
# =========================
diagnosis_stats = df.groupby("diagnosis")["变点个数"].agg(
    人数="count",
    均值="mean",
    方差="var",
    最小值="min",
    中位数="median",
    最大值="max"
)

print("\n按 diagnosis 分组的变点个数分布：")
print(diagnosis_stats)

# =========================
# 5. 整体直方图
# =========================
plt.figure(figsize=(8, 5))
plt.hist(df["变点个数"], bins=range(df["变点个数"].min(), df["变点个数"].max() + 2), edgecolor="black")
plt.xlabel("Number of change points")
plt.ylabel("Number of subjects")
plt.title("Distribution of Number of Change Points - Overall")
plt.xticks(range(df["变点个数"].min(), df["变点个数"].max() + 1))
plt.tight_layout()
plt.show()

# =========================
# 6. 按 diagnosis 分组画直方图
# =========================
for diagnosis, group in df.groupby("diagnosis"):
    plt.figure(figsize=(8, 5))
    plt.hist(
        group["变点个数"],
        bins=range(df["变点个数"].min(), df["变点个数"].max() + 2),
        edgecolor="black"
    )
    plt.xlabel("Number of change points")
    plt.ylabel("Number of subjects")
    plt.title(f"Distribution of Number of Change Points - {diagnosis}")
    plt.xticks(range(df["变点个数"].min(), df["变点个数"].max() + 1))
    plt.tight_layout()
    plt.show()