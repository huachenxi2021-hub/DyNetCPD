import os
import glob
import pandas as pd
import cpdmethod

root_dir = r"E:\ds000030\rest_s_series"
participants_path = r"D:\Net_Code\DS000030\participants.tsv"
save_path = r"E:\ds000030\change_point_results_with_info.csv"

# 读取 participants.tsv
participants_df = pd.read_csv(participants_path, sep="\t")

# 只保留需要的列，并改名
participants_df = participants_df[["participant_id", "diagnosis", "age", "gender"]]

participants_df = participants_df.rename(columns={
    "participant_id": "sub",
    "diagnosis": "diagnosis",
    "age": "年龄",
    "gender": "性别"
})

# 做变点检测
results = []

sub_dirs = sorted(glob.glob(os.path.join(root_dir, "sub-*")))

for sub_dir in sub_dirs:
    sub_id = os.path.basename(sub_dir)

    files = glob.glob(os.path.join(sub_dir, "*.csv"))

    if len(files) == 0:
        print(f"跳过 {sub_id}: 没有找到 csv 文件")
        continue

    csv_path = files[0]

    df = pd.read_csv(csv_path)

    metricbar_series = df["s_series"].dropna().values

    change_points = cpdmethod.detect_change_points_from_metricbar(metricbar_series)

    results.append({
        "sub": sub_id,
        "变点结果": change_points
    })

change_df = pd.DataFrame(results)

# 合并 participants 信息和变点结果
final_df = pd.merge(
    participants_df,
    change_df,
    on="sub",
    how="inner"
)

# 调整列顺序
final_df = final_df[["sub", "diagnosis", "年龄", "性别", "变点结果"]]

print(final_df.head())

final_df.to_csv(save_path, index=False, encoding="utf-8-sig")