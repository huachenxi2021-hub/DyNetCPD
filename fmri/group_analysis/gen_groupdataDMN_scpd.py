import pickle
import pandas as pd
import numpy as np
import cpdmethod


# =========================
# 1. 路径设置
# =========================

# 你刚刚提取好的 DMN s_series pkl
s_series_pkl_path = r"E:\ds000030\rest_s_series_DMN\all_subjects_DMN_s_series.pkl"

# participants 信息
participants_path = r"D:\Net_Code\DS000030\participants.tsv"

# CPD 后保存的 pkl 文件
save_pkl_path = r"E:\ds000030\DMN_CPD_results.pkl"


# =========================
# 2. 读取 participants.tsv
# =========================

participants_df = pd.read_csv(participants_path, sep="\t")

participants_df = participants_df[[
    "participant_id",
    "diagnosis",
    "age",
    "gender"
]]

participants_df = participants_df.rename(columns={
    "participant_id": "sub",
    "age": "年龄",
    "gender": "性别"
})

# 转成字典，方便按 sub 查找
participants_info = {}

for _, row in participants_df.iterrows():
    sub_id = row["sub"]

    participants_info[sub_id] = {
        "diagnosis": row["diagnosis"],
        "年龄": row["年龄"],
        "性别": row["性别"]
    }


# =========================
# 3. 读取 DMN s_series pkl
# =========================

with open(s_series_pkl_path, "rb") as f:
    all_subject_s_series = pickle.load(f)

print("读取 DMN s_series 完成")
print("数据类型:", type(all_subject_s_series))
print("subject 数量:", len(all_subject_s_series))


# =========================
# 4. 对每个 subject 做 CPD
# =========================

cpd_results = {}

failed_subjects = []

for sub_id, s_df in all_subject_s_series.items():

    print(f"\n正在处理: {sub_id}")

    try:
        if sub_id not in participants_info:
            raise ValueError("participants.tsv 中没有这个 subject")

        if not isinstance(s_df, pd.DataFrame):
            raise ValueError("该 subject 的 s_series 不是 DataFrame")

        if "s_series" not in s_df.columns:
            raise ValueError("DataFrame 中没有 s_series 列")

        # 提取 DMN s_series
        metricbar_series = s_df["s_series"].dropna().values

        if len(metricbar_series) == 0:
            raise ValueError("s_series 为空")

        # 做变点检测
        change_points = cpdmethod.detect_change_points_from_metricbar(
            metricbar_series
        )

        # 统一 change_points 格式
        if change_points is None:
            change_points = []
        elif isinstance(change_points, np.ndarray):
            change_points = change_points.tolist()
        elif not isinstance(change_points, list):
            change_points = list(change_points)

        n_change_points = len(change_points)

        # 保留原来的 window + s_series DataFrame
        # 为了安全，copy 一份
        s_df_saved = s_df.copy()

        # 保存为你想要的 dictionary 格式
        cpd_results[sub_id] = {
            "sub_info": participants_info[sub_id],
            "s_series": s_df_saved,
            "change_points": change_points,
            "n_change_points": n_change_points
        }

        print(f"s_series 长度: {len(metricbar_series)}")
        print(f"变点数量: {n_change_points}")
        print(f"变点结果: {change_points}")

    except Exception as e:
        print(f"处理失败: {sub_id}")
        print(f"错误信息: {e}")

        failed_subjects.append({
            "sub": sub_id,
            "reason": str(e)
        })


# =========================
# 5. 保存 CPD pkl
# =========================

with open(save_pkl_path, "wb") as f:
    pickle.dump(cpd_results, f)

print("\n==============================")
print("CPD 全部完成")
print(f"成功处理 subject 数量: {len(cpd_results)}")
print(f"失败 subject 数量: {len(failed_subjects)}")
print(f"已保存 pkl 文件: {save_pkl_path}")


# =========================
# 6. 可选：保存失败日志
# =========================

if len(failed_subjects) > 0:
    failed_path = r"E:\ds000030\DMN_CPD_failed_subjects.csv"
    failed_df = pd.DataFrame(failed_subjects)
    failed_df.to_csv(failed_path, index=False, encoding="utf-8-sig")
    print(f"失败日志已保存: {failed_path}")