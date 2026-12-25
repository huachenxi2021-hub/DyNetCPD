from pathlib import Path
import pickle
import numpy as np
import pandas as pd
import nibabel as nib

from nilearn import datasets
import dynetwork
import extract


# =========================
# 1. 路径设置
# =========================

data_root = Path(r"E:\ds000030\rest_preproc_nii")

output_root = Path(r"E:\ds000030\rest_s_series_DMN")
output_root.mkdir(parents=True, exist_ok=True)

finished_subjects = []
failed_subjects = []

# 用来保存所有 subject 的结果
# 格式: {"sub-xxxxx": DataFrame(window, s_series)}
all_subject_s_series = {}


# =========================
# 2. 加载 Schaefer atlas，并只保留 DMN nodes
# =========================

print("正在下载/加载 Schaefer 2018 atlas...")
atlas = datasets.fetch_atlas_schaefer_2018(n_rois=500, yeo_networks=7)

atlas_img = atlas.maps
labels = atlas.labels

print("Atlas 加载完成")
print("正在筛选 DMN nodes...")

labels_str = [
    label.decode("utf-8") if isinstance(label, bytes) else str(label)
    for label in labels
]

dmn_indices = [
    i for i, label in enumerate(labels_str)
    if "Default" in label
]

print(f"DMN node 数量: {len(dmn_indices)}")
print("DMN nodes:")
for i in dmn_indices:
    print(i + 1, labels_str[i])

atlas_nii = nib.load(atlas_img) if isinstance(atlas_img, str) else atlas_img
atlas_data = atlas_nii.get_fdata().astype(int)

dmn_atlas_data = np.zeros_like(atlas_data, dtype=np.int16)

for new_label, old_index in enumerate(dmn_indices, start=1):
    old_label = old_index + 1
    dmn_atlas_data[atlas_data == old_label] = new_label

dmn_atlas_img = nib.Nifti1Image(
    dmn_atlas_data,
    affine=atlas_nii.affine,
    header=atlas_nii.header
)

atlas_img = dmn_atlas_img

print("DMN-only atlas 创建完成")


# =========================
# 3. 批量处理每个 sub
# =========================

for sub_dir in sorted(data_root.glob("sub-*")):
    if not sub_dir.is_dir():
        continue

    sub_id = sub_dir.name
    print(f"\n==============================")
    print(f"正在处理: {sub_id}")

    nii_file = sub_dir / f"{sub_id}_task-rest_bold_space-MNI152NLin2009cAsym_preproc.nii"

    if not nii_file.exists():
        print(f"未找到文件: {nii_file}")
        failed_subjects.append((sub_id, "未找到 NIfTI 文件"))
        continue

    try:
        img = nib.load(str(nii_file))

        print(f"图像维度: {img.shape}")

        if len(img.shape) != 4:
            raise ValueError(f"不是 4D fMRI 数据，当前 shape = {img.shape}")

        # 计算 DMN 内部动态功能连接矩阵
        A = dynetwork.sliding_window_connectivity(
            img=img,
            labels_img=atlas_img,
            window_size=20,
            step_size=1,
            t_r=1.0,
            kind="correlation",
            return_list=False
        )

        # 计算 s_series
        s_series, _, _ = extract.compute_sbar_series(A)
        s_series = np.asarray(s_series).reshape(-1)

        # 每个 subject 对应一个 DataFrame
        df = pd.DataFrame({
            "window": np.arange(len(s_series)),
            "s_series": s_series
        })

        # 放入总 dictionary
        all_subject_s_series[sub_id] = df

        print(f"s_series 长度: {len(s_series)}")
        print(f"已加入总结果 dictionary: {sub_id}")

        finished_subjects.append(sub_id)

    except Exception as e:
        print(f"处理失败: {sub_id}")
        print(f"错误信息: {e}")
        failed_subjects.append((sub_id, str(e)))


# =========================
# 4. 保存总 pkl 文件
# =========================

pkl_file = output_root / "all_subjects_DMN_s_series.pkl"

with open(pkl_file, "wb") as f:
    pickle.dump(all_subject_s_series, f)

print(f"\n已保存总 pkl 文件: {pkl_file}")
print(f"总 subject 数量: {len(all_subject_s_series)}")


# =========================
# 5. 保存处理日志
# =========================

summary_file = output_root / "processing_summary.txt"

with open(summary_file, "w", encoding="utf-8") as f:
    f.write("成功处理的 subjects:\n")
    for sub_id in finished_subjects:
        f.write(f"{sub_id}\n")

    f.write("\n处理失败的 subjects:\n")
    for sub_id, reason in failed_subjects:
        f.write(f"{sub_id}: {reason}\n")

print("\n==============================")
print("全部处理结束！")
print(f"成功数量: {len(finished_subjects)}")
print(f"失败数量: {len(failed_subjects)}")
print(f"日志文件: {summary_file}")