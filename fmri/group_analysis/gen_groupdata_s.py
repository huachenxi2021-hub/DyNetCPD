from pathlib import Path
import numpy as np
import pandas as pd
import nibabel as nib

from nilearn import datasets
import dynetwork
import extract


# =========================
# 1. 路径设置
# =========================

# 你的 NIfTI 数据所在目录
data_root = Path(r"E:\ds000030\rest_preproc_nii")

# s_series 输出目录
output_root = Path(r"E:\ds000030\rest_s_series")
output_root.mkdir(parents=True, exist_ok=True)

finished_subjects = []
failed_subjects = []


# =========================
# 2. 加载 Schaefer atlas
# =========================

print("正在下载/加载 Schaefer 2018 atlas...")
atlas = datasets.fetch_atlas_schaefer_2018(n_rois=100)
atlas_img = atlas.maps
print("Atlas 加载完成")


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

        # 计算动态功能连接矩阵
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

        # 每个 sub 单独保存
        sub_output_dir = output_root / sub_id
        sub_output_dir.mkdir(parents=True, exist_ok=True)

        # 保存 npy
        npy_file = sub_output_dir / f"{sub_id}_s_series.npy"
        np.save(npy_file, s_series)

        # 保存 csv
        csv_file = sub_output_dir / f"{sub_id}_s_series.csv"
        df = pd.DataFrame({
            "window": np.arange(len(s_series)),
            "s_series": s_series
        })
        df.to_csv(csv_file, index=False, encoding="utf-8-sig")

        print(f"已保存: {npy_file}")
        print(f"已保存: {csv_file}")
        print(f"s_series 长度: {len(s_series)}")

        finished_subjects.append(sub_id)

    except Exception as e:
        print(f"处理失败: {sub_id}")
        print(f"错误信息: {e}")
        failed_subjects.append((sub_id, str(e)))


# =========================
# 4. 保存处理日志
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