from pathlib import Path
import shutil
import gzip

# 原始 fmriprep 文件夹
source_root = Path(r"E:\ds000030\ds000030_R1.0.4\uncompressed\derivatives\fmriprep")

# 输出文件夹
target_root = Path(r"E:\ds000030\rest_preproc_nii")
target_root.mkdir(parents=True, exist_ok=True)

copied = []
unzipped = []
missing = []

for sub_dir in source_root.glob("sub-*"):
    if not sub_dir.is_dir():
        continue

    sub_id = sub_dir.name
    func_dir = sub_dir / "func"

    if not func_dir.exists():
        missing.append(f"{sub_id}: 没有 func 文件夹")
        print(f"未找到 func 文件夹: {func_dir}")
        continue

    # 找 task-rest + MNI152 + preproc 的 nii.gz 压缩包
    files = list(func_dir.glob(f"{sub_id}_task-rest_bold_space-MNI152NLin2009cAsym_preproc.nii.gz"))

    if len(files) == 0:
        missing.append(f"{sub_id}: 没有找到 rest MNI preproc nii.gz")
        print(f"未找到目标文件: {sub_id}")
        continue

    gz_file = files[0]

    # 每个 sub 单独放一个文件夹
    target_sub_dir = target_root / sub_id
    target_sub_dir.mkdir(parents=True, exist_ok=True)

    target_gz = target_sub_dir / gz_file.name
    target_nii = target_sub_dir / gz_file.name.replace(".nii.gz", ".nii")

    # 复制压缩包
    if not target_gz.exists():
        shutil.copy2(gz_file, target_gz)
        copied.append(target_gz)
        print(f"已复制: {target_gz}")
    else:
        print(f"已存在，跳过复制: {target_gz}")

    # 解压成 .nii
    if not target_nii.exists():
        print(f"正在解压: {target_gz.name}")
        with gzip.open(target_gz, "rb") as f_in:
            with open(target_nii, "wb") as f_out:
                shutil.copyfileobj(f_in, f_out)

        unzipped.append(target_nii)
        print(f"已解压: {target_nii}")
    else:
        print(f"已存在，跳过解压: {target_nii}")

print("\n全部完成！")
print(f"复制数量: {len(copied)}")
print(f"解压数量: {len(unzipped)}")
print(f"缺失数量: {len(missing)}")

if missing:
    print("\n缺失列表：")
    for item in missing:
        print(item)