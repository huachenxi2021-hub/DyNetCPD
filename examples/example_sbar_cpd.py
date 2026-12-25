from nilearn import datasets, connectome, plotting
from nilearn.maskers import NiftiLabelsMasker
import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt

# =========================
# 1. 读取 atlas 和 fMRI
# =========================
atlas = datasets.fetch_atlas_schaefer_2018(n_rois=100)
atlas_img = atlas.maps

img = nib.load(r"sub-10159-rest-mini152.nii")

masker = NiftiLabelsMasker(
    labels_img=atlas_img,
    standardize="zscore_sample",
    detrend=True,
    t_r=1.0
)

time_series = masker.fit_transform(img)
print("Time series shape:", time_series.shape)   # (timepoints, n_regions)

# =========================
# 2. 参数
# =========================
window_size = 20
step = 1
top_percent = 5   # 保留 top 5%
n_timepoints, n_regions = time_series.shape

correlation_measure = connectome.ConnectivityMeasure(kind='correlation')

# 保存每个窗口的结果
sbar_series = []
window_start_indices = []
all_strengths = []   # 每个窗口的 node strength（可选）
all_sparse_matrices = []  # 每个窗口稀疏后的FC矩阵（可选）

# =========================
# 3. 滑动窗口计算
# =========================
for start in range(0, n_timepoints - window_size + 1, step):
    end = start + window_size
    window_data = time_series[start:end, :]   # shape: (20, 100)

    # 3.1 计算当前窗口的相关矩阵
    fc = correlation_measure.fit_transform([window_data])[0]   # (100, 100)

    # 去掉对角线
    np.fill_diagonal(fc, 0)

    # 3.2 只保留 top 5% 的边
    # 只在上三角里找阈值，避免重复计算
    iu = np.triu_indices(n_regions, k=1)
    edge_values = fc[iu]

    # 如果你想只保留“最大的正相关”，用这个：
    threshold = np.percentile(edge_values, 100 - top_percent)

    sparse_fc = np.zeros_like(fc)
    mask = fc >= threshold
    sparse_fc[mask] = fc[mask]

    # 确保对称，且对角线为0
    sparse_fc = np.maximum(sparse_fc, sparse_fc.T)
    np.fill_diagonal(sparse_fc, 0)

    # 3.3 计算 node strength: s_i = sum_j w_ij
    s_i = sparse_fc.sum(axis=1)

    # 3.4 计算平均 strength: sbar
    s_bar = s_i.mean()

    # 保存
    sbar_series.append(s_bar)
    window_start_indices.append(start)
    all_strengths.append(s_i)
    all_sparse_matrices.append(sparse_fc)

sbar_series = np.array(sbar_series)
all_strengths = np.array(all_strengths)

print("sbar_series shape:", sbar_series.shape)   # (n_windows,)
print("all_strengths shape:", all_strengths.shape)  # (n_windows, n_regions)



import ruptures as rpt
import numpy as np

signal = np.array(sbar_series).reshape(-1, 1)

algo = rpt.Pelt(model="l2").fit(signal)
breakpoints = algo.predict(pen=4)

print(breakpoints)


# =========================
# 4. 画 sbar 时间序列
# =========================
import matplotlib.pyplot as plt

plt.figure(figsize=(10, 4))
plt.plot(window_start_indices, sbar_series)

# 画变点垂线
for bkp in breakpoints[:-1]:  # 最后一个是序列末尾，不画
    x = window_start_indices[bkp]
    plt.axvline(x=x,color="black")

plt.xlabel("Time")
plt.ylabel("Mean node strength (s̄)")
plt.title("Sliding-window mean node strength (top 5% edges, T=20)")
plt.tight_layout()
plt.show()
