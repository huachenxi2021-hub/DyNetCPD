from nilearn import datasets, connectome
from nilearn.maskers import NiftiLabelsMasker
import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
import ruptures as rpt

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
top_percent = 5
def choose_pen(signal): 
    return 2 * np.var(signal) * np.log(len(signal))

n_boot = 500
avg_block_size = 10   # stationary bootstrap 平均 block 长度
random_state = 42

n_timepoints, n_regions = time_series.shape


# =========================
# 3. 工具函数
# =========================
def stationary_bootstrap_multivariate(ts, avg_block_size, random_state=None):
    """
    对 multivariate time series 做 stationary bootstrap
    ts: shape (T, R)
    返回:
        boot_ts: shape (T, R)
        sampled_idx: shape (T,)
    """
    rng = np.random.default_rng(random_state)

    T, R = ts.shape
    p = 1.0 / avg_block_size

    boot_ts = np.zeros_like(ts)
    sampled_idx = np.zeros(T, dtype=int)

    # 随机起点
    i = rng.integers(0, T)

    for t in range(T):
        boot_ts[t, :] = ts[i, :]
        sampled_idx[t] = i

        # 以概率 p 重新开始一个 block
        if rng.random() < p:
            i = rng.integers(0, T)
        else:
            i = (i + 1) % T

    return boot_ts, sampled_idx


def compute_sbar_series(ts, window_size=20, step=1, top_percent=5):
    """
    输入 ROI time series: shape (T, R)
    输出:
        sbar_series: shape (n_windows,)
    """
    T, R = ts.shape
    correlation_measure = connectome.ConnectivityMeasure(kind='correlation')

    sbar_series = []
    window_start_indices = []

    for start in range(0, T - window_size + 1, step):
        end = start + window_size
        window_data = ts[start:end, :]

        # 相关矩阵
        fc = correlation_measure.fit_transform([window_data])[0]

        # 对角线置 0
        np.fill_diagonal(fc, 0)

        # 仅在上三角找阈值
        iu = np.triu_indices(R, k=1)
        edge_values = fc[iu]

        # 保留 top_percent 的正相关边
        threshold = np.percentile(edge_values, 100 - top_percent)

        sparse_fc = np.zeros_like(fc)
        mask = fc >= threshold
        sparse_fc[mask] = fc[mask]

        # 保证对称
        sparse_fc = np.maximum(sparse_fc, sparse_fc.T)
        np.fill_diagonal(sparse_fc, 0)

        # node strength
        s_i = sparse_fc.sum(axis=1)

        # 平均 strength
        s_bar = s_i.mean()

        sbar_series.append(s_bar)
        window_start_indices.append(start)

    return np.array(sbar_series), np.array(window_start_indices)


def detect_change_points(signal_1d):
    """
    signal_1d: shape (n_windows,)
    返回 ruptures 的 breakpoints
    """
    signal = signal_1d.reshape(-1, 1)
    algo = rpt.Pelt(model="l2").fit(signal)
    bkps = algo.predict(pen=choose_pen(signal))
    return bkps


# =========================
# 4. 原始数据先跑一次
# =========================
orig_sbar_series, window_start_indices = compute_sbar_series(
    time_series,
    window_size=window_size,
    step=step,
    top_percent=top_percent
)

orig_breakpoints = detect_change_points(orig_sbar_series)

print("Original sbar_series shape:", orig_sbar_series.shape)
print("Original breakpoints:", orig_breakpoints)

# n_windows
n_windows = len(orig_sbar_series)


# =========================
# 5. Bootstrap 500次
# =========================
all_bkps = []
all_sampled_indices = []
freq = np.zeros(n_windows, dtype=float)

rng = np.random.default_rng(random_state)
seeds = rng.integers(0, 10**9, size=n_boot)

for b in range(n_boot):
    # 5.1 对 ROI time series 做 bootstrap
    boot_ts, sampled_idx = stationary_bootstrap_multivariate(
        time_series,
        avg_block_size=avg_block_size,
        random_state=int(seeds[b])
    )
    all_sampled_indices.append(sampled_idx)

    # 5.2 重新计算 sbar 序列
    boot_sbar_series, _ = compute_sbar_series(
        boot_ts,
        window_size=window_size,
        step=step,
        top_percent=top_percent
    )

    # 5.3 做变点检测
    bkps = detect_change_points(boot_sbar_series)
    all_bkps.append(bkps)

    # 5.4 统计每个位置出现为变点的次数
    # ruptures 返回最后一个点 = n_windows，不算真实变点
    for cp in bkps[:-1]:
        if 0 <= cp < n_windows:
            freq[cp] += 1

    if (b + 1) % 50 == 0:
        print(f"Finished {b+1}/{n_boot} bootstraps")

freq = freq / n_boot
all_sampled_indices = np.array(all_sampled_indices)   # shape: (n_boot, T)

print("Bootstrap done.")
print("Frequency shape:", freq.shape)


# =========================
# 6. 变点个数分布
# =========================
n_bkps_list = [len(bkps) - 1 for bkps in all_bkps]   # 去掉最后一个终点


# =========================
# 7. 输出结果
# =========================
print("\nOriginal breakpoints (window index):", orig_breakpoints[:-1])

print("\nTop breakpoint positions by frequency:")
top_idx = np.argsort(freq)[::-1][:20]
for idx in top_idx:
    if freq[idx] > 0:
        print(f"Window index = {idx:3d}, start TR = {window_start_indices[idx]:3d}, frequency = {freq[idx]:.3f}")


# =========================
# 8. 作图：频率
# =========================
plt.figure(figsize=(12, 4))
plt.plot(freq, linewidth=1.5)
plt.xlabel("Window index")
plt.ylabel("Breakpoint frequency")
plt.title("Bootstrap breakpoint frequency (from ROI time series)")
plt.tight_layout()
plt.show()


# =========================
# 9. 作图：原始 sbar + 原始变点
# =========================
plt.figure(figsize=(12, 4))
plt.plot(orig_sbar_series, label="Original sbar_series")

for cp in orig_breakpoints[:-1]:
    plt.axvline(cp, linestyle="--")

plt.xlabel("Window index")
plt.ylabel("s_bar")
plt.title("Original sbar_series with detected breakpoints")
plt.legend()
plt.tight_layout()
plt.show()


# =========================
# 10. 作图：断点个数分布
# =========================
plt.figure(figsize=(6, 4))
plt.hist(n_bkps_list, bins=np.arange(min(n_bkps_list), max(n_bkps_list) + 2) - 0.5)
plt.xlabel("Number of breakpoints")
plt.ylabel("Frequency")
plt.title("Distribution of breakpoint counts across bootstraps")
plt.tight_layout()
plt.show()


###################################################################
# =========================
# 11. 随机挑 9 个 bootstrap 画 sbar
# =========================
n_plot = 9
rng = np.random.default_rng(123)

# 随机选 9 个 bootstrap index
selected = rng.choice(n_boot, size=n_plot, replace=False)

fig, axes = plt.subplots(3, 3, figsize=(18, 10), sharex=True, sharey=True)
axes = axes.flatten()

for i, idx in enumerate(selected):
    ax = axes[i]

    # 重新取该 bootstrap 的 time series
    boot_ts = stationary_bootstrap_multivariate(
        time_series,
        avg_block_size=avg_block_size,
        random_state=int(seeds[idx])
    )[0]

    # 重新算 sbar
    sbar_b, _ = compute_sbar_series(
        boot_ts,
        window_size=window_size,
        step=step,
        top_percent=top_percent
    )

    # 对应的变点
    bkps = all_bkps[idx]

    # 画 sbar
    ax.plot(sbar_b, linewidth=1.5)

    # 画变点
    for cp in bkps[:-1]:
        ax.axvline(cp, linestyle="--")

    ax.set_title(f"Bootstrap #{idx}")

# 统一标签
fig.suptitle("Bootstrap sbar_series (9 samples)", fontsize=14)

for ax in axes[-3:]:
    ax.set_xlabel("Window index")

for ax in axes[::3]:
    ax.set_ylabel("s_bar")

plt.tight_layout()
plt.show()