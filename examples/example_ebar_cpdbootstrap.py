from nilearn import datasets, connectome
from nilearn.maskers import NiftiLabelsMasker
import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
import ruptures as rpt
import networkx as nx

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
avg_block_size = 10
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

    i = rng.integers(0, T)

    for t in range(T):
        boot_ts[t, :] = ts[i, :]
        sampled_idx[t] = i

        if rng.random() < p:
            i = rng.integers(0, T)
        else:
            i = (i + 1) % T

    return boot_ts, sampled_idx


def weighted_global_efficiency_from_matrix(W):
    """
    W: shape (N, N)
       非负、对称、对角线为0的加权邻接矩阵

    将 weight 转成 length = 1 / weight
    再计算加权最短路径上的 global efficiency:
        Eglob = 1/(N*(N-1)) * sum_{i!=j} 1/d_ij
    """
    N = W.shape[0]
    G = nx.Graph()
    G.add_nodes_from(range(N))

    for i in range(N):
        for j in range(i + 1, N):
            w = W[i, j]
            if w > 0:
                G.add_edge(i, j, weight=w, length=1.0 / w)

    path_lengths = dict(nx.all_pairs_dijkstra_path_length(G, weight="length"))

    eff_sum = 0.0
    for i in range(N):
        for j in range(N):
            if i == j:
                continue
            dij = path_lengths.get(i, {}).get(j, np.inf)
            if np.isfinite(dij) and dij > 0:
                eff_sum += 1.0 / dij

    return eff_sum / (N * (N - 1))


def compute_global_efficiency_series(ts, window_size=20, step=1, top_percent=5):
    """
    输入 ROI time series: shape (T, R)
    输出:
        efficiency_series: shape (n_windows,)
        window_start_indices: shape (n_windows,)
    """
    T, R = ts.shape
    correlation_measure = connectome.ConnectivityMeasure(kind='correlation')

    efficiency_series = []
    window_start_indices = []

    for start in range(0, T - window_size + 1, step):
        end = start + window_size
        window_data = ts[start:end, :]

        # 相关矩阵
        fc = correlation_measure.fit_transform([window_data])[0]

        # 对角线置0
        np.fill_diagonal(fc, 0)

        # 只在上三角找阈值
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

        # global efficiency
        eglob = weighted_global_efficiency_from_matrix(sparse_fc)

        efficiency_series.append(eglob)
        window_start_indices.append(start)

    return np.array(efficiency_series), np.array(window_start_indices)


def detect_change_points(signal_1d):
    signal = signal_1d.reshape(-1, 1)
    algo = rpt.Pelt(model="l2").fit(signal)
    bkps = algo.predict(pen=choose_pen(signal))
    return bkps


# =========================
# 4. 原始数据先跑一次
# =========================
orig_efficiency_series, window_start_indices = compute_global_efficiency_series(
    time_series,
    window_size=window_size,
    step=step,
    top_percent=top_percent
)

orig_breakpoints = detect_change_points(orig_efficiency_series)

print("Original efficiency_series shape:", orig_efficiency_series.shape)
print("Original breakpoints:", orig_breakpoints)

n_windows = len(orig_efficiency_series)


# =========================
# 5. Bootstrap 500次
# =========================
all_bkps = []
all_sampled_indices = []
all_efficiency_series = []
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

    # 5.2 重新计算 efficiency 序列
    boot_efficiency_series, _ = compute_global_efficiency_series(
        boot_ts,
        window_size=window_size,
        step=step,
        top_percent=top_percent
    )
    all_efficiency_series.append(boot_efficiency_series)

    # 5.3 做变点检测
    bkps = detect_change_points(boot_efficiency_series)
    all_bkps.append(bkps)

    # 5.4 统计每个位置出现为变点的次数
    for cp in bkps[:-1]:
        if 0 <= cp < n_windows:
            freq[cp] += 1

    if (b + 1) % 50 == 0:
        print(f"Finished {b+1}/{n_boot} bootstraps")

freq = freq / n_boot
all_sampled_indices = np.array(all_sampled_indices)
all_efficiency_series = np.array(all_efficiency_series)

print("Bootstrap done.")
print("Frequency shape:", freq.shape)


# =========================
# 6. 变点个数分布
# =========================
n_bkps_list = [len(bkps) - 1 for bkps in all_bkps]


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
plt.title("Bootstrap breakpoint frequency (global efficiency)")
plt.tight_layout()
plt.show()


# =========================
# 9. 作图：原始 efficiency + 原始变点
# =========================
plt.figure(figsize=(12, 4))
plt.plot(orig_efficiency_series, label="Original global efficiency")

for cp in orig_breakpoints[:-1]:
    x = window_start_indices[min(cp - 1, len(window_start_indices) - 1)]
    plt.axvline(x=x, linestyle="--")

plt.xlabel("Time")
plt.ylabel("Global efficiency")
plt.title("Original global efficiency series with detected breakpoints")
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


# =========================
# 11. 随机挑 9 个 bootstrap 画 global efficiency
# =========================
n_plot = 9
rng = np.random.default_rng(123)
selected = rng.choice(n_boot, size=n_plot, replace=False)

fig, axes = plt.subplots(3, 3, figsize=(18, 10), sharex=True, sharey=True)
axes = axes.flatten()

for i, idx in enumerate(selected):
    ax = axes[i]

    efficiency_b = all_efficiency_series[idx]
    bkps = all_bkps[idx]

    ax.plot(efficiency_b, linewidth=1.5)

    for cp in bkps[:-1]:
        ax.axvline(cp, linestyle="--")

    ax.set_title(f"Bootstrap #{idx}")

fig.suptitle("Bootstrap global efficiency series (9 samples)", fontsize=14)

for ax in axes[-3:]:
    ax.set_xlabel("Window index")

for ax in axes[::3]:
    ax.set_ylabel("Global efficiency")

plt.tight_layout()
plt.show()