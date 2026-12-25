# ==========================================================
# Figure 3
# Fixed CP = [57, 115]
# Longest stable DMN regime
# Final revised thesis version
# ==========================================================

import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt

from nilearn import datasets
from nilearn import plotting

from matplotlib.gridspec import GridSpec
from matplotlib.ticker import FormatStrFormatter

import dynetwork
import extract


# ==========================================================
# 1. Figure style
# ==========================================================
plt.rcParams.update({
    "font.family": "Times New Roman",
    "font.size": 9,
    "axes.labelsize": 10,
    "axes.titlesize": 10,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 300
})


# ==========================================================
# 2. Load fMRI
# ==========================================================
fmri_path = (
    r"E:\ds000030\rest_preproc_nii\sub-10159"
    r"\sub-10159_task-rest_bold_space-MNI152NLin2009cAsym_preproc.nii"
)

img = nib.load(fmri_path)


# ==========================================================
# 3. Schaefer atlas
# ==========================================================
atlas = datasets.fetch_atlas_schaefer_2018(n_rois=100)
atlas_img = atlas.maps

labels = [
    x.decode() if isinstance(x, bytes) else x
    for x in atlas.labels[1:]
]

coords_all = plotting.find_parcellation_cut_coords(labels_img=atlas_img)


# ==========================================================
# 4. Extract DMN
# ==========================================================
dmn_indices = []

for i, label in enumerate(labels):
    if "Default" in label:
        dmn_indices.append(i)

dmn_coords = coords_all[dmn_indices]

print("DMN parcels:", len(dmn_indices))


# ==========================================================
# 5. Dynamic connectivity
# ==========================================================
window_size = 20
step_size = 1

A_all = dynetwork.sliding_window_connectivity(
    img=img,
    labels_img=atlas_img,
    window_size=window_size,
    step_size=step_size,
    t_r=1.0,
    kind="correlation",
    return_list=False
)

A_dmn = A_all[:, dmn_indices][:, :, dmn_indices]

print("DMN FC shape:", A_dmn.shape)


# ==========================================================
# 6. Calculate Cbar(t)
# ==========================================================
cbar_series, clusterings, sparse_networks = extract.compute_weighted_clustering_series(
    A_dmn,
    top_percent=15
)

T = len(cbar_series)
print("Cbar length:", T)


# ==========================================================
# 7. Fixed change points
# ==========================================================
change_points = [57, 115]
print("Fixed CP:", change_points)

# include start and end
boundaries = [0] + change_points + [T]
print("Boundaries:", boundaries)

durations = np.diff(boundaries)
print("Durations:", durations)

# longest duration
longest_id = int(np.argmax(durations))
seg_start = boundaries[longest_id]
seg_end = boundaries[longest_id + 1]   # exclusive
duration = seg_end - seg_start

print("Longest segment:", seg_start, "-", seg_end - 1)
print("Duration:", duration)

# ----------------------------------------------------------
# Representative time point: manually choose t = 60
# ----------------------------------------------------------
rep_t = 60
print("Representative t:", rep_t)

mean_cbar = np.mean(cbar_series[seg_start:seg_end])
print("Mean Cbar:", mean_cbar)


# ==========================================================
# 8. Representative network
# ==========================================================
rep_network = sparse_networks[rep_t].copy()

# remove negative edges for a cleaner display
rep_network[rep_network < 0] = 0

edge_max = np.max(rep_network)
if edge_max == 0:
    edge_max = 1


# ==========================================================
# 9. Figure layout
# ==========================================================
fig = plt.figure(figsize=(12, 4), facecolor="white")

gs = GridSpec(
    1, 2,
    width_ratios=[1.7, 1],
    left=0.07,
    right=0.97,
    bottom=0.18,
    top=0.90,
    wspace=0.25
)


# ==========================================================
# Panel A
# ==========================================================
ax1 = fig.add_subplot(gs[0, 0])

time = np.arange(T)

# Cbar curve
ax1.plot(
    time,
    cbar_series,
    color="#2C7FB8",
    linewidth=1.5
)

# longest duration shading
ax1.axvspan(
    seg_start,
    seg_end,
    color="0.88",
    alpha=0.8
)

# CP dashed lines
for cp in change_points:
    ax1.axvline(
        cp,
        color="0.55",
        linestyle="--",
        linewidth=1
    )

# duration arrow
ymax = ax1.get_ylim()[1]

ax1.annotate(
    "",
    xy=(seg_end, ymax * 0.95),
    xytext=(seg_start, ymax * 0.95),
    arrowprops=dict(
        arrowstyle="<->",
        linewidth=1,
        color="0.35"
    )
)

ax1.text(
    (seg_start + seg_end) / 2,
    ymax * 0.97,
    f"Duration = {duration}",
    ha="center",
    fontsize=9
)

# ----------------------------------------------------------
# Mean horizontal line within the longest duration
# ----------------------------------------------------------
ax1.hlines(
    mean_cbar,
    seg_start,
    seg_end,
    colors="0.25",
    linestyles="-",
    linewidth=1.2
)

# mean label
ax1.text(
    seg_end + 1.5,
    mean_cbar,
    r"$\bar{C}$" + f" = {mean_cbar:.1f}",
    ha="left",
    va="center",
    fontsize=9,
    color="0.2"
)

# interval label
ax1.text(
    0.96,
    0.20,
    f"t = {seg_start}-{seg_end - 1}",
    transform=ax1.transAxes,
    ha="right",
    fontsize=9
)

ax1.set_xlabel("Time index, t")
ax1.set_ylabel(r"Mean clustering coefficient, $\bar{C}(t)$")

ax1.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))

ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)
ax1.grid(False)

ax1.text(
    -0.10,
    1.05,
    "(a)",
    transform=ax1.transAxes,
    fontsize=11,
    fontweight="bold"
)


# ==========================================================
# Panel B
# ==========================================================
ax2 = fig.add_subplot(gs[0, 1])

plotting.plot_connectome(
    rep_network,
    dmn_coords,
    edge_threshold=0,
    node_size=32,
    node_color="#2C7FB8",
    edge_cmap=plt.cm.Greys,
    edge_vmin=0,
    edge_vmax=edge_max,
    edge_kwargs={
        "linewidth": 1.6,
        "alpha": 0.75
    },
    display_mode="z",
    annotate=False,
    colorbar=False,
    axes=ax2
)

# panel label only
ax2.text(
    0.02,
    0.95,
    "(b)",
    transform=ax2.transAxes,
    fontsize=11,
    fontweight="bold"
)


# ==========================================================
# 10. Save
# ==========================================================
fig.savefig(
    "Figure3_fixedCP57_115_longest_DMN_state_revised.pdf",
    bbox_inches="tight",
    facecolor="white"
)

fig.savefig(
    "Figure3_fixedCP57_115_longest_DMN_state_revised.png",
    dpi=300,
    bbox_inches="tight",
    facecolor="white"
)

plt.show()