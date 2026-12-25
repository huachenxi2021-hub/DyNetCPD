# ==========================================================
# Figure 2
# Temporal evolution of dynamic DMN connectivity
# Final thesis version
# ==========================================================


import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt

from nilearn import datasets
from nilearn import connectome
from nilearn import plotting
from nilearn.maskers import NiftiLabelsMasker



# ==========================================================
# 1. Figure style
# ==========================================================

plt.rcParams.update({

    "font.family": "Times New Roman",

    "font.size": 9,

    "axes.titlesize": 10,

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


print(
    "fMRI shape:",
    img.shape
)



# ==========================================================
# 3. Schaefer atlas
# ==========================================================

atlas = datasets.fetch_atlas_schaefer_2018(
    n_rois=100
)


atlas_img = atlas.maps



labels = [

    x.decode()
    if isinstance(x, bytes)
    else x

    for x in atlas.labels[1:]

]



coords_all = plotting.find_parcellation_cut_coords(
    labels_img=atlas_img
)



# ==========================================================
# 4. Extract DMN parcels
# ==========================================================

dmn_indices = []


for i,label in enumerate(labels):

    if "Default" in label:

        dmn_indices.append(i)



dmn_coords = coords_all[dmn_indices]


print(
    "DMN parcels:",
    len(dmn_indices)
)



# ==========================================================
# 5. Extract ROI time series
# ==========================================================

masker = NiftiLabelsMasker(

    labels_img=atlas_img,

    standardize="zscore_sample",

    detrend=True,

    t_r=1.0

)


ts_all = masker.fit_transform(img)


dmn_ts = ts_all[:,dmn_indices]


print(
    "DMN time series:",
    dmn_ts.shape
)



# ==========================================================
# 6. Sliding window FC
# ==========================================================

window_size = 20

step_size = 1



corr = connectome.ConnectivityMeasure(
    kind="correlation"
)



dynamic_fc = []

window_start = []


for start in range(

    0,

    dmn_ts.shape[0]-window_size+1,

    step_size

):

    window_ts = dmn_ts[
        start:start+window_size,
        :
    ]


    fc = corr.fit_transform(
        [window_ts]
    )[0]


    dynamic_fc.append(fc)

    window_start.append(start)



dynamic_fc = np.array(dynamic_fc)

window_start = np.array(window_start)



print(
    "Dynamic FC:",
    dynamic_fc.shape
)



# ==========================================================
# 7. Select four temporal points
# ==========================================================

selected = np.array([

    0,
    49,
    99,
    129

])


# Labels shown in figure

display_times = [

    1,
    50,
    100,
    130

]



# ==========================================================
# 8. Threshold FC and keep connection strength
# ==========================================================

fc_selected = []


for idx in selected:


    fc = dynamic_fc[idx].copy()



    # keep positive connectivity only
    fc[fc < 0] = 0



    # strongest 15% edges

    values = np.abs(

        fc[
            np.triu_indices(
                fc.shape[0],
                k=1
            )
        ]

    )


    threshold = np.percentile(

        values,

        85

    )


    fc[
        fc < threshold
    ] = 0



    np.fill_diagonal(

        fc,

        0

    )


    fc_selected.append(fc)



# ==========================================================
# 9. Create figure
# ==========================================================

fig = plt.figure(

    figsize=(12,3.6),

    facecolor="white"

)



panel_labels = [

    "(a)",
    "(b)",
    "(c)",
    "(d)"

]


left_positions = [

    0.03,
    0.27,
    0.51,
    0.75

]



for i,idx in enumerate(selected):


    ax = fig.add_axes(

        [

            left_positions[i],

            0.12,

            0.20,

            0.70

        ]

    )


    plotting.plot_connectome(

        fc_selected[i],

        dmn_coords,


        edge_threshold=0,


        node_size=28,


        node_color="#2C7FB8",


        # strength-dependent edge colour

        edge_cmap=plt.cm.Greys,


        edge_vmin=0,

        edge_vmax=1,


        edge_kwargs={

            "linewidth":1.5,

            "alpha":0.75

        },


        display_mode="z",


        annotate=False,


        colorbar=False,


        axes=ax

    )



    # -----------------------------
    # panel label
    # -----------------------------

    ax.text(

        0.02,

        0.90,

        panel_labels[i],

        transform=ax.transAxes,

        fontsize=11,

        fontweight="bold",

        ha="left",

        va="top"

    )



    # -----------------------------
    # time label
    # -----------------------------

    ax.text(

        0.20,

        0.93,

        f"t = {display_times[i]}",

        transform=ax.transAxes,

        fontsize=10,

        ha="center",

        va="bottom"

    )



# ==========================================================
# 10. Time arrow
# ==========================================================

ax_arrow = fig.add_axes(

    [0,0,1,1],

    frameon=False

)

ax_arrow.axis("off")



ax_arrow.annotate(

    "",

    xy=(0.92,0.91),

    xytext=(0.08,0.91),

    xycoords="figure fraction",

    arrowprops={

        "arrowstyle":"->",

        "linewidth":1,

        "color":"0.4"

    }

)



fig.text(

    0.50,

    0.94,

    "Time",

    ha="center",

    fontsize=10

)



# ==========================================================
# 11. Save
# ==========================================================


fig.savefig(

    "Figure2_DMN_temporal_dynamic_connectivity_final.pdf",

    bbox_inches="tight",

    facecolor="white"

)



fig.savefig(

    "Figure2_DMN_temporal_dynamic_connectivity_final.png",

    dpi=300,

    bbox_inches="tight",

    facecolor="white"

)



plt.show()