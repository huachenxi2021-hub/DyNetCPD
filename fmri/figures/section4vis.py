# ==========================================================
# Sub-10159 fMRI temporal evolution figure
# Thesis / NeuroImage style
# ==========================================================


import nibabel as nib
import matplotlib.pyplot as plt

from nilearn import plotting
from nilearn.image import index_img

from matplotlib.patches import FancyArrowPatch
from matplotlib.gridspec import GridSpec



# ==========================================================
# 1. Figure style settings
# ==========================================================

plt.rcParams.update({

    # Thesis font
    "font.family": "Times New Roman",

    # Base font size
    "font.size": 9,

    # Axis / title
    "axes.titlesize": 10,

    # Tick labels
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,

    # Legend
    "legend.fontsize": 9,

    # Export vector text
    "pdf.fonttype": 42,
    "ps.fonttype": 42,

    "savefig.dpi": 300
})



# ==========================================================
# 2. Load fMRI data
# ==========================================================

nii_path = (
    r"E:\ds000030\rest_preproc_nii\sub-10159"
    r"\sub-10159_task-rest_bold_space-MNI152NLin2009cAsym_preproc.nii"
)


img = nib.load(nii_path)


print("fMRI shape:")
print(img.shape)


# Expected:
# (65,77,49,152)



# ==========================================================
# 3. Select four time points
# ==========================================================

time_points = [
    0,
    49,
    99,
    149
]


panel_labels = [
    "(a)",
    "(b)",
    "(c)",
    "(d)"
]



# Fixed MNI coordinates
# Keep identical across panels

cut_coords = (
    0,
    -20,
    10
)



# ==========================================================
# 4. Create figure
# ==========================================================

fig = plt.figure(
    figsize=(10,3.5),
    facecolor="white"
)



gs = GridSpec(
    1,
    4,
    figure=fig,

    left=0.03,
    right=0.98,
    bottom=0.15,
    top=0.75,

    wspace=0.05
)



axes = []



# ==========================================================
# 5. Plot four fMRI volumes
# ==========================================================


for i, t in enumerate(time_points):

    ax = fig.add_subplot(
        gs[0,i]
    )

    axes.append(ax)


    # extract 3D volume
    vol = index_img(
        img,
        t
    )


    # Plot EPI volume
    plotting.plot_epi(

        vol,

        display_mode="ortho",

        cut_coords=cut_coords,

        axes=ax,

        black_bg=True,

        cmap="gray",

        draw_cross=False,

        annotate=False,

        colorbar=False

    )


    # --------------------------
    # panel label
    # --------------------------

    ax.text(

        0.03,
        0.95,

        panel_labels[i],

        transform=ax.transAxes,

        fontsize=11,

        fontweight="bold",

        color="white",

        ha="left",

        va="top"

    )


    # --------------------------
    # TR title
    # --------------------------

    ax.set_title(

        f"s = {t+1}",

        fontsize=10,

        pad=8,

        color="black"

    )



# ==========================================================
# 6. Add global title
# ==========================================================


#fig.suptitle(

#    "Temporal evolution of preprocessed resting-state fMRI\n"
#    "Subject sub-10159",

#    fontsize=10,

 #   y=0.92

#)



# ==========================================================
# 7. Add time axis arrow
# ==========================================================


arrow = FancyArrowPatch(

    (0.18,0.82),

    (0.83,0.82),

    transform=fig.transFigure,

    arrowstyle="->",

    linewidth=1,

    color="0.35"

)


fig.add_artist(
    arrow
)



fig.text(

    0.505,

    0.84,

    "Time (s)",

    ha="center",

    fontsize=10,

    color="0.25"

)



# ==========================================================
# 8. Save figures
# ==========================================================


output_name = (
    "sub10159_fMRI_temporal_evolution_thesis"
)







plt.show()






######################################
# ==========================================================
# Figure 2
# Dynamic DMN network evolution
# Thesis style
# ==========================================================


import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt

from nilearn import datasets
from nilearn.maskers import NiftiLabelsMasker
from nilearn import connectome
from nilearn import plotting

import networkx as nx



# ==========================================================
# 1. Thesis style
# ==========================================================

plt.rcParams.update({

    "font.family": "Times New Roman",

    "font.size": 9,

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
# 3. Schaefer 100 atlas
# ==========================================================

atlas = datasets.fetch_atlas_schaefer_2018(
    n_rois=100
)


atlas_img = atlas.maps


# remove background label
labels = [

    x.decode()
    if isinstance(x, bytes)
    else x

    for x in atlas.labels[1:]

]



