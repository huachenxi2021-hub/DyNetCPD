import numpy as np
import ruptures as rpt
import simulation_case2
import extract
import cpdmethod
import measure
import time
import simulation_global_supp


A,_,_=simulation_case2.simulate_global_change(seed=42)
data_roi=simulation_global_supp.network_to_roi(networks=A,noise_std=0.1,seed=43)

print(data_roi.shape)

import numpy as np
import matplotlib.pyplot as plt

# data_roi.shape = (180, 100)

import matplotlib.pyplot as plt

time_points = [0,29,59,89,119,149,179]

fig, axes = plt.subplots(
    1, 
    len(time_points), 
    figsize=(15, 3)
)

for ax, t in zip(axes, time_points):

    img = data_roi[t].reshape(10, 10)

    im = ax.imshow(
        img,
        cmap='gray',
        aspect='equal'
    )

    ax.set_title(f"s={t+1}")
    ax.axis('off')



plt.tight_layout()
plt.show()


import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams


# ---------------------------
# Thesis style settings
# ---------------------------
rcParams["font.family"] = "Arial"   # 可替换成你的 thesis font
rcParams["font.size"] = 9


def plot_roi_sequence_thesis(
        data_roi,
        time_points,
        save_pdf=None,
        save_png=None
):
    """
    Plot ROI activity snapshots in thesis style.

    Parameters
    ----------
    data_roi : ndarray
        Shape (T, N)

    time_points : list
        Time indices (0-based)

    save_pdf : str
        pdf path

    save_png : str
        png path
    """

    n_panels = len(time_points)

    fig, axes = plt.subplots(
        1,
        n_panels,
        figsize=(12, 2.2),
        constrained_layout=True
    )

    if n_panels == 1:
        axes = [axes]


    panel_labels = [
        f"({chr(97+i)})"
        for i in range(n_panels)
    ]


    # fixed colour scale
    vmin = np.min(data_roi)
    vmax = np.max(data_roi)


    for ax, t, label in zip(
            axes,
            time_points,
            panel_labels
    ):

        img = data_roi[t].reshape(
            int(np.sqrt(data_roi.shape[1])),
            int(np.sqrt(data_roi.shape[1]))
        )


        ax.imshow(
            img,
            cmap="gray",
            aspect="equal",
            vmin=vmin,
            vmax=vmax
        )


        # panel label
        ax.text(
            -0.05,
            1.05,
            label,
            transform=ax.transAxes,
            fontsize=11,
            fontweight="bold",
            va="bottom"
        )


        # subtitle
        ax.set_title(
            f"Time = {t+1}",
            fontsize=10,
            pad=6
        )


        ax.axis("off")


    if save_pdf:
        plt.savefig(
            save_pdf,
            format="pdf",
            bbox_inches="tight"
        )


    if save_png:
        plt.savefig(
            save_png,
            dpi=300,
            bbox_inches="tight"
        )


    plt.show()

time_points = [
    0,
    29,
    59,
    89,
    119,
    149,
    179
]


plot_roi_sequence_thesis(
    data_roi,
    time_points,
    save_pdf="ROI_sequence.pdf",
    save_png="ROI_sequence.png"
)