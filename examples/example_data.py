import nibabel as nib
from nilearn import plotting
from nilearn.image import index_img

img = nib.load(r"sub-10159-rest-mini152.nii")

print(img.shape)

img3d_0= index_img(img, 0)  # 取第一个时间点
img3d_100= index_img(img, 0)
img3d_200= index_img(img, 0)

plotting.view_img(img3d_0)
plotting.view_img(img3d_100)
plotting.view_img(img3d_200)


plotting.plot_epi(
    img3d_0,
    cut_coords=(-1, -23, 17)
)

plotting.show()

plotting.plot_epi(
    img3d_100,
    cut_coords=(-1, -23, 17)
)

plotting.show()


import matplotlib.pyplot as plt
from nilearn import plotting

fig, axes = plt.subplots(1, 3, figsize=(12,4))

plotting.plot_epi(
    img3d_0,
    cut_coords=(-1, -23, 17),
    axes=axes[0],
    title="Time 0"
)

plotting.plot_epi(
    img3d_100,
    cut_coords=(-1, -23, 17),
    axes=axes[1],
    title="Time 100"
)

plotting.plot_epi(
    img3d_200,
    cut_coords=(-1, -23, 17),
    axes=axes[2],
    title="Time 200"
)

plt.tight_layout()
plt.show()