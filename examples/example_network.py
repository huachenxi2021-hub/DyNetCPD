from nilearn import datasets, connectome
from nilearn.maskers import NiftiLabelsMasker
import nibabel as nib
import numpy as np

# 1. atlas
atlas = datasets.fetch_atlas_schaefer_2018(n_rois=100)
atlas_img = atlas.maps
# 2. 读取fMRI数据
img = nib.load(r"sub-10159-rest-mini152.nii")

# 3. 提取ROI时间序列
masker = NiftiLabelsMasker(
    labels_img=atlas_img,
    standardize="zscore_sample",
    detrend=True,
    t_r=1.0 #每1秒取一次样
)

time_series = masker.fit_transform(img)

print("Time series shape:", time_series.shape)
# (timepoints, n_regions)

# 4. 计算functional connectivity
correlation_measure = connectome.ConnectivityMeasure(kind='correlation')
connectivity_matrix = correlation_measure.fit_transform([time_series])[0]

print("Connectivity matrix shape:", connectivity_matrix.shape)
# (n_regions, n_regions)


from nilearn import plotting

coords = plotting.find_parcellation_cut_coords(labels_img=atlas_img)

plotting.plot_connectome(
    connectivity_matrix,
    coords,
    edge_threshold="95%",
    title="Brain Network"
)
plotting.show()



##############################sliding window###########
img = nib.load(r"D:\Net_Code\DS000030\sub-10159_task-rest_bold_space-MNI152NLin2009cAsym_preproc.nii\vol0000_trans_merged.nii")
from nilearn import datasets
import nibabel as nib
import dynetwork

# 1. atlas
atlas = datasets.fetch_atlas_schaefer_2018(n_rois=100)
atlas_img = atlas.maps



# 3. dynamic functional connectivity
A = dynetwork.sliding_window_connectivity(
    img=img,
    labels_img=atlas_img,
    window_size=20,
    step_size=1,
    t_r=1.0,
    kind="correlation",
    return_list=False
)

print(A.shape)
# (T, 100, 100)

