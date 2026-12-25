import numpy as np
import ruptures as rpt
import polishedsimulation_module
import extract
import cpdmethod
import measure
import time
import pandas as pd 
import simulation_global_supp
import dynetworkmethod
from methodbaseline import DCD



def sample_pixels(Y, N_sampling, seed=1):
    """
    从 Y 中随机抽取 N_sampling 个像素（列）。

    Parameters
    ----------
    Y : array-like, shape (T, N)
        时间序列数据。
    N_sampling : int
        要抽取的像素数量。
    seed : int, optional
        随机种子。

    Returns
    -------
    Y_small : ndarray, shape (T, N_sampling)
        抽样后的数据。
    """
    Y = np.asarray(Y)

    if Y.ndim != 2:
        raise ValueError("Y 必须是二维数组，形状为 (T, N)。")

    T, N = Y.shape

    if not isinstance(N_sampling, (int, np.integer)) or N_sampling < 1:
        raise ValueError("N_sampling 必须是正整数。")

    if N_sampling > N:
        raise ValueError(f"N_sampling ({N_sampling}) 不能大于 Y 的列数 ({N})。")

    rng = np.random.default_rng(seed)
    sampled_indices = rng.choice(N, size=N_sampling, replace=False)

    return Y[:, sampled_indices]




def get_rates(window_result):
    tpr1 = [w["TPR"] for w in window_result["cp_windows"]][0]
    fpr1, fpr2= [s["FPR"] for s in window_result["outside_segments"]]
    return [fpr1, tpr1, fpr2]



def get_metrics(overall_result):
    metric_names = ["Accuracy", "Sensitivity", "Precision","G_mean", "F1_score"]
    return [overall_result["metrics"][name] for name in metric_names]


dcd_configs = {
    "DCD_default": {
        "alpha": 0.3,
        "beta": 0.2,
        "eta": 0.2,
        "min_size": 10
    },
    "DCD_alpha_0.2": {
        "alpha": 0.2,
        "beta": 0.2,
        "eta": 0.2,
        "min_size": 10
    },
    "DCD_alpha_0.4": {
        "alpha": 0.4,
        "beta": 0.2,
        "eta": 0.2,
        "min_size": 10
    },
    "DCD_beta_0.1": {
        "alpha": 0.3,
        "beta": 0.1,
        "eta": 0.2,
        "min_size": 10
    },
    "DCD_beta_0.3": {
        "alpha": 0.3,
        "beta": 0.3,
        "eta": 0.2,
        "min_size": 10
    },
    "DCD_eta_0.1": {
        "alpha": 0.3,
        "beta": 0.2,
        "eta": 0.1,
        "min_size": 10
    },
    "DCD_eta_0.3": {
        "alpha": 0.3,
        "beta": 0.2,
        "eta": 0.3,
        "min_size": 10
    },
    "DCD_min_size_5": {
        "alpha": 0.3,
        "beta": 0.2,
        "eta": 0.2,
        "min_size": 5
    },
    "DCD_min_size_15": {
        "alpha": 0.3,
        "beta": 0.2,
        "eta": 0.2,
        "min_size": 15
    },
}




table_1 = pd.DataFrame(index=[
    "Before τ₁: FPR",
    "At τ₁: TPR",
    "After τ₁: FPR",
])

table_2 = pd.DataFrame(index=[
    "Mean runtime (s)",
    "Accuracy",
    "Sensitivity",
    "Precision",
    "G_mean",
    "F1_score"
    
])

for N in [25,50,100]:
    for L in [10,15,20,25,30,35,40,45,50]:

        cp_fromsims=[]
        cp_fromsime=[]

        total_times = 0  # 累计总时间
        total_timee=0

        for seed in range(200):
            # 开始计时
            
            A,_,_,_=polishedsimulation_module.simulate_module_specific_change(seed,a=0.5,b=0.2,a2=0.54,b2=0.225,a3=0.5,b3=0.2,N=N)
            data_roi = simulation_global_supp.network_to_roi(
                networks=A,
                noise_std=0.1,
                seed=seed
            )
            data_roi_sample=sample_pixels(data_roi,N,seed)
            start = time.time() 
            A=dynetworkmethod.roi_to_network(data_roi_sample,L)
            sbar,_,_=extract.compute_sbar_series(A)
            cp=cpdmethod.detect_change_points_from_metricbar(sbar)
            cp_fromsims.append(cp)
            end = time.time()  # 结束计时
            total_times += (end - start)
            start = time.time() 
            A=dynetworkmethod.roi_to_network(data_roi_sample,L)
            ebar,_=extract.compute_global_efficiency_series(A)
            cp=cpdmethod.detect_change_points_from_metricbar(ebar)
            cp_fromsime.append(cp)
            end = time.time()  # 结束计时
            total_timee += (end - start)
        table_1[("N=",N,"L=",L,"S")]=get_rates(measure.evaluate_cpd_local(cp_fromsims,200-L,[100-L]))
        table_2[("N=", N, "L=",L,"S")] = [total_times / 200,*get_metrics(measure.evaluate_cpd_global(cp_fromsims, 200-L, [100-L])),
         ]
        table_1[("N=",N,"L=",L,"E")]=get_rates(measure.evaluate_cpd_local(cp_fromsime,200-L,[100-L]))
        table_2[("N=", N, "L=",L,"E")] = [total_timee / 200,*get_metrics(measure.evaluate_cpd_global(cp_fromsime, 200-L, [100-L])),
            ]
    i=1
    for name, params in dcd_configs.items():
        i=i+1
        cp_fromsimbase=[]
        total_timebase = 0
        for seed in range(200):
            A,_,_,_=polishedsimulation_module.simulate_module_specific_change(seed,a=0.5,b=0.2,a2=0.54,b2=0.225,a3=0.5,b3=0.2,N=N)
            data_roi = simulation_global_supp.network_to_roi(
                networks=A,
                noise_std=0.1,
                seed=seed
            )
            start=time.time()
            data_roi_sample=sample_pixels(data_roi,N,seed)
            dcd = DCD(
                alpha=params["alpha"],
                beta=params["beta"],
                eta=params["eta"],
                min_size=params["min_size"]
            )
            result_dcd = dcd.fit(data_roi_sample)
            cp=result_dcd.change_points
            cp_fromsimbase.append(cp)
            end = time.time()  # 结束计时
            total_timebase += (end - start)
        table_1[("DCD N=",N,i)]=get_rates(measure.evaluate_cpd_local(cp_fromsimbase,200,[100]))
        table_2[("DCD N=",N,i)] = [total_timebase / 200,*get_metrics(measure.evaluate_cpd_global(cp_fromsimbase, 200, [100])),
         ]


print(table_1,table_2)

with pd.ExcelWriter("261204resultsroimodule.xlsx") as writer:
    table_1.to_excel(writer, sheet_name="261127roimoduletable_1")
    table_2.to_excel(writer, sheet_name="261127roimoduletable_2")