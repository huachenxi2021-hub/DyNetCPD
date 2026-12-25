import numpy as np
import ruptures as rpt
import polishedsimulation_module
import extract
import cpdmethod
import measure
import time
import pandas as pd 





def get_rates(window_result):
    tpr1 = [w["TPR"] for w in window_result["cp_windows"]][0]
    fpr1, fpr2 = [s["FPR"] for s in window_result["outside_segments"]]
    return [fpr1, tpr1, fpr2]



def get_metrics(overall_result):
    metric_names = ["Accuracy", "Sensitivity","Precision", "G_mean", "F1_score"]
    return [overall_result["metrics"][name] for name in metric_names]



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

    cp_fromsims=[]
    cp_fromsimc=[]
    cp_fromsime=[]

    total_times = 0  # 累计总时间
    total_timec = 0
    total_timee = 0

    for seed in range(200):
         # 开始计时
        
        A,_,_,_=polishedsimulation_module.simulate_module_specific_change(seed,a=0.5,b=0.2,a2=0.54,b2=0.225,a3=0.5,b3=0.2,N=N)
        start = time.time() 
        sbar,_,_=extract.compute_sbar_series(A)
        cp=cpdmethod.detect_change_points_from_metricbar(sbar)
        cp_fromsims.append(cp)
        end = time.time()  # 结束计时
        total_times += (end - start)
        start=time.time()
        cbar,_,_=extract.compute_weighted_clustering_series(A)
        cp=cpdmethod.detect_change_points_from_metricbar(cbar)
        cp_fromsimc.append(cp)
        end=time.time()
        total_timec+=(end-start)
        start=time.time()
        ebar,_=extract.compute_global_efficiency_series(A)
        cp=cpdmethod.detect_change_points_from_metricbar(ebar)
        cp_fromsime.append(cp)
        end=time.time()
        total_timee+=(end-start)
    table_1[("N=",N,"S")]=get_rates(measure.evaluate_cpd_local(cp_fromsims,200,[100]))
    table_1[("N=",N,"C")]=get_rates(measure.evaluate_cpd_local(cp_fromsimc,200,[100]))
    table_1[("N=",N,"e")]=get_rates(measure.evaluate_cpd_local(cp_fromsime,200,[100]))
    table_2[("N=", N, "S")] = [
    total_times / 200,
    *get_metrics(measure.evaluate_cpd_global(cp_fromsims,200,[100])),
     ]

    table_2[("N=", N, "C")] = [
    total_timec / 200,
    *get_metrics(measure.evaluate_cpd_global(cp_fromsimc,200,[100])),
        ]

    table_2[("N=", N, "E")] = [
    total_timee / 200,
    *get_metrics(measure.evaluate_cpd_global(cp_fromsime,200,[100])),
        ]


    
print(table_1)
print(table_2)
with pd.ExcelWriter("261204resultsmodule.xlsx") as writer:
    table_1.to_excel(writer, sheet_name="261127netmoduletable_1")
    table_2.to_excel(writer, sheet_name="261127netmoduletable_2")
