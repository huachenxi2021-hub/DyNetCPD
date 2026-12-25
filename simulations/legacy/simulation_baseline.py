import numpy as np
import ruptures as rpt
import simulation_case1
import extract
import cpdmethod
import measure
import time
import simulation_global_supp
from methodbaseline import DCD, DCR
import dynetworkmethod 
#DCR(2013) DCD(2015)
N=200
L=10
cps_fromsim1=[]
times=0
cpc_fromsim1=[]
timec=0
cpe_fromsim1=[]
timee=0
cp_fromsim2=[]
time2=0

for seed in range(N):
    A,_,_=simulation_case1.simulate_global_change(seed=seed)
    data_roi=simulation_global_supp.network_to_roi(networks=A,noise_std=0.1,seed=43)
    At=dynetworkmethod.roi_to_network(data_roi,L)
    start=time.time()
    sbar,_,_=extract.compute_sbar_series(At)
    cps=cpdmethod.detect_change_points_from_metricbar(sbar)
    end=time.time()
    times+=(end-start)
    cps_fromsim1.append([x + L for x in cps])

    start=time.time()
    cbar,_,_=extract.compute_weighted_clustering_series(At)
    cpc=cpdmethod.detect_change_points_from_metricbar(cbar)
    end=time.time()
    timec+=(end-start)
    cpc_fromsim1.append([x + L for x in cpc])

    start=time.time()
    ebar,_=extract.compute_global_efficiency_series(At)
    cpe=cpdmethod.detect_change_points_from_metricbar(ebar)
    end=time.time()
    timee+=(end-start)
    cpe_fromsim1.append([x + L for x in cpe])
    
    
    
    start=time.time()
    dcd = DCD(
        alpha=0.3,
        beta=0.2,
        eta=0.2,
        min_size=10
    )

    result_dcd = dcd.fit(data_roi)
    end=time.time()
    time2+=(end-start)
    cp=result_dcd.change_points
    cp_fromsim2.append(cp)
    
print("case1","#"*10)
print("case1sbar","time:",times/N,"#"*5)
print(measure.evaluate_cpd_global(cps_fromsim1,180,[60,120]))
print(measure.evaluate_cpd_local(cps_fromsim1,180,[60,120]))
print("case1cbar","time:",timec/N,"#"*5)
print(measure.evaluate_cpd_global(cpc_fromsim1,180,[60,120]))
print(measure.evaluate_cpd_local(cpc_fromsim1,180,[60,120]))
print("case1ebar","time:",timee/N,"#"*5)
print(measure.evaluate_cpd_global(cpe_fromsim1,180,[60,120]))
print(measure.evaluate_cpd_local(cpe_fromsim1,180,[60,120]))
print("dcd","time:",time2/N,"#"*5)
print(measure.evaluate_cpd_global(cp_fromsim2,180,[60,120]))
print(measure.evaluate_cpd_local(cp_fromsim2,180,[60,120]))