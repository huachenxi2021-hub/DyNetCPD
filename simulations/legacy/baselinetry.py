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
L=10
cp_fromsim1=[]
cp_fromsim2=[]

for seed in range(200):
    A,_,_=simulation_case1.simulate_global_change(seed=seed)
    data_roi=simulation_global_supp.network_to_roi(networks=A,noise_std=0.1,seed=43)
    At=dynetworkmethod.roi_to_network(data_roi,L)
    sbar,_,_=extract.compute_sbar_series(At)
    cp=cpdmethod.detect_change_points_from_metricbar(sbar)
    cp_fromsim1.append([x + L for x in cp])

    dcd = DCD(
        alpha=0.3,
        beta=0.2,
        eta=0.2,
        min_size=10
    )

    result_dcr = dcd.fit(data_roi)
    cp=result_dcr.change_points
    cp_fromsim2.append(cp)
    

print("dynet",measure.evaluate_cpd_global(cp_fromsim1,180,[60,120]))
print("dynet",measure.evaluate_cpd_local(cp_fromsim1,180,[60,120]))

print("dcd",measure.evaluate_cpd_global(cp_fromsim2,180,[60,120]))
print("dcd",measure.evaluate_cpd_local(cp_fromsim2,180,[60,120]))