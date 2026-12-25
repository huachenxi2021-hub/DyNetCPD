import numpy as np
import ruptures as rpt
import simulation_hub7
import extract
import cpdmethod
import measure
import time


reptime=200
cp_fromsim=[]

total_time = 0  # 累计总时间

for seed in range(reptime):
    start = time.time()  # 开始计时
    
    A,_,_=simulation_hub7.simulate_hub_specific_change(seed)
    sbar,_,_=extract.compute_sbar_series(A)
    cp=cpdmethod.detect_change_points_from_metricbar(sbar)
    cp_fromsim.append(cp)
    
    end = time.time()  # 结束计时
    total_time += (end - start)

avg_time = total_time / reptime
print("平均运行时间:s", avg_time)

print("s",measure.evaluate_cpd_global(cp_fromsim,180,[60,120]))
print("s",measure.evaluate_cpd_local(cp_fromsim,180,[60,120]))





cp_fromsim=[]

total_time = 0  # 累计总时间

for seed in range(reptime):
    start = time.time()  # 开始计时
    
    A,_,_=simulation_hub7.simulate_hub_specific_change(seed)
    sbar,_,_=extract.compute_sbar_series(A)
    ebar,_=extract.compute_global_efficiency_series(A)
    cp=cpdmethod.detect_change_points_from_metricbar(ebar)
    cp_fromsim.append(cp)
    
    end = time.time()  # 结束计时
    total_time += (end - start)

avg_time = total_time / reptime
print("平均运行时间:e", avg_time)

print("e",measure.evaluate_cpd_global(cp_fromsim,180,[60,120]))
print("e",measure.evaluate_cpd_local(cp_fromsim,180,[60,120]))





cp_fromsim=[]

total_time = 0  # 累计总时间

for seed in range(reptime):
    start = time.time()  # 开始计时
    
    A,_,_=simulation_hub7.simulate_hub_specific_change(seed)
    sbar,_,_=extract.compute_sbar_series(A)
    cbar,_,_=extract.compute_weighted_clustering_series(A)
    cp=cpdmethod.detect_change_points_from_metricbar(cbar)
    cp_fromsim.append(cp)
    
    end = time.time()  # 结束计时
    total_time += (end - start)

avg_time = total_time / reptime
print("平均运行时间:c", avg_time)

print("c",measure.evaluate_cpd_global(cp_fromsim,180,[60,120]))
print("c",measure.evaluate_cpd_local(cp_fromsim,180,[60,120]))




    