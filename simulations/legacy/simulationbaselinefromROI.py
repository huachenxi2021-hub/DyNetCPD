import time
import pandas as pd

import simulation_case1
import simulation_case2
import simulation_case3
import simulation_case4
import simulation_case5
import simulation_case6
import simulation_case7
import simulation_case8
import simulation_case9

import simulation_module1
import simulation_module2
import simulation_module3
import simulation_module4
import simulation_module5
import simulation_module6
import simulation_module7
import simulation_module8
import simulation_module9

import simulation_hub1
import simulation_hub2
import simulation_hub3
import simulation_hub4
import simulation_hub5
import simulation_hub6
import simulation_hub7
import simulation_hub8
import simulation_hub9

import measure
import simulation_global_supp
import dynetworkmethod
import extract
import cpdmethod
from methodbaseline import DCD


# 每种模拟情形的重复次数
# 先用 N=2 检查代码；确认后可改成 N=200
N = 200

# 新方法测试的 L 值
L_values = [10,15,20,30]


# DCD 参数配置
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




# 模拟情形与对应模拟函数
simulation_cases = {
    "global1": simulation_case1.simulate_global_change,
    "global2": simulation_case2.simulate_global_change,
    "global3": simulation_case3.simulate_global_change,
    "global4": simulation_case4.simulate_global_change,
    "global5": simulation_case5.simulate_global_change,
    "global6": simulation_case6.simulate_global_change,
    "global7": simulation_case7.simulate_global_change,
    "global8": simulation_case8.simulate_global_change,
    "global9": simulation_case9.simulate_global_change,

    "module1": simulation_module1.simulate_module_specific_change,
    "module2": simulation_module2.simulate_module_specific_change,
    "module3": simulation_module3.simulate_module_specific_change,
    "module4": simulation_module4.simulate_module_specific_change,
    "module5": simulation_module5.simulate_module_specific_change,
    "module6": simulation_module6.simulate_module_specific_change,
    "module7": simulation_module7.simulate_module_specific_change,
    "module8": simulation_module8.simulate_module_specific_change,
    "module9": simulation_module9.simulate_module_specific_change,

    "hub1": simulation_hub1.simulate_hub_specific_change,
    "hub2": simulation_hub2.simulate_hub_specific_change,
    "hub3": simulation_hub3.simulate_hub_specific_change,
    "hub4": simulation_hub4.simulate_hub_specific_change,
    "hub5": simulation_hub5.simulate_hub_specific_change,
    "hub6": simulation_hub6.simulate_hub_specific_change,
    "hub7": simulation_hub7.simulate_hub_specific_change,
    "hub8": simulation_hub8.simulate_hub_specific_change,
    "hub9": simulation_hub9.simulate_hub_specific_change,
}


output_file = "simulation_results261111.xlsx"

# 收集两个工作表的数据
interval_rows = []
performance_rows = []


def add_result_rows(
    simulation_name,
    method_name,
    configuration,
    L,
    average_time,
    global_result,
    local_result
):
    """把一次方法配置的结果拆成区间率和性能指标两类表格行。"""

    # 性能指标：每个指标单独占一列
    metrics = global_result["metrics"]

    performance_rows.append({
        "Simulation": simulation_name,
        "Method": method_name,
        "Configuration": configuration,
        "L": L,
        "Replicates": N,
        "Runtime (s)": average_time,
        "Accuracy": metrics["Accuracy"],
        "Sensitivity": metrics["Sensitivity"],
        "Precision": metrics["Precision"],
        "G-mean": metrics["G_mean"],
        "F1 score": metrics["F1_score"],
    })

    # 变化点窗口：输出 TPR
    for index, item in enumerate(local_result["cp_windows"], start=1):
        start_point, end_point = item["window"]

        interval_rows.append({
            "Simulation": simulation_name,
            "Method": method_name,
            "Configuration": configuration,
            "L": L,
            "Interval": f"{start_point}-{end_point}",
            "CP": f"τ{index}",
            "Rate type": "TPR",
            "Rate": item["TPR"],
            "Replicates": N,
        })

    # 非变化点区间：输出 FPR
    for item in local_result["outside_segments"]:
        start_point, end_point = item["range"]

        interval_rows.append({
            "Simulation": simulation_name,
            "Method": method_name,
            "Configuration": configuration,
            "L": L,
            "Interval": f"{start_point}-{end_point}",
            "CP": "–",
            "Rate type": "FPR",
            "Rate": item["FPR"],
            "Replicates": N,
        })


def run_experiment(case_name, simulate_func):
    # 保存每组 DCD 参数的变化点和运行时间
    cps_dcd = {
        config_name: []
        for config_name in dcd_configs
    }
    time_dcd = {
        config_name: 0.0
        for config_name in dcd_configs
    }

    # 保存新方法在不同 L 下的变化点和运行时间
    cps_by_L = {
        L: []
        for L in L_values
    }
    time_by_L = {
        L: 0.0
        for L in L_values
    }

    for seed in range(N):
        # 生成模拟网络数据
        dataA, _, _ = simulate_func(seed=seed)

        # 转换成 ROI 数据
        # 当前重复下，所有方法共用这份 ROI 数据
        data_roi = simulation_global_supp.network_to_roi(
            networks=dataA,
            noise_std=0.1,
            seed=43
        )

        # -------------------------
        # DCD：测试不同参数配置
        # -------------------------
        for config_name, params in dcd_configs.items():
            start = time.time()

            dcd = DCD(**params)
            result_dcd = dcd.fit(data_roi)

            cps_dcd[config_name].append(result_dcd.change_points)
            time_dcd[config_name] += time.time() - start

        # -------------------------
        # 新方法：测试不同 L
        # -------------------------
        for L in L_values:
            start = time.time()

            Ahat = dynetworkmethod.roi_to_network(data_roi, L)
            shat, _, _ = extract.compute_sbar_series(Ahat)
            cp = cpdmethod.detect_change_points_from_metricbar(shat)

            cps_by_L[L].append(cp)
            time_by_L[L] += time.time() - start

    # -------------------------
    # 评估各组 DCD 配置
    # -------------------------
    for config_name, params in dcd_configs.items():
        global_result = measure.evaluate_cpd_global(
            cps_dcd[config_name],
            180,
            [60, 120]
        )
        local_result = measure.evaluate_cpd_local(
            cps_dcd[config_name],
            180,
            [60, 120]
        )

        add_result_rows(
            simulation_name=case_name,
            method_name="DCD",
            configuration=config_name,
            L=None,
            average_time=time_dcd[config_name] / N,
            global_result=global_result,
            local_result=local_result
        )

    # -------------------------
    # 评估新方法的不同 L
    # -------------------------
    for L in L_values:
        total_time_points = 180 - L
        true_change_points = [60 - L, 120 - L]

        global_result = measure.evaluate_cpd_global(
            cps_by_L[L],
            total_time_points,
            true_change_points
        )
        local_result = measure.evaluate_cpd_local(
            cps_by_L[L],
            total_time_points,
            true_change_points
        )

        add_result_rows(
            simulation_name=case_name,
            method_name="roi_to_network",
            configuration=f"L={L}",
            L=L,
            average_time=time_by_L[L] / N,
            global_result=global_result,
            local_result=local_result
        )


# 运行全部模拟情形
for case_name, simulate_func in simulation_cases.items():
    print(f"Running {case_name} ...")
    run_experiment(case_name, simulate_func)


# 写入 Excel：只输出两类表格
interval_df = pd.DataFrame(interval_rows)
performance_df = pd.DataFrame(performance_rows)

with pd.ExcelWriter(output_file) as writer:
    interval_df.to_excel(
        writer,
        sheet_name="Interval rates",
        index=False
    )
    performance_df.to_excel(
        writer,
        sheet_name="Performance",
        index=False
    )

print(f"Results saved to {output_file}")