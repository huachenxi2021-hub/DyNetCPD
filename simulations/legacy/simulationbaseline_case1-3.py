import numpy as np
import ruptures as rpt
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
import time
import simulation_global_supp
from methodbaseline import DCD
from contextlib import redirect_stdout


N = 200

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
    "hub1":simulation_hub1.simulate_hub_specific_change,
    "hub2":simulation_hub2.simulate_hub_specific_change,
    "hub3":simulation_hub3.simulate_hub_specific_change,
    "hub4":simulation_hub4.simulate_hub_specific_change,
    "hub5":simulation_hub5.simulate_hub_specific_change,
    "hub6":simulation_hub6.simulate_hub_specific_change,
    "hub7":simulation_hub7.simulate_hub_specific_change,
    "hub8":simulation_hub8.simulate_hub_specific_change,
    "hub9":simulation_hub9.simulate_hub_specific_change,

}

output_file = "simulation_results261031.txt"


def run_experiment(case_name, simulate_func):


    cp_fromsim2 = []
    time2 = 0

    for seed in range(N):

        # Generate simulation data
        A, _, _ = simulate_func(seed=seed)

        data_roi = simulation_global_supp.network_to_roi(
            networks=A,
            noise_std=0.1,
            seed=43
        )


        # -------------------------
        # DCD
        # -------------------------
        start = time.time()

        dcd = DCD(
            alpha=0.3,
            beta=0.2,
            eta=0.2,
            min_size=10
        )

        result_dcd = dcd.fit(data_roi)

        end = time.time()
        time2 += end - start

        cp = result_dcd.change_points
        cp_fromsim2.append(cp)

    # -------------------------
    # Evaluation
    # -------------------------

    print("\n" + "=" * 60)
    print(f"Simulation: {case_name} | N = {N}")
    print("=" * 60)


    print("DCD", "time:", time2 / N, "#" * 5)
    print(measure.evaluate_cpd_global(cp_fromsim2, 180, [60, 120]))
    print(measure.evaluate_cpd_local(cp_fromsim2, 180, [60, 120]))


# ====================================
# Run all experiments and save to txt
# ====================================

with open(output_file, "w", encoding="utf-8") as f:

    with redirect_stdout(f):

        print("Monte Carlo Simulation Results")
        print("N =", N)
        print("True change points = [60, 120]")
        print("Total time points = 180")
        print("=" * 60)

        for case_name, simulate_func in simulation_cases.items():

            run_experiment(case_name, simulate_func)

print(f"All results saved to {output_file}")