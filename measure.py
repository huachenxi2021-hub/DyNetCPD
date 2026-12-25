from math import sqrt

def safe_div(a, b):
    return a / b if b != 0 else 0.0

def evaluate_cpd_global(results_list, T, true_cps, tol=5, one_indexed=True):
    """
    Parameters
    ----------
    results_list : list[list[int]]
        N次 change point detection 的结果
    T : int
        原始序列长度
    true_cps : list[int]
        真实变点位置，例如 [a, b, c]
    tol : int
        容忍半径，默认5，对应窗口 [tau-5, tau+5]
    one_indexed : bool
        True表示时间点为1,...,T；False表示0,...,T-1

    Returns
    -------
    dict
        {
            "per_run_counts": [...],   # 每次run的 TP/FP/TN/FN
            "total_counts": {...},     # N次累计后的 TP/FP/TN/FN
            "metrics": {...}           # 用累计结果算出的各项指标
        }
    """
    if T <= 0:
        raise ValueError("T must be positive.")

    # 时间点全集
    if one_indexed:
        valid_points = set(range(1, T + 1))
    else:
        valid_points = set(range(T))

    # 真实变点去重、过滤
    true_cps = sorted(set(int(x) for x in true_cps if int(x) in valid_points))

    # 构造所有真实变点容忍窗口的并集
    positive_region = set()
    for tau in true_cps:
        left = tau - tol
        right = tau + tol
        for t in range(left, right + 1):
            if t in valid_points:
                positive_region.add(t)

    negative_region = valid_points - positive_region

    per_run_counts = []

    total_TP = 0
    total_FP = 0
    total_TN = 0
    total_FN = 0

    for i, detected_cps in enumerate(results_list):
        detected_set = set(int(x) for x in detected_cps if int(x) in valid_points)

        # TP: 对每个真实变点，看其窗口内是否至少有一个检测点
        TP = 0
        for tau in true_cps:
            if any((tau - tol) <= d <= (tau + tol) for d in detected_set):
                TP += 1

        # FN: 没有被成功检测到的真实变点数
        FN = len(true_cps) - TP

        # FP: 检测出的点中，不在任何真实变点窗口内的
        FP = sum(1 for d in detected_set if d not in positive_region)

        # TN: 负类区域内，没有被检测成变点的时间点数
        TN = len(negative_region - detected_set)

        per_run_counts.append({
            "run_id": i,
            "TP": TP,
            "FP": FP,
            "TN": TN,
            "FN": FN
        })

        total_TP += TP
        total_FP += FP
        total_TN += TN
        total_FN += FN



    # 用累计后的 TP/FP/TN/FN 计算指标
    TPR = safe_div(total_TP, total_TP + total_FN)
    FPR = safe_div(total_FP, total_FP + total_TN)
    Accuracy = safe_div(total_TP + total_TN,
                        total_TP + total_TN + total_FP + total_FN)
    Sensitivity = TPR
    Precision = safe_div(total_TP, total_TP + total_FP)
    Specificity = safe_div(total_TN, total_TN + total_FP)
    G_mean = sqrt(Sensitivity * Specificity)
    F1_score = safe_div(2 * Precision * Sensitivity, Precision + Sensitivity)

    return {
        "total_counts": {
            "TP": total_TP,
            "FP": total_FP,
            "TN": total_TN,
            "FN": total_FN
        },
        "metrics": {
            "TPR": TPR,
            "FPR": FPR,
            "Accuracy": Accuracy,
            "Sensitivity": Sensitivity,
            "Precision": Precision,
            "G_mean": G_mean,
            "F1_score": F1_score
        }
    }




def evaluate_cpd_local(results_list, T, true_cps, tol=5, one_indexed=True):
    """
    评估：
    1) 每个真实变点窗口 [tau-tol, tau+tol] 的 TPR
       = 命中该窗口的 run 数 / 总 run 数
    2) 每个窗口外分段的 FPR
       = 该分段内检测点总数 / (该分段长度 * 总 run 数)

    Parameters
    ----------
    results_list : list[list[int]]
        多次 change point detection 的结果
    T : int
        原始序列长度
    true_cps : list[int]
        真实变点位置，例如 [a, b, c]
    tol : int
        容忍半径，默认5
    one_indexed : bool
        True表示时间点为1,...,T；False表示0,...,T-1

    Returns
    -------
    dict
        {
            "cp_windows": [
                {
                    "cp": tau,
                    "window": (l, r),
                    "hit_runs": x,
                    "total_runs": N,
                    "TPR": ...
                },
                ...
            ],
            "outside_segments": [
                {
                    "segment_id": 0,
                    "range": (l, r),
                    "length": seg_len,
                    "detections": total_det_in_seg,
                    "total_runs": N,
                    "FPR": ...
                },
                ...
            ]
        }
    """
    if T <= 0:
        raise ValueError("T must be positive.")

    num_runs = len(results_list)
    if num_runs == 0:
        raise ValueError("results_list must not be empty.")

    # 时间点全集
    if one_indexed:
        valid_start, valid_end = 1, T
        valid_points = set(range(1, T + 1))
    else:
        valid_start, valid_end = 0, T - 1
        valid_points = set(range(T))

    # 真实变点去重、过滤
    true_cps = sorted(set(int(x) for x in true_cps if int(x) in valid_points))

    # ---- 1) 构造每个真实变点对应的窗口 ----
    cp_windows = []
    raw_windows = []
    for tau in true_cps:
        left = max(valid_start, tau - tol)
        right = min(valid_end, tau + tol)
        raw_windows.append((tau, left, right))

    # ---- 2) 每个窗口单独算 TPR ----
    for tau, left, right in raw_windows:
        hit_runs = 0
        for detected_cps in results_list:
            detected_set = set(int(x) for x in detected_cps if int(x) in valid_points)
            if any(left <= d <= right for d in detected_set):
                hit_runs += 1

        cp_windows.append({
            "cp": tau,
            "window": (left, right),
            "hit_runs": hit_runs,
            "total_runs": num_runs,
            "TPR": hit_runs / num_runs
        })

    # ---- 3) 用所有窗口的并集，构造窗口外分段 ----
    merged_windows = []
    sorted_intervals = sorted((left, right) for _, left, right in raw_windows)

    for left, right in sorted_intervals:
        if not merged_windows:
            merged_windows.append([left, right])
        else:
            prev_left, prev_right = merged_windows[-1]
            if left <= prev_right + 1:
                merged_windows[-1][1] = max(prev_right, right)
            else:
                merged_windows.append([left, right])

    outside_segments = []

    if not merged_windows:
        # 没有真实变点时，整个序列就是一个 outside segment
        merged_outside = [(valid_start, valid_end)]
    else:
        merged_outside = []

        # 开头一段
        if valid_start < merged_windows[0][0]:
            merged_outside.append((valid_start, merged_windows[0][0] - 1))

        # 中间若干段
        for i in range(len(merged_windows) - 1):
            seg_left = merged_windows[i][1] + 1
            seg_right = merged_windows[i + 1][0] - 1
            if seg_left <= seg_right:
                merged_outside.append((seg_left, seg_right))

        # 最后一段
        if merged_windows[-1][1] < valid_end:
            merged_outside.append((merged_windows[-1][1] + 1, valid_end))

    # ---- 4) 每个 outside segment 分别算 FPR ----
    for seg_id, (seg_left, seg_right) in enumerate(merged_outside):
        seg_len = seg_right - seg_left + 1
        total_det_in_seg = 0

        for detected_cps in results_list:
            detected_set = set(int(x) for x in detected_cps if int(x) in valid_points)
            total_det_in_seg += sum(1 for d in detected_set if seg_left <= d <= seg_right)

        fpr = total_det_in_seg / (seg_len * num_runs) if seg_len > 0 else 0.0

        outside_segments.append({
            "segment_id": seg_id,
            "range": (seg_left, seg_right),
            "length": seg_len,
            "detections": total_det_in_seg,
            "total_runs": num_runs,
            "FPR": fpr
        })

    return {
        "cp_windows": cp_windows,
        "outside_segments": outside_segments
    }