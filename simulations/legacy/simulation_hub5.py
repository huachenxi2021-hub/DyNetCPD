import numpy as np

def build_template(N, labels, a, b):
    """
    Build block-structured template matrix Θ
    """
    Theta = np.zeros((N, N))
    for i in range(N):
        for j in range(N):
            if i == j:
                continue
            elif labels[i] == labels[j]:
                Theta[i, j] = a
            else:
                Theta[i, j] = b
    return Theta


def simulate_hub_specific_change(seed, N=100, T=180, M=10, noise_std=0.5):
    """
    Simulate dynamic network with two hub-specific change points.
    Only a small set of hub nodes are perturbed.

    cp1 后：hub 节点连接强度下降
    cp2 后：hub 节点发生 rewiring，连接模式改变
    """

    rng = np.random.default_rng(seed)

    # -------- Step 1: module assignment g(i) --------
    labels = np.repeat(np.arange(M), N // M)
    if len(labels) < N:
        labels = np.concatenate([labels, rng.integers(0, M, N - len(labels))])

    # -------- Step 2: baseline parameters --------
    a, b = 0.5, 0.2

    # hub 节点数量
    num_hubs = max(1, int(0.05 * N))

    # 选取 hub 节点
    hub_nodes = rng.choice(N, size=num_hubs, replace=False)

    # baseline 下 hub 节点连接更强
    hub_boost = 0.4

    # cp1 后 hub strength reduction
    hub_reduced_weight = 0.2

    # cp2 后 rewiring 到新的目标节点
    rewiring_weight = 0.9
    num_rewire_targets = max(3, N // 5)

    non_hub_nodes = np.setdiff1d(np.arange(N), hub_nodes)
    rewire_targets = rng.choice(non_hub_nodes, size=num_rewire_targets, replace=False)

    # -------- Step 3: change points --------
    cp1 = T // 3
    cp2 = 2 * T // 3
    change_points = [cp1, cp2]

    # -------- Step 4: generate dynamic networks --------
    networks = []

    for t in range(T):

        Theta = build_template(N, labels, a, b)

        # baseline: hub 节点整体连接更强
        for h in hub_nodes:
            for j in range(N):
                if h != j:
                    Theta[h, j] += hub_boost
                    Theta[j, h] += hub_boost

        # cp1 后：hub 节点连接强度下降
        if cp1 <= t:
            for h in hub_nodes:
                for j in range(N):
                    if h != j:
                        Theta[h, j] = hub_reduced_weight
                        Theta[j, h] = hub_reduced_weight

        # cp2 后：hub rewiring
        if t >= cp2:
            for h in hub_nodes:
                for j in range(N):
                    if h != j:
                        Theta[h, j] = hub_reduced_weight
                        Theta[j, h] = hub_reduced_weight

                # hub 与新的目标节点连接增强
                for j in rewire_targets:
                    if h != j:
                        Theta[h, j] = rewiring_weight
                        Theta[j, h] = rewiring_weight

        # symmetric noise
        noise = rng.normal(0, noise_std, size=(N, N))
        noise = (noise + noise.T) / 2

        A = Theta + noise
        A = np.clip(A, 0, None)
        np.fill_diagonal(A, 0)

        networks.append(A)

    return networks, hub_nodes, change_points