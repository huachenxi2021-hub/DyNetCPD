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


def simulate_hub_specific_change(seed, N=50, T=200, noise_std=0.5,hub0=0.7,hub1=0.6,hub2 = 0.7):
    """
    Simulate dynamic network with two hub-specific change points.
    Only a small set of hub nodes are perturbed.

    cp1 后：hub 节点连接强度下降
    cp2 后：hub 节点发生 rewiring，连接模式改变

    """
    M=np.ceil(N/10)
    rng = np.random.default_rng(seed)

    # -------- Step 1: module assignment g(i) --------
    labels = np.repeat(np.arange(M), N // M)
    if len(labels) < N:
        labels = np.concatenate([labels, rng.integers(0, M, N - len(labels))])

    # -------- Step 2: baseline parameters --------
    a, b = 0.5, 0.2

    # hub 节点数量
    num_hubs = max(1, int(0.04 * N))+1

    # 选取 hub 节点
    hub_nodes = rng.choice(N, size=num_hubs, replace=False)

    # baseline 下 hub 节点连接更强

    # cp1 后 hub strength reduction

    

    non_hub_nodes = np.setdiff1d(np.arange(N), hub_nodes)
    
    # -------- Step 3: change points --------
    cp1 = T // 2
    change_points = [cp1]

    # -------- Step 4: generate dynamic networks --------
    networks = []

    for t in range(T):

        Theta = build_template(N, labels, a, b)

        # baseline: hub 节点整体连接更强
        for h in hub_nodes:
            for j in range(N):
                if h != j:
                    Theta[h, j] = hub0
                    Theta[j, h] = hub0

        # cp1 后：hub 节点连接强度下降
        if cp1 <= t:
            for h in hub_nodes:
                for j in range(N):
                    if h != j:
                        Theta[h, j] = hub1
                        Theta[j, h] = hub1


        # symmetric noise
        noise = rng.normal(0, noise_std, size=(N, N))
        noise = (noise + noise.T) / 2

        A = Theta + noise
        A = np.clip(A, 0, None)
        np.fill_diagonal(A, 0)

        networks.append(A)

    return networks, hub_nodes, change_points