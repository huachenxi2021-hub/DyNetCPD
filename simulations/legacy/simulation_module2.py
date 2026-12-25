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



def simulate_module_specific_change(seed, N=100, T=180, M=10, noise_std=0.5):
    """
    Simulate dynamic network with two module-specific change points.
    Only local module-related structure changes.
    """

    rng = np.random.default_rng(seed)

    # -------- Step 1: module assignment g(i) --------
    labels = np.repeat(np.arange(M), N // M)
    if len(labels) < N:
        labels = np.concatenate([labels, rng.integers(0, M, N - len(labels))])

    # -------- Step 2: baseline parameters --------
    a, b = 0.5, 0.2
    a1=0.8
    b2=0.45

    target_module = 0
    target_pair = (1, 2)

    # -------- Step 3: change points --------
    cp1 = T // 3
    cp2 = 2 * T // 3
    change_points = [cp1, cp2]

    # -------- Step 4: generate dynamic networks --------
    networks = []

    for t in range(T):

        Theta = build_template(N, labels, a, b)

        # cp1 后：只改变 module 0 内部连接
        if cp1 <= t :
            for i in range(N):
                for j in range(N):
                    if i != j and labels[i] == target_module and labels[j] == target_module:
                        Theta[i, j] = a1

        # cp2 后：只改变 module 1 和 module 2 之间连接
        elif t >= cp2:
            for i in range(N):
                for j in range(N):
                    if i != j:
                        in_pair = (
                            (labels[i] == target_pair[0] and labels[j] == target_pair[1]) or
                            (labels[i] == target_pair[1] and labels[j] == target_pair[0])
                        )
                        if in_pair:
                            Theta[i, j] = b2

        # symmetric noise
        noise = rng.normal(0, noise_std, size=(N, N))
        noise = (noise + noise.T) / 2

        A = Theta + noise
        A = np.clip(A, 0, None)
        np.fill_diagonal(A, 0)

        networks.append(A)

    return networks, labels, change_points