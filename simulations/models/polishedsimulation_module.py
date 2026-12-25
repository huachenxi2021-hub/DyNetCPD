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


import numpy as np


def build_template(N, labels, a, b):
    same_module = labels[:, None] == labels[None, :]
    Theta = np.where(same_module, a, b).astype(float)
    np.fill_diagonal(Theta, 0)
    return Theta


def simulate_module_specific_change(
    seed,
    N,
    T=200,
    noise_std=0.5,
    change_fraction=0.05,
    a=0.5,
    b=0.2,
    a2=0.55,
    b2=0.3,
    a3=0.5,
    b3=0.2,
):
    rng = np.random.default_rng(seed)

    # 根据 N 决定 module 数
    M = int(np.ceil(N / 10))

    # Module assignment
    labels = np.repeat(np.arange(M), N // M)
    if len(labels) < N:
        labels = np.concatenate([
            labels,
            rng.integers(0, M, size=N - len(labels)),
        ])

    # 随机选择 ceil(5% * M) 个 modules
    n_selected = min(M, int(np.ceil(change_fraction * M)))
    selected_modules = np.sort(
        rng.choice(M, size=n_selected, replace=False)
    )

    cp1 = T // 2
    change_points = [cp1]

    same_module = labels[:, None] == labels[None, :]
    selected_endpoint = (
        np.isin(labels[:, None], selected_modules)
        | np.isin(labels[None, :], selected_modules)
    )
    off_diagonal = ~np.eye(N, dtype=bool)

    selected_internal = same_module & selected_endpoint & off_diagonal
    selected_between = (~same_module) & selected_endpoint & off_diagonal

    networks = []

    for t in range(T):
        if t < cp1:
            current_a, current_b = a, b
        else:
            current_a, current_b = a2, b2

        Theta = build_template(N, labels, a, b)
        Theta[selected_internal] = current_a
        Theta[selected_between] = current_b

        noise = rng.normal(0, noise_std, size=(N, N))
        noise = (noise + noise.T) / 2

        A = np.clip(Theta + noise, 0, None)
        np.fill_diagonal(A, 0)
        networks.append(A)

    return networks, labels, change_points, selected_modules