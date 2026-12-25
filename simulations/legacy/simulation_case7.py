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


def simulate_global_change(seed, N=50, T=180, M=5, noise_std=0.5):
    """
    Simulate dynamic network with two global change points.
    """

    rng = np.random.default_rng(seed)

    # -------- Step 1: module assignment g(i) --------
    labels = np.repeat(np.arange(M), N // M)
    if len(labels) < N:
        labels = np.concatenate([labels, rng.integers(0, M, N - len(labels))])

    # -------- Step 2: define (a_k, b_k) for 3 states --------
    a1, b1 = 0.5, 0.2
    a2, b2 = 0.6, 0.26
    a3, b3 = 0.6, 0.23

    params = [(a1, b1), (a2, b2), (a3, b3)]

    # -------- Step 3: change points --------
    cp1 = T // 3
    cp2 = 2 * T // 3
    change_points = [cp1, cp2]

    # -------- Step 4: generate dynamic networks --------
    networks = []

    for t in range(T):

        # determine state k
        if t < cp1:
            k = 0
        elif t < cp2:
            k = 1
        else:
            k = 2

        a, b = params[k]

        #
        Theta = build_template(N, labels, a, b)

        # symmetric noise
        noise = rng.normal(0, noise_std, size=(N, N))
        noise = (noise + noise.T) / 2

        A = Theta + noise
        A = np.clip(A, 0, None)
        np.fill_diagonal(A, 0)

        networks.append(A)

    return networks, labels, change_points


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


def simulate_global_change(seed, N=50, T=180, M=5, noise_std=0.5):
    """
    Simulate dynamic network with two global change points.
    """

    rng = np.random.default_rng(seed)

    # -------- Step 1: module assignment g(i) --------
    labels = np.repeat(np.arange(M), N // M)
    if len(labels) < N:
        labels = np.concatenate([labels, rng.integers(0, M, N - len(labels))])

    # -------- Step 2: define (a_k, b_k) for 3 states --------
    a1, b1 = 0.5, 0.2
    a2, b2 = 0.6, 0.26
    a3, b3 = 0.6, 0.23

    params = [(a1, b1), (a2, b2), (a3, b3)]

    # -------- Step 3: change points --------
    cp1 = T // 3
    cp2 = 2 * T // 3
    change_points = [cp1, cp2]

    # -------- Step 4: generate dynamic networks --------
    networks = []

    for t in range(T):

        # determine state k
        if t < cp1:
            k = 0
        elif t < cp2:
            k = 1
        else:
            k = 2

        a, b = params[k]

        #
        Theta = build_template(N, labels, a, b)

        # symmetric noise
        noise = rng.normal(0, noise_std, size=(N, N))
        noise = (noise + noise.T) / 2

        A = Theta + noise
        A = np.clip(A, 0, None)
        np.fill_diagonal(A, 0)

        networks.append(A)

    return networks, labels, change_points


