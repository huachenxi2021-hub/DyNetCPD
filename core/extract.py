import numpy as np
import networkx as nx
def compute_sbar_series(A, top_percent=100):
    """
    Compute s_bar time series from a dynamic network sequence A.

    Parameters
    ----------
    A : list of ndarray or ndarray
        Dynamic network sequence.
        Can be:
        - list of length T, each element is (N, N)
        - ndarray of shape (T, N, N)
    top_percent : float
        Keep top x% edges in each network.

    Returns
    -------
    sbar_series : ndarray, shape (T,)
        Mean node strength at each time point.
    all_strengths : ndarray, shape (T, N)
        Node strengths at each time point.
    all_sparse_matrices : ndarray, shape (T, N, N)
        Thresholded sparse matrices.
    """
    
    A = np.asarray(A)   # 转成 ndarray, shape (T, N, N)
    T, N, _ = A.shape

    sbar_series = []
    all_strengths = []
    all_sparse_matrices = []

    for t in range(T):
        fc = A[t].copy()

        # 对角线清零
        np.fill_diagonal(fc, 0)

        # 只看上三角，避免重复
        iu = np.triu_indices(N, k=1)
        edge_values = fc[iu]

        # 计算 top_percent 对应阈值
        threshold = np.percentile(edge_values, 100 - top_percent)

        # 稀疏化：只保留 top_percent 的边
        sparse_fc = np.zeros_like(fc)
        mask = fc >= threshold
        sparse_fc[mask] = fc[mask]

        # 保证对称
        sparse_fc = np.maximum(sparse_fc, sparse_fc.T)
        np.fill_diagonal(sparse_fc, 0)

        # node strength: s_i = sum_j w_ij
        s_i = sparse_fc.sum(axis=1)

        # 平均 node strength
        s_bar = s_i.mean()

        sbar_series.append(s_bar)
        all_strengths.append(s_i)
        all_sparse_matrices.append(sparse_fc)

    sbar_series = np.array(sbar_series)
    all_strengths = np.array(all_strengths)
    all_sparse_matrices = np.array(all_sparse_matrices)

    return sbar_series, all_strengths, all_sparse_matrices




def weighted_global_efficiency_from_matrix(W):
    """
    Compute weighted global efficiency from a weighted adjacency matrix.

    Parameters
    ----------
    W : ndarray, shape (N, N)
        Weighted adjacency matrix.
        Assumes larger weight = stronger connection.

    Returns
    -------
    ge : float
        Global efficiency of the weighted network.
    """
    W = np.asarray(W).copy()
    N = W.shape[0]

    # 去掉自连接
    np.fill_diagonal(W, 0)

    # 构图
    G = nx.Graph()
    for i in range(N):
        for j in range(i + 1, N):
            if W[i, j] > 0:
                # 权重越大，距离越短
                dist = 1.0 / W[i, j]
                G.add_edge(i, j, weight=W[i, j], distance=dist)

    # 如果图没有边
    if G.number_of_edges() == 0:
        return 0.0

    # 所有点对最短路径长度（按 distance 算）
    length_dict = dict(nx.all_pairs_dijkstra_path_length(G, weight='distance'))

    inv_dist_sum = 0.0
    for i in range(N):
        for j in range(N):
            if i != j:
                d = length_dict.get(i, {}).get(j, np.inf)
                if np.isfinite(d) and d > 0:
                    inv_dist_sum += 1.0 / d

    ge = inv_dist_sum / (N * (N - 1))
    return ge






def compute_global_efficiency_series(A, top_percent=100):
    """
    Compute global efficiency time series from a dynamic network sequence A.

    Parameters
    ----------
    A : list of ndarray or ndarray
        Dynamic network sequence.
        Can be:
        - list of length T, each element is (N, N)
        - ndarray of shape (T, N, N)
    top_percent : float
        Keep top x% edges in each network.

    Returns
    -------
    ge_series : ndarray, shape (T,)
        Global efficiency at each time point.
    all_sparse_matrices : ndarray, shape (T, N, N)
        Thresholded sparse matrices.
    """
    
    A = np.asarray(A)   # 转成 ndarray, shape (T, N, N)
    T, N, _ = A.shape

    ge_series = []
    all_sparse_matrices = []

    for t in range(T):
        fc = A[t].copy()

        # 对角线清零
        np.fill_diagonal(fc, 0)

        # 只看上三角，避免重复
        iu = np.triu_indices(N, k=1)
        edge_values = fc[iu]

        # 计算 top_percent 对应阈值
        threshold = np.percentile(edge_values, 100 - top_percent)

        # 稀疏化：只保留 top_percent 的边
        sparse_fc = np.zeros_like(fc)
        mask = fc >= threshold
        sparse_fc[mask] = fc[mask]

        # 保证对称
        sparse_fc = np.maximum(sparse_fc, sparse_fc.T)
        np.fill_diagonal(sparse_fc, 0)

        # 计算 global efficiency
        ge = weighted_global_efficiency_from_matrix(sparse_fc)

        ge_series.append(ge)
        all_sparse_matrices.append(sparse_fc)

    ge_series = np.array(ge_series)
    all_sparse_matrices = np.array(all_sparse_matrices)

    return ge_series, all_sparse_matrices





def compute_weighted_clustering_series(A, top_percent=100):
    """
    Compute weighted clustering coefficient time series from a dynamic network sequence A.

    Parameters
    ----------
    A : list of ndarray or ndarray
        Dynamic network sequence.
        Can be:
        - list of length T, each element is (N, N)
        - ndarray of shape (T, N, N)
    top_percent : float
        Keep top x% edges in each network.

    Returns
    -------
    cbar_series : ndarray, shape (T,)
        Mean weighted clustering coefficient at each time point.
    all_clusterings : ndarray, shape (T, N)
        Weighted clustering coefficient of each node at each time point.
    all_sparse_matrices : ndarray, shape (T, N, N)
        Thresholded sparse matrices.
    """

    A = np.asarray(A)   # 转成 ndarray, shape (T, N, N)
    T, N, _ = A.shape

    cbar_series = []
    all_clusterings = []
    all_sparse_matrices = []

    for t in range(T):
        fc = A[t].copy()

        # 对角线清零
        np.fill_diagonal(fc, 0)

        # 只看上三角，避免重复
        iu = np.triu_indices(N, k=1)
        edge_values = fc[iu]

        # 计算 top_percent 对应阈值
        threshold = np.percentile(edge_values, 100 - top_percent)

        # 稀疏化：只保留 top_percent 的边
        sparse_fc = np.zeros_like(fc)
        mask = fc >= threshold
        sparse_fc[mask] = fc[mask]

        # 保证对称
        sparse_fc = np.maximum(sparse_fc, sparse_fc.T)
        np.fill_diagonal(sparse_fc, 0)

        # 构图
        G = nx.from_numpy_array(sparse_fc)

        # weighted clustering coefficient
        clustering_dict = nx.clustering(G, weight='weight')
        clustering_values = np.array(list(clustering_dict.values()), dtype=float)

        # 平均 clustering coefficient
        c_bar = clustering_values.mean()

        cbar_series.append(c_bar)
        all_clusterings.append(clustering_values)
        all_sparse_matrices.append(sparse_fc)

    cbar_series = np.array(cbar_series)
    all_clusterings = np.array(all_clusterings)
    all_sparse_matrices = np.array(all_sparse_matrices)

    return cbar_series, all_clusterings, all_sparse_matrices