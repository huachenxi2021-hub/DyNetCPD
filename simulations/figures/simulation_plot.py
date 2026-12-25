import numpy as np
import networkx as nx
import matplotlib.pyplot as plt


def plot_network(A, labels=None, threshold=0.15, title=""):
    """
    Visualize a network from adjacency matrix A.

    Parameters
    ----------
    A : ndarray (N x N)
    labels : array (N,)
        module labels (for coloring)
    threshold : float
        only show edges above threshold
    """

    N = A.shape[0]
    G = nx.Graph()

    # add nodes
    for i in range(N):
        G.add_node(i)

    # add edges
    for i in range(N):
        for j in range(i + 1, N):
            if A[i, j] > threshold:
                G.add_edge(i, j, weight=A[i, j])

    # layout（固定seed保证每次一样）
    pos = nx.spring_layout(G, seed=42)

    # node colors
    if labels is not None:
        colors = labels
    else:
        colors = "skyblue"

    # edge widths
    edges = G.edges(data=True)
    weights = [d["weight"] * 3 for (_, _, d) in edges]

    plt.figure(figsize=(6, 6))
    nx.draw(
        G,
        pos,
        node_color=colors,
        node_size=200,
        width=weights,
        cmap=plt.cm.Set2,
        with_labels=False
    )

    plt.title(title)
    plt.show()
