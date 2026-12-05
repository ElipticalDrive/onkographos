# Gaussian Graph Network


## Overview
Gaussian Graph Network (GGN) is a feed-forward method that generates efficient and generalizable 3D Gaussian representations from multi-view images by modeling relations between Gaussian groups from different views using a Gaussian Graph structure [S1]. It solves the problem of artifacts and excessive memory costs caused by previous methods that simply combine pixel-aligned Gaussians from multiple views without capturing their inter-view relations [S1]. Unlike sibling methods that treat multi-view Gaussians as independent sets, GGN performs message passing and aggregation at the Gaussian level, allowing each Gaussian to benefit from connected groups in other views [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of $N$ input images $I = \{I_i\} \in \mathbb{R}^{N \times H \times W \times 3}$ and their corresponding camera parameters $C = \{c_i\}$ [S1].
*   **Outputs:** Gaussian parameters $(\mu, \Sigma, \alpha, c)$, where $\mu$ is the mean position, $\Sigma$ is the covariance matrix, $\alpha$ is opacity, and $c$ is color [S1].

**Data Structures:**
*   **Node $v_i$:** Represents a group of pixel-aligned Gaussians for view $i$ [S1]. It consists of a mean position vector $\mu_i \in \mathbb{R}^{HW \times 3}$ and a feature vector $f_i \in \mathbb{R}^{HW \times D}$ [S1].
*   **Edge Weight Matrix $E_{s \to k}$:** A matrix of size $HW \times HW$ containing binary values (0 or 1) indicating pixel correspondence between Gaussians in group $s$ and group $k$ [S1]. Specifically, $e_{mn}^{s \to k} = 1$ if $\psi_{proj}(\mu_{s,m}, c_s) = \psi_{proj}(\mu_{k,n}, c_s)$, and 0 otherwise, where $\psi_{proj}$ projects the Gaussian center to the image plane [S1].
*   **Adjacency Matrix $A$:** A matrix of size $N \times N$ where $a_{ij} = 1$ if $i=j$, and $a_{ij} = \psi_{overlap}(v_i, v_j)$ if $i \neq j$, where $\psi_{overlap}$ computes the overlap ratio between views [S1].
*   **Degree Matrix $D$:** A diagonal matrix where $d_{ii} = \sum_j a_{ij}$ [S1].

**Parameters:**
*   $N$: Number of input images [S1].
*   $h$: Number of graph layers in the Gaussian Graph Network [S1].
*   $n$: Number of top edges to preserve during graph pruning [S1].
*   $W$: Learnable weight matrix of size $D \times D$ used in the linear operation [S1].
*   $\lambda$: Threshold for the similarity function in the merge operation [S1].
*   $P_h$: Number of iterations or hidden layers for the Gaussian Graph linear operation [S1].

**Steps:**
1.  **Feature Extraction:** Extract image features $F$ from input images $I$ using a 2D backbone $\Phi_{image}$:
    $$F = \Phi_{image}(I)$$
    where $F \in \mathbb{R}^{N \times H/4 \times W/4 \times C}$ [S1].
2.  **Initial Gaussian Prediction:** For each view $i$, predict mean positions $\mu_i$ and features $f_i$:
    $$\mu_i = \psi_{unproj}(\Phi_{depth}(F_i), c_i) \in \mathbb{R}^{HW \times 3}$$
    $$f_i = \Phi_{feat}(F_i) \in \mathbb{R}^{HW \times D}$$
    where $\Phi_{depth}$ and $\Phi_{feat}$ are neural networks predicting depth maps and Gaussian features, and $\psi_{unproj}$ is the unprojection operation [S1].
3.  **Graph Construction:** Construct a Gaussian Graph $G$ with nodes $V = \{v_i\} = \{(\mu_i, f_i)\}$ for $i=1$ to $N$ [S1].
4.  **Graph Pruning:** Prune the graph by preserving edges with the top $n$ weights and ignoring others to limit computational complexity [S1].
5.  **Adjacency Scaling:** Compute the degree matrix $D$ and calculate the scaled adjacency matrix $\tilde{A}$:
    $$\tilde{A} = D^{-1}A \quad \text{or} \quad \tilde{A} = D^{-1/2}AD^{-1/2}$$
    where $\tilde{A} = [\tilde{a}_{ij}]^{N \times N}$ [S1].
6.  **Feature Aggregation (Message Passing):** For each graph layer $k$ from 1 to $h$, update features $f_i$ for each node $i=1$ to $N$:
    $$f_i \leftarrow \sigma\left( \sum_{j=1}^{N} \tilde{a}_{ij} E_{j \to i} f_j W \right)$$
    where $\sigma$ is a non-linearity (e.g., ReLU or GeLU) [S1].
7.  **Gaussian Pooling:** Aggregate Gaussians from connected subgraphs $G_s$ to reduce redundancy:
    $$(\mu, f) \leftarrow \bigcup_{s=1}^{l} \phi_{pooling}(G_s)$$
    If a subgraph $G_s$ has one node $v_s$, $\phi_{pooling}(G_s) = v_s$ [S1]. If $G_s$ has multiple nodes, the pooling operation merges them step-by-step using a similarity function $\psi_{similarity}$ and a merge function $\psi_{merge}$ controlled by threshold $\lambda$ [S1].
8.  **Parameter Prediction:** Predict remaining Gaussian parameters from the pooled features $f$:
    $$R = \psi_R(f), \quad S = \psi_S(f), \quad \alpha = \psi_\alpha(f), \quad c = \psi_c(f)$$
    Compute the covariance matrix:
    $$\Sigma = R S S^T R^T$$
    where $\psi_R, \psi_S, \psi_\alpha, \psi_c$ are prediction heads [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def gaussian_graph_network(I, C, h, n, W, lambda_threshold):
    """
    I: List of N images, shape (H, W, 3)
    C: List of N camera parameters
    h: Number of graph layers
    n: Number of top edges to preserve
    W: Learnable weight matrix (D, D)
    lambda_threshold: Similarity threshold for pooling
    """
    N = len(I)
    
    # 1. Feature Extraction
    F = phi_image(I)  # Shape: (N, H/4, W/4, C)
    
    # 2. Initial Gaussian Prediction
    mu_list = []
    f_list = []
    for i in range(N):
        mu_i = psi_unproj(phi_depth(F[i]), C[i])  # Shape: (HW, 3)
        f_i = phi_feat(F[i])  # Shape: (HW, D)
        mu_list.append(mu_i)
        f_list.append(f_i)
        
    # 3. Graph Construction & 4. Adjacency Matrix Calculation
    A = compute_adjacency_matrix(mu_list, C, psi_overlap)  # Shape: (N, N)
    
    # 5. Graph Pruning
    A = prune_graph(A, n)
    
    # 6. Degree and Scaled Adjacency
    D = compute_degree_matrix(A)
    D_inv_sqrt = inverse_sqrt(D)
    A_tilde = matmul(matmul(D_inv_sqrt, A), D_inv_sqrt)
    
    # 7. Gaussian Graph Linear Layers (Message Passing)
    for k in range(h):
        new_f_list = []
        for i in range(N):
            mu_i, f_i = mu_list[i], f_list[i]
            aggregated = zeros_like(f_i)
            for j in range(N):
                mu_j, f_j = mu_list[j], f_list[j]
                E_ji = compute_edge_matrix(mu_j, mu_i, C[j], psi_proj)  # Shape: (HW, HW)
                term = A_tilde[i, j] * matmul(matmul(E_ji, f_j), W)
                aggregated = add(aggregated, term)
            f_i_new = activation(aggregated)  # sigma is non-linearity
            new_f_list.append(f_i_new)
        f_list = new_f_list
        
    # 8. Gaussian Pooling
    subgraphs = find_connected_components(A)
    pooled_mu = []
    pooled_f = []
    
    for s in subgraphs:
        G_s = [(mu_list[idx], f_list[idx]) for idx in s]
        if len(G_s) == 1:
            pooled_mu.append(G_s[0][0])
            pooled_f.append(G_s[0][1])
        else:
            mu_p, f_p = gaussian_pool(G_s, lambda_threshold)
            pooled_mu.append(mu_p)
            pooled_f.append(f_p)
            
    # 9. Parameter Prediction
    final_mu = []
    final_sigma = []
    final_alpha = []
    final_color = []
    
    for i in range(len(pooled_f)):
        f = pooled_f[i]
        R = psi_R(f)
        S = psi_S(f)
        alpha = psi_alpha(f)
        c = psi_c(f)
        Sigma = matmul(matmul(matmul(R, S), transpose(S)), transpose(R))
        final_mu.append(pooled_mu[i])
        final_sigma.append(Sigma)
        final_alpha.append(alpha)
        final_color.append(c)
        
    return final_mu, final_sigma, final_alpha, final_color

def phi_image(I): return [I_i for I_i in I]  # Placeholder for 2D backbone
def phi_depth(F): return F  # Placeholder for depth network
def phi_feat(F): return F  # Placeholder for feature network
def psi_unproj(depth, c): return depth  # Placeholder for unprojection
def psi_R(f): return f  # Placeholder for rotation head
def psi_S(f): return f  # Placeholder for scale head
def psi_alpha(f): return f  # Placeholder for opacity head
def psi_c(f): return f  # Placeholder for color head
def psi_proj(mu, c): return mu[:2]  # Projects 3D center to 2D pixel coords
def psi_overlap(v_i, v_j): return 1.0  # Placeholder for overlap ratio
def psi_similarity(v_j, v_i): return 0.5  # Placeholder for similarity metric
def psi_merge(v_j, v_i): return v_i  # Placeholder for merge operation

def compute_adjacency_matrix(mu_list, C, psi_overlap):
    N = len(mu_list)
    A = [[0.0]*N for _ in range(N)]
    for i in range(N):
        for j in range(N):
            if i == j:
                A[i][j] = 1.0
            else:
                A[i][j] = psi_overlap((mu_list[i], None), (mu_list[j], None))
    return A

def prune_graph(A, n):
    N = len(A)
    edges = []
    for i in range(N):
        for j in range(N):
            if A[i][j] > 0:
                edges.append((i, j, A[i][j]))
    edges.sort(key=lambda x: x[2], reverse=True)
    top_edges = edges[:n]
    A_pruned = [[0.0]*N for _ in range(N)]
    for i, j, w in top_edges:
        A_pruned[i][j] = w
    return A_pruned

def compute_degree_matrix(A):
    N = len(A)
    D = [[0.0]*N for _ in range(N)]
    for i in range(N):
        D[i][i] = sum(A[i])
    return D

def inverse_sqrt(D):
    N = len(D)
    D_inv_sqrt = [[0.0]*N for _ in range(N)]
    for i in range(N):
        val = D[i][i]
        D_inv_sqrt[i][i] = 1.0 / (val ** 0.5) if val > 0 else 0.0
    return D_inv_sqrt

def find_connected_components(A):
    N = len(A)
    visited = [False]*N
    components = []
    for i in range(N):
        if not visited[i]:
            comp = []
            stack = [i]
            while stack:
                u = stack.pop()
                if not visited[u]:
                    visited[u] = True
                    comp.append(u)
                    for v in range(N):
                        if A[u][v] > 0 and not visited[v]:
                            stack.append(v)
            components.append(comp)
    return components

def compute_edge_matrix(mu_j, mu_i, c_j, psi_proj):
    HW = len(mu_i)
    E = [[0.0]*HW for _ in range(HW)]
    for m in range(HW):
        for n in range(HW):
            coord_j = psi_proj(mu_j[m], c_j)
            coord_i = psi_proj(mu_i[n], c_j)
            if coord_j == coord_i:
                E[m][n] = 1.0
    return E

def gaussian_pool(G_s, lambda_threshold):
    if len(G_s) == 1:
        return G_s[0]
    current_node = G_s[0]
    remaining = G_s[1:]
    while remaining:
        neighbor = remaining.pop(0)
        sim = psi_similarity(neighbor, current_node)
        if sim < lambda_threshold:
            current_node = psi_merge(neighbor, current_node)
        else:
            remaining.append(neighbor)
            # Fallback to ensure reduction to one node as per source
            current_node = psi_merge(neighbor, current_node)
    return current_node

def zeros_like(tensor): return [[0.0]*len(row) for row in tensor]
def add(a, b): return [[a[i][j]+b[i][j] for j in range(len(a[0]))] for i in range(len(a))]
def matmul(A, B):
    rows_A, cols_A = len(A), len(A[0])
    rows_B, cols_B = len(B), len(B[0])
    C = [[0.0]*cols_B for _ in range(rows_A)]
    for i in range(rows_A):
        for j in range(cols_B):
            for k in range(cols_A):
                C[i][j] += A[i][k] * B[k][j]
    return C
def transpose(A): return [[A[j][i] for j in range(len(A))] for i in range(len(A[0]))]
def activation(x): return [[max(0, val) for val in row] for row in x]  # ReLU
```

**Edge Cases and Pitfalls:**
*   **Precision:** The binary edge matrix $E_{j \to i}$ relies on exact pixel coordinate matching via $\psi_{proj}$ [S1]. Floating-point inaccuracies in projection or unprojection may lead to missed connections [G]. A small tolerance threshold for coordinate comparison might be necessary in implementation [G].
*   **Boundaries:** The unprojection $\psi_{unproj}$ may produce invalid 3D points for pixels with unreliable depth [G]. Invalid points should be filtered or masked out before graph construction [G].
*   **Degenerate Input:** If input views have minimal overlap, the graph may become disconnected, leading to isolated components that do not benefit from message passing [S1].

## Subtopics

### Gaussian Graph Pooling
An aggregation operation that combines connected subgraphs (Gaussian groups) into a single node to reduce redundancy and prevent artifacts [S1]. It improves rendering quality by 4.9dB on PSNR and reduces the number of Gaussians to nearly one-fourth compared to the model without it [S1]. Previous methods can be seen as a degraded Gaussian Graph without edges, where pooling degenerates to a simple union of nodes [S1]. It uses a similarity function $\psi_{similarity}$ and a merge function $\psi_{merge}$ controlled by a threshold $\lambda$ [S1].

### Gaussian Graph Linear Layer
A feature fusion block that enables Gaussian Graph nodes to learn from their neighbor nodes by performing a linear operation on the graph structure [S1]. It computes aggregated features by summing transformed features of neighbors weighted by the scaled adjacency matrix and edge matrices [S1]. Removing this layer leads to a performance drop of 0.43 dB on PSNR, indicating its importance for feature fusion [S1]. It uses a learnable weight matrix $W$ and a non-linear activation $\sigma$ [S1].

## Operating characteristics
*   **Time Complexity:** The method involves graph construction, pruning, and $h$ layers of message passing [S1]. Exact asymptotic bounds are not given in the sources [G]. The complexity depends on the number of nodes $N$ and the number of edges preserved after pruning [G].
*   **Memory Complexity:** Stores Gaussian parameters for each node [S1]. Pooling reduces the number of Gaussians to nearly one-fourth, significantly lowering memory usage compared to non-pooled methods [S1]. Exact asymptotic bounds are not given in the sources [G].
*   **Measured Performance:** Outperforms previous methods under different input settings with higher rendering quality and fewer Gaussian representations on RealEstate10K and ACID datasets [S1]. Performance improves with more input views, unlike previous methods [S1].
*   **Strengths:** Efficient and generalizable representations; reduces artifacts and floaters; benefits from more input views [S1].
*   **Limitations:** Computational complexity of graph operations; requires careful tuning of pruning and pooling parameters [S1].

## Background
Gaussian Graph Network (GGN) was proposed to address the limitations of previous methods that simply combine pixel-aligned Gaussians from multiple views without modeling relations [S1]. It was introduced in the paper "Gaussian Graph Network: Learning Efficient and Generalizable Gaussian Representations from Multi-view Images" [S1]. The method builds on the concept of pixelSplat and MVSplat but extends them by introducing Gaussian Graphs and specific layers for message passing and pooling [S1].

## Sources
[S1] Gaussian Graph Network: Learning Efficient and Generalizable Gaussian Representations from Multi-view Images, https://doi.org/10.48550/arXiv.2503.16338, fetched 2026-10-29
