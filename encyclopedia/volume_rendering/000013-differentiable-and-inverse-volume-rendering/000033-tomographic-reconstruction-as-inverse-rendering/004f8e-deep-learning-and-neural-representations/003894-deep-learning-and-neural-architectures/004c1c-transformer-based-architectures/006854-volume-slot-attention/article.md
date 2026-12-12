# Volume Slot Attention

Also called: Slot Attention with GRU

## Overview
Volume Slot Attention extracts a fixed set of $K$ object-centric slot features from volumetric scene representations by iteratively refining attention between input features and persistent slot states [S1, unofficial]. It differs from standard Transformer attention by maintaining slot states across iterations and timestamps, enabling the decomposition of a 3D scene into distinct components for dynamic rendering [S1, unofficial][S2].

## How it works
**Inputs and Outputs:**
*   **Input:** Current timestamp feature vectors $h_t \in \mathbb{R}^{N \times D_f}$ (where $N$ is the number of input features/voxels and $D_f$ is the feature dimension) and previous slot features $S_{t-1} \in \mathbb{R}^{K \times D_s}$ [S1, unofficial][S2].
*   **Output:** Updated slot features $S_t \in \mathbb{R}^{K \times D_s}$ [S1, unofficial].

**Data Structures:**
*   $h_t$: Tensor of shape $(N, D_f)$.
*   $S_{t-1}$: Tensor of shape $(K, D_s)$.
*   $A_t$: Attention matrix of shape $(K, N)$ [S1, unofficial].
*   $U_t$: Aggregated feature vector of shape $(K, D_s)$.
*   $q, k, v$: Learnable linear projection layers mapping $\mathbb{R}^{D_f} \to \mathbb{R}^{D_s}$ [S1, unofficial][S2].

**Parameters:**
*   $D$: Fixed softmax temperature scalar used in the attention denominator [S1, unofficial]. (Note: [S2] uses $D$ for feature dimension in its base Slot-Attention formula, but [S1, unofficial] explicitly defines $D$ as the temperature for Volume Slot Attention [S1, unofficial][S2].)
*   Iteration count: 3 repetitions of the attention/GRU update per timestamp [S1, unofficial].

**Algorithm:**
The method performs $M=3$ iterative updates at each timestamp $t$ [S1, unofficial]. In each iteration, the slots compete to explain the input features $h_t$ [S2].

1.  **Key/Query/Value Projection:** Compute keys from input features and queries from previous slots:
    $$ K = k(h_t), \quad Q = q(S_{t-1}) $$
    where $K \in \mathbb{R}^{N \times D_f}$ and $Q \in \mathbb{R}^{K \times D_s}$ [S1, unofficial][S2].
2.  **Attention Matrix Computation:** Calculate the attention weights $A_t \in \mathbb{R}^{K \times N}$:
    $$ A_t = \mathrm{softmax}\left( \frac{Q K^T}{\sqrt{D}} \right) $$
    The softmax is applied over the input feature dimension ($N$) to distribute each slot's attention across features [S1, unofficial][S2].
3.  **Weight Normalization:** Normalize the attention matrix to form weights $W_t \in \mathbb{R}^{K \times N}$:
    $$ W_{t,i,j} = \frac{A_{t,i,j}}{\sum_{m} A_{t,m,j}} $$
    This normalizes over the first dimension (slots) for each feature, ensuring proper weighted aggregation [S1, unofficial][S2].
4.  **Feature Aggregation:** Compute the aggregated features $U_t \in \mathbb{R}^{K \times D_s}$ using value projections $V = v(h_t)$:
    $$ U_t = W_t^T V $$
    This matches the Slot-Attention update structure $W^T v(X)$ [S2] and the Volume Slot Attention definition $U_t = W^T \cdot v(h_t)$ [S1, unofficial].
5.  **GRU Update:** Update the slot features using a Gated Recurrent Unit (GRU) with the aggregated features $U_t$ and previous state $S_{t-1}$:
    $$ S_t = \mathrm{GRU}(U_t, S_{t-1}) $$
    The GRU typically consists of a residual MLP and LayerNorm [S2].
6.  **Iteration:** Repeat steps 1–5 for $M=3$ iterations per timestamp [S1, unofficial]. The output of iteration $m$ becomes the input $S_{t-1}$ for iteration $m+1$ [S1, unofficial][S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def volume_slot_attention(h_t, S_prev, k_layer, q_layer, v_layer, gru_cell, D_temp):
    """
    h_t: Input features (N, D_f)
    S_prev: Previous slot features (K, D_s)
    k_layer, q_layer, v_layer: Linear projection functions
    gru_cell: GRU update function
    D_temp: Fixed softmax temperature scalar
    """
    S_curr = S_prev
    # Repeat 3 times as per source [S1, unofficial]
    for _ in range(3):
        # 1. Projections
        K = k_layer(h_t)  # (N, D_f)
        Q = q_layer(S_curr)  # (K, D_s)
        V = v_layer(h_t)  # (N, D_f)
        
        # 2. Attention Matrix: scores = Q @ K^T / sqrt(D_temp)
        # Compute dot products and scale
        scores = [[sum(Q[i][d] * K[j][d] for d in range(len(Q[0]))) / (D_temp ** 0.5)
                   for j in range(len(K))]
                  for i in range(len(Q))]
        
        # Softmax over N (second dimension)
        A = [[math.exp(scores[i][j]) for j in range(len(scores[0]))] for i in range(len(scores))]
        row_sums = [sum(A[i]) for i in range(len(A))]
        A = [[A[i][j] / row_sums[i] for j in range(len(A[0]))] for i in range(len(A))]
        
        # 3. Weight Normalization: W[i,j] = A[i,j] / sum_m(A[m,j])
        # Normalize over the first dimension (slots) for each feature j
        col_sums = [sum(A[i][j] for i in range(len(A))) for j in range(len(A[0]))]
        W = [[A[i][j] / col_sums[j] for j in range(len(A[0]))] for i in range(len(A))]
        
        # 4. Aggregation: U_t = W^T @ V
        # W is (K, N), V is (N, D_f) -> U_t is (K, D_f)
        U_t = [[sum(W[j][i] * V[j][d] for j in range(len(W))) for d in range(len(V[0]))]
               for i in range(len(W))]
        
        # 5. GRU Update
        S_curr = gru_cell(U_t, S_curr)
        
    return S_curr
```

**Edge Cases and Pitfalls:**
*   **Gradient Instability:** The iterative update process is susceptible to instability when propagating gradients back through the iterations [S2].
*   **Initialization:** Standard Slot-Attention uses random initialization for slots, which can exacerbate instability [S2].

## Subtopics

### Slot-Attention
Slot-Attention is the foundational object-centric attention mechanism that Volume Slot Attention extends to the volumetric domain [S2]. It maps $N$ input feature vectors to $K$ output slots via iterative attention where slots compete to explain inputs [S2]. The attention matrix is computed as $A = \mathrm{softmax}\left(\frac{k(X) q(\tilde{S})^T}{\sqrt{D}}\right)$ and slots are updated as $S = \mathcal{U}_\theta(\tilde{S}, W^T v(X))$ with $W_{i,j} = \frac{A_{i,j}}{\sum_{m=1}^N A_{m,j}}$ [S2]. It is chosen when object-centric decomposition is required for static or feature-based inputs [S2]. Its link is [Slot-Attention](slot-attention.md) [S2]. A key pitfall is gradient instability during iterative updates [S2].

## Operating characteristics
*   **Time Complexity:** $O(M \cdot K \cdot N \cdot D_{feat})$ per timestamp, where $M=3$ is the iteration count, $K$ is the number of slots, $N$ is the number of input features, and $D_{feat}$ is the feature dimension [S1, unofficial][S2].
*   **Memory Complexity:** $O(K \cdot D_s + N \cdot D_f)$ for storing slots and input features, plus intermediate attention matrices $O(K \cdot N)$ [S1, unofficial][S2].
*   **Strengths:** Enables unsupervised object-centric learning in dynamic scenes by decomposing volumetric data into distinct object slots [S1, unofficial].
*   **Limitations:** Susceptible to gradient instability during training due to iterative updates [S2].
*   **When to use:** When reconstructing and decomposing dynamic 3D scenes into object-centric components is required [S1, unofficial].
*   **When not to use:** When gradient stability is critical and alternative optimization methods (like BO-QSA) are not employed [S2].

## Background
Volume Slot Attention was introduced in the context of unsupervised learning for dynamic scenes through object-centric voxelization [S1, unofficial]. It builds upon the Slot-Attention mechanism [S2] and integrates it with a neural renderer to handle dynamic volumetric data [S1, unofficial]. The method addresses the challenge of learning scene reconstruction and decomposition by treating slots as persistent object representations across time [S1, unofficial][S2].

## Sources
[S1] DynaVol: Unsupervised Learning for Dynamic Scenes through Object-Centric Voxelization, https://doi.org/10.48550/arxiv.2305.00393, fetched 2026-10-26 (unofficial)
[S2] SlotLifter: Slot-Guided Feature Lifting for Learning Object-Centric Radiance Fields, https://doi.org/10.1007/978-3-031-72673-6_15, fetched 2026-10-29
