# Progressively-connected Light Field Network (ProLiF) Architecture
## Overview
ProLiF is a neural light field representation that decomposes the scene into multiple independent subnetworks, each processing specific depth samples, and progressively merges them during training [S1, unofficial]. It sets itself apart from direct MLP training by enforcing an inductive bias for consistent scene geometry at the start, avoiding the overfitting and geometric inaccuracies typical of standard end-to-end optimization [S1, unofficial].
## How it works
**Inputs and Outputs:**
The method takes a ray defined by origin $(u, v)$ and direction $(s, t)$, and a set of depth samples [S1, unofficial]. It outputs density $\sigma$ and color $\mathbf{c}$ for each sample [S1, unofficial]. The core input to the subnetworks is the concatenation of sampled 3D coordinates $\mathbf{x}$ derived from the ray parameters [S1, unofficial].

**Data Structures:**
At training stage $k$, the architecture consists of $N_k = D \times 2^{-k}$ subnetworks $\Phi^k = \{F^k_0, F^k_1, \dots, F^k_{N_k-1}\}$ [S1, unofficial].
- Each subnetwork $F^k_i$ is a Multi-Layer Perceptron (MLP) [G].
- The hidden width of each subnetwork is $W \times 2^k$, where $W$ is a preset base width parameter [S1, unofficial].
- The sum of hidden widths for each layer remains constant throughout training [S1, unofficial].
- At the final stage $k = \log_2(D)$, $N_k = 1$, and the architecture becomes a single fully-connected MLP [S1, unofficial].

**Numbered Steps:**

1.  **Initialization (Stage $k=0$):**
    -   Set number of subnetworks $N_0 = D$ and depth samples $D_0 = D$ [S1, unofficial].
    -   Initialize $D$ independent subnetworks $F^0_i$, each with hidden width $W$ [S1, unofficial].
    -   Each subnetwork $F^0_i$ processes a specific depth interval [S1, unofficial]. The input to $F^0_i$ is the coordinate pair $(x^0_i, y^0_i)$ corresponding to the $i$-th depth sample along the ray [S1, unofficial].

2.  **Forward Pass (Stage $k$):**
    -   For a given ray, compute $D_k$ depth samples $d^k_0, \dots, d^k_{D_k-1}$ [S1, unofficial].
    -   Compute 3D coordinates for each sample: $x^k_i = u + (s - u)d^k_i$ and $y^k_i = v + (t - v)d^k_i$ [S1, unofficial].
    -   The input vector for stage $k$ is $p_k = [x^k_0, y^k_0, \dots, x^k_{D_k-1}, y^k_{D_k-1}]$ [S1, unofficial].
    -   Split $p_k$ into $N_k$ chunks. Each chunk is fed to the corresponding subnetwork $F^k_i$ [S1, unofficial].
    -   Each subnetwork $F^k_i$ outputs concatenated density and color values [S1, unofficial].

3.  **Progressive Connection (Merging Subnetworks):**
    -   At the end of stage $k$, merge neighboring subnetworks to form stage $k+1$ [S1, unofficial].
    -   For $i \in \{0, \dots, D \times 2^{-(k+1)} - 1\}$, merge $F^k_{2i}$ and $F^k_{2i+1}$ into $F^{k+1}_i$ [S1, unofficial].
    -   **Weight Matrix Construction:** To maintain output invariance, the weight matrix $W^{k+1}_i$ of the merged subnetwork is constructed by zero-padding and concatenating the weights of the two parent subnetworks:
        $$ W^{k+1}_i = \begin{bmatrix} W^k_{2i} & 0 \\ 0 & W^k_{2i+1} \end{bmatrix} $$
        This ensures the hidden output $z^{k+1}_i = [z^k_{2i}, z^k_{2i+1}]$ remains unchanged [S1, unofficial].
    -   **Bias Vector Construction:** The bias vector is concatenated:
        $$ b^{k+1}_i = [b^k_{2i}, b^k_{2i+1}] $$
    -   The hidden width of $F^{k+1}_i$ becomes $W \times 2^{k+1}$, which is the sum of the widths of $F^k_{2i}$ and $F^k_{2i+1}$ [S1, unofficial].

4.  **Depth Subdivision (Input Re-parameterization):**
    -   When transitioning from stage $k$ to $k+1$, the number of depth samples doubles: $D_{k+1} = D \times 2^{k+1}$ [S1, unofficial].
    -   The input vector changes from $p_k$ (size $2 D_k$) to $p_{k+1}$ (size $2 D_{k+1}$) [S1, unofficial].
    -   To ensure the network output remains unchanged despite the input dimension doubling, the weights of the input layer are re-parameterized [S1, unofficial].
    -   **Pseudocode for Input Subdivision:**
        ```python
        def subdiv_input_layers(org_weight, org_bias):
            # org_weight shape: [n_subnetworks, d_out, d_in]
            # org_bias shape: [n_subnetworks, d_out]
            n_sub, d_out, d_in = org_weight.shape
            half = d_in // 2
            # Reshape to [n_sub, d_out, half, 2] to separate the two halves of the input dimension
            weight_split = [[[org_weight[n][o][h * 2 + c] for c in range(2)] for h in range(half)] for o in range(d_out)]
            # Duplicate the split weights along the last dimension and scale by 0.5
            weight_doubled = [[[w * 0.5 for _ in range(2)] for w in row] for row in weight_split]
            # Flatten back to [n_sub, d_out, d_in]
            new_weight = [[[weight_doubled[n][o][h][c] for c in range(2) for h in range(half)] for o in range(d_out)] for n in range(n_sub)]
            return new_weight, org_bias
        ```
    -   This construction ensures that hidden features and final outputs remain unchanged despite the input dimension doubling [S1, unofficial].

5.  **Output Subdivision (Output Re-parameterization):**
    -   Similarly, the output predictions (color and density) are subdivided [S1, unofficial].
    -   The last layer of each subnetwork is re-parameterized by doubling-copying the original parameters to match the increased output dimensionality required by the finer depth sampling [S1, unofficial].
    -   **Pseudocode for Output Subdivision:**
        ```python
        def add_connections(org_weight, org_bias):
            # org_weight shape: [n_subnetworks, d_out, d_in]
            # org_bias shape: [n_subnetworks, d_out]
            n_sub, d_out, d_in = org_weight.shape
            # Double the output dimension by duplicating the weight and bias parameters
            new_weight = [[[org_weight[n][o][h] for h in range(d_in)] for _ in range(2)] for o in range(d_out)]
            new_bias = [[org_bias[n][o] for _ in range(2)] for o in range(d_out)]
            return new_weight, new_bias
        ```

**Parameters:**
-   $D$: Preset parameter determining the initial number of subnetworks and depth samples. At stage $k=0$, $N_0 = D$ and $D_0 = D$ [S1, unofficial].
-   $W$: Preset parameter determining the base hidden width. At stage $k$, each subnetwork has hidden width $W \times 2^k$ [S1, unofficial].

**Edge Cases and Pitfalls:**
-   **Output Invariance:** It is critical to maintain output invariance during subdivision and merging [S1, unofficial]. Failure to correctly re-parameterize weights (e.g., forgetting the 0.5 scaling factor in `subdiv_input_layers`) will cause the network output to change arbitrarily between stages, breaking the progressive training logic [S1, unofficial].
-   **Boundary Conditions:** The merging process assumes a strict hierarchy of subnetworks [S1, unofficial]. The number of subnetworks must be even at each stage before merging [S1, unofficial]. The final stage results in a single MLP [S1, unofficial].
## Subtopics

### [Progressive Training Scheme](17248-progressive-training-scheme.md)
A training strategy for neural light field networks that incrementally increases neuron connections across training stages to prevent overfitting and improve detail reconstruction. It solves the problem of point coordinate entanglement by starting with sparse, independent subnetworks to ensure point consistency, then progressively densifying connections to increase network capacity for high-quality rendering. It sets itself apart from direct MLP training by enforcing an inductive bias for consistent scene geometry at the start, avoiding the overfitting and geometric inaccuracies typical of standard end-to-end optimization.

## Operating characteristics
-   **Time Complexity:** Not given in the sources [S1, unofficial].
-   **Memory Complexity:** The total number of parameters (sum of hidden widths) is constant throughout training, as the increase in width per subnetwork is offset by the decrease in the number of subnetworks [S1, unofficial].
-   **Measured Performance:** Not given in the sources [S1, unofficial].
-   **Strengths:** Prevents point coordinate entanglement, improves detail reconstruction, and avoids overfitting compared to standard NeRF [S1, unofficial].
-   **Limitations:** Requires a multi-stage training process [S1, unofficial].
-   **When to use:** When high-quality view synthesis is required and standard NeRF suffers from overfitting or geometric inaccuracies due to point entanglement [S1, unofficial].
-   **When not to use:** When a single-stage, end-to-end training is preferred for simplicity or speed, and the scene does not exhibit severe entanglement issues [S1, unofficial].
## Background
ProLiF was introduced in the paper "Progressively-connected Light Field Network for Efficient View Synthesis" in 2022 [S1, unofficial]. It is part of the family of Neural Light Field Representations, building on the principles of mapping 6D coordinates to radiance field properties [G].
## Sources
[S1] Progressively-connected Light Field Network for Efficient View Synthesis, https://doi.org/10.48550/arxiv.2207.04465, fetched 2026-10-27 (unofficial)
