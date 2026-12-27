# NeRF-ID

Also called: NeRF in detail

## Overview
NeRF-ID (NeRF in detail) is a method that replaces the heuristic coarse-to-fine sampling of NeRF with a differentiable 'proposer' module, enabling end-to-end training of the entire system (coarse network, proposer, and fine network) to improve view synthesis quality [S1, unofficial]. Unlike the original NeRF heuristic which uses a handcrafted procedure involving coarse densities to define a piece-wise constant PDF, NeRF-ID uses a learnable proposer that takes coarse features and positions as input to directly output fine sample locations [S1, unofficial]. It builds on [Coarse-to-Fine Hierarchical Sampling](14488-coarse-to-fine-hierarchical-sampling.md) [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A ray defined by origin and direction [S1, unofficial].
*   **Output:** A rendered color $\hat{\mathbf{C}}$ for the ray [S1, unofficial].

**Data Structures:**
*   **Coarse Samples:** $N_c$ points $t_i$ equally spaced along the ray interval $[t_{near}, t_{far}]$ [S1, unofficial].
*   **Coarse Features:** For each coarse sample $i$, a feature vector $\mathbf{f}_i$ representing the activations of the coarse network just before the density projection layer [S1, unofficial].
*   **Proposer Input:** A sequence of pairs $(\mathbf{f}_i, p_i)$ where $p_i \in [0, 1]$ is the normalized position of the $i$-th coarse sample along the ray [S1, unofficial].
*   **Proposer Output:** $N_f$ scalar values $q_j \in [0, 1]$, representing normalized positions for the fine samples [S1, unofficial].
*   **Fine Samples:** $N_f$ points $t'_j$ derived from $q_j$ [S1, unofficial].

**Numbered Steps:**

1.  **Coarse Sampling:** Query the coarse network on $N_c$ equally spaced samples along the ray [S1, unofficial].
2.  **Feature Extraction:** Obtain the feature vectors $\mathbf{f}_i$ from the coarse network for each coarse sample [S1, unofficial].
3.  **Proposer Processing:** Pass the sequence of $(\mathbf{f}_i, p_i)$ through the proposer network to generate $N_f$ proposal values [S1, unofficial].
4.  **Position Normalization:** Apply a sigmoid function $\sigma(x) = \frac{1}{1+e^{-x}}$ to the proposer's scalar outputs to constrain them to $[0, 1]$ [S1, unofficial].
5.  **Fine Sampling:** Map the normalized proposals $q_j$ back to the ray interval $[t_{near}, t_{far}]$ to get fine sample locations $t'_j$ [S1, unofficial].
6.  **Rendering:** Query the fine network on the union of coarse samples ($N_c$) and fine samples ($N_f$) [S1, unofficial]. Compute the final color using the volume rendering equation [S1, unofficial].

**Formulas:**

The rendering equation for ray color $\hat{\mathbf{C}}$ is:
$$
\hat{\mathbf{C}} = \sum_{i=1}^N w_i \mathbf{c}_i
$$
where $N = N_c + N_f$, $\mathbf{c}_i$ is the color at the $i$-th sample, and $w_i$ is the weight [S1, unofficial]:
$$
w_i = T_i \left( 1 - \exp(-\sigma_i(t_{i+1} - t_i)) \right)
$$
The transmittance $T_i$ is:
$$
T_i = \exp\left(-\sum_{j=1}^{i-1} \sigma_j(t_{j+1} - t_j)\right)
$$
Here $\sigma_i$ is density, $\mathbf{c}_i$ is color, and $t_i$ is location along the ray for the $i$-th sample [S1, unofficial].

**Parameters:**
*   $N_c$: Number of equally spaced samples queried from the coarse network. Not given in the sources.
*   $N_f$: Number of additional samples proposed by the proposer for the fine network. Not given in the sources.

**Proposer Architectures:**
The proposer is a small neural network [S1, unofficial]. Three architectures are considered:

1.  **Transformer Proposer:**
    *   A transformer encoder processes the input features [S1, unofficial].
    *   A transformer decoder produces the final set of proposals via cross-attention with $N_f$ learned queries [S1, unofficial].

2.  **Pool Proposer:**
    *   For each point feature $\mathbf{f}_i$, sum it with the positional encoding of its location $p_i$ along the ray [S1, unofficial].
    *   Pass through a fully connected (FC) layer followed by ReLU [S1, unofficial].
    *   Average the processed features to form a single ray representation vector [S1, unofficial].
    *   Pass through an FC with output dimension $N_f$ to produce proposals [S1, unofficial].

3.  **MLPMix Proposer:**
    *   Stack the point features sorted by their position along the ray [S1, unofficial].
    *   Apply a single MLPMix block [S1, unofficial].
    *   Average pool to get the ray representation [S1, unofficial].
    *   Decode proposals via an FC [S1, unofficial].

**Training Strategy:**
A two-stage training strategy is used to ensure stability [S1, unofficial]:
1.  **Pre-training:** Train the network to mimic vanilla NeRF [S1, unofficial].
2.  **Fine-tuning:** Make the network free to learn better sampling strategies [S1, unofficial]. The proposer is introduced, and the entire system (coarse, proposer, fine) is trained end-to-end using gradient descent on the L2 loss between predicted and ground truth ray color [S1, unofficial].

**Pseudocode:**

```python
import math

def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))

def render_ray(coarse_net, fine_net, proposer, ray_origin, ray_direction, t_near, t_far, N_c, N_f):
    # Step 1: Coarse Sampling
    t_coarse = [t_near + i * (t_far - t_near) / (N_c - 1) for i in range(N_c)]
    p_coarse = [(t - t_near) / (t_far - t_near) for t in t_coarse]
    
    # Query coarse network
    points_coarse = [(ray_origin[0] + t * ray_direction[0], ray_origin[1] + t * ray_direction[1], ray_origin[2] + t * ray_direction[2]) for t in t_coarse]
    density_coarse, features_coarse = coarse_net(points_coarse, ray_direction)
    
    # Step 2 & 3: Proposer Processing
    proposals_raw = proposer(features_coarse, p_coarse)
    
    # Step 4: Position Normalization
    q_fine = [sigmoid(q) for q in proposals_raw]
    
    # Step 5: Fine Sampling
    t_fine = [q * (t_far - t_near) + t_near for q in q_fine]
    
    # Combine and sort samples
    t_all = sorted(t_coarse + t_fine)
    
    # Query fine network
    points_all = [(ray_origin[0] + t * ray_direction[0], ray_origin[1] + t * ray_direction[1], ray_origin[2] + t * ray_direction[2]) for t in t_all]
    density_all, color_all = fine_net(points_all, ray_direction)
    
    # Step 6: Rendering
    dt = [t_all[i+1] - t_all[i] for i in range(len(t_all)-1)]
    dt.append(dt[-1]) # Handle last interval by repeating length
    sigma_dt = [density_all[i] * dt[i] for i in range(len(t_all))]
    
    # Transmittance T_i = exp(-sum_{j=1}^{i-1} sigma_j * dt_j)
    T = []
    cum_sum = 0.0
    for i in range(len(t_all)):
        T.append(math.exp(-cum_sum))
        cum_sum += sigma_dt[i]
        
    alpha = [1.0 - math.exp(-s) for s in sigma_dt]
    w = [T[i] * alpha[i] for i in range(len(t_all))]
    
    color = [sum(w[i] * color_all[i][c] for i in range(len(t_all))) for c in range(3)]
    return color
```

**Edge Cases and Pitfalls:**
*   **Training Instability:** Training the proposer from scratch can be unstable due to lack of supervision; the two-stage training strategy is critical to mitigate this [S1, unofficial].
*   **Precision:** The sigmoid function ensures proposals are in $[0, 1]$, preventing out-of-bounds ray samples.
*   **Degenerate Input:** If the coarse network produces zero density everywhere, the proposer may not receive meaningful features. The pre-training stage addresses instability and lack of supervision when training the proposer module from scratch [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** The proposer adds a small computational overhead compared to the heuristic method, as it involves a neural network forward pass [S1, unofficial]. However, the proposer can learn to focus samples on important regions, potentially allowing for fewer total samples ($N_c + N_f$) to achieve the same quality, thus reducing overall rendering time [S1, unofficial].
*   **Memory Complexity:** The proposer is designed to be small relative to the coarse and fine networks, resulting in negligible additional parameters and computational overhead [S1, unofficial].
*   **Measured Performance:** NeRF-ID achieves superior view synthesis quality over NeRF and state-of-the-art methods on the synthetic Blender benchmark and on par or better performance on real LLFF-NeRF scenes [S1, unofficial].
*   **Scaling:** The method scales with the number of samples $N_c$ and $N_f$ [S1, unofficial]. The proposer's efficiency allows for adaptive filtering of samples, achieving up to 25% saving in computation without significantly sacrificing rendering quality [S1, unofficial].
*   **Strengths:** End-to-end training allows the system to learn optimal sampling strategies [S1, unofficial]. The proposer is small and adds negligible overhead [S1, unofficial].
*   **Limitations:** Training from scratch is unstable, requiring a two-stage strategy [S1, unofficial]. The proposer architecture choice can impact performance [S1, unofficial].
*   **When to Use:** When high-quality view synthesis is required and computational resources allow for the additional training complexity [S1, unofficial].
*   **When Not to Use:** When real-time rendering is required and the overhead of the proposer is unacceptable, or when training data is insufficient for stable end-to-end training [S1, unofficial].

## Background
NeRF-ID was introduced in the paper "NeRF in detail: Learning to sample for view synthesis" [S1, unofficial]. It addresses the limitation of the vanilla coarse-to-fine approach in NeRF, which relies on a heuristic and is not trained end-to-end [S1, unofficial]. The method was developed to improve view synthesis quality by learning a differentiable proposer module [S1, unofficial]. It has been evaluated on the synthetic Blender benchmark and the real LLFF-NeRF scenes [S1, unofficial].

## Sources
[S1] NeRF in detail: Learning to sample for view synthesis, https://doi.org/10.48550/arxiv.2106.05264, fetched 2026-10-27 (unofficial)
