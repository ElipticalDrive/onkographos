# Adaptive Offset Masking

Also called: Learnable Binary Masking for Anchors and Offsets

## Overview
Adaptive Offset Masking is a pruning strategy that uses learnable binary masks to eliminate invalid Gaussians and their parent anchors, integrating the mask directly into the rate calculation for adaptive updates without requiring extra loss terms [S1]. It distinguishes itself from static pruning methods by allowing the mask ratio to be adaptively adjusted according to the compression rate via backpropagation, thereby balancing fidelity and bit consumption dynamically [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Learnable features $\mathbf{f}_i^m \in \mathbb{R}^K$ for each anchor $i$, where $K$ is the number of Gaussian offsets per anchor [S1]. Threshold $\epsilon_m$ for mask generation [S1]. Trade-off hyperparameter $\lambda$ [S1].
*   **Outputs:** Binary Gaussian-level masks $m_{i,k}$, binary anchor-level masks $m_i^a$, and updated entropy loss $L_{\text{entropy}}$ [S1].

**Data Structures:**
*   $\mathbf{f}_i^m$: A vector of size $K$ containing learnable features used to determine the validity of each offset within anchor $i$ [S1].
*   $m_{i,k}$: A binary scalar (0 or 1) indicating if the $k$-th offset of anchor $i$ is valid [S1].
*   $m_i^a$: A binary scalar indicating if anchor $i$ is valid [S1].

**Numbered Steps:**
1.  **Gaussian-Level Mask Generation:** For each anchor $i$, compute the Gaussian-level mask $m_i$ using the learnable feature $\mathbf{f}_i^m$ and a sigmoid function with straight-through estimation [S1].
2.  **Anchor-Level Mask Derivation:** Compute the average offset mask ratio $\overline{m}_i$ for anchor $i$ [S1]. Derive the anchor-level mask $m_i^a$ from $\overline{m}_i$ [S1].
3.  **Pruning Logic:** If all offsets in an anchor are pruned ($m_i = \mathbf{0}$), the anchor is removed entirely from the rendering pipeline, including its position $\mathbf{x}_a$, covariance $\mathbf{A}$, and mask features $\mathbf{m}$ [S1].
4.  **Rendering Application:** Apply the Gaussian-level mask to the opacity $\alpha_{i,k}$ and scale $s_{i,k}$ of each Gaussian during rendering: $m_{i,k} \alpha_{i,k}$ and $m_{i,k} s_{i,k}$ [S1].
5.  **Entropy Loss Calculation:** Include both Gaussian-level and anchor-level masks in the bit consumption calculation for the entropy loss $L_{\text{entropy}}$ [S1].

**Formulas:**
The Gaussian-level mask $m_i$ is defined as [S1]:
$$m_i = \text{sg}(\mathbb{1}[\text{Sig}(\mathbf{f}_i^m) > \epsilon_m] - \text{Sig}(\mathbf{f}_i^m)) + \text{Sig}(\mathbf{f}_i^m) - \mathbf{0}$$
where:
*   $\text{sg}$ is the stop-gradient operator [S1].
*   $\text{Sig}$ is the sigmoid function [S1].
*   $\mathbf{f}_i^m \in \mathbb{R}^K$ is the learnable feature [S1].
*   $\epsilon_m$ is a threshold [S1].
*   $\mathbb{1}[\cdot]$ is the indicator function [S1].
*   A value of 1 in $m$ indicates the corresponding Gaussian offset is valid, while 0 denotes invalid [S1].

The anchor-level mask $m_i^a$ is derived from the average offset mask ratio $\overline{m}_i$ [S1]:
$$m_i^a = \text{sg}(\mathbb{1}[\overline{m}_i > 0] - \overline{m}_i) + \overline{m}_i$$
where:
$$\overline{m}_i = \frac{1}{K} \sum_{k=1}^K m_{i,k}$$
If $\overline{m}_i = 0$, the anchor is pruned [S1].

The entropy loss $L_{\text{entropy}}$ is defined as [S1]:
$$L_{\text{entropy}} = \sum_i^N b_i$$
where $b_i$ is the bit consumption of the $i$-th anchor:
$$b_i = m_i^a \sum_{\mathbf{f} \in \{\mathbf{f}^a, \mathbf{l}\}} \sum_{j=1}^{D^f} \left( -\log_2 p(\hat{\mathbf{f}}_{i,j}) \right) + m_i^a \sum_{\mathbf{f} \in \{\mathbf{o}\}} \sum_{k=1}^K m_{i,k} \sum_{j=1}^3 \left( -\log_2 p(\hat{\mathbf{f}}_{i,3k+j}) \right)$$
where:
*   $N$ is the total number of anchors [S1].
*   $\mathbf{f}^a$ and $\mathbf{l}$ represent anchor attributes and scaling factors [S1].
*   $\mathbf{o}$ represents opacity attributes [S1].
*   $D^f$ is the dimensionality of the features [S1].
*   $p(\hat{\mathbf{f}})$ is the estimated probability of the quantized feature [S1].

**Parameters:**
*   $\lambda$: Trade-off hyperparameter balancing rate and fidelity in the overall loss function [S1].
*   $\epsilon_m$: Threshold for mask generation [S1].

**Edge Cases and Pitfalls:**
*   If all offsets associated with an anchor are pruned, the anchor becomes irrelevant for rendering and must be entirely removed to save parameters [S1].
*   The method eliminates the need to manually adjust the mask loss weight across different rate-distortion trade-off points, which was previously tedious and difficult to optimize effectively [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))

def compute_gaussian_mask(f_m, epsilon_m):
    """
    Compute Gaussian-level mask for an anchor using straight-through estimation.
    Args:
        f_m: Learnable feature vector of size K.
        epsilon_m: Threshold for mask generation.
    Returns:
        m: Binary mask vector of size K.
    """
    sig = [sigmoid(f) for f in f_m]
    # Forward pass: binary indicator based on threshold
    # Backward pass: gradient flows through sig (straight-through estimator)
    m = [1.0 if s > epsilon_m else 0.0 for s in sig]
    return m

def compute_anchor_mask(m_gaussian):
    """
    Compute anchor-level mask from Gaussian-level masks.
    Args:
        m_gaussian: Binary mask vector of size K.
    Returns:
        m_a: Binary anchor mask.
    """
    avg_m = sum(m_gaussian) / len(m_gaussian)
    # Forward pass: binary indicator based on threshold
    # Backward pass: gradient flows through avg_m (straight-through estimator)
    m_a = 1.0 if avg_m > 0 else 0.0
    return m_a

def apply_mask_to_rendering(alpha, scale, m_gaussian):
    """
    Apply Gaussian-level mask to opacity and scale.
    Args:
        alpha: Opacity vector of size K.
        scale: Scale vector of size K.
        m_gaussian: Binary mask vector of size K.
    Returns:
        masked_alpha, masked_scale
    """
    return [m * a for m, a in zip(m_gaussian, alpha)], \
           [m * s for m, s in zip(m_gaussian, scale)]

def compute_entropy_loss(anchors, masks):
    """
    Compute entropy loss including mask information.
    Args:
        anchors: List of anchor objects with attributes f_a, l, o, and prob_estimate method.
        masks: Dictionary with anchor masks m_a and Gaussian masks m_g.
    Returns:
        L_entropy: Total entropy loss.
    """
    L_entropy = 0.0
    for i, anchor in enumerate(anchors):
        m_a = masks['anchor'][i]
        m_g = masks['gaussian'][i]
        
        # Bit consumption for anchor attributes f^a and l
        bits_a = 0.0
        for attr in [anchor.f_a, anchor.l]:
            for j in range(len(attr)):
                bits_a += -math.log2(anchor.prob_estimate(attr[j]))
        
        # Bit consumption for opacity attributes o
        bits_o = 0.0
        for k in range(len(m_g)):
            if m_g[k] > 0:
                for j in range(3):
                    bits_o += -math.log2(anchor.prob_estimate(anchor.o[3 * k + j]))
        
        # Formula: b_i = m_a * bits_a + m_a * bits_o
        b_i = m_a * bits_a + m_a * bits_o
        L_entropy += b_i
    return L_entropy
```

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Not given in the sources.
*   **Scaling:** Not given in the sources.
*   **Strengths:** Allows adaptive mask ratio adjustment according to the rate via backpropagation, eliminating the need for manual tuning of mask loss weights across different RD trade-off points [S1]. Enhances parameter savings by encouraging anchor pruning [S1].
*   **Limitations:** Requires maintaining learnable features $\mathbf{f}_i^m$ and probability estimation models for entropy coding [S1].
*   **When to use:** When compressing 3D Gaussian Splatting models and needing adaptive pruning to balance fidelity and bit consumption [S1].
*   **When not to use:** When static pruning is sufficient or when probability estimation models cannot be integrated into the training pipeline [S1].

## Background
The technique originates from the HAC++ paper, which introduces learnable binary masks for pruning Gaussians and anchors while integrating them into rate calculation for adaptive updates [S1]. It is applied within differentiable 3D Gaussian Splatting training pipelines to control sparsity and compression rate jointly [S1].

## Sources
[S1] HAC++: Towards 100X Compression of 3D Gaussian Splatting, https://doi.org/10.1109/tpami.2025.3594066, fetched 2026-10-28
