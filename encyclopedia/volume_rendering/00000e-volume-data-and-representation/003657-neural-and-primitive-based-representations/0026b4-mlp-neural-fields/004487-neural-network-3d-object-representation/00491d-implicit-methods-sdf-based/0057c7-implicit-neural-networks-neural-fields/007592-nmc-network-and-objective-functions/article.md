# NMC Network and Objective Functions

Also called: NMC loss functions, NMC training

## Overview
The NMC (Neural Marching Cubes) network and objective functions define the architecture and training losses for predicting discrete boolean occupancy and continuous float vertex offsets from an implicit field input [S1]. It solves the problem of generating high-quality meshes from neural implicit representations by decoupling the prediction of topology and geometry into two separate networks, avoiding manual loss weighting [S1]. It differs from standard implicit neural fields by explicitly predicting the parameters required for the Marching Cubes tessellation algorithm rather than just a scalar field value [S1].

## How it works
**Inputs and Outputs**
*   **Input:** An array of implicit field values $I_s$ for a shape $s$, which can be Signed Distance Field (SDF) values or binary voxel values [S1].
*   **Outputs:**
    *   Boolean array $D_s = f_B(I_s)$, representing voxel occupancy [S1].
    *   Float array $H_s = f_F(I_s)$, representing vertex offsets for Marching Cubes tessellation [S1].
*   **Ground Truth:**
    *   Boolean array $B_s$ [S1].
    *   Float array $F_s$ [S1].
    *   Masks $M_{B_s}$ and $M_{F_s}$ indicating valid values in the ground truth arrays [S1].

**Data Structures**
The method uses two distinct 3D convolutional neural networks based on a 3D ResNet variant [S1].
1.  **Boolean Network ($f_B$):** Predicts $D_s$ [S1].
2.  **Float Network ($f_F$):** Predicts $H_s$ [S1].
*   **SDF Input Configuration:** Backbone receptive field size is $7^3$ [S1].
*   **Binary Voxel Input Configuration:** Receptive field size is enlarged to $15^3$ to reduce shape ambiguity [S1].

**Objective Functions**
The method trains the two networks independently to avoid the tedious process of tuning a combined loss weighting parameter [S1].

1.  **Boolean Loss ($L_{bool}$):** Binary cross entropy [S1].
    $$L_{bool} = \mathbb{E}_{s \sim \mathcal{S}} \| - M_{B_s}(B_s \log(D_s) + (1 - B_s) \log(1 - D_s)) \|_1$$
    Where $\mathcal{S}$ is the shape dataset, multiplication is element-wise, and $\| \cdot \|_1$ is the L1 norm [S1].

2.  **Float Loss ($L_{float}$):** Mean squared error [S1].
    $$L_{float} = \mathbb{E}_{s \sim \mathcal{S}} \| M_{F_s}(F_s - H_s) \|_2^2$$
    Where $\| \cdot \|_2^2$ denotes the squared L2 norm, which the source formulates as the mean squared error loss [S1].

3.  **Smooth Float Loss ($L_{float}^*$):** Applied only when inputs are binary voxels [S1].
    $$L_{float}^* = L_{float} + \gamma L_{smooth}$$
    Where $\gamma = 10$ [S1].

4.  **Smoothness Term ($L_{smooth}$):** Encourages output surfaces to align with coordinate axes [S1].
    $$L_{smooth} = \mathbb{E}_{s \sim \mathcal{S}} \sum_{(u,v) \in E_s} \| \mathbb{1}(|F_s^u - F_s^v| < \sigma) \cdot (H_s^u - H_s^v) \|_2^2$$
    Where $E_s$ is the set of edges in the ground truth mesh, $F_s^u$ and $H_s^u$ are the ground truth and predicted coordinates of vertex $u$, $\mathbb{1}(\cdot)$ is an indicator function converting true/false to 1/0, and $\sigma = 0.0002$ is the threshold [S1]. The tessellation is determined solely by the boolean part, so the ground truth boolean part is used when training the float network [S1].

**Parameters**
*   $\sigma = 0.0002$ [S1].
*   $\gamma = 10$ [S1].

**Pitfalls and Edge Cases**
*   **Binary Voxel Ambiguity:** Binary voxel inputs contain considerable ambiguities regarding possible shapes [S1]. This is mitigated by the larger $15^3$ receptive field and the smoothness term [S1].
*   **Loss Weighting:** Summing $L_{bool}$ and $L_{float}$ with a single weighting parameter is discouraged due to tuning difficulty [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def compute_boolean_loss(D_s, B_s, M_B_s):
    """Computes L_bool for a single shape s."""
    # Clamp to avoid log(0); D_s represents predicted probabilities
    D_clamped = np.clip(D_s, 1e-7, 1 - 1e-7)
    term = -M_B_s * (B_s * np.log(D_clamped) + (1 - B_s) * np.log(1 - D_clamped))
    # L1 norm sum; expectation over S is handled by averaging over training batches
    return np.sum(np.abs(term))

def compute_float_loss(H_s, F_s, M_F_s):
    """Computes L_float for a single shape s."""
    diff = M_F_s * (F_s - H_s)
    # Squared L2 norm sum; expectation over S is handled by averaging over training batches
    return np.sum(np.square(diff))

def compute_smoothness_term(H_s, F_s, E_s, sigma=0.0002):
    """Computes L_smooth for a single shape s."""
    smooth_loss = 0.0
    for u, v in E_s:
        gt_diff = np.abs(F_s[u] - F_s[v])
        # Indicator function: 1 if condition true, else 0
        if np.all(gt_diff < sigma):
            pred_diff = H_s[u] - H_s[v]
            smooth_loss += np.sum(np.square(pred_diff))
    return smooth_loss

def forward_and_compute_losses(I_s, B_s, F_s, M_B_s, M_F_s, E_s, is_binary_voxel=False):
    """Simulates forward pass and loss computation for NMC."""
    # Network architectures: 3D ResNet variants
    # Receptive field: 7^3 for SDF, 15^3 for binary voxel
    receptive_field = 15**3 if is_binary_voxel else 7**3

    # Forward pass through separate networks
    D_s = f_B(I_s)  # Boolean network output
    H_s = f_F(I_s)  # Float network output

    # Compute base losses
    loss_bool = compute_boolean_loss(D_s, B_s, M_B_s)
    loss_float = compute_float_loss(H_s, F_s, M_F_s)

    if is_binary_voxel:
        gamma = 10
        loss_smooth = compute_smoothness_term(H_s, F_s, E_s, sigma=0.0002)
        total_loss = loss_bool + loss_float + gamma * loss_smooth
    else:
        total_loss = loss_bool + loss_float

    return total_loss
```

## Operating characteristics
*   **Time and Memory Complexity:** Training directly with dense point clouds is computationally intractable due to time and memory costs [S1]. The NMC network avoids this by predicting voxel-level parameters, improving efficiency over dense point cloud optimization [S1].
*   **Strengths:** Decoupling boolean and float predictions eliminates manual loss weighting [S1]. The smoothness term effectively reduces ambiguities in binary voxel inputs [S1].
*   **Limitations:** The method requires ground truth mesh edges for the smoothness term calculation [S1]. It is specifically designed for the Marching Cubes tessellation context [S1].
*   **When to use:** When generating meshes from implicit fields using Marching Cubes, particularly with binary voxel inputs where ambiguity is a concern [S1].
*   **When not to use:** When using SDF inputs with small receptive fields and not requiring the specific smoothness alignment with coordinate axes [S1].

## Background
The NMC network and objective functions were introduced in the "Neural Marching Cubes" paper [S1]. The method addresses the limitations of training neural networks directly with optimization objectives on dense point clouds, which are computationally expensive [S1]. It builds on implicit neural networks [Parent].

## Sources
[S1] Neural marching cubes, https://doi.org/10.1145/3478513.3480518, fetched 2026-10-26
