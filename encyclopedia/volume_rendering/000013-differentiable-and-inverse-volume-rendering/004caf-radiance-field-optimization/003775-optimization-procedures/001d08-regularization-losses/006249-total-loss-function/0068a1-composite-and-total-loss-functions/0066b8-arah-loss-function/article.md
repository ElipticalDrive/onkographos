# ARAH Loss Function

Also called: ARAH Total Loss

## Overview
The ARAH loss function is the composite training objective for the ARAH model, combining RGB color loss, Eikonal regularization, off-surface point loss, an inside point loss, and a skinning loss [S1]. It distinguishes itself from standard radiance field losses by incorporating geometric constraints tailored to articulated human meshes, specifically leveraging the canonical SMPL mesh for off-surface and inside point sampling [S1].

## How it works

### Inputs and Outputs
**Inputs:**
*   $P$: Set of all pixels sampled from a training image [S1].
*   $I_p \in [0, 1]^3$: Ground-truth RGB value for pixel $p \in P$ [S1].
*   $\hat{\mathbf{x}}^{(p)}$: Canonical 3D position corresponding to pixel $p$ [S1].
*   $\mathbf{n}^{(p)}$: Surface normal at $\hat{\mathbf{x}}^{(p)}$ [S1].
*   $\mathbf{v}^{(p)}$: View direction at $\hat{\mathbf{x}}^{(p)}$ [S1].
*   $\mathbf{z}$: Local latent code [S1].
*   $\mathcal{Z}$: Global latent code [S1].
*   $\hat{\mathbf{X}}_{\text{eik}}$: Set of 1024 points sampled in the range $[-1, 1]^3$ in canonical space [S1].
*   $\hat{\mathbf{X}}_{\text{off}}$: Set of 1024 points in canonical space whose distance to the canonical SMPL mesh is greater than 20cm [S1].
*   $\hat{\mathbf{X}}_{\text{in}}$: Set of 1024 points in canonical space that are inside the canonical SMPL mesh and whose distance to the SMPL surface is greater than 1cm [S1].

**Outputs:**
*   $\mathcal{L}$: Scalar total loss value [S1].

### Data Structures
The method relies on two neural network functions [S1]:
1.  $f_{\sigma_f}(\hat{\mathbf{x}})$: Predicts the signed distance value (SDF) at canonical position $\hat{\mathbf{x}}$.
2.  $f_{\sigma_c}(\hat{\mathbf{x}}, \mathbf{n}, \mathbf{v}, \mathbf{z}, \mathcal{Z})$: Predicts the RGB color value given canonical position, normal, view direction, and latent codes.

### Formulas
The total loss is a weighted sum of five terms [S1]:

$$
\mathcal{L} = \lambda_C \cdot \mathcal{L}_C + \lambda_E \cdot \mathcal{L}_E + \lambda_O \cdot \mathcal{L}_O + \lambda_I \cdot \mathcal{L}_I + \lambda_S \cdot \mathcal{L}_S
$$

Where:

1.  **RGB Color Loss ($\mathcal{L}_C$)**: Measures the difference between rendered and ground truth colors [S1].
    $$
    \mathcal{L}_C = \frac{1}{|P|} \sum_{p \in P} \left| f_{\sigma_c}(\hat{\mathbf{x}}^{(p)}, \mathbf{n}^{(p)}, \mathbf{v}^{(p)}, \mathbf{z}, \mathcal{Z}) - I_p \right|
    $$

2.  **Eikonal Regularization ($\mathcal{L}_E$)**: Enforces that the gradient of the SDF has unit norm [S1].
    $$
    \mathcal{L}_E = \frac{1}{|P|} \sum_{\hat{\mathbf{x}} \in \hat{\mathbf{X}}_{\text{eik}}} \left| \| \nabla_{\hat{\mathbf{x}}} f_{\sigma_f}(\hat{\mathbf{x}}) \|_2 - 1 \right|
    $$

3.  **Off-surface Point Loss ($\mathcal{L}_O$)**: Penalizes points far from the surface [S1].
    $$
    \mathcal{L}_O = \frac{1}{|P|} \sum_{\hat{\mathbf{x}} \in \hat{\mathbf{X}}_{\text{off}}} \exp \left (-1e2 \cdot f_{\sigma_f}(\hat{\mathbf{x}}) \right )
    $$

4.  **Inside Point Loss ($\mathcal{L}_I$)**: Penalizes points inside the mesh [S1].
    $$
    \mathcal{L}_I = \frac{1}{|P|} \sum_{\hat{\mathbf{x}} \in \hat{\mathbf{X}}_{\text{in}}} \text{sigmoid} \left ( 5e3 \cdot f_{\sigma_f}(\hat{\mathbf{x}}) \right )
    $$

5.  **Skinning Loss ($\mathcal{L}_S$)**: Defined in the source but the specific formula is not provided in the excerpt [S1].

### Parameters
*   $\lambda_C, \lambda_E, \lambda_O, \lambda_I, \lambda_S$: Weighting coefficients for the respective loss terms [S1]. Typical values are not provided in the sources [S1].
*   $1e2$: Constant multiplier in $\mathcal{L}_O$ (100) [S1].
*   $5e3$: Constant multiplier in $\mathcal{L}_I$ (5000) [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_arah_loss(
    pixels: List[int],
    ground_truth_rgbs: List[Tuple[float, float, float]],
    canonical_positions: List[Tuple[float, float, float]],
    normals: List[Tuple[float, float, float]],
    view_directions: List[Tuple[float, float, float]],
    latent_codes: List[Tuple[float, ...]],
    global_latent_codes: List[Tuple[float, ...]],
    sdf_network: Callable,
    color_network: Callable,
    smpl_mesh: Mesh,
    lambda_c: float,
    lambda_e: float,
    lambda_o: float,
    lambda_i: float,
    lambda_s: float
) -> float:
    """
    Computes the ARAH total loss.
    
    Args:
        pixels: List of pixel indices or objects.
        ground_truth_rgbs: List of RGB tuples in [0, 1].
        canonical_positions: List of 3D canonical positions.
        normals: List of surface normals.
        view_directions: List of view directions.
        latent_codes: List of local latent codes.
        global_latent_codes: List of global latent codes.
        sdf_network: Network predicting SDF values.
        color_network: Network predicting RGB values.
        smpl_mesh: Canonical SMPL mesh object for distance queries.
        lambda_c, lambda_e, lambda_o, lambda_i, lambda_s: Loss weights.
        
    Returns:
        Total loss scalar.
    """
    N = len(pixels)
    
    # 1. RGB Color Loss
    predicted_rgbs = [color_network(x, n, v, z, Z) for x, n, v, z, Z in zip(canonical_positions, normals, view_directions, latent_codes, global_latent_codes)]
    l_c = sum(abs(pc - gt) for pc, gt in zip(predicted_rgbs, ground_truth_rgbs)) / N
    
    # 2. Eikonal Regularization
    # Sample 1024 points in [-1, 1]^3 (sampling method not specified in sources)
    x_eik = sample_points_in_box(1024)
    grad_eik = [compute_gradient(sdf_network, x) for x in x_eik]
    # Source divides sum by |P| (N), not by number of eikonal points
    l_e = sum(abs(norm(g) - 1.0) for g in grad_eik) / N
    
    # 3. Off-surface Point Loss
    # Sample 1024 points > 20cm from SMPL mesh (sampling method not specified in sources)
    x_off = sample_points_far_from_mesh(smpl_mesh, 1024, min_dist=20.0)
    sdf_off = [sdf_network(x) for x in x_off]
    # Source divides sum by |P| (N)
    l_o = sum(exp(-100.0 * s) for s in sdf_off) / N
    
    # 4. Inside Point Loss
    # Sample 1024 points inside mesh, > 1cm from surface (sampling method not specified in sources)
    x_in = sample_points_inside_mesh(smpl_mesh, 1024, min_dist=1.0)
    sdf_in = [sdf_network(x) for x in x_in]
    # Source divides sum by |P| (N)
    l_i = sum(sigmoid(5000.0 * s) for s in sdf_in) / N
    
    # 5. Skinning Loss
    # Formula not provided in the sources [G]
    l_s = 0.0
    
    return lambda_c * l_c + lambda_e * l_e + lambda_o * l_o + lambda_i * l_i + lambda_s * l_s
```

### Edge Cases and Pitfalls
*   **Normalization**: The source formulas divide the sums for $\mathcal{L}_E, \mathcal{L}_O, \mathcal{L}_I$ by $|P|$ (number of pixels) rather than the number of sampled points (1024) [S1].

## Subtopics

### Inside Point Loss
A regularization term that penalizes SDF values for points inside the canonical SMPL mesh [S1]. It is distinguished by its specific sampling constraint relative to the SMPL surface and its sigmoid scaling [S1]. Not given in the sources.

### Off-surface Point Loss
A regularization term that penalizes SDF values for points far from the surface to enforce positive SDF values [S1]. It is distinguished by its exponential scaling and distance threshold relative to the SMPL mesh [S1]. Not given in the sources.

### Eikonal Regularization
A standard SDF regularization term enforcing that the gradient of the SDF has unit norm [S1]. It is distinguished by its uniform sampling in the canonical bounding box $[-1, 1]^3$ [S1]. Not given in the sources.

## Operating characteristics
Not given in the sources.

## Background
The ARAH loss function is defined in the ARAH (Animatable Volume Rendering of Articulated Human SDFs) paper [S1]. It builds upon differentiable volume rendering and signed distance function representations [S1]. It integrates Eikonal regularization [S1] and geometric constraints derived from the SMPL human body model [S1].

## Sources

[S1] ARAH: Animatable Volume Rendering of Articulated Human SDFs, https://doi.org/10.1007/978-3-031-19824-3_1, fetched 2026-10-26
