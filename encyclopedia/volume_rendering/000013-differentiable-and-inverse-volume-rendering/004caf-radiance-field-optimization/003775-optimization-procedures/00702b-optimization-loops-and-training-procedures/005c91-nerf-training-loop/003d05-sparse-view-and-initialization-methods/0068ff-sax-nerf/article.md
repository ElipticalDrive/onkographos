# SAX-NeRF

Also called: NAF, Neural Attenuation Fields, Structure-Aware X-ray Neural Radiodensity Fields

## Overview
SAX-NeRF is a neural field method for sparse-view Cone-Beam CT (CBCT) reconstruction that models the 3D volume as a continuous radiodensity field, addressing the limitations of standard NeRFs that overlook X-ray penetration and attenuation properties [S2]. It differs from visible-light NeRFs by predicting a scalar radiodensity $\rho$ dependent only on position, rather than view-dependent color and density, and uses a Lineformer backbone to capture internal 3D structures via line-segment attention [S2]. Unlike traditional iterative reconstruction algorithms, it learns a continuous representation from sparse projections, though it is significantly slower than differentiable voxel-based methods like DiffVox [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Inputs:** $K$ sparse 2D X-ray projections $I$. Each projection corresponds to a set of X-ray paths $r(t) = \mathbf{o} + t\mathbf{d}$, where $\mathbf{o}$ is the source, $\mathbf{d}$ is the direction, and $t$ is the distance along the ray.
*   **Outputs:** A continuous radiodensity field $F_{\Theta_L}: \mathbb{R}^3 \rightarrow \mathbb{R}$, where $\rho = F_{\Theta_L}(\mathbf{x})$ represents the radiodensity at point $\mathbf{x}$.

**Data Structures**
*   **Lineformer:** The core neural network. It consists of stacked Line Segment-based Attention Blocks (LSAB).
*   **LSAB Unit:** Contains a fully connected (fc) layer, two Layer Normalization (LN) layers, a Feed-Forward Network (FFN), and a Line Segment-based Multi-head Self-Attention (LS-MSA) module [S2].
*   **LS-MSA:** Splits query, key, and value projections into $k$ heads. For each head $i$, learnable weights $WQ_i, WK_i, WVi \in \mathbb{R}^{C \times C}$ are split into $\mathbf{Q}_i^j, \mathbf{K}_i^j, \mathbf{V}_i^j$ for $j=1 \dots k$ [S2].

**Algorithm Steps**
1.  **Ray Sampling (MLG Strategy):** Use the Masked Local-Global (MLG) strategy to sample a batch of X-rays $\mathcal{R}$ landing on the 2D projections. This extracts contextual and geometric information from the 2D projection space [S2].
2.  **Point Sampling:** For each X-ray $r \in \mathcal{R}$, sample $N$ point positions $\mathcal{P} = \{\mathbf{p}_1, \dots, \mathbf{p}_N\} \in \mathbb{R}^{N \times 3}$ along the ray path between near bound $t_n$ and far bound $t_f$ [S2].
3.  **Radiodensity Prediction:** Feed the point positions $\mathcal{P}$ into the Lineformer $F_{\Theta_L}$ to produce the radiodensity values $\mathcal{D} = \{\rho_1, \dots, \rho_N\}$ for each point [S2].
4.  **Rendering (Beer-Lambert Law):** Compute the predicted intensity $I_{pred}(r)$ for each X-ray using the discrete approximation of the Beer-Lambert law [S2]:
    $$ I_{pred}(r) = I_0 \cdot \exp\left(-\sum_{i=1}^{N} \rho_i \cdot \Delta t_i\right) $$
    where $I_0$ is the initial intensity, $\rho_i$ is the radiodensity at point $i$, and $\Delta t_i$ is the step size along the ray [S2].
5.  **Loss Calculation:** Minimize the difference between $I_{pred}(r)$ and the ground-truth intensity $I_{gt}(r)$ from the input projections. The ground-truth intensity is defined as:
    $$ I_{gt}(r) = I_0 \cdot \exp\left(-\int_{t_n}^{t_f} \rho(r(t)) dt\right) $$
    [S2].

**Parameters**
*   $N$: Number of points sampled per ray. Not given in the sources.
*   $k$: Number of attention heads in LS-MSA. Not given in the sources.
*   $C$: Channel dimension in LSAB. Not given in the sources.

**Edge Cases and Pitfalls**
*   **Precision:** The exponential integration in the Beer-Lambert law can lead to vanishing gradients if the total attenuation is high. Standard NeRF sampling strategies (e.g., stratified sampling) are not explicitly described; the MLG strategy focuses on 2D projection context [S2].
*   **Boundaries:** The near ($t_n$) and far ($t_f$) bounds must be correctly defined for each ray to ensure the integration covers the object of interest [S2].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def sax_nerf_forward(projections, camera_params, lineformer, num_points):
    """
    Forward pass for SAX-NeRF.
    projections: List of 2D X-ray images.
    camera_params: List of (origin, direction) tuples for each projection.
    lineformer: The SAX-NeRF Lineformer model.
    num_points: N, number of points sampled per ray.
    """
    batch_loss = 0.0
    # 1. Sample rays using Masked Local-Global (MLG) strategy
    # The MLG strategy selects rays based on 2D projection context.
    # Returns a list of ray objects, each containing origin, direction, and bounds.
    rays = mlg_ray_sampling(projections, camera_params)
    
    for ray in rays:
        origin = ray.origin
        direction = ray.direction
        t_near = ray.t_near
        t_far = ray.t_far
        ground_truth_intensity = ray.gt_intensity
        initial_intensity = ray.initial_intensity # I_0
        
        # 2. Sample N points along the ray
        # Uniformly or stratified sampling between t_near and t_far
        t_values = linspace(t_near, t_far, num_points)
        points = origin + t_values[:, None] * direction # Shape: (N, 3)
        
        # 3. Compute step sizes for integration
        # Delta t is the distance between consecutive points
        if num_points > 1:
            dt = t_values[1:] - t_values[:-1]
            # Use midpoints for integration if using trapezoidal, 
            # but standard NeRF often uses left/right or midpoint.
            # Assuming simple Riemann sum with point values.
            # We need radiodensity at each point.
        else:
            dt = t_far - t_near
            
        # 4. Feed points into Lineformer to get radiodensity
        # lineformer expects shape (N, 3)
        radiodensities = lineformer(points) # Shape: (N,)
        
        # 5. Render intensity using Beer-Lambert law
        # I_pred = I_0 * exp(- sum(rho_i * dt_i))
        # Note: dt should correspond to the segment associated with rho_i.
        # If using N points, we typically associate rho_i with segment [t_i, t_{i+1}]
        # or use a differentiable volume rendering formulation.
        # Based on [S2], it is a direct discretization.
        
        # Simple approximation: sum of rho * dt
        # If dt is constant:
        total_attenuation = sum(radiodensities * dt) # Element-wise mult and sum
        
        predicted_intensity = initial_intensity * exp(-total_attenuation)
        
        # 6. Compute loss (e.g., MSE)
        loss = (predicted_intensity - ground_truth_intensity) ** 2
        batch_loss += loss
        
    return batch_loss / len(rays)
```

## Subtopics

### [DIF-Net](19518-dif-net.md)
DIF-Net is a supervised deep learning method for sparse-view Cone-Beam CT (CBCT) reconstruction that formulates the CT volume as a continuous intensity field $g: \mathbb{R}^3 \rightarrow \mathbb{R}$, regressing the intensity value $v$ of an arbitrary 3D point $p$ from $K$ 2D projections $I$. Unlike NeRF-based methods that require per-patient optimization, DIF-Net learns prior knowledge from a large dataset, enabling high-quality reconstruction from extremely sparse views ($\le 10$) without per-scan training. It differs from voxel-based methods by avoiding 3D CNNs for feature decoding, thereby reducing memory requirements and enabling scalable output resolutions without model retraining.

## Operating characteristics
*   **Time Complexity:** SAX-NeRF is computationally expensive. It takes approximately 10.3 hours to reconstruct a volume from 60 input views on an RTX A6000 GPU [S1, unofficial].
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** On 30-60 views, SAX-NeRF achieves higher PSNR than DiffVox [S1, unofficial]. However, across other view counts and metrics, DiffVox outperforms SAX-NeRF in both reconstruction and novel view synthesis [S1, unofficial].
*   **Strengths:** Captures 2D and 3D structures in X-ray imaging better than existing NeRF methods by explicitly modeling radiodensity and using Lineformer for structural dependencies [S2].
*   **Limitations:** Prohibitively slow for real-world deployment compared to differentiable voxel-based methods like DiffVox, which take no more than 5 minutes for any number of views on the same hardware [S1, unofficial].
*   **When to use:** When high-fidelity reconstruction from sparse views is required and computational time is not a constraint, or as a baseline for comparison in research [S1, unofficial].
*   **When not to use:** When real-time or near-real-time reconstruction is needed, or when deploying on clinical scanners with strict time limits [S1, unofficial].

## Background
SAX-NeRF was proposed to address the limitations of existing NeRF methods in X-ray imaging, which often overlook the physical properties of X-ray penetration and attenuation [S2]. It introduces a Structure-Aware X-ray Neural Radiodensity Fields framework, utilizing a Lineformer backbone to model dependencies within each line segment of an X-ray [S2]. The method was evaluated on a large-scale dataset called X3D, covering wider X-ray applications [S2]. It is cited as a baseline in evaluations of differentiable voxel-based methods like DiffVox [S1, unofficial].

## Sources
[S1] Differentiable Voxel-based X-ray Rendering Improves Sparse-View 3D CBCT Reconstruction, https://doi.org/10.48550/arxiv.2411.19224, fetched 2026-10-26 (unofficial)
[S2] Structure-Aware Sparse-View X-Ray 3D Reconstruction, https://doi.org/10.1109/cvpr52733.2024.01062, fetched 2026-10-26
