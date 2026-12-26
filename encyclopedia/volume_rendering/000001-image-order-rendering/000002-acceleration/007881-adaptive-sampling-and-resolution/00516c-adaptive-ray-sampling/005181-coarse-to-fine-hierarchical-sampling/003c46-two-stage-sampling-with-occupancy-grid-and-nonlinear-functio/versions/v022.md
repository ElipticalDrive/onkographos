# Two-Stage Sampling with Occupancy Grid and Nonlinear Function

Also called: Hybrid Sampling Strategy, Two-Phase Sampling

## Overview
This method is a sampling strategy for neural implicit surface reconstruction that combines an Occupancy Grid to skip empty regions during a coarse stage and a nonlinear piecewise exponential function to guide sampling points closer to the object surface during a fine stage [S1]. It reduces training time and sample count while maintaining reconstruction quality compared to uniform sampling or standard inverse transform sampling [S1]. Unlike [Coarse-to-Fine NeRF](3406-coarse-to-fine-nerf.md) and [Context-Based Adaptive Ray Sampling with Quadtree Subdivision](8164-context-based-adaptive-ray-sampling-with-quadtree-subdivisio.md), which rely on hierarchical tree structures or proposal networks, this method uses a fixed occupancy grid with a nonlinear weight interpolation [S1]. Unlike [NeuS](8828-terminerf.md) (via its baseline), which uses uniform sampling followed by inverse transform sampling leading to random scatter near the surface, this method uses a nonlinear function to bias samples towards the surface [S1]. Unlike [Instant-NGP](8867-nerf-id.md) (via its baseline), which uses uniform sampling within occupied grid cells, this method uses a nonlinear function to guide sampling within those cells [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Camera parameters (position, direction), RGB images, and optional binary masks for training [S1].
*   **Outputs:** Rendered colors and a reconstructed 3D surface extracted via Marching Cubes [S1].

**Data Structures:**
1.  **Occupancy Grid:** A binary array where each cell indicates whether an object surface intersects that spatial region [S1]. It is used to skip empty cells during ray marching [S1].
2.  **Hash Encoding:** A multi-resolution hash grid with 16 levels, ranging from $2^5$ to $2^{16}$ [S1]. The hash feature size is 2 per level [S1].
3.  **Geometry Network ($F_\theta$):** A Multi-Layer Perceptron (MLP) with 1 layer and hidden size 64 [S1]. It takes the hashed position $\gamma(x)$ as input [S1]. It outputs the Signed Distance Field (SDF) value $f_{sdf}(x)$ and a geometry feature vector $enc$ [S1].
4.  **Appearance Network ($F_\beta$):** An MLP with 2 layers and hidden size 64 [S1]. It takes position $x$, normal $n$, geometry feature $enc$, and direction $d$ as inputs [S1]. The direction $d$ is encoded using Spherical Harmonics (SH) [S1]. It outputs the color $c$ [S1].

**Numbered Steps:**
1.  **Coarse Stage (Occupancy Grid Filtering):** For a given ray, traverse the scene using the Occupancy Grid [S1]. Identify cells marked as occupied (intersecting the object surface) [S1]. Skip sampling in empty cells to avoid invalid computations [S1]. For each sample point $t_i$ along the ray, query the Geometry Network to obtain $f_{sdf}(t_i)$ [S1]. Compute the weight $w(t_i)$ for each sample point using $w(t_i) = T_i \alpha_i$, where $T_i$ is the transmittance and $\alpha_i$ is the opacity derived from the SDF [S1]. The weight $w$ approaches infinity near the surface and 0 away from it [S1].
2.  **Fine Stage (Nonlinear Function Guidance):** For each interval $[t_i, t_{i+1}]$ between coarse samples, define a nonlinear weight function $\hat{w}(s)$ to guide the placement of fine samples [S1]. Let $a = w(t_i)$ and $b = w(t_{i+1})$ [S1]. The source specifies $a \ge 0$ and $b \le 1$ for the formula derivation [S1]. Evaluate $\hat{w}(s)$ to interpolate weights within the interval rather than using constant weights [S1]. This pushes samples closer to the surface where weight is high [S1]. When $a \ll b$, $\hat{w}(s)$ increases rapidly as $s$ approaches 1, concentrating samples near $t_{i+1}$ [S1]. When $a \gg b$, $\hat{w}(s)$ decreases rapidly towards the $b$ endpoint [S1]. Perform Inverse Transform Sampling using the cumulative distribution function derived from $\hat{w}(s)$ to place fine samples within $[t_i, t_{i+1}]$ [S1].
3.  **Rendering and Loss Calculation:** For each fine sample point $x$, compute the normal $n$ using finite differences of the SDF [S1]. Compute the color $c$ using the Appearance Network [S1]. Compute accumulated opacity $O_k$ for ray $k$ [S1]. Calculate the total loss $\mathcal{L}$ [S1]. Update network weights using the AdamW optimizer [S1]. Apply progressive training by updating the multi-resolution hash encoding levels every 1000 iterations [S1].

**Formulas:**
*   **Nonlinear Weight Function:** $\hat{w}(s) = a \left( \frac{b}{a} \right)^s$, where $s \in [0, 1]$ is the normalized position within the interval $[t_i, t_{i+1}]$ [S1].
*   **Normalization Constraint:** $\int_{t_i}^{t_{i+1}} w(t) dt = \int_{0}^{1} \hat{w}(s) ds = \ln b - \ln a$ [S1].
*   **Normal Approximation:** $\nabla f_{sdf}(x) = \frac{f_{sdf}(x + \epsilon) - f_{sdf}(x - \epsilon)}{2\epsilon}$, where $\epsilon$ is the hash grid size [S1]. The normal is $n = \nabla f_{sdf}(x)$ [S1].
*   **Total Loss:** $\mathcal{L} = \mathcal{L}_{color} + \lambda_1 \mathcal{L}_{eik} + \lambda_2 \mathcal{L}_{mask}$ [S1].
*   **Rendering Loss:** $\mathcal{L}_{color} = \sum_{x} (\hat{C}(x) - C(x))^2$, which sums the L2 loss between rendered color $\hat{C}(x)$ and ground truth $C(x)$ over all sample points [S1].
*   **Eikonal Loss:** $\mathcal{L}_{eik} = \sum_{x} (\|\nabla f_{sdf}(x)\| - 1)^2$, which sums the squared difference between the SDF gradient magnitude and 1 [S1].
*   **Mask Loss:** $\mathcal{L}_{mask} = BCE(M_k, \hat{O}_k)$, which computes the Binary Cross-Entropy between mask $M_k$ and accumulated opacity $\hat{O}_k$ [S1].
*   **Accumulated Opacity:** $O_k = \sum_{i=1}^{n} T_{k,i} \alpha_{k,i}$, where $n$ is the number of samples [S1].

**Parameters:**
*   Hash Encoding Levels: 16 levels, ranging from $2^5$ to $2^{16}$ [S1].
*   Hash Feature Size: 2 per level [S1].
*   Geometry MLP Layers: 1 layer [S1].
*   Geometry MLP Hidden Size: 64 [S1].
*   Appearance MLP Layers: 2 layers [S1].
*   Learning Rate: 0.001 for both Geometry Network $F_\theta$ and Appearance Network $F_\beta$ [S1].
*   Optimizer Betas: 0.9 and 0.99 [S1].
*   Regularization Weights: $\lambda_1$ (Eikonal) = 0.1, $\lambda_2$ (Mask) = 0.1 [S1].
*   Progressive Training Update Step: 1000 iterations [S1].
*   Optimizer: AdamW [S1].
*   Training Schedule: Constant factor learning rate decay for the first 5000 iterations, followed by exponential decay [S1].

**Edge Cases and Pitfalls:**
*   **Normal Noise:** Using analytic gradients for normals in NeuS can be noisy; this method uses finite differences for smoother normals [S1].
*   **Low Resolution Grid:** If the Occupancy Grid resolution is low, uniform sampling within occupied cells can still introduce many invalid samples; the nonlinear function mitigates this by biasing samples within the cell [S1].
*   **Input Requirements:** Unlike DoNeRF, this method only requires RGB images, not RGBD [S1].

## Operating characteristics
*   **Time Complexity:** Faster than NeuS due to skipping empty regions via Occupancy Grid and reducing the number of samples needed for convergence [S1]. Faster than Instant-NGP in terms of sampling efficiency within occupied cells due to the nonlinear guidance [S1].
*   **Memory Complexity:** Uses multi-resolution hash encoding, which is memory efficient compared to dense voxel grids [S1].
*   **Performance:** Achieves good surface reconstruction quality (Chamfer Distance) and novel view synthesis (PSNR) on DTU and NeRF Synthetic datasets [S1].
*   **Strengths:** Reduces training time, handles fewer samples effectively, avoids invalid computations in empty space, and biases samples towards surfaces for better geometry recovery [S1].
*   **Limitations:** Relies on the quality of the Occupancy Grid and the effectiveness of the nonlinear function approximation [S1].
*   **When to use:** When efficient training and inference are required for neural implicit surface reconstruction, especially when computational resources are limited [S1].
*   **When not to use:** The method is designed for RGB-only inputs and does not utilize depth guidance, distinguishing it from RGBD-dependent approaches [S1].

## Background
*   **Origin:** Proposed by Siyuan He and Xinglin Liu from Wuyi University, published in March 2024 [S1].
*   **History:** Builds upon [Coarse-to-Fine Hierarchical Sampling](14488-coarse-to-fine-hierarchical-sampling.md) [S1]. Inspired by Instant-NGP for occupancy grids and DoNeRF for nonlinear sampling concepts, but combines them specifically for implicit surface reconstruction without requiring RGBD input [S1].
*   **Usage:** Used for 3D object surface reconstruction and novel view synthesis [S1].

## Sources
[S1] Research on Efficient Sampling of Neural Implicit Surface Reconstruction, https://doi.org/10.12677/csa.2024.143065, fetched 2026-10-29
