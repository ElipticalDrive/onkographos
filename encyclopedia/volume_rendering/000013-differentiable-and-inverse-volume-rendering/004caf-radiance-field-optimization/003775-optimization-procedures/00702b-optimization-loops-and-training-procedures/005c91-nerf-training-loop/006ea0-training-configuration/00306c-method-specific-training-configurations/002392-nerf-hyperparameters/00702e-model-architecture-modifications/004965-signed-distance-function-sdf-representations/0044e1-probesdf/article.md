# ProbeSDF

Also called: Light Field Probes For Neural Surface Reconstruction

## Overview
ProbeSDF is a neural surface reconstruction method that decouples spatial and angular light field components using two volumetric grids of different resolutions to achieve real-time rendering and fast training [S1]. It replaces the core appearance and decoding model of standard SDF approaches by storing angular features as spherical harmonic light field probes in a coarser grid, while encoding high-frequency spatial texture in a finer grid [S1]. This separation exploits the hypothesis that angular components (lighting/environment) are predominantly extrinsic and locally invariant to parallax, allowing them to be encoded at a lower spatial resolution than intrinsic spatial texture [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Multi-view images and camera poses [S1].
*   **Outputs:** Optimized SDF values, spatial feature grid, angular feature grid (probes), and optionally per-camera bias vectors [S1]. The method produces rendered colors $C$ via volumetric integration [S1].

**Data Structures:**
1.  **SDF Grid:** A sparse voxel grid storing implicit SDF values $s(\mathbf{x})$ and derived surface normals $\mathbf{n} = \nabla s(\mathbf{x})$ [S1].
2.  **Spatial Feature Grid ($F_s$):** A high-resolution grid using planar factorization [S1]. Each $16^3$ tile stores three orthogonal $16 \times 16$ planes, each containing $n_s$ coefficients, totaling $3 \times 16 \times 16 \times n_s$ coefficients per tile [S1].
3.  **Angular Feature Grid (Probes, $F_a$):** A coarser grid storing spherical harmonic (SH) coefficients [S1]. Each $16^3$ tile contains $8 \times l^2 \times n_a$ SH features, corresponding to $n_a$ SH vectors of order $l$ stored at the 8 tile corners [S1]. Probes at shared corners are duplicated in memory but maintain shared values to benefit from hardware-accelerated interpolation [S1].
4.  **Per-Camera Bias Vectors:** Optional vectors trained per camera to handle inconsistent shadows or large exposure changes [S1].

**Parameters:**
*   $n_s$: Number of spatial coefficients per probe dimension. Typical value: 4 or 8 [S1].
*   $n_a$: Number of angular features. Typical value: 4 or 8 [S1].
*   $l$: Spherical harmonic order. Maximum supported: 4 (16 coefficients). Typical value: 4 [S1].
*   MLP: 2 hidden layers with 32 neurons, ReLU activations, and a sigmoid activation for the last layer [S1].
*   Grid Resolutions: DTU ($1000^3$), BlendedMVS ($666^3$), MVMannequins ($2500 \times 1250 \times 2500$, 2 mm/voxel), ActorsHQ ($3000 \times 4000 \times 3000$, 0.6 mm/voxel) [S1].

**Formulas:**
The physical radiance is defined by the rendering equation:
$$C = \int_{\Omega} f_r(\mathbf{v}, \omega, \mathbf{x}) L(\omega, \mathbf{x}) (\omega \cdot \mathbf{n}) d\omega$$
where $f_r$ is the SVBRDF, $L$ is incoming radiance, $\omega$ is the incoming direction, and $\mathbf{n}$ is the surface normal [S1]. ProbeSDF approximates this integral by decoupling spatial and angular features:
$$C = MLP(\mathbf{F}_s(\mathbf{x}), \mathbf{F}_a(\mathbf{x}, \mathbf{r}), (1 - \mathbf{n} \cdot \mathbf{v})^0, \dots, (1 - \mathbf{n} \cdot \mathbf{v})^5)$$
where $\mathbf{F}_s$ is the spatial feature vector, $\mathbf{F}_a$ is the angular feature vector, $\mathbf{n}$ is the surface normal, $\mathbf{v}$ is the view direction, and $\mathbf{r}$ is the reflected vector [S1]. Spatial features are computed via planar factorization: $\mathbf{F}_s = F_x \otimes F_y \otimes F_z$ [S1]. To enable volumetric rendering, the predicted SDF value is converted into a density $\sigma(\mathbf{x})$ using a differentiable mapping that concentrates density near the zero-level set [G]. The surface normal $\mathbf{n}$ is derived from the SDF gradient $\nabla s(\mathbf{x})$ [G].

**Algorithm Steps:**
1.  **Initialization:** Initialize the sparse voxel grid with SDF values and feature grids to zero or small random values [G].
2.  **Ray Marching:** For each pixel, cast a ray $\mathbf{r}(t) = \mathbf{o} + t\mathbf{d}$ and sample points along the ray at fixed intervals $\delta_t$ [G].
3.  **SDF Evaluation:** At each sample point $\mathbf{x}$, query the SDF grid to get $s(\mathbf{x})$ and compute the surface normal $\mathbf{n}$ via the SDF gradient [S1, G].
4.  **Density Conversion:** Convert SDF to density $\sigma(\mathbf{x})$ using a differentiable mapping that concentrates density near the zero-level set [G]. Compute opacity $\alpha = 1 - \exp(-\sigma \delta_t)$ [G].
5.  **Feature Retrieval:** Identify the $16^3$ tile containing $\mathbf{x}$ and retrieve the three $16 \times 16$ planes for spatial features $\mathbf{F}_s(\mathbf{x})$ [S1]. Compute the reflected vector $\mathbf{r} = 2(\mathbf{v} \cdot \mathbf{n})\mathbf{n} - \mathbf{v}$, then query the coarser probe grid at $\mathbf{x}$ using tri-linear interpolation of the SH coefficients stored at the 8 corners of the containing coarse cell to evaluate $\mathbf{F}_a(\mathbf{x}, \mathbf{r})$ [S1].
6.  **Fresnel/Incidence Embedding:** Compute the cosine of the angle between the view direction $\mathbf{v}$ and surface normal $\mathbf{n}$ as $c = \mathbf{n} \cdot \mathbf{v}$, then generate power terms $p_k = (1 - c)^k$ for $k = 0, \dots, 5$ [S1].
7.  **Color Prediction (MLP):** Concatenate inputs $[\mathbf{F}_s(\mathbf{x}), \mathbf{F}_a(\mathbf{x}, \mathbf{r}), p_0, \dots, p_5]$ and pass through the tiny MLP to predict outgoing radiance $C$ [S1]. If per-camera biases are enabled, add the camera-specific bias vector to the MLP input or output [S1].
8.  **Volume Rendering:** Accumulate color and opacity along the ray using standard volume rendering integration $C(\mathbf{r}) = \sum_{i=1}^{N} T_i \alpha_i C_i$, where $T_i = \prod_{j=1}^{i-1} (1 - \alpha_j)$ [G]. Early-terminate when transmittance $T < \epsilon$ [G].
9.  **Optimization:** Minimize photometric loss between rendered and ground truth images, updating the SDF grid, spatial features, angular probes, and biases via gradient descent [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def render_ray(ray_o, ray_d, sdf_grid, spatial_grid, probe_grid, 
               sh_order, ns, na, mlp_weights, bias=None, 
               t_near=0.0, t_far=10.0, num_samples=64, eps=1e-4):
    delta_t = (t_far - t_near) / num_samples
    T = 1.0
    accumulated_color = [0.0, 0.0, 0.0]
    
    for i in range(num_samples):
        t = t_near + i * delta_t
        x = [ray_o[j] + ray_d[j] * t for j in range(3)]
        
        # 1. SDF & Normal: Sparse grid lookup for SDF value [S1]
        s = sdf_grid.query(x)
        n = normalize(sdf_grid.gradient(x))
        
        # 2. Density & Opacity
        sigma = max(0.0, -s) * 10.0  # Differentiable mapping concentrating density near zero-level set [G]
        alpha = 1.0 - math.exp(-sigma * delta_t)
        
        if alpha > eps:
            # 3. View & Reflected Directions
            v = normalize([ray_o[j] - x[j] for j in range(3)])
            r = [2.0 * dot(v, n) * n[j] - v[j] for j in range(3)]
            
            # 4. Features
            # Spatial: Planar factorization interpolation from 3 orthogonal planes per tile [S1]
            # (Implementation depends on sparse grid traversal; standard bilinear interpolation per plane applies)
            Fs = spatial_grid.query_tile_and_interpolate(x, ns)
            # Angular: Tri-linear interpolation of SH coefficients at 8 corners, evaluated at r [S1]
            Fa = probe_grid.query_sh_and_evaluate(x, r, sh_order, na)
            
            # 5. Fresnel/Incidence Embedding
            c = dot(n, v)
            powers = [(1.0 - c)**k for k in range(6)]
            
            # 6. MLP Forward
            mlp_input = Fs + Fa + powers
            if bias is not None:
                mlp_input = [mlp_input[j] + bias[j] for j in range(len(mlp_input))]
            color = mlp_forward(mlp_input, mlp_weights)
            
            # 7. Accumulate
            for k in range(3):
                accumulated_color[k] += T * alpha * color[k]
            T *= (1.0 - alpha)
            
        if T < eps:
            break
            
    return accumulated_color, T

def mlp_forward(x, weights):
    # 2 hidden layers, 32 neurons, ReLU, sigmoid output [S1]
    h1 = relu([sum(x[j] * weights[0][j][i] for j in range(len(x))) + weights[0][len(x)][i] for i in range(32)])
    h2 = relu([sum(h1[j] * weights[1][j][i] for j in range(32)) + weights[1][32][i] for i in range(32)])
    return [1.0 / (1.0 + math.exp(-sum(h2[j] * weights[2][j][i] for j in range(32)) + weights[2][32][i])) for i in range(3)]

def dot(a, b): return sum(a[j] * b[j] for j in range(len(a)))
def normalize(v):
    mag = math.sqrt(sum(x*x for x in v))
    return [x/mag for x in v] if mag > 0 else [0.0, 0.0, 0.0]
def relu(x): return max(0.0, x)
```

## Operating characteristics
*   **Time Complexity:** Training converges in minutes (e.g., 1–4 minutes) compared to hours for MLP-based SDF methods like NeuS2 or Voxurf [S1]. Rendering achieves real-time speeds (200–400 Hz) due to the fully fused CUDA kernel computing $F_a$, $F_s$, and the MLP call [S1].
*   **Memory Complexity:** Highly memory efficient, requiring as little as four parameters per voxel (equivalent to albedo and roughness) [S1]. Probes require 1/6th of the memory taken by spatial features when $l=4$ and $n_s=n_a$ [S1]. Model sizes are small (e.g., 30 MB for MVMannequins, 57–232 MB for ActorsHQ depending on resolution) [S1].
*   **Performance:**
    *   **MVMannequins:** PSNR 36.81–36.90, Chamfer 1.03–1.04 mm. Training ~1 min, VRAM 5 GB, Rendering 300–400 Hz [S1].
    *   **DTU:** PSNR 37.03–37.74, Chamfer 0.68–0.71 mm. Training 150–160 s, Rendering 200–300 Hz. Twice as fast as NeuS2 [S1].
    *   **ActorsHQ:** PSNR 37.48 (r/1), 36.62 (r/4). Model size 232 MB (r/1), 57 MB (r/4) [S1].
    *   **BlendedMVS:** PSNR 35.19–35.89, Chamfer 2.22–2.37 mm. Training 110–120 s [S1].
    *   **Ablations:** Removing probes smoothing yields Chamfer 1.04 mm, PSNR 36.61. Removing the Fresnel term yields Chamfer 1.09 mm, PSNR 36.91 [S1].
*   **Strengths:** Real-time rendering, fast training, high memory efficiency, and strong performance on generic objects and humans with mild specularities [S1].
*   **Limitations:** Local lighting encoding degrades extrapolation, causing shadow artifacts when viewing from angles with limited camera overlap (e.g., looking up/down at ActorsHQ legs) [S1]. Does not explicitly simulate light transport, leading to local minima due to shape-radiance ambiguities; relighting and material editing are not supported [S1]. Targets objects with mild specularities; cone tracing methods are better for strong reflections but require >10 GPU-hours per scene [S1].

## Background
ProbeSDF was introduced in the paper "ProbeSDF: Light Field Probes For Neural Surface Reconstruction" (CVPR 2025) [S1]. It builds on the idea of light field probes used in explicit rendering, where angular components are precomputed at sparse 3D locations [S1]. The method decouples spatial and angular variations, leveraging the observation that angular components (lighting/environment) are less sensitive to parallax than spatial texture [S1]. It uses a sparse voxel grid based on Voxurf with targeted modifications to implement probes [S1]. Evaluated on four representative datasets for generic object and human subject shape reconstruction (MVMannequins, DTU, ActorsHQ, BlendedMVS) [S1].

## Sources
[S1] ProbeSDF: Light Field Probes For Neural Surface Reconstruction, https://doi.org/10.1109/CVPR52734.2025.01030, fetched 2026-10-26
