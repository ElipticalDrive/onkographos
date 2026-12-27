# Total Loss Function for Neural Scene Reconstruction

Also called: Multi-component Training Loss, Neural Scene Reconstruction Loss

## Overview
This method defines the composite objective function used to optimize neural scene reconstruction models utilizing Signed Radial Distance Functions (SRDF) [S1]. It combines photometric, geometric, and regularization terms into a single scalar loss to support training [S1]. It is distinguished from photometric-only approaches by explicitly volume rendering 2.5D depth and normal maps from the density field $\sigma_{SRDF}$ to exploit geometric cues, and by incorporating 3D visibility priors that provide direct constraints on 3D geometry [S1].

## How it works
**Inputs:** Camera poses and intrinsics for a batch of views, ground truth RGB images, and neural network parameters defining the SRDF density field $\sigma_{SRDF}$ and color field [S1].
**Outputs:** Scalar total loss value $\mathcal{L}$ and gradients for backpropagation [G].
**Data Structures:** The loss components are computed per-pixel or per-ray and aggregated (summed or averaged) over the batch [G]. Weights $\lambda_k$ are scalar hyperparameters [G].

**Formulas:**
The total loss is defined as [S1]:
$$ \mathcal{L} = \mathcal{L}_c + \lambda_n \mathcal{L}_n + \lambda_d \mathcal{L}_d + \lambda_e \mathcal{L}_e + \lambda_s \mathcal{L}_s + \lambda_{con} \mathcal{L}_{con} + \lambda_{vis} \mathcal{L}_{vis} $$
Where:
*   $\mathcal{L}_c$: RGB photometric loss.
*   $\mathcal{L}_n$: Normal consistency loss.
*   $\mathcal{L}_d$: Depth consistency loss.
*   $\mathcal{L}_e$: Eikonal regularization loss.
*   $\mathcal{L}_s$: Smoothness regularization loss.
*   $\mathcal{L}_{con}$: SRDF-SDF consistency loss.
*   $\mathcal{L}_{vis}$: Visibility loss.
*   $\lambda_n, \lambda_d, \lambda_e, \lambda_s, \lambda_{con}, \lambda_{vis}$: Scalar hyperparameters controlling the weight of each term. Typical values are not specified in the source [S1].

**Steps:**
1. **Volume Rendering of Geometry:** Compute 2.5D depth and normal maps using volume rendering with the density function $\sigma_{SRDF}$ [S1]. This exploits geometric cues to support training [S1].
2. **Compute RGB Loss ($\mathcal{L}_c$):** Compute the RGB photometric loss component [S1].
3. **Compute Normal Loss ($\mathcal{L}_n$):** Compute the normal consistency loss component [S1].
4. **Compute Depth Loss ($\mathcal{L}_d$):** Compute the depth consistency loss component [S1].
5. **Compute Eikonal Loss ($\mathcal{L}_e$):** Compute the Eikonal regularization loss component [S1].
6. **Compute Smooth Loss ($\mathcal{L}_s$):** Compute the smoothness regularization loss component [S1].
7. **Compute SRDF-SDF Consistency Loss ($\mathcal{L}_{con}$):** Compute the consistency loss between the SRDF and SDF representations [S1].
8. **Compute Visibility Loss ($\mathcal{L}_{vis}$):** Apply a visibility prior that provides 3D space priors, imparting a more direct influence on 3D geometry than 2D supervision alone [S1].
9. **Aggregate:** Sum the weighted components to produce the final loss $\mathcal{L}$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_total_loss(rendered_rgb, gt_rgb, rendered_depth, rendered_normal,
                       network_params, coords,
                       lambda_n=1.0, lambda_d=1.0, lambda_e=1.0, lambda_s=1.0,
                       lambda_con=1.0, lambda_vis=1.0):
    # Standard operations [G]
    def mean(x): return sum(x) / len(x)
    def norm(x): return (sum(v**2 for v in x))**0.5
    def dot(a, b): return sum(ai*bi for ai, bi in zip(a, b))
    def cross(a, b): return [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]
    def normalize(v): n = norm(v); return [vi/n for vi in v]
    def gradient(field_fn, points): # Numerical gradient [G]
        h = 1e-5; return [(field_fn(p + [h,0,0]) - field_fn(p - [h,0,0]))/(2*h) for p in points]

    # 1. RGB Loss [S1]
    L_c = mean(abs(rendered_rgb - gt_rgb))

    # 2. Normal Loss [S1]
    # Not given in the sources. Computed per-pixel and aggregated over batch [G].
    L_n = 0.0

    # 3. Depth Loss [S1]
    # Not given in the sources. Computed per-pixel and aggregated over batch [G].
    L_d = 0.0

    # 4. Eikonal Loss [S1]
    # Not given in the sources. Computed per-pixel and aggregated over batch [G].
    L_e = 0.0

    # 5. Smooth Loss [S1]
    # Not given in the sources. Computed per-pixel and aggregated over batch [G].
    L_s = 0.0

    # 6. SRDF-SDF Consistency Loss [S1]
    # Not given in the sources. Computed per-pixel and aggregated over batch [G].
    L_con = 0.0

    # 7. Visibility Loss [S1]
    # Not given in the sources. Computed per-pixel and aggregated over batch [G].
    L_vis = 0.0

    # Aggregate weighted components [S1]
    L_total = (L_c +
               lambda_n * L_n +
               lambda_d * L_d +
               lambda_e * L_e +
               lambda_s * L_s +
               lambda_con * L_con +
               lambda_vis * L_vis)
    return L_total
```

## Subtopics

### Gaussian Scene Loss
A variant used in Gaussian Splatting-based reconstruction (e.g., $\text{VG}^2$GT) [S3, unofficial]. It differs by using Gaussian primitives instead of a continuous density field [S3, unofficial]. The loss combines RGB, SSIM, depth, and normal terms [S3, unofficial].
**Formula:**
$$ \mathcal{L}_G = \mathcal{L}_{c1} + \mathcal{L}_{cSSIM} + \mathcal{L}_1(D, D^G) + \mathcal{L}_1(D_{gt}, D^G) + \mathcal{L}_n $$
Where:
*   $\mathcal{L}_{c1}$: L1 loss on RGB [S3, unofficial].
*   $\mathcal{L}_{cSSIM}$: SSIM loss on RGB [S3, unofficial].
*   $D$: Regressed depth [S3, unofficial].
*   $D^G$: Rendered depth [S3, unofficial].
*   $D_{gt}$: Ground truth depth [S3, unofficial].
*   $\mathcal{L}_n$: Normal loss, computed via cosine similarity between rendered normal map and normal map derived from depth [S3, unofficial].

## Operating characteristics
*   **Complexity:** The computational cost is dominated by the volume rendering steps for RGB, depth, and normals, which are performed per batch iteration [G]. The additional geometric losses require gradient computations through the neural network, adding overhead proportional to the network size [G].
*   **When to use:** Suitable for indoor scene reconstruction where high-fidelity 3D geometry is required [S1].

## Background
The method originates from the paper Ray-Distance Volume Rendering for Neural Scene Reconstruction [S1]. It builds upon prior work such as MonoSDF and NeuRIS, adapting their loss structures to the SRDF framework [S1]. The approach was developed to address limitations in SDF-based volume rendering, particularly regarding the learning of SDF in complex spaces [S1].

## Sources
[S1] Ray-Distance Volume Rendering for Neural Scene Reconstruction, https://doi.org/10.1007/978-3-031-72630-9_22, fetched 2026-10-26
[S3] $\text{VG}^2$GT: Voxel-Gaussian Splatting Visual Geometry Grounded Transformer, https://doi.org/10.48550/arxiv.2606.01573, fetched 2026-10-26 (unofficial)
