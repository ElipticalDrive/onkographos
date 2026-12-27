# MaGS Pipeline

Also called: Mesh-adsorbed Gaussian Splatting Pipeline

## Overview
The MaGS Pipeline reconstructs and simulates dynamic 3D objects by optimizing mesh-adsorbed Gaussians from input video frames and an initial static mesh [S1, unofficial]. It anchors Gaussians to a deformable mesh topology, distinguishing it from sibling methods like [4D Neural Voxel Splatting](16404-4d-neural-voxel-splatting.md) and [Computational Deformation Field (CDF)](19197-computational-deformation-field-cdf.md) that do not explicitly maintain mesh-Gaussian correspondence [S1, unofficial]. This approach enables high-fidelity rendering and physical simulation of dynamic scenes with fewer facets than traditional mesh-based methods [S1, unofficial].

## How it works
**Inputs:** A sequence of video frames $F$ and an initial static mesh $M_0$ [S1, unofficial].
**Outputs:** A refined dynamic mesh $M$ and a set of optimized Gaussians $G$ [S1, unofficial].

**Data Structures:**
*   **Mesh $M$:** Defined by vertices $V$ and faces $F_{mesh}$ [S1, unofficial].
*   **Gaussians $G$:** Each Gaussian $g_i$ is defined by position $w_i$, scaling $s_i$, rotation $q_i$ (quaternion), opacity $\sigma_i$, and feature embeddings $c_i$ [S1, unofficial]. Gaussians are initialized on the facets of $M_0$ [S1, unofficial].
*   **Networks:**
    *   **MPE-Net:** Multi-Perspective Encoder, extracts feature embeddings $E_M$ (mesh) and $E_V$ (view) [S1, unofficial].
    *   **RMD-Net:** Refinement Mesh Deformation Network, predicts mesh vertex updates $\Delta v$ and Gaussian parameter updates $\Delta \text{params}$ (scaling, rotation, opacity, features) [S1, unofficial].
    *   **RGD-Net:** Refinement Gaussian Deformation Network, predicts position updates $\Delta w$ [S1, unofficial].

**Parameters:**
*   Network depth $D=8$ for RMD-Net and RGD-Net [S1, unofficial].
*   Positional encoding exponent $E=10$ for MPE-Net [S1, unofficial].
*   Batch size: 2 [S1, unofficial].
*   Initial Gaussians per facet: 50 [S1, unofficial].
*   Background color: Black; Random background: False [S1, unofficial].
*   SSIM loss weight $\lambda_{ssim} = 0.2$ [S1, unofficial].

**Optimization Settings:**
*   **Learning Rates:**
    *   Learning rate for $w$-parameters (position): $1.6 \times 10^{-4}$, decaying to $1.6 \times 10^{-6}$ over 40,000 iterations [S1, unofficial].
    *   Learning rate for feature optimization: $2.5 \times 10^{-3}$ [S1, unofficial].
    *   Learning rate for opacity: $5.0 \times 10^{-2}$ [S1, unofficial].
    *   Learning rate for scaling: $5.0 \times 10^{-3}$ [S1, unofficial].
    *   Learning rate for rotation: $1.0 \times 10^{-3}$ [S1, unofficial].
*   **Densification:** Occurs from iteration 100 to 15,000. Size threshold: 20. Gradient threshold: $2.0 \times 10^{-4}$ [S1, unofficial].
*   **Opacity Reset:** Starts at iteration 300, with an interval of 300,000 iterations [S1, unofficial].

**Algorithm:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def MaGS_Pipeline(F, M0):
    """
    Reconstruct and simulate dynamic 3D objects.
    Args:
        F: List of input video frames.
        M0: Initial static mesh.
    Returns:
        M: Refined dynamic mesh.
        G: Optimized Gaussians.
    """
    # Step 1: Initialize Gaussians on the initial mesh facets
    # 50 Gaussians per facet, parameters initialized to defaults
    G = initialize_gaussians(M0)

    for f in F:
        # Step 2: Extract feature embeddings using MPE-Net (positional encoding exponent E=10)
        EM, EV = mpe_net_forward(M0, f)

        # Step 3: Predict mesh vertex updates and Gaussian parameter updates using RMD-Net (depth D=8)
        Delta_v, Delta_params = rmd_net_forward(EM, EV)

        # Step 4: Predict Gaussian position updates using RGD-Net (depth D=8)
        Delta_w = rgd_net_forward(EM, EV, G)

        # Step 5: Update mesh vertices
        M = M0 + Delta_v

        # Step 6: Update Gaussians by interpolating parameter and position updates relative to the updated mesh
        # INTERP maps the updates to the Gaussian structure anchored to M
        G = G + interp(Delta_params, G + Delta_w, M)

        # Step 7: Render the Gaussians to get image I (standard differentiable splatting)
        I = render_gaussians(G)

        # Step 8: Compute loss L between rendered image and ground truth frame f_gt
        # Loss combines L1 and SSIM terms with lambda_ssim = 0.2
        L = loss_function(I, f.gt)

        # Step 9: Backpropagate loss through MPE-Net, RMD-Net, and RGD-Net
        # Optimizer applies specified learning rates and schedules
        backpropagate(L, [mpe_net, rmd_net, rgd_net])

        # Step 10: Apply optimization updates
        # w-parameters LR decays from 0.00016 to 0.0000016 over 40,000 iterations
        # Densification applied between iteration 100 and 15,000
        # Opacity reset every 300,000 iterations starting from iteration 300
        optimize_step()

        # Update M0 for the next frame iteration (mesh evolves)
        M0 = M

    # Step 11: Final refinement of mesh and Gaussians
    M, G = refine_mesh_and_gaussians(M, G)

    return M, G
```

**Edge Cases and Pitfalls:**
*   **Topological Changes:** Scenes with significant topological changes, such as Torus2Sphere, may have inconsistent vertex/face correspondences in ground-truth meshes, making them unsuitable for methods preserving inter-frame correspondences [S1, unofficial]. Such scenes are excluded from main quantitative evaluations [S1, unofficial].
*   **Data Inconsistencies:** The Lego scene test set contains temporal and image inconsistencies; a corrected version of the dataset must be used for valid evaluation [S1, unofficial].

## Operating characteristics
*   **Performance:** Achieves an average FPS of 70.18 with 151k Gaussians across D-NeRF scenes at 800x800 resolution [S1, unofficial].
*   **Complexity:** The method involves iterative optimization of mesh and Gaussian parameters through neural networks (MPE-Net, RMD-Net, RGD-Net), which adds computational overhead compared to static splatting but allows for dynamic simulation [S1, unofficial].
*   **Strengths:** Superior rendering accuracy and mesh quality with fewer facets compared to previous methods; effective handling of soft-body simulation and deformation [S1, unofficial].
*   **Limitations:** Requires consistent vertex-face correspondence across frames; sensitive to data inconsistencies in ground-truth meshes [S1, unofficial].

## Background
The MaGS Pipeline was introduced in the paper "Reconstructing and Simulating Dynamic 3D Objects with Mesh-adsorbed Gaussian Splatting" [S1, unofficial]. It builds upon the principles of 3D Gaussian Splatting by integrating a deformable mesh structure to guide Gaussian optimization, addressing the challenge of reconstructing dynamic objects with consistent topology [S1, unofficial].

## Sources
[S1] Reconstructing and Simulating Dynamic 3D Objects with Mesh-adsorbed Gaussian Splatting, https://doi.org/10.48550/arXiv.2406.01593, fetched 2026-10-30 (unofficial)
