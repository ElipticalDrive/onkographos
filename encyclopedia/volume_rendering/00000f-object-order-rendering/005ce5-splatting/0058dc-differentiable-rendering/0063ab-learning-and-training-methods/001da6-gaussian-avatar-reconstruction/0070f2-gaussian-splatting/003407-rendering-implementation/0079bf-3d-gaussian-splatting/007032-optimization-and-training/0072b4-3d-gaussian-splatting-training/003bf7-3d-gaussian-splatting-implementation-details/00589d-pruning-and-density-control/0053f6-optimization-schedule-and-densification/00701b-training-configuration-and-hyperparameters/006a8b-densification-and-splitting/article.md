# Densification and Splitting

Also called: 3D Gaussian Splatting Densification and Splitting

## Overview
Densification and splitting is a training strategy for 3D Gaussian Splatting that adapts the primitive population to scene complexity during optimization [S1]. It addresses depth error and surface bumps or protrusions caused by standard densification methods by subdividing large Gaussians [S1]. Unlike sibling strategies that focus on reduction, it focuses on constructive growth guided by scale, gradient, or error thresholds [S1, S7].

## How it works
### Inputs and Outputs
*   **Inputs**: Active 3D Gaussians $G=\{g_i\}$, where each $g_i$ has position $\mu_i$, covariance $\Sigma_i$ (scale $s_i$ and rotation $R_i$), color $c_i$, and opacity $\alpha_i$ [S1, S7]. Training camera views, randomly sampled from a cuboid encompassing the scene for outdoor environments or from training views for indoor scenes [S1]. Hyperparameters: scale threshold $\beta$, opacity threshold $\epsilon_o$, and densification interval $T_{\text{densify}}$ (default 25K) [S1][S6, unofficial].
*   **Outputs**: Updated set of Gaussians $G'$ with an increased count [S1].

### Data Structures
Gaussians are stored in an array of structures (AoS) or structure of arrays (SoA) format on the GPU for parallel access [S3, unofficial]. Each Gaussian stores position (`float3`), scale/rotation (`float3`/`float4`), color (`float3` spherical harmonics or RGB), opacity (`float`), and accumulated gradient magnitude (`float`) [S3, G, unofficial].

### Algorithm (Scale-Based Variant)
To address depth errors and surface protrusions caused by clustering in standard splitting, the scale-based variant [S1] modifies the selection and splitting criteria:
1.  **View Sampling**: Randomly sample camera views from a scene cuboid (outdoor) or training views (indoor) [S1].
2.  **Ray Casting**: For each ray emitted from the camera, keep only the first intersected Gaussian and discard the rest [S1].
3.  **Selection**: Densify only those Gaussians whose scale (e.g., maximum eigenvalue of $\Sigma$) exceeds threshold $\beta$ [S1].
4.  **Splitting**: Split each selected Gaussian into two new Gaussians along the axis with the largest scale [S1].
5.  **Position Initialization**: Set the positions of the new Gaussians to evenly divide the maximum scale of the old Gaussian along that axis [S1].
6.  **Parameter Inheritance**: Obtain other parameters (color, rotation, opacity) following the original 3DGS rules [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def densify_and_split(gaussians, beta, T_densify, iteration):
    """
    gaussians: List of dicts with keys: mu (3,), cov (3,3), color (3,), alpha (float)
    beta: Scale threshold for densification
    T_densify: Densification interval
    iteration: Current training iteration
    """
    if iteration % T_densify != 0:
        return gaussians

    new_gaussians = []
    
    # 1. Sample views and collect first-hit Gaussians
    # (Assumes a ray-casting function that returns the first intersected Gaussian per ray)
    surface_gaussians = collect_first_hit_gaussians(gaussians)
    
    # 2. Filter by scale threshold
    candidates = [g for g in surface_gaussians if get_max_scale(g.cov) > beta]
    
    for g in candidates:
        # 3. Find axis with largest scale
        eigenvalues, eigenvectors = torch.linalg.eigh(g.cov)
        max_idx = torch.argmax(eigenvalues)
        axis = eigenvectors[:, max_idx]
        max_scale = torch.sqrt(eigenvalues[max_idx])
        
        # 4. Create two children
        g_a = copy_gaussian(g)
        g_b = copy_gaussian(g)
        
        # 5. Set positions to evenly divide max scale
        offset = (max_scale / 2.0) * axis
        g_a['mu'] = g['mu'] + offset
        g_b['mu'] = g['mu'] - offset
        
        # 6. Inherit other parameters following original 3DGS
        # Opacity halved, covariance scaled by 1.6 (variance)
        g_a['alpha'] = g['alpha'] / 2.0
        g_b['alpha'] = g['alpha'] / 2.0
        g_a['cov'] = g['cov'] / 1.6
        g_b['cov'] = g['cov'] / 1.6
        
        new_gaussians.append(g_a)
        new_gaussians.append(g_b)
        
    return gaussians + new_gaussians

def copy_gaussian(g):
    return {k: v.clone() if torch.is_tensor(v) else v for k, v in g.items()}

def get_max_scale(cov):
    eigenvalues = torch.linalg.eigvalsh(cov)
    return torch.sqrt(torch.max(eigenvalues))

def collect_first_hit_gaussians(gaussians):
    # Placeholder for ray-casting logic; returns list of first-intersected Gaussians
    # Implementation depends on rasterizer; returns subset of gaussians
    return gaussians
```

### Edge Cases and Pitfalls
*   **Clustering**: Standard splitting samples from the same parent distribution, causing clustered Gaussians that protrude the ground truth surface and create depth errors [S1].
*   **Needle Artifacts**: In flat, untextured regions, Gaussians may become elongated if not constrained by scale or shape metrics [S1, S7].
*   **Opacity Decay**: Repeated splitting halves opacity. Gaussians that have not contributed for iterations equal to twice the training set size are zeroed and respawned in the next iteration to prevent hierarchy degeneration [S3, unofficial].
*   **Threshold Sensitivity**: If thresholds are too loose, excessive splitting leads to memory overflow; if too tight, under-reconstruction occurs [S1].

## Subtopics

### [Score-based Densification](4705-score-based-densification.md)
Replaces heuristic gradients with a guided score to hit a specific model size budget without pruning. Unlike original 3DGS which requires substantial pruning or culling to control size, this method steers the addition of new Gaussians toward primitives that raise reconstruction quality, ensuring model size increases in a controlled manner towards an exact budget without requiring pruning or culling during training. It distinguishes itself from siblings like [Gaussian Insertion and Pruning](10074-gaussian-insertion-and-pruning.md) by avoiding the optimization instability caused by removal steps, and from [Fixed-Budget Optimisation](21417-fixed-budget-optimisation.md) by using a dynamic score-based selection rather than a fractional assignment of a fixed cost.

### [Gaussian Insertion and Pruning](10074-gaussian-insertion-and-pruning.md)
Integrates insertion and pruning directly into the keyframe-based optimization loop for SLAM, using rendered depth and visibility checks to maintain a coherent 3D structure without requiring strong external priors. It differs from static densification methods by managing the Gaussian population during optimization to capture newly visible scene elements and remove geometrically unstable outliers.

### [Mixed-Primitive Densification](13287-mixed-primitive-densification.md)
Extends 3D Gaussian Splatting by introducing Gaussian triangles and lines alongside standard ellipsoids to better represent thin, linear, or planar structures.

### [Error-guided Guided Sampling](15896-error-guided-guided-sampling.md)
Targets regions of high perceptual error rather than relying solely on gradient magnitude or opacity thresholds. It identifies low-SSIM training views, computes a pixel-wise error mask, and spawns new Gaussians specifically in high-error areas while using depth information and spatial masks to prevent overlapping placements and edge artifacts. Unlike standard densification which refines existing primitives based on local gradients, EMS performs a global view-based error analysis to insert new primitives where the current representation fails to reconstruct the image structure.

### [AdpSplit](16061-adpsplit.md)
An error-driven adaptive split operator that replaces fixed-cardinality random child placement with view-loss-aware child generation. It determines the number of split children and initializes their parameters from L1-pixel-error region statistics, enabling fewer densification iterations and reduced training time while preserving rendering quality. Unlike vanilla 3DGS which uses a fixed $N=2$ binary split, AdpSplit adaptively determines the number of children based on the observed error structure, avoiding the bottleneck where binary splits require $\log_2 G$ rounds to expose a structure requiring $G$ Gaussians.

### [Child Gaussian Initialization](16063-child-gaussian-initialization.md)
The specific procedure for generating the geometric and photometric properties of new 3D Gaussian primitives during the splitting phase of adaptive densification. It solves the problem of how to accurately map a parent Gaussian's error region—identified in camera space—into a valid 3D Gaussian in world space, ensuring the child is positioned on the scene geometry and oriented correctly relative to the viewing direction. It sets itself apart from generic splitting methods by explicitly unprojecting image-space covariance ellipses into world-space scales and orientations using Mahalanobis distance minimization and perspective-aware clamping, rather than simple isotropic scaling or random sampling.

### [Compactness-Aware Frequency-Guided Densification (CAFe-GS)](19575-compactness-aware-frequency-guided-densification-cafe-gs.md)
Replaces the traditional positional-gradient criterion with a per-Gaussian error score modulated by local frequency guidance. It solves the problem of redundant primitive generation in smooth regions and insufficient detail in underfit areas, providing a single interpretable parameter $\tau$ to control the quality-compactness trade-off. Unlike the gradient-based baseline which suffers from steep quality drops and narrow usable ranges, CAFe-GS offers a smoother trade-off, achieving comparable PSNR with 2–4× fewer Gaussians or up to 12–15× fewer Gaussians with a controlled 2–2.5 dB PSNR drop.

### [Inhomogeneity-Based Splitting](22991-inhomogeneity-based-splitting.md)
Addresses the formation of "needle-like" artifacts and sparse point clouds in large, flat, untextured regions. It sets itself apart from standard densification by explicitly measuring the ratio of principal scale eigenvalues to determine split necessity, rather than relying solely on position or opacity gradients.

### [KNN-based Densification](24230-knn-based-densification.md)
Identifies and subdivides large Gaussian primitives by comparing their shape against the average shape of their $K$-nearest neighbors. It solves the problem of "resistant" large Gaussians that fail to split under standard gradient-based densification, particularly in scenes with uneven Gaussian distributions where large ellipsoids coexist with smaller ones. Unlike vanilla 3DGS regular densification which relies on view-average gradient magnitude thresholds, this method effectively grows points in regions where the initial point cloud is insufficient.

### Blur Splitting
A densification step added to the 3DGS baseline that improves rendering quality and LPIPS metrics [S2]. Adding Blur Split to 3DGS baseline increases Gaussians from 3.35M to 3.74M, SSIM from 0.815 to 0.819, and LPIPS from 0.216 to 0.195 [S2].

### Parallel Respawning and Densification with Edge Case Handling
A densification strategy where respawn and densify operations are performed in parallel, requiring specific edge case handling to prevent hierarchy degeneration [S3, unofficial]. If two sibling nodes both need to be respawned, only respawn the right node, causing the left node to become a new dead leaf respawned in the next iteration [S3, unofficial]. If a node needs respawn whose sibling is not a leaf, replace the parent with the subtree of the node being respawned [S3, unofficial]. Prunes Gaussians with zero contribution for iterations equal to twice the training set size [S3, unofficial].

### Densify and Prune Optimization
Adjusting and removing the `densify_and_split` operation within the `densify_and_prune` process to improve speed without impacting rendering quality [S4, unofficial].

### Rendering-Guided Densification
Improves quality of re-observed parts and allows map extension by densifying based on color and depth rendering errors [S5]. Unlike methods using separate networks for color/depth (e.g., Point-SLAM), this optimizes the same Gaussian parameters for both, impacting depth estimation but allowing unified densification [S5]. On Replica Room0, improved PSNR from 25.58 to 25.96 dB and SSIM from 0.85 to 0.89 [S5].

### Global-to-local densification framework
A two-phase strategy separating global spatial distribution from local refinement to reduce computational redundancy [S6, unofficial]. Phase 1 (Global Spread) applies only split operations for fast distribution. Phase 2 (Local Refinement) employs both split and clone operations for local detail [S6, unofficial]. Default total densification iteration count $T_{\text{densify}}$ is 25K [S6, unofficial].

### Spectral-GS Algorithm
Uses spectral entropy to guide densification (splitting/cloning) and employs a 2D view-consistent filtering kernel to maintain view consistency during camera zooming [S7]. Prunes Gaussians if opacity $o < \epsilon_o$ or spectrum is invalid. Densifies if Frobenius norm of projected position gradient $\|\nabla_\mu^{proj} \mathcal{L}\|_F > \tau_{loss}$ and radius $\rho(\Sigma) > \tau_{radius}$ (split) or clone. Also densifies if spectral entropy $H(\Sigma) < \tau_{spectral}$ [S7].

## Operating characteristics
*   **Time Complexity**: Densification occurs every $T_{\text{densify}}$ iterations (typically 100 to 25K depending on the variant) [S6, unofficial]. Cloning is $O(1)$ per Gaussian; splitting is $O(1)$ but doubles the count for selected primitives [G]. Overall training time increases with densification frequency and scene complexity [G].
*   **Memory Complexity**: Memory usage grows linearly with the number of Gaussians [G]. Standard 3DGS can reach millions of Gaussians, requiring significant VRAM [S2]. Variants like [Mini-Splatting](2) or [CAFe-GS](19575-compactness-aware-frequency-guided-densification-cafe-gs.md) aim to reduce this count [S1, S2].
*   **Performance**: Scale-based variants improve depth accuracy and reduce surface bumps [S1]. Blur splitting increases SSIM to 0.819 and reduces LPIPS to 0.195 at the cost of increasing Gaussians to 3.74M [S2]. Rendering-guided densification improves PSNR from 25.58 to 25.96 dB and SSIM from 0.85 to 0.89 on Replica Room0 [S5].
*   **Strengths**: Adaptive resolution; no need for manual grid sizing; handles complex geometry well [G].
*   **Limitations**: Prone to clustering artifacts; sensitive to hyperparameters ($\tau_{clone}, \tau_{split}, \beta$); can explode in memory if thresholds are too loose [S1].

## Background
3D Gaussian Splatting was introduced by Kerbl et al. in 2023 [S1, S2]. The original densification and splitting strategy was designed to allow the sparse initial point cloud to adapt to the scene's detail [S1]. Subsequent research identified issues with depth errors and surface protrusions caused by this method, leading to variants like VCR-GauS [S1], Blur Split [S2], and spectral-based methods [S7]. The method is now a standard component of 3DGS training pipelines, with numerous extensions targeting efficiency, SLAM integration, and artifact reduction [S1, S5, S7].

## Sources
[S1] VCR-GauS: View Consistent Depth-Normal Regularizer for Gaussian Surface Reconstruction, https://doi.org/10.52202/079017-4434, fetched 2026-10-29
[S2] Mini-Splatting: Representing Scenes with a Constrained Number of Gaussians, https://doi.org/10.1007/978-3-031-72980-5_10, fetched 2026-10-26
[S3] A LoD of Gaussians: Unified Training and Rendering for Ultra-Large Scale Reconstruction with External Memory, https://doi.org/10.48550/arXiv.2507.01110, fetched 2026-10-28 (unofficial)
[S4] I3DGS: Improve 3D Gaussian Splatting from Multiple Dimensions, https://arxiv.org/abs/2405.06408v1, fetched 2026-10-26 (unofficial)
[S5] High-Fidelity SLAM Using Gaussian Splatting with Rendering-Guided Densification and Regularized Optimization, https://core.ac.uk/download/685139838.pdf, fetched 2026-10-31
[S6] Decomposing Densification in Gaussian Splatting for Faster 3D Scene Reconstruction, https://doi.org/10.48550/arXiv.2507.20239, fetched 2026-10-30 (unofficial)
[S7] Spectral-GS: Taming 3D Gaussian Splatting with Spectral Entropy, https://doi.org/10.1145/3757377.3763907, fetched 2026-10-29
