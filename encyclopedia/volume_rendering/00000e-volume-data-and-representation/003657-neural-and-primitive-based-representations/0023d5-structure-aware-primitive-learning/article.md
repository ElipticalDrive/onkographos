# Structure-aware primitive learning

Also called: Ellipsoid-based Sparse Volume Rendering (ESVR)

## Overview
Structure-aware primitive learning represents volumetric data using a sparse set of parameterized ellipsoids, optimizing for structural fidelity through subvolume-based reconstruction [S1, unofficial]. It sets itself apart from sibling methods by explicitly optimizing ellipsoid parameters (mean, covariance, intensity) via iterative densification and pruning based on combined L1 and structural similarity loss [S1, unofficial].

## How it works
**Inputs:** Ground-truth volume data $V$ and an initial set of ellipsoids $E$ [S1, unofficial].
**Outputs:** Optimized set of ellipsoids $E$, where each ellipsoid $j$ is defined by parameters $(\boldsymbol{\mu}_j, \boldsymbol{\Sigma}_j, I_j)$: mean position $\boldsymbol{\mu}_j$, covariance matrix $\boldsymbol{\Sigma}_j$, and intensity $I_j$ [S1, unofficial].
**Data Structures:** Each ellipsoid $E_j$ stores $\boldsymbol{\mu}_j \in \mathbb{R}^3$, $\boldsymbol{\Sigma}_j \in \mathbb{R}^{3 \times 3}$, and $I_j \in \mathbb{R}$ [S1, unofficial]. Training proceeds on sequential chunks of $V$ called subvolumes $V_{gt}$ [S1, unofficial].
**Parameters:** $\beta$ weights the L1 loss component (typical value not given), and $d, p$ denote densification and pruning iteration counts (typical values not given) [S1, unofficial].
**Algorithm:**
1. Fetch the next sequential ground-truth subvolume $V_{gt} \leftarrow \text{NextSubvolume}(V)$ [S1, unofficial].
2. Retrieve ellipsoids overlapping the current subvolume: $E' \leftarrow \text{GetOverlappingEllipsoids}(E, V_{gt})$ [S1, unofficial].
3. Voxelize the overlapping ellipsoids to predict the subvolume: $\hat{V} \leftarrow \text{Voxelize}(E')$ [S1, unofficial].
4. Compute the reconstruction loss: $L_{rec} \leftarrow \beta L_1(\hat{V}, V_{gt}) + (1 - \beta) L_{DSSIM}(\hat{V}, V_{gt})$ [S1, unofficial].
5. Update primitive parameters using the Adam optimizer on the loss gradient: $E \leftarrow \text{Adam}(\nabla L_{rec})$ [S1, unofficial].
6. Compute fractional anisotropy from the covariance matrix: $FA_j \leftarrow \text{ComputeFA}(\boldsymbol{\Sigma}_j)$ [S1, unofficial].
7. Prune primitives with low importance scores: $\text{RemoveLowScore}(E)$ [S1, unofficial].
8. Repeat steps 1–7 until convergence [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def structure_aware_primitive_learning(V, E, beta, max_iter=1000):
    """
    V: Ground-truth volume data
    E: Set of ellipsoids, each with (mu, Sigma, I)
    beta: Weight for L1 loss
    max_iter: Convergence iteration limit [G]
    """
    iteration = 0
    while iteration < max_iter:
        # 1. Fetch next sequential ground-truth subvolume [G]
        # Implementation not given in sources
        V_gt = ...
        
        # 2. Retrieve ellipsoids overlapping the current subvolume [G]
        # Implementation not given in sources
        E_overlapping = ...
        
        # 3. Voxelize the overlapping ellipsoids to predict the subvolume [G]
        # Implementation not given in sources
        V_hat = ...
        
        # 4. Compute the reconstruction loss
        L1_loss = np.mean(np.abs(V_hat - V_gt))
        DSSIM_loss = 1.0 - ssim(V_hat, V_gt) # Standard structural similarity [G]
        L_rec = beta * L1_loss + (1 - beta) * DSSIM_loss
        
        # 5. Update primitive parameters using the Adam optimizer on the loss gradient [G]
        # Standard optimizer update
        E = adam_optimizer_step(E, L_rec)
        
        # 6. Compute fractional anisotropy from the covariance matrix
        for ellipsoid in E:
            eigenvalues = np.linalg.eigvalsh(ellipsoid.Sigma)
            trace = eigenvalues[0] + eigenvalues[1] + eigenvalues[2]
            if trace > 0:
                ellipsoid.FA = np.sqrt(1.5 * ((eigenvalues[0]-eigenvalues[1])**2 + (eigenvalues[1]-eigenvalues[2])**2 + (eigenvalues[2]-eigenvalues[0])**2) / (trace**2))
            else:
                ellipsoid.FA = 0.0
        
        # 7. Prune primitives with low importance scores [G]
        # Threshold not given in sources
        E = [e for e in E if e.FA > 0.5]
        
        iteration += 1
    return E
```

**Edge Cases and Pitfalls:** Not given in the sources [S1, unofficial].

## Subtopics

### [Volume Exploration-Optimized INR](6823-volume-exploration-optimized-inr.md)
Volume Exploration-Optimized INR is a dual-pathway Implicit Neural Representation architecture designed to learn voxel-level feature representations for volume exploration tasks, specifically image-based transfer function design. It solves the problem of capturing local structural context and spatial coherence in scientific simulation data, which standard INRs often miss by relying solely on global positional encoding. It sets itself apart from standard INRs by combining a multi-resolution hash grid for positional encoding with a local structural encoder, fused via Feature-wise Linear Modulation (FiLM), to jointly estimate intensity, gradient, and local statistics. See [Volume Exploration-Optimized INR](6823-volume-exploration-optimized-inr.md).

### [Mixture-of-Experts Neural Fields](10460-mixture-of-experts-neural-fields.md)
Mixture-of-Experts Neural Fields (MoE-INR) decomposes a volumetric or radiance field into a collection of local expert decoders, each specializing in a spatially distinct subdomain, routed by a policy network. It distinguishes itself from standard single-network INRs by explicitly partitioning the input space among multiple neural networks, enabling higher compression ratios for heterogeneous scenes. Unlike [Volume Exploration-Optimized INR](6823-volume-exploration-optimized-inr.md) which optimizes sampling, or [Hybrid Training for Explicit Primitives](17979-hybrid-training-for-explicit-primitives.md) which combines explicit geometry with neural fields, MoE-INR relies on spatial routing to distribute representational capacity. See [Mixture-of-Experts Neural Fields](10460-mixture-of-experts-neural-fields.md).

### [Hybrid Training for Explicit Primitives](17979-hybrid-training-for-explicit-primitives.md)
Hybrid training is a two-stage optimization procedure for explicit primitive-based scene representations that combines vanilla geometric primitives with appearance embeddings to balance geometric fidelity, photometric quality, and parameter efficiency. It sets itself apart from single-stage training by decoupling geometry initialization from appearance modeling, allowing the model to first establish a robust structural baseline before adapting to lighting variations. This approach is specifically designed for space robotics applications where compactness and safety-critical robustness are prioritized over pure photometric fidelity. It builds on [Structure-aware primitive learning](3157-structure-aware-primitive-learning.md) and contrasts with [Volume Exploration-Optimized INR](6823-volume-exploration-optimized-inr.md), [Mixture-of-Experts Neural Fields](10460-mixture-of-experts-neural-fields.md), and [Direction-Dependent Representations](18699-direction-dependent-representations.md). See [Hybrid Training for Explicit Primitives](17979-hybrid-training-for-explicit-primitives.md).

### [Direction-Dependent Representations](18699-direction-dependent-representations.md)
Direction-Dependent Representations extend scalar coverage and error metrics for Gaussian primitives by encoding how these values vary with the viewing direction. This method solves the limitation of direction-independent aggregations, which treat all viewing angles equally, by weighting contributions based on the angular proximity to training views. See [Direction-Dependent Representations](18699-direction-dependent-representations.md).

### Mixture of Volumetric Primitives
A model for rendering dynamic, animatable virtual humans in real time by modeling a scene or object with a set of volumetric primitives that can dynamically change position and content [S2, unofficial]. Each volumetric primitive is a voxel grid produced by a decoder network from a latent code [S2, unofficial]. The latent code defines the configuration of the scene (e.g., a facial expression) and is used by the decoder network to produce primitive locations and voxel values (which contain RGB color and opacity) [S2, unofficial]. To render, a raymarching procedure is used to accumulate color and opacity values along the rays corresponding to each pixel [S2, unofficial]. Training data consists of multi-view video [S2, unofficial]. It is capable of creating extremely high-quality real-time renderings that look realistic even on challenging materials, like hair and clothing [S2, unofficial].

## Operating characteristics
* Time Complexity: Not given in the sources [S1, unofficial].
* Memory Complexity: Not given in the sources [S1, unofficial].
* Measured Performance: Not given in the sources [S1, unofficial].
* Strengths: Not given in the sources [S1, unofficial].
* Limitations: Not given in the sources [S1, unofficial].
* When to use: Not given in the sources [S1, unofficial].
* When not to use: Not given in the sources [S1, unofficial].

## Background
Structure-aware primitive learning, specifically implemented as Ellipsoid-based Sparse Volume Rendering (ESVR), was introduced in the paper "ESVR: 3D Ellipsoid-based Sparse Volume Rendering via Structure-aware Primitive Learning and Per-primitive Ray Sampling" [S1, unofficial].

## Sources
[S1] ESVR: 3D Ellipsoid-based Sparse Volume Rendering via Structure-aware Primitive Learning and Per-primitive Ray Sampling, https://arxiv.org/abs/2608.05564v1, fetched 2026-10-26 (unofficial)
[S2] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
