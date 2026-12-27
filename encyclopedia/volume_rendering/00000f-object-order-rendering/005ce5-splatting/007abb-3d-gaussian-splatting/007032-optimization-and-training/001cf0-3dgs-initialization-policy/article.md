# 3DGS Initialization Policy

Also called: Initialization Policy, OTS Initialization

## Overview
The 3DGS Initialization Policy defines the strategy for seeding the initial set of 3D Gaussians before the optimization process begins [S1]. It establishes a uniform baseline for synthetic scenes and provides a configurable Gaussian count for real-world experiments [S1].

## How it works
**Inputs and Outputs:**
- **Input:** Total number of Gaussians $N$ and scene configuration [S1].
- **Output:** A set of $N$ 3D Gaussians, each defined by a mean position $\boldsymbol{\mu}$, covariance parameters (scale and rotation), and opacity $\alpha$ [G].

**Data Structures:**
Each Gaussian $i$ is stored with:
- $\boldsymbol{\mu}_i \in \mathbb{R}^3$: Position [G].
- $\mathbf{q}_i \in \mathbb{R}^4$: Unit quaternion for rotation [G].
- $\mathbf{s}_i \in \mathbb{R}^3$: Scale vector [G].
- $\alpha_i \in [0, 1]$: Opacity [S1].
- $\mathbf{c}_i$: Color coefficients (SH coefficients) [G].

**Steps:**
1. **Position Seeding:** For synthetic datasets (e.g., Nerf-Synthetic), initialize $N$ Gaussians with random positions uniformly distributed within a unit cube centered at the scene origin [S1].
2. **Opacity Initialization:** Set all Gaussians to a uniform initial opacity value derived from a power function of $N$ [S1]. The value is computed as $2 \cdot N^{0.35}$ for standard 3DGS or $2 \cdot N^{0.55}$ for OTS-based methods [S1].
3. **Scale, Rotation, and Color Initialization:** Initialize rotations to identity or random orientations, scales to a small fixed range, and colors to neutral or averaged values [G].

**Parameters:**
- $N$: Total number of Gaussians. Typical values: 4k, 12k, 36k, 100k, 500k, 1M [S1].

**Edge Cases and Pitfalls:**
- **Incorrect Geometry:** Starting with incorrect geometry at the start of finetuning causes artifacts like a second ear, an unrealistic forehead, and a fuzzy surface [S3].
- **Opacity Scaling:** The power function values ($2 \cdot N^{0.35}$ or $2 \cdot N^{0.55}$) are used as a single scaling value for all Gaussians rather than clamped per-pixel opacities [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import random

class Gaussian:
    def __init__(self):
        self.mu = [0.0, 0.0, 0.0]
        self.q = [1.0, 0.0, 0.0, 0.0]
        self.s = [0.0, 0.0, 0.0]
        self.alpha = 0.0
        self.c = [0.0, 0.0, 0.0]

def initialize_gaussians(N, method="3dgs"):
    """
    Initialize N 3D Gaussians based on the 3DGS Initialization Policy.
    
    Args:
        N (int): Total number of Gaussians.
        method (str): '3dgs' or 'ots'. Determines the opacity exponent.
        
    Returns:
        list: List of Gaussian objects with initialized parameters.
    """
    gaussians = []
    # Determine exponent based on method: 0.35 for standard 3DGS, 0.55 for OTS
    exponent = 0.35 if method == "3dgs" else 0.55
    initial_opacity_val = 2.0 * (N ** exponent)

    for i in range(N):
        g = Gaussian()
        
        # Step 1: Position Seeding (Synthetic unit cube)
        g.mu = [random.uniform(-1.0, 1.0) for _ in range(3)]
        
        # Step 2: Opacity Initialization
        g.alpha = initial_opacity_val
        
        # Step 3: Scale, Rotation, and Color Initialization [G]
        g.q = [1.0, 0.0, 0.0, 0.0]
        g.s = [random.uniform(0.01, 0.1) for _ in range(3)]
        g.c = [0.5, 0.5, 0.5]
        
        gaussians.append(g)
        
    return gaussians
```

## Subtopics

### [Gaussian Pruning (Monocular)](10098-gaussian-pruning-monocular.md)
Gaussian Pruning (Monocular) is a preprocessing step for 3D Gaussian Splatting initialization in monocular SLAM that filters out unreliable initial Gaussian centers based on per-view projection and visibility checks. It prevents incorrect initial geometry from degrading camera tracking performance by ensuring only Gaussians with valid, consistent observations in the training views are retained. Unlike sibling methods that focus on replication or allocation density, this method focuses on quality control of the initial point cloud.

### [DART (Distance-Aware Replication on Tangent-planes)](12512-dart-distance-aware-replication-on-tangent-planes.md)
DART is a pre-processing initialization policy for 3D Gaussian Splatting that enriches a sparse Structure-from-Motion (SfM) point cloud by generating additional samples on local tangent planes. It solves the problem of sparse seeding in scene peripheries and low-texture regions, which typically leads to poor reconstruction quality in those areas. Unlike dynamic densification methods that spawn primitives during training based on view-space gradients, DART acts once before optimization using only the initial SfM geometry, making it independent of the backbone’s densification dynamics. Its distinguishing feature is distance-aware replication: the radius of the tangent disk grows with the point’s distance from the scene center, providing wider spread where the SfM cloud is naturally sparser.

### [Gaussian Allocation Policy](16605-gaussian-allocation-policy.md)
The Gaussian Allocation Policy (GAP) is a reinforcement learning method that determines how to distribute a fixed budget of 3D Gaussians among learned anchor tokens to maximize rendering fidelity. It differs from heuristic initialization methods by treating allocation as a discrete optimization problem solved via Group Sequence Policy Optimization (GSPO), allowing the policy to learn complex geometric dependencies between anchors and required Gaussian density.

### Geometric Correction via Neural Gaussians
A strategy to maximize overlap between cells and emitted neural Gaussians by dynamically aligning cell geometry with Gaussian properties [S2]. It involves: 1. Dynamically defining the cell's quaternion as a weighted average of the quaternions associated with its emitted Gaussians [S2]. 2. Periodically updating cell centers using the formula $\mathbf{x}_n = \frac{\sum_{k=1}^K \boldsymbol{\mu}_{n,k}}{K}$, where $\mathbf{x}_n$ is the cell center, $K$ is the number of Gaussians in the cell, and $\boldsymbol{\mu}_{n,k}$ is the mean of the k-th Gaussian in cell n [S2]. 3. Learning the three-dimensional covariances and positions of first-layer cells in accordance with the updates to the second-layer Gaussians, leveraging the differentiability of cell scales [S2].

### Inversion Initialization
An initialization strategy that starts optimization from an inversion result to prevent geometric artifacts [S3]. Incorrect geometry initialization at the start of finetuning causes artifacts like a second ear, an unrealistic forehead, and a fuzzy surface [S3]. Starting from the inversion result mitigates these artifacts [S3].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Performance:** Not given in the sources.
- **Strengths:** Not given in the sources.
- **Limitations:** Not given in the sources.

## Background
The 3DGS Initialization Policy originates from the original 3D Gaussian Splatting implementation and is detailed in "Does 3D Gaussian Splatting Need Accurate Volumetric Rendering?" [S1]. It establishes the baseline seeding strategy for synthetic scene reconstruction [S1].

## Sources
[S1] Does 3D Gaussian Splatting Need Accurate Volumetric Rendering?, https://doi.org/10.1111/cgf.70032, fetched 2026-10-26
[S2] Duplex-GS: Proxy-Guided Weighted Blending for Real-Time Order-Independent Gaussian Splatting, https://doi.org/10.1109/tcsvt.2026.3666188, fetched 2026-10-30
[S3] Preface: A Data-driven Volumetric Prior for Few-shot Ultra High-resolution Face Synthesis, https://doi.org/10.1109/iccv51070.2023.00315, fetched 2026-10-27
