# Hierarchical Gaussian Generation with Densify

Also called: coarse-to-fine Gaussian hierarchy, densify operation

## Overview
Hierarchical Gaussian Generation with Densify is a method for constructing 3D Gaussian representations in a coarse-to-fine hierarchy, primarily designed to stabilize Generative Adversarial Network (GAN) training by regularizing the position and scale of synthesized primitives [S1]. It solves the problem of training instability and poor management of geometric parameters (position $\mu$ and scale $s$) in generative models by enforcing locality constraints between adjacent hierarchy levels [S1]. Unlike flat initialization methods, it establishes a dependency where fine-level Gaussians are derived from coarse-level counterparts via residual updates, allowing the generator to model multi-scale details effectively [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** Latent code $z$, initial learnable positions $const \in \mathbb{R}^{N \times 3}$, and hierarchy level index $l$ [S1].
*   **Output:** A set of 3D Gaussian parameters $G_l$ at level $l$, comprising position $\mu_l$, scale $s_l$, rotation $q_l$, opacity $\alpha_l$, and color $c_l$ [S1].

**Data Structures:**
Each Gaussian $G$ is defined by the tuple $(\mu, s, q, \alpha, c)$ [S1].
*   $\mu \in \mathbb{R}^3$: 3D position [S1].
*   $s \in \mathbb{R}^3$: Scale [S1].
*   $q \in \mathbb{R}^4$: Unit quaternion representing rotation [S1].
*   $\alpha \in \mathbb{R}$: Opacity scalar [S1].
*   $c \in \mathbb{R}^3$: Color vector [S1].

Intermediate residual parameters $\hat{G}_l$ contain $(\hat{\mu}_l, \hat{s}_l, \hat{q}_l, \hat{\alpha}_l, \hat{c}_l)$ [S1].

**Parameters:**
*   $l$: Hierarchy level index, integer, range $\{0, \dots, L-1\}$ [S1].
*   $N$: Number of initial Gaussians at level $l=0$ [S1].
*   $r$: Upsampling ratio, multiplier for the number of Gaussians at each finer level [S1].

**Steps:**

1.  **Level 0 Initialization:**
    *   Input $N$ learnable positions $const$ and latent code $z$ into generator block $block_0$ [S1].
    *   Output high-dimensional features $x_0$ [S1].
    *   Process each feature $x_{0i}$ through output layer $toGaus_0$ to obtain initial Gaussian parameters $G_{0i} = \{\mu_{0i}, s_{0i}, q_{0i}, \alpha_{0i}, c_{0i}\}$ [S1].

2.  **Hierarchical Expansion (Level $l > 0$):**
    *   For each Gaussian $G_{l-1,i}$ from the previous level, generate $r$ new Gaussians at level $l$ [S1].
    *   The index mapping is $j = r \cdot i + k$, where $k \in \{0, \dots, r-1\}$ [S1].
    *   Compute features $x_{lj}$ using generator block $block_l$ taking input from the parent feature $x_{l-1,i}$ and latent code $z$:
        $$x_{lj} = block_l(x_{l-1,i}, z)$$ [S1]
    *   Generate intermediate residual parameters $\hat{G}_{lj}$ using output layer $toGaus_l$:
        $$\hat{G}_{lj} = toGaus_l(x_{lj})$$ [S1]
        Where $\hat{G}_{lj} = \{\hat{\mu}_{lj}, \hat{s}_{lj}, \hat{q}_{lj}, \hat{\alpha}_{lj}, \hat{c}_{lj}\}$ [S1].

3.  **Densify Operation:**
    Combine the coarse Gaussian $G_{l-1,i}$ with the residual parameters $\hat{G}_{lj}$ to produce the fine-level Gaussian $G_{lj}$ [S1]. This operation is denoted as $G_{lj} = densify(G_{l-1,i}, \hat{G}_{lj})$ [S1].
    *   **Position Update:**
        The position $\mu_{lj}$ is constrained to be local relative to the parent $G_{l-1,i}$ [S1]. The residual $\hat{\mu}_{lj}$ is defined in the coordinate system centered, rotated, and scaled by $G_{l-1,i}$ [S1].
        $$\mu_{lj} = \mu_{l-1,i} + R_{l-1,i} S_{l-1,i} \hat{\mu}_{lj}$$ [S1]
        Where $R_{l-1,i}$ and $S_{l-1,i}$ are the rotation and scaling matrices derived from the quaternion $q_{l-1,i}$ and scale $s_{l-1,i}$ of the parent Gaussian $G_{l-1,i}$ [S1].
    *   **Residual Updates for Other Parameters:**
        Opacity, rotation, and color are updated via simple addition of residuals [S1]:
        $$\alpha_{lj} = \alpha_{l-1,i} + \hat{\alpha}_{lj}$$ [S1]
        $$q_{lj} = q_{l-1,i} + \hat{q}_{lj}$$ [S1]
        $$c_{lj} = c_{l-1,i} + \hat{c}_{lj}$$ [S1]
        The source explicitly specifies this additive form for quaternions [S1].

4.  **Rendering:**
    *   Render the scene using all generated Gaussians from all levels $l \in \{0, \dots, L-1\}$ [S1].
    *   Total number of Gaussians: $N + rN + \dots + r^{L-1}N$ [S1].
    *   Use a tile-based rasterizer following 3D Gaussian Splatting [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def quaternion_to_rotation_matrix(q):
    """Converts a unit quaternion [w, x, y, z] to a 3x3 rotation matrix."""
    w, x, y, z = q
    return np.array([
        [1 - 2*(y**2 + z**2), 2*(x*y - w*z),     2*(x*z + w*y)],
        [2*(x*y + w*z),       1 - 2*(x**2 + z**2), 2*(y*z - w*x)],
        [2*(x*z - w*y),       2*(y*z + w*x),     1 - 2*(x**2 + y**2)]
    ])

def densify(parent_g, residual_params):
    """
    Combines a parent Gaussian with residual parameters to create a child Gaussian.
    parent_g: dict with keys 'mu', 's', 'q', 'alpha', 'c'
    residual_params: dict with keys 'mu_hat', 's_hat', 'q_hat', 'alpha_hat', 'c_hat'
    Returns: dict with keys 'mu', 's', 'q', 'alpha', 'c'
    """
    R = quaternion_to_rotation_matrix(parent_g['q'])
    S = np.diag(parent_g['s'])
    
    # Position update (Eq. 3)
    mu_c = parent_g['mu'] + R @ S @ residual_params['mu_hat']
    
    # Opacity update (Eq. 4)
    alpha_c = parent_g['alpha'] + residual_params['alpha_hat']
    
    # Color update (Eq. 5)
    c_c = parent_g['c'] + residual_params['c_hat']
    
    # Quaternion update (Eq. 5)
    q_c = parent_g['q'] + residual_params['q_hat']
    
    # Scale update: The source provides explicit formulas for mu, alpha, q, c 
    # but does not explicitly define the update rule for scale s using s_hat [S1].
    s_c = parent_g['s'] 
    
    return {'mu': mu_c, 's': s_c, 'q': q_c, 'alpha': alpha_c, 'c': c_c}

def generate_hierarchical_gaussians(N, r, L, z, const, block_func, toGaus_func):
    """
    Generates hierarchical Gaussians following the densify method.
    N: Initial number of Gaussians at level 0
    r: Upsampling ratio
    L: Number of levels (0 to L-1)
    z: Latent code
    const: Initial learnable positions [N, 3]
    block_func: block_l(x_prev, z) -> x_curr
    toGaus_func: toGaus_l(x) -> params_or_residuals
    """
    all_levels = []
    
    # Level 0 Initialization
    x0 = block_func(0, const, z)
    G0 = [toGaus_func(0, x) for x in x0]
    all_levels.append(G0)
    
    # Hierarchical Expansion for levels 1 to L-1
    for l in range(1, L):
        G_prev = all_levels[-1]
        G_curr = []
        x_prev = all_levels[l-2] if l > 1 else x0 # Features from previous level
        
        for i in range(len(G_prev)):
            for k in range(r):
                j = r * i + k
                x_lj = block_func(l, x_prev[i], z)
                residual = toGaus_func(l, x_lj)
                G_lj = densify(G_prev[i], residual)
                G_curr.append(G_lj)
        all_levels.append(G_curr)
        
    return all_levels
```

**Edge Cases and Pitfalls:**
*   **Zero Variance:** The scale of Gaussians can become nearly zero along a specific axis, leading to excessively strong regularization on the position of finer-level Gaussians [S1].
*   **Quaternion Normalization:** The additive update $q_{lj} = q_{l-1,i} + \hat{q}_{lj}$ is explicitly defined in the source [S1].
*   **Scale Update:** The source provides explicit formulas for $\mu, \alpha, q, c$ but does not explicitly define the update rule for scale $s$ using $\hat{s}_l$ in equations 3-5, despite mentioning $\hat{s}_l$ as an intermediate parameter [S1].

## Subtopics

### Anchor Gaussian Regularization
An auxiliary set of Gaussians $A_l$ used only for regularization (input to densify) to prevent strong regularization issues (e.g., zero variance) when guiding finer-level Gaussians, without contributing to actual rendering [S1]. For level $l=0$, $A_{0i} = \hat{A}_{0i}$ and $G_{0i} = densify(A_{0i}, \hat{G}_{0i})$ [S1]. Anchors relieve the effect of strong regularization caused by zero variance in the parent Gaussians [S1].

## Operating characteristics
*   **Complexity:** The number of Gaussians grows exponentially with hierarchy depth $L$: $N(1 + r + \dots + r^{L-1})$ [S1].
*   **Performance:** Rendering uses a tile-based rasterizer following 3D-GS [S1].
*   **Strengths:** Stabilizes GAN training by reducing the possible positions of Gaussians and encourages the use of various scales, boosting the capability to model both coarse and fine details [S1].
*   **Limitations:** Requires careful handling of scale parameters to avoid zero variance [S1].

## Background
Originated in GSGAN (Gaussian Splatting GAN), which proposes a generator architecture with hierarchical 3D Gaussians to handle unstructured 3D point cloud data [S1]. The method addresses training instability and failure to properly manage position and scale in generative models [S1].

## Sources
[S1] GSGAN: Adversarial Learning for Hierarchical Generation of 3D Gaussian Splats, https://doi.org/10.52202/079017-2171, fetched 2026-10-29
