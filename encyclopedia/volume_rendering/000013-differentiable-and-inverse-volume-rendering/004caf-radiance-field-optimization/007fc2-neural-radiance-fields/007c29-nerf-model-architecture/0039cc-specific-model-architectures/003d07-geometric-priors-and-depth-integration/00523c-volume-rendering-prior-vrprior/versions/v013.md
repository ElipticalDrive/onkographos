# Volume Rendering Prior (VRPrior)

Also called: learnable differentiable renderer, neural weight function

## Overview
VRPrior replaces handcrafted equations for mapping unsigned distance functions (UDFs) to opaque density with a learned neural network $f_w$, providing 3D awareness and robustness to unsigned distance outliers [S1]. It differs from sibling methods like [SfMNeRF](8664-sfmnerf.md) and [GeoNeRF](8710-geonerf.md) by explicitly learning the volume rendering weighting function from ground truth depth rather than relying on fixed mathematical formulations or direct RGB supervision during the prior training phase [S1].

## How it works
**Inputs and Outputs:**
*   **Training Input:** Ground truth meshes $\{S_h\}_{h=1}^H$, from which ground truth UDFs $f_{u_{gt}}$ are computed [S1].
*   **Training Output:** Network parameters $\theta_w$ for $f_w$ [S1].
*   **Inference Input:** Unseen scene RGB images $\{I_j\}_{j=1}^J$, an initialized UDF field $f_u$ (e.g., spherical), and a color network $f_c$ [S1].
*   **Inference Output:** Optimized UDF field $f_u$ and color network $f_c$ [S1].

**Data Structures:**
The network $f_w$ takes two sets of size $M$ as input for a query point $q_n$:
1.  Sampling intervals $\{\delta_m\}_{m=1}^M$, where $\delta_m$ is the distance between neighbor $q'_m$ and $q'_{m+1}$ [S1].
2.  Unsigned distances $\{f_{u_{gt}}(q'_m)\}_{m=1}^M$ (during training) or $\{f_u(q'_m)\}_{m=1}^M$ (during inference) of $M$ nearest neighbors $q'_m$ of $q_n$ along the ray [S1].

The neighbors are grouped into three sets based on distance to $q_n$ with sizes $M_1=10$, $M_2=20$, and $M_3=30$ [S1].

**Network Architecture $f_w$:**
1.  Three separate MLPs ($f_{w1}$) with non-shared parameters process each neighbor group [S1].
2.  Each $f_{w1}$ takes the concatenated features of unsigned distances and sampling intervals for its specific group [S1].
3.  The outputs (features) of the three $f_{w1}$ networks are summed [S1].
4.  The sum is passed to a final MLP ($f_{w2}$) with skip connections to predict the opaque density $\sigma_n$ [S1].

**Numbered Steps:**

**Phase 1: Prior Training**
1.  For each shape $S_h$ in the training set, calculate the ground truth UDF $f_{u_{gt}}$ [S1].
2.  Render $A=100$ ground truth depth images $\{D_a^h\}_{a=1}^A$ from randomly sampled view angles around the shape using $f_{u_{gt}}$ and the current network $f_w$ [S1].
3.  For each ray, hierarchically sample $N=128$ points. For each query point $q_n$, identify $M$ nearest neighbors $q'_m$ along the ray [S1].
4.  Compute opaque density $\sigma_n$ using the formula:
    $$ \sigma_n = f_w(\{\delta_m\}_{m=1}^M, \{f_{u_{gt}}(q'_m)\}_{m=1}^M) $$
    [S1].
5.  Compute rendering weights $w_n$:
    $$ w_n = \sigma_n \times \prod_{n'=1}^{n-1} (1 - \sigma_{n'}) $$
    [S1].
6.  Render depth $\tilde{D}_a^h$ for each view:
    $$ \tilde{D}_a^h = \sum_{n'=1}^N w_{n'} \times d_{n'} $$
    where $d_{n'}$ is the depth of point $q_{n'}$ [S1].
7.  Optimize $\theta_w$ by minimizing the L2 error between rendered depth and ground truth depth:
    $$ \min_{\theta_w} \sum_{h=1}^H \sum_{a=1}^A \|D_a^h - \tilde{D}_a^h\|_2^2 $$
    [S1].

**Phase 2: Generalization (Inference)**
1.  Freeze $f_w$ parameters $\theta_w$ [S1].
2.  Initialize a UDF field $f_u$ (e.g., spherical) and a color network $f_c$ for the unseen scene [S1].
3.  For each pixel in input RGB images $\{I_j\}$, shoot a ray and sample points [S1].
4.  Compute opaque density $\sigma_n$ using the frozen $f_w$ and current UDF values $f_u(q'_m)$:
    $$ \sigma_n = f_w(\{\delta_m\}_{m=1}^M, \{f_u(q'_m)\}_{m=1}^M) $$
    [S1].
5.  Compute weights $w_n$ and render color $I'$ and depth $D'$:
    $$ I' = \sum_{n'=1}^N w_{n'} \times f_c(q_{n'}), \quad D' = \sum_{n'=1}^N w_{n'} \times d_{n'} $$
    [S1].
6.  Optimize $f_u$ and $f_c$ by minimizing the total loss:
    $$ \mathcal{L} = \mathcal{L}_{rgb} + \lambda \mathcal{L}_e $$
    where $\mathcal{L}_{rgb} = \sum_{j=1}^J \|I_j - I'_j\|$ and $\mathcal{L}_e$ is the Eikonal loss [S1].
7.  Extract the surface by finding the zero-level set of the optimized $f_u$ [S1].

**Parameters:**
*   $N=128$: Number of hierarchical samples along each ray [S1].
*   $A=100$: Number of ground truth depth images rendered per shape during prior training [S1].
*   $M_1=10, M_2=20, M_3=30$: Sizes of the three neighbor groups [S1].
*   $\lambda=0.1$: Balance weight for Eikonal loss [S1].

**Edge Cases and Pitfalls:**
*   Handcrafted equations using only $M=2$ neighbors are biased at ray-surface intersections and sensitive to unsigned distance outliers due to lack of 3D awareness and small receptive fields [S1].
*   Using RGB images during prior training reduces generalization ability; the prior must be trained only on depth errors to learn the UDF-to-density mapping [S1].

## Operating characteristics
*   **Computational Cost:** Not given in the sources.
*   **Memory Usage:** Requires storing parameters for three $f_{w1}$ MLPs and one $f_{w2}$ MLP [S1]. The UDF field $f_u$ and color field $f_c$ are optimized during inference [G].
*   **Strengths:** The multi-resolution grouping ($M_1=10, M_2=20, M_3=30$) enhances generalization ability and robustness to different UDF variants (e.g., large near-surface regions, sharp corners) compared to single-window methods [S1]. It is more adaptive to different rays than handcrafted equations and becomes more 3D aware with the flexibility of using a larger neighboring size [S1].
*   **Limitations:** Requires ground truth meshes for prior training; generalization depends on the quality of the learned prior [S1].
*   **When to use:** When robust mapping from UDF to density is needed for unseen scenes, especially where handcrafted functions fail due to outliers or bias [S1].

## Background
VRPrior was introduced in "VRP-UDF: Toward Unbiased Learning of Unsigned Distance Functions From Multi-View Images With Volume Rendering Priors" [S1]. It addresses limitations of previous methods like NeUDF [2] and 2S-UDF [28], which used handcrafted equations (e.g., inverse proportional functions or bell-shaped weights) that were biased and sensitive to outliers [S1]. The method builds on the idea of learnable neural rendering frameworks [66–68] and hierarchical volume sampling [69] [S1].

## Sources
[S1] VRP-UDF: Toward Unbiased Learning of Unsigned Distance Functions From Multi-View Images With Volume Rendering Priors., https://doi.org/10.1109/tpami.2026.3653901, fetched 2026-10-27
