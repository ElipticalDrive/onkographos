# Neural Articulated Radiance Field (NARF)

Also called: NARFP, Part-Wise NARF

## Overview
Neural Articulated Radiance Field (NARF) is a method for modeling articulated objects by decomposing them into rigid parts, each represented by a separate Rigidly Transformed Neural Radiance Field (RT-NeRF) [S1]. It solves the problem of implicit pose modeling in standard NeRFs by explicitly estimating global rigid transformations via forward kinematics, ensuring that each part maintains a consistent radiance field across different 3D pose configurations [S1]. Unlike its siblings [Fig-NeRF](12006-fig-nerf.md), [DM-NeRF](13525-dm-nerf.md), and [Unified Decompositional and Compositional NeRF](14413-unified-decompositional-and-compositional-nerf.md) which may rely on implicit or unified latent spaces, NARF explicitly separates the geometric transformation from the radiance field learning, avoiding the "part dependency" issue where networks learn erroneous correlations between unrelated parts [S1].

## How it works
**Inputs:**
*   A set of images of an articulated object with known 3D pose configurations $\{T_0, \boldsymbol{\zeta}, \boldsymbol{\theta}\}$, where $T_0$ is the base transform, $\boldsymbol{\zeta}$ are shape parameters, and $\boldsymbol{\theta}$ are joint angles [S1].
*   The number of rigid parts $P$ and their kinematic hierarchy [S1].

**Outputs:**
*   A unified NeRF model capable of rendering novel views, estimating depth, and generating segmentation masks for any given pose [S1].

**Data Structures:**
*   **RT-NeRF ($F_{\Theta^i}^{l^i, \boldsymbol{\zeta}}$):** A neural network for each part $i$ [S1]. It takes a local position $\mathbf{x}^i$, local viewing direction $\mathbf{d}^i$, local shape parameters $\boldsymbol{\xi}^i$, and global shape parameters $\boldsymbol{\zeta}$ as input [S1].
*   **Global Transformation ($l_i$):** Defined as $\{R_i, \mathbf{t}_i\}$, computed explicitly via forward kinematics for each part $i$ [S1].

**Steps:**

1.  **Compute Global Rigid Transformations:**
    For each rigid part $i \in \{1, \dots, P\}$, compute the global rigid transformation $l_i = \{R_i, \mathbf{t}_i\}$ from the input pose configuration using forward kinematics [S1].

2.  **Transform Coordinates:**
    For a global 3D location $\mathbf{x}$ and viewing direction $\mathbf{d}$, compute the local coordinates for each part $i$:
    $$
    \mathbf{x}^i = R_i^{-1}(\mathbf{x} - \mathbf{t}_i)
    $$
    $$
    \mathbf{d}^i = R_i^{-1}\mathbf{d}
    $$
    [S1]

3.  **Evaluate Part-Wise RT-NeRFs:**
    For each part $i$, query its specific RT-NeRF $F_{\Theta^i}^{l^i, \boldsymbol{\zeta}}$ to obtain density $\sigma^i$ and color $\mathbf{c}^i$:
    $$
    F_{\Theta^i}^{l^i, \boldsymbol{\zeta}} : (\gamma(\mathbf{x}^i), \gamma(\mathbf{d}^i), \gamma(\boldsymbol{\xi}^i), \gamma(\boldsymbol{\zeta})) \rightarrow (\mathbf{c}^i, \sigma^i)
    $$
    where $\gamma(\cdot)$ denotes positional encoding [S1].

4.  **Combine Densities and Colors:**
    Combine the estimates from all $P$ parts into a global density $\sigma$ and color $\mathbf{c}$ using a differentiable weighted sum via softmax over the densities, controlled by a temperature parameter $\tau$:
    $$
    \sigma = \frac{\sum_{i=1}^P \exp(\sigma^i/\tau)\sigma^i}{\sum_{i=1}^P \exp(\sigma^i/\tau)}, \quad \mathbf{c} = \frac{\sum_{i=1}^P \exp(\sigma^i/\tau)\mathbf{c}^i}{\sum_{i=1}^P \exp(\sigma^i/\tau)}
    $$
    [S1]
    *Note: The max operation for selecting the highest density is not differentiable, so softmax is used to allow gradient flow to all RT-NeRF models during training [S1].*

5.  **Volume Rendering:**
    Perform standard volume rendering using the combined density $\sigma$ and color $\mathbf{c}$ to generate the rendered color $\mathbf{C}(\mathbf{r})$ along a camera ray $\mathbf{r}$:
    $$
    \mathbf{C}(\mathbf{r}) = \sum_{j=1}^N T_j (1 - \exp(-\sigma_j \delta_j)) \mathbf{c}_j
    $$
    where $T_j = \exp(-\sum_{k=1}^{j-1} \sigma_k \delta_k)$ is the accumulated transmittance, $\delta_j$ is the distance between samples, and $\mathbf{c}_j$ is the color at sample $j$ [S1].

6.  **Optional Segmentation:**
    Estimate a foreground mask $\mathbf{M}(\mathbf{r})$ as the integral of opacity:
    $$
    \mathbf{M}(\mathbf{r}) = \sum_{j=1}^N T_j (1 - \exp(-\sigma_j \delta_j))
    $$
    [S1]
    To generate a segmentation image $\mathbf{S}^i(\mathbf{r})$ for part $i$, determine the part index with the greatest density at each sample $j$:
    $$
    s_j(\mathbf{r}) = \arg \max_i \{\sigma_j^i \mid i \in [1, P]\}
    $$
    $$
    \mathbf{S}^i(\mathbf{r}) = \sum_{j=1}^N T_j (1 - \exp(-\sigma_j \delta_j)) (s_j(\mathbf{r}) == i)
    $$
    [S1]

**Parameters:**
*   $\tau$: Temperature parameter for the softmax function. Typical value not given in the sources [S1].

**Pitfalls:**
*   **Zero Density Problem:** Training is dominated by zero-density point samples because a surface point belongs to only one part, resulting in zero density for all other parts [S1].
*   **Computational Cost:** The computational cost is proportional to the number of object parts $P$, limiting representation capacity for complex articulated objects [S1].
*   **Non-Differentiable Max:** Using a max operation to select the highest density prevents gradient flow to all RT-NeRF models, necessitating the use of softmax [S1].

## Subtopics

### Holistic NARF
Holistic NARF (NARFH) combines the inputs of the RT-NeRF models from Part-Wise NARF and feeds them as a whole into a single NeRF model for direct regression of final density and color [S1]. Unlike Part-Wise NARF, NARFH does not satisfy Part Dependency because all parameters are considered for each 3D location, and object part segmentation masks cannot be generated using Eq. 18 [S1]. However, NARFH has computational cost almost constant to the number of object parts and naturally avoids the zero density problem [S1].

## Operating characteristics
*   **Time Complexity:** Proportional to the number of object parts $P$ in Part-Wise NARF, as each part's RT-NeRF must be queried [S1]. Holistic NARF has computational cost almost constant to the number of object parts [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Strengths:** Explicitly estimated rigid transformations avoid implicit transformation issues and part dependency, allowing for better generalization to novel poses compared to methods that learn transformations implicitly [S1].
*   **Limitations:** Part-Wise NARF suffers from high computational cost and inefficient training due to zero-density samples [S1]. Holistic NARF loses the ability to generate explicit part segmentation masks based on density dominance [S1].
*   **When to use:** Use when explicit control over articulated parts is required and pose annotations are available [S1][S2, unofficial]. Use Holistic NARF if computational efficiency is critical and segmentation masks are not needed [S1].

## Background
NARF is a method that decomposes articulated objects into rigid parts with local coordinate systems and global shape variations [S2, unofficial]. It builds on the concept of Rigidly Transformed Neural Radiance Fields (RT-NeRF) [S1]. The method was developed to address the limitations of previous approaches like P-NeRF, which suffered from part dependency issues where the network learned erroneous dependencies between parts [S1]. NARF is trained via pose-annotated images, and the converged model can be used to render novel views by manipulating poses, estimate depth maps, and perform body parts segmentation [S2, unofficial].

## Sources
[S1] Neural Articulated Radiance Field, https://doi.org/10.1109/iccv48922.2021.00571, fetched 2026-10-26
[S2] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
