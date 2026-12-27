# Skeleton-Relative Encoding

Also called: A-NeRF Skeleton-Relative Encoding, Relative Encoding, Skeleton-Relative Input Encoding

## Overview
Skeleton-Relative Encoding transforms query locations and view directions relative to a skeleton before determining color and opacity, incorporating domain knowledge of body part linkage [S1, unofficial]. It sets itself apart from standard Position Encoding by explicitly mapping world coordinates into local bone-relative coordinate systems, thereby handling articulated motion and preserving piece-wise rigidity [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** World query position $q \in \mathbb{R}^3$, view direction $d \in \mathbb{R}^3$, and skeleton pose parameters $\theta_k$ defining the transformation $T(\theta_k, m)$ for each bone $m$ [S1, unofficial].
*   **Outputs:** Combined encoding vector $e_k$ passed to the NeRF network $F_\phi$ [S1, unofficial].

**Data Structures:**
*   **Skeleton:** Defined by $M$ bones (typically $M=24$) [S1, unofficial]. Each bone $m$ has a bone-to-world transformation matrix $T(\theta_k, m) \in \mathbb{R}^{4 \times 4}$ [S1, unofficial].
*   **Encoding Components:**
    *   $\tilde{v}_k \in \mathbb{R}^M$: Relative distances.
    *   $\tilde{r}_k \in \mathbb{R}^{3M}$: Relative directions.
    *   $\tilde{d}_k \in \mathbb{R}^{3M}$: Relative ray directions [S1, unofficial].

**Steps:**
1.  **Compute Bone-relative Position:** For each bone $m \in \{1, \dots, M\}$, transform the world query $q$ to local bone coordinates:
    $$ \tilde{q}_{k,m} = T^{-1}(\theta_k, m)q $$
    where $T^{-1}(\theta_k, m)$ is the inverse of the bone-to-world transformation [S1, unofficial].

2.  **Compute Relative Distance:** Calculate the L2 norm of the bone-relative position:
    $$ \tilde{v}_{k,m} = \|\tilde{q}_{k,m}\|_2 \in \mathbb{R} $$
    This radial encoding captures spherically shaped limbs and is preferred over full position vectors for lower dimensionality and better reconstruction accuracy [S1, unofficial].

3.  **Compute Relative Direction:** Normalize the bone-relative position to capture orientation:
    $$ \tilde{r}_{k,m} = \frac{\tilde{q}_{k,m}}{\|\tilde{q}_{k,m}\|_2} \in \mathbb{R}^3 $$
    This direction encoding is passed directly into the final input without subsequent positional encoding [S1, unofficial].

4.  **Compute Relative Ray Direction:** Rotate the incoming ray direction $d$ by the rotational part of the bone-to-world transformation:
    $$ \tilde{d}_{k,m} = [T^{-1}(\theta_k, m)]_{3\times3} d \in \mathbb{R}^3 $$
    where $[T^{-1}(\theta_k, m)]_{3\times3}$ is the upper-left $3 \times 3$ rotation submatrix [S1, unofficial].

5.  **Apply Cutoff Function:** To reduce the influence of irrelevant bones, apply a windowed cutoff to the distance and ray direction encodings:
    $$ h(\tilde{v}_{k,m}) = 1 - S(\tau(\tilde{v}_{k,m} - t)) $$
    where $S$ is the sigmoid function, $t$ is the cutoff point, and $\tau$ is the sharpness parameter [S1, unofficial].

6.  **Construct Final Encoding:** Combine the components. Let $\Gamma$ denote the standard Positional Encoding function [G]. The final input $e_k$ is:
    $$ e_k = [h(\tilde{v}_k)\Gamma(\tilde{v}_k), \tilde{r}_k, h(\tilde{v}_k)\Gamma(\tilde{d}_k)] $$
    Here, $\tilde{v}_k$ and $\tilde{d}_k$ are vectors of length $M$, and $\tilde{r}_k$ is a vector of length $3M$ [S1, unofficial]. The notation $h(\tilde{v}_k)\Gamma(\tilde{v}_k)$ implies element-wise multiplication of the scalar cutoff $h(\tilde{v}_{k,m})$ with the encoded distance $\Gamma(\tilde{v}_{k,m})$ for each bone [S1, unofficial].

**Parameters:**
*   **Number of bones ($M$):** 24 [S1, unofficial].
*   **Cutoff point ($t$):** Not given in the sources [G].
*   **Sharpness ($\tau$):** Not given in the sources [G].

**Pitfalls:**
*   **Dimensionality:** Using full bone-relative position vectors $\tilde{q}_{k,m}$ increases dimensionality by an order of magnitude compared to relative distance $\tilde{v}_{k,m}$ [S1, unofficial].
*   **Direction Encoding:** Relative direction $\tilde{r}_{k,m}$ does not benefit from subsequent positional encoding and must be passed directly [S1, unofficial].
*   **Ambiguity:** Bone-relative position encoding can have ambiguities when $q$ is at equal distance to two bones; relative distance mitigates this [S1, unofficial].

## Subtopics

### P-NeRF Input Encoding
P-NeRF takes a global 3D location $x$ and part transformations $\{l_i | i=1,\dots,P\}$ as input [S2]. It uses the 6D vector se(3) representation $\xi_i$ of transformation $l_i$ [S2]. The network input is the concatenation of positional encodings of $x$, $\{\xi_i\}$, bone length $\zeta$, and view direction $d$: $F_{\Theta}^{\mathcal{P}} : (\gamma(\mathbf{x}), \{\gamma(\xi^i) | i = 1, \dots, P\}, \gamma(\zeta), \gamma(\mathbf{d})) \rightarrow (\sigma, c)$ [S2]. This approach concatenates encoded transformations rather than transforming query points into local bone coordinates [S2].

## Operating characteristics
*   **Complexity:** Time complexity increases linearly with the number of bones $M$ due to the computation of relative coordinates for each bone [G]. Memory complexity also scales with $M$ as the encoding vector size grows [G].
*   **Strengths:** Explicitly incorporates domain knowledge of body part linkage; invariant to global shift and rotation of the person; preserves piece-wise rigidity of articulated motion; allows for pose-dependent deformation [S1, unofficial].
*   **Limitations:** Requires a skeleton pose estimator for initialization; higher dimensionality if full position vectors are used instead of distances; requires careful tuning of cutoff parameters [S1, unofficial].
*   **When to use:** When rendering articulated human bodies with dynamic poses where standard NeRF fails to capture rigid body part motion [S1, unofficial].

## Background
Originated in A-NeRF (Articulated Neural Radiance Fields) [S1, unofficial]. It was developed to learn human shape, appearance, and pose from monocular video without relying on explicit parametric surface models like SMPL, instead using the skeleton as a reparameterization tool [S1, unofficial].

## Sources
[S1] A-NeRF: Articulated Neural Radiance Fields for Learning Human Shape, Appearance, and Pose, https://doi.org/10.48550/arxiv.2102.06199, fetched 2026-10-30 (unofficial)
[S2] Neural Articulated Radiance Field, https://doi.org/10.1109/iccv48922.2021.00571, fetched 2026-10-26
