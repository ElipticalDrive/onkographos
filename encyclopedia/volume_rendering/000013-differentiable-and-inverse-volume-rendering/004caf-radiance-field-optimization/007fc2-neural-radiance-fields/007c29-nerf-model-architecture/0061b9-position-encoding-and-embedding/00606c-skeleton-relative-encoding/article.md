# Skeleton-Relative Encoding

Also called: A-NeRF Skeleton-Relative Encoding, Relative Encoding, Skeleton-Relative Input Encoding

## Overview
Skeleton-Relative Encoding transforms query locations and view directions into local bone-relative coordinate systems before processing them through a NeRF network, explicitly incorporating domain knowledge of human body part linkage [S1, unofficial]. It differs from standard position encoding by mapping queries to multiple local frames rather than a single global frame, allowing the model to capture articulated motion and piece-wise rigidity [S1, unofficial]. Builds on [Position Encoding and Embedding](18459-position-encoding-and-embedding.md) and differs from [Frequency-Modulated Position Encoding](15897-frequency-modulated-position-encoding.md), [Neural Light Fields with Ray-Space Embedding](17616-neural-light-fields-with-ray-space-embedding.md), [Ray-Space Embedding Network with Local Affine Transformation](18128-ray-space-embedding-network-with-local-affine-transformation.md), [Position Encoding](18204-position-encoding.md), and [Random Offset Annealed Fourier Encoding](18686-random-offset-annealed-fourier-encoding.md).

## How it works
**Inputs and Outputs:** The method takes a world query position $q \in \mathbb{R}^3$, a view direction $d \in \mathbb{R}^3$, and skeleton pose parameters $\theta_k$ as inputs [S1, unofficial]. It outputs a combined encoding vector $e_k$ passed to the NeRF network $F_\phi$ [S1, unofficial].

**Data Structures:** The skeleton pose is represented by transformations $T(\theta_k, m)$ for $m=1 \dots 24$ bones [S1, unofficial]. The transformation $T(\theta_k, m)$ maps local bone coordinates to world coordinates, and its inverse $T^{-1}(\theta_k, m)$ maps world coordinates to local bone coordinates [S1, unofficial]. The rotational part of the inverse transformation is denoted $[T^{-1}(\theta_k, m)]_{3\times3}$ [S1, unofficial].

**Steps:**
1. Compute Bone-relative Position: For each bone $m$, transform the world query $q$ to the local bone coordinate system [S1, unofficial].
2. Compute Relative Distance: Calculate the L2 norm of the bone-relative position for each bone [S1, unofficial].
3. Compute Relative Direction: Normalize the bone-relative position to capture orientation information [S1, unofficial].
4. Compute Relative Ray Direction: Rotate the incoming ray direction $d$ by the rotational part of the inverse transformation $[T^{-1}(\theta_k, m)]_{3\times3}$ [S1, unofficial].
5. Apply Cutoff Function: Multiply the distance and ray direction encodings by a cutoff function to reduce the influence of distant bones [S1, unofficial].
6. Combine Encoding: Concatenate the encoded components to form the final input vector [S1, unofficial].

**Formulas:**
* Bone-relative Position: $\tilde{q}_{k,m} = T^{-1}(\theta_k, m)q$ [S1, unofficial].
* Relative Distance: $\tilde{v}_{k,m} = \|\tilde{q}_{k,m}\|_2 \in \mathbb{R}$ [S1, unofficial].
* Relative Direction: $\tilde{r}_{k,m} = \frac{\tilde{q}_{k,m}}{\|\tilde{q}_{k,m}\|_2} \in \mathbb{R}^3$ [S1, unofficial].
* Relative Ray Direction: $\tilde{d}_{k,m} = [T^{-1}(\theta_k, m)]_{3\times3} d \in \mathbb{R}^3$ [S1, unofficial].
* Cutoff Function: $h(\tilde{v}_{k,m}) = 1 - S(\tau(\tilde{v}_{k,m} - t))$ [S1, unofficial].
* Combined Encoding: $e_k = [h(\tilde{v}_k)\Gamma(\tilde{v}_k), \tilde{r}_k, h(\tilde{v}_k)\Gamma(\tilde{d}_k)]$ [S1, unofficial].
Where $\tilde{q}_k, \tilde{v}_k, \tilde{r}_k, \tilde{d}_k$ are vectors of size 24 containing the per-bone values, $S$ is the sigmoid function, $\Gamma$ denotes positional encoding, and $[\cdot]_{3\times3}$ extracts the rotational submatrix [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def skeleton_relative_encoding(q, d, T_inv_matrices, t=0.5, tau=10.0):
    # q: (3,), d: (3,), T_inv_matrices: list of 24 4x4 matrices
    # t: cutoff point, tau: sharpness
    v_list, r_list, d_list = [], [], []
    for m in range(24):
        # 1. Bone-relative position
        q_tilde = T_inv_matrices[m] @ q
        # 2. Relative distance
        v = np.linalg.norm(q_tilde)
        # 3. Relative direction
        r = q_tilde / v if v > 1e-8 else np.zeros(3)
        # 4. Relative ray direction
        d_tilde = T_inv_matrices[m][:3, :3] @ d
        v_list.append(v)
        r_list.append(r)
        d_list.append(d_tilde)
    # 5. Apply cutoff
    v_arr = np.array(v_list)
    h = 1.0 - 1.0 / (1.0 + np.exp(-tau * (v_arr - t)))
    # 6. Combine encoding
    # Gamma is positional encoding [G]
    enc_v = h * positional_encoding(v_arr)
    enc_d = h * positional_encoding(np.array(d_list))
    enc_r = np.array(r_list)
    e_k = np.concatenate([enc_v, enc_r, enc_d])
    return e_k
```

**Parameters:**
* Number of bones: 24 (indices 1 to 24) [S1, unofficial].
* Cutoff parameters: $t$ (cutoff point) and $\tau$ (sharpness) are defined in the cutoff function, but specific numerical values are not given in the sources [S1, unofficial].

**Pitfalls:**
* Dimensionality: Using bone-relative position vectors instead of relative distance scalars increases the input dimensionality by an order of magnitude [S1, unofficial].
* Direction Encoding: The relative direction encoding $\tilde{r}_k$ does not benefit from positional encoding and must be passed directly into $e_k$ [S1, unofficial].
* Ambiguity: Mapping queries to a single closest bone causes ambiguities at equidistant points and fails to capture muscle bulging, which the all-bone cutoff approach mitigates [S1, unofficial].

## Subtopics

### P-NeRF Input Encoding
P-NeRF takes a global 3D location $x$ and part transformations $\{l_i | i=1,\dots,P\}$ as input [S2]. It uses the 6D vector se(3) representation $\xi_i$ of each transformation $l_i$ [S2]. The network input is formed by concatenating the positional encodings of $x$, $\{\xi_i\}$, bone length $\zeta$, and view direction $d$ [S2]. Formally: $F_{\Theta}^{\mathcal{P}} : (\gamma(\mathbf{x}), \{\gamma(\xi^i) | i = 1, \dots, P\}, \gamma(\zeta), \gamma(\mathbf{d})) \rightarrow (\sigma, c)$ [S2]. This approach concatenates encoded transformations rather than transforming queries into local bone frames [S2].

## Operating characteristics
* Complexity: Computational cost increases linearly with the number of bones $M$ due to per-bone transformations [S1, unofficial].
* Memory: Input dimensionality scales with the number of bones $M$, with bone-relative position vectors increasing it by an order of magnitude compared to relative distance scalars [S1, unofficial].
* Strengths: Captures articulated motion and piece-wise rigidity, maintains invariance to global person shift and rotation, and allows pose-dependent deformation [S1, unofficial].
* Limitations: Higher dimensionality when using relative position instead of distance, and a dependency on skeleton pose estimation or optimization [S1, unofficial].
* When to use: Modeling articulated human bodies where bone linkage is critical, particularly when global position encoding fails to capture local rigid body motion [S1, unofficial].

## Background
The method originated in A-NeRF (Articulated Neural Radiance Fields) [S1, unofficial]. It was designed to learn human shape, appearance, and pose from dynamic skeleton poses by incorporating domain knowledge of body part linkage [S1, unofficial]. The approach avoids reliance on explicit parametric surface models like SMPL [S1, unofficial].

## Sources
[S1] A-NeRF: Articulated Neural Radiance Fields for Learning Human Shape, Appearance, and Pose, https://doi.org/10.48550/arxiv.2102.06199, fetched 2026-10-30 (unofficial)
[S2] Neural Articulated Radiance Field, https://doi.org/10.1109/iccv48922.2021.00571, fetched 2026-10-26
