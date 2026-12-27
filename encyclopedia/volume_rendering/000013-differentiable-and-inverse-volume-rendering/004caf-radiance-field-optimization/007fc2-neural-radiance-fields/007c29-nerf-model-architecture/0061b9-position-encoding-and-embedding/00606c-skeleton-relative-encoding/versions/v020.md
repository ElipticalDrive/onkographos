# Skeleton-Relative Encoding

Also called: A-NeRF Skeleton-Relative Encoding, Relative Encoding, Skeleton-Relative Input Encoding

## Overview
Skeleton-Relative Encoding transforms query locations and view directions into local bone-relative coordinate systems before processing them through a NeRF network, explicitly incorporating domain knowledge of human body part linkage [S1, unofficial]. It differs from standard position encoding by mapping queries to multiple local frames rather than a single global frame, allowing the model to capture articulated motion and piece-wise rigidity [S1, unofficial].

## How it works
**Inputs and Outputs:**
The method takes a world query position $q \in \mathbb{R}^3$, a view direction $d \in \mathbb{R}^3$, and skeleton pose parameters $\theta_k$ as inputs [S1, unofficial]. It outputs a combined encoding vector $e_k$ passed to the NeRF network $F_\phi$ [S1, unofficial].

**Data Structures:**
The skeleton pose is represented by transformations $T(\theta_k, m)$ for $m=1 \dots M$ bones [S1, unofficial]. In the primary implementation, $M=24$ [S1, unofficial]. The transformation $T(\theta_k, m)$ maps local bone coordinates to world coordinates, and its inverse $T^{-1}(\theta_k, m)$ maps world coordinates to local bone coordinates [S1, unofficial]. The rotational part of the inverse transformation is denoted $[T^{-1}(\theta_k, m)]_{3\times3}$ [S1, unofficial].

**Steps:**
1. Compute Bone-relative Position: For each bone $m$, transform the world query $q$ to the local bone coordinate system [S1, unofficial].
2. Compute Relative Distance: Calculate the L2 norm of the bone-relative position for each bone [S1, unofficial].
3. Compute Relative Direction: Normalize the bone-relative position to capture orientation information [S1, unofficial].
4. Compute Relative Ray Direction: Rotate the incoming ray direction $d$ by the rotational part of the inverse bone-to-world transformation [S1, unofficial].
5. Apply Cutoff Function: Multiply the distance and ray direction encodings by a cutoff function to reduce the influence of distant bones [S1, unofficial].
6. Combine Encoding: Concatenate the encoded components to form the final input vector [S1, unofficial].

**Formulas:**
* Bone-relative Position: $\tilde{q}_{k,m} = T^{-1}(\theta_k, m)q$ [S1, unofficial].
* Relative Distance: $\tilde{v}_{k,m} = \|\tilde{q}_{k,m}\|_2 \in \mathbb{R}$ [S1, unofficial].
* Relative Direction: $\tilde{r}_{k,m} = \frac{\tilde{q}_{k,m}}{\|\tilde{q}_{k,m}\|_2} \in \mathbb{R}^3$ [S1, unofficial].
* Relative Ray Direction: $\tilde{d}_{k,m} = [T^{-1}(\theta_k, m)]_{3\times3} d \in \mathbb{R}^3$ [S1, unofficial].
* Cutoff Function: $h(\tilde{v}_{k,m}) = 1 - S(\tau(\tilde{v}_{k,m} - t))$ [S1, unofficial].
* Combined Encoding: $e_k = [h(\tilde{v}_k)\Gamma(\tilde{v}_k), \tilde{r}_k, h(\tilde{v}_k)\Gamma(\tilde{d}_k)]$ [S1, unofficial].
Where $\tilde{q}_k, \tilde{v}_k, \tilde{r}_k, \tilde{d}_k$ are vectors of size $M$ containing the per-bone values, $S$ is the sigmoid function, $\Gamma$ denotes positional encoding, and $[\cdot]_{3\times3}$ extracts the rotational submatrix [S1, unofficial].

**Parameters:**
* Number of bones: 24 (indices 1 to 24) [S1, unofficial].
* Cutoff parameters ($t, \tau$): Not given in the sources [S1, unofficial].

**Pitfalls:**
* Dimensionality: Using bone-relative position vectors instead of relative distance scalars increases the input dimensionality by an order of magnitude [S1, unofficial].
* Direction Encoding: The relative direction encoding $\tilde{r}_k$ does not benefit from positional encoding and must be passed directly into $e_k$ [S1, unofficial].
* Ambiguity: Mapping queries to a single closest bone causes ambiguities at equidistant points and fails to capture muscle bulging, which the all-bone cutoff approach mitigates [S1, unofficial].

## Subtopics

### P-NeRF Input Encoding
P-NeRF takes a global 3D location $x$ and part transformations $\{l_i | i=1,\dots,P\}$ as input [S2]. It uses the 6D vector se(3) representation $\xi_i$ of each transformation $l_i$ [S2]. The network input is formed by concatenating the positional encodings of $x$, $\{\xi_i\}$, bone length $\zeta$, and view direction $d$ [S2]. Formally: $F_{\Theta}^{\mathcal{P}} : (\gamma(\mathbf{x}), \{\gamma(\xi^i) | i = 1, \dots, P\}, \gamma(\zeta), \gamma(\mathbf{d})) \rightarrow (\sigma, c)$ [S2]. This approach concatenates encoded transformations rather than transforming queries into local bone frames [S2].

## Operating characteristics
* Complexity: Computational cost increases linearly with the number of bones $M$ due to per-bone transformations [S1, unofficial].
* Memory: Input dimensionality scales with $M$ [S1, unofficial].
* Strengths: Captures articulated motion and piece-wise rigidity, maintains invariance to global person shift and rotation, and allows pose-dependent deformation [S1, unofficial].
* Limitations: Higher dimensionality when using relative position instead of distance, and a dependency on skeleton pose estimation or optimization [S1, unofficial].
* When to use: Modeling articulated human bodies where bone linkage is critical, particularly when global position encoding fails to capture local rigid body motion [S1, unofficial].

## Background
The method originated in A-NeRF (Articulated Neural Radiance Fields) [S1, unofficial]. It was designed to learn human shape, appearance, and pose from monocular video by incorporating domain knowledge of body part linkage [S1, unofficial]. The approach avoids reliance on explicit parametric surface models like SMPL [S1, unofficial].

## Sources
[S1] A-NeRF: Articulated Neural Radiance Fields for Learning Human Shape, Appearance, and Pose, https://doi.org/10.48550/arxiv.2102.06199, fetched 2026-10-30 (unofficial)
[S2] Neural Articulated Radiance Field, https://doi.org/10.1109/iccv48922.2021.00571, fetched 2026-10-26
