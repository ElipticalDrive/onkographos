# 4D-Rotor Gaussian Splatting

Also called: 4D-Rotor GS, Clifford Algebra 4DGS

## Overview
4D-Rotor Gaussian Splatting (4DRotorGS) is a differentiable rendering method for dynamic scenes that lifts 3D Gaussians into 4D space $(x, y, z, t)$ using a rotor-based rotation representation from Clifford algebra [S3, S4, unofficial]. Unlike sibling methods such as [Real-time 4DGS](7335-real-time-4dgs.md) which use dual-quaternions that entangle spatial and temporal rotations, 4DRotorGS provides a spatial-temporal separable and interpretable rotation representation [S3, unofficial]. It avoids the numerical instability of directly inverting the 3D covariance matrix by leveraging block matrix inversion formulas on the 4D covariance to compute sliced 3D parameters [S3, unofficial].

## How it works

### Inputs and Outputs
**Inputs:**
*   A set of $N$ 4D Gaussians, each defined by a 4D center $\boldsymbol{\mu}_{4D}$, a 4D covariance $\boldsymbol{\Sigma}_{4D}$, spherical harmonics coefficients (or RGB color), and opacity $o$ [S3, unofficial].
*   Camera parameters (extrinsics $\mathbf{V}$, intrinsics) and a specific timestamp $t$ for the frame to render [G].
*   Scene scales for normalizing 4D neighbor distances [S3, unofficial].

**Outputs:**
*   A 2D rendered image $C$ and depth/alpha buffers [G].

### Data Structures
**4D Rotor $\mathbf{r}$:**
A 4D rotor consists of 8 components stored as a vector of size 8: $[s, b_{01}, b_{02}, b_{12}, b_{03}, b_{13}, b_{23}, p]$ [S3, unofficial]. These correspond to the Clifford algebra basis elements $1, \mathbf{e}_{01}, \mathbf{e}_{02}, \mathbf{e}_{12}, \mathbf{e}_{03}, \mathbf{e}_{13}, \mathbf{e}_{23}, \mathbf{e}_{0123}$, where $\mathbf{e}_{ij} = \mathbf{e}_i \wedge \mathbf{e}_j$ and $\mathbf{e}_{0123} = \mathbf{e}_0 \wedge \mathbf{e}_1 \wedge \mathbf{e}_2 \wedge \mathbf{e}_3$ [S3, unofficial]. The axes $0,1,2,3$ correspond to $x,y,z,t$ [S3, unofficial].

**4D Covariance Block Matrices:**
The 4D covariance $\boldsymbol{\Sigma}_{4D}$ and its inverse $\boldsymbol{\Sigma}_{4D}^{-1}$ are partitioned into symmetric block matrices [S3, unofficial]:
$$
\boldsymbol{\Sigma}_{4D} = \begin{pmatrix} \mathbf{U} & \mathbf{V} \\ \mathbf{V}^T & \mathbf{W} \end{pmatrix}, \quad \boldsymbol{\Sigma}_{4D}^{-1} = \begin{pmatrix} \mathbf{A} & \mathbf{M} \\ \mathbf{M}^T & \mathbf{Z} \end{pmatrix}
$$
where $\mathbf{U}, \mathbf{A}$ are $3 \times 3$ matrices, $\mathbf{V}$ is $3 \times 1$, and $\mathbf{W}, \mathbf{Z}$ are scalars [S3, unofficial].

### Steps
1.  **Initialization**: Randomly sample spatial positions within an axis-aligned bounding box (e.g., $[-1.3, 1.3]^3$ for D-NeRF, or SfM range for Plenoptic Video) [S3, unofficial]. Uniformly sample time means $\mu_t$ from $[0, 1]$ for D-NeRF or $[0, 10]$ for Plenoptic Video [S3, unofficial]. Initialize time scale $s_t$ to $0.1414$ for D-NeRF or $1.414$ for Plenoptic Video [S3, unofficial]. Initialize 3D scales $s_x, s_y, s_z$ [S3, unofficial]. Initialize rotor components $\mathbf{r}$ to satisfy normalization constraints [S3, unofficial].
2.  **Rotor Normalization**: To ensure $\mathbf{r}$ represents a valid rotation, enforce two conditions: $ps - b_{01}b_{23} + b_{02}b_{13} - b_{03}b_{12} = 0$ and $\sum \text{components}^2 = 1$ [S3, unofficial]. Compute squared norm $l^2 = \sum \text{components}^2$ and $\Delta = b_{01}b_{23} - b_{02}b_{13} + b_{03}b_{12}$ [S3, unofficial]. Compute $\varepsilon = ps - \Delta$ [S3, unofficial]. Compute gradient $\nabla \varepsilon$ with components $\frac{\partial \varepsilon}{\partial p} = s, \frac{\partial \varepsilon}{\partial s} = p, \frac{\partial \varepsilon}{\partial b_{01}} = -b_{23}, \frac{\partial \varepsilon}{\partial b_{23}} = -b_{01}, \frac{\partial \varepsilon}{\partial b_{02}} = b_{13}, \frac{\partial \varepsilon}{\partial b_{13}} = b_{02}, \frac{\partial \varepsilon}{\partial b_{03}} = -b_{12}, \frac{\partial \varepsilon}{\partial b_{12}} = -b_{03}$ [S3, unofficial]. Calculate step size $\delta = \frac{-l^2 + \sqrt{l^4 - 4\varepsilon^2}}{2\varepsilon}$ [S3, unofficial]. Update $\mathbf{r} \leftarrow \mathbf{r} + \delta \nabla \varepsilon$ [S3, unofficial].
3.  **Rotor-to-Matrix Mapping**: Unpack normalized $\mathbf{r}$ into $s, b_{01}, b_{02}, b_{12}, b_{03}, b_{13}, b_{23}, p$ [S1, S3, unofficial]. Construct matrix $\mathbf{M}_l$ from $s, b_{01}, b_{02}, b_{03}$ using the permutation pattern `[s, -b_01, -b_02, -b_03, b_01, s, -b_03, b_02, b_02, b_03, s, -b_01, b_03, -b_02, b_01, s]` reshaped to $(N, 4, 4)$ and permuted [S1, unofficial]. Construct matrix $\mathbf{M}_r$ from $b_{12}, b_{13}, b_{23}, p$ using the pattern `[p, b_12, b_13, b_23, -b_12, p, -b_23, b_13, -b_13, b_23, p, -b_12, -b_23, -b_13, b_12, p]` reshaped to $(N, 4, 4)$ and permuted [S1, unofficial]. Compute $\mathbf{R}_{4D} = \mathbf{M}_l \mathbf{M}_r$ and flip the last two dimensions [S1, unofficial].
4.  **Temporal Slicing**: At timestamp $t$, extract blocks $\mathbf{U}, \mathbf{V}, \mathbf{W}$ from $\boldsymbol{\Sigma}_{4D}$ [S3, unofficial]. Compute temporal decay $\lambda = \mathbf{W}^{-1}$ [S3, unofficial]. Compute sliced 3D covariance $\boldsymbol{\Sigma}_{3D} = \mathbf{U} - \frac{\mathbf{V}\mathbf{V}^T}{\mathbf{W}}$ [S3, unofficial]. Compute time-dependent center $\boldsymbol{\mu}(t) = (\mu_x, \mu_y, \mu_z)^T + (t - \mu_t) \frac{\mathbf{V}}{\mathbf{W}}$ [S3, unofficial].
5.  **Rendering**: Project sliced 3D Gaussians to 2D image plane using standard projection $\boldsymbol{\Sigma}' = \mathbf{J}\mathbf{V}\mathbf{V}^T\mathbf{J}^T$ [S3, unofficial]. Sort by depth and perform alpha blending $C = \sum_{i=1}^N c_i \alpha_i \prod_{j=1}^{i-1} (1 - \alpha_j)$ [S3, unofficial].
6.  **Optimization**: Back-propagate gradients from image loss to guide adaptive density control [S3, unofficial]. Prune Gaussians with near-zero opacity [S3, unofficial]. Calculate 4D nearest neighbors using Euclidean distance, balancing scales with scene scales [S3, unofficial].

### Formulas
*   4D Gaussian: $G_{4D}(\mathbf{x}) = e^{-\frac{1}{2}(\mathbf{x} - \boldsymbol{\mu}_{4D})^T \boldsymbol{\Sigma}_{4D}^{-1} (\mathbf{x} - \boldsymbol{\mu}_{4D})}$ [S3, unofficial].
*   4D Covariance factorization: $\boldsymbol{\Sigma}_{4D} = \mathbf{R}_{4D} \mathbf{S}_{4D} \mathbf{S}_{4D}^T \mathbf{R}_{4D}^T$, where $\mathbf{S}_{4D} = \text{diag}(s_x, s_y, s_z, s_t)$ [S3, unofficial].
*   Sliced 3D Gaussian: $G_{3D}(\mathbf{x}, t) = e^{-\frac{1}{2}\lambda(t-\mu_t)^2} e^{-\frac{1}{2}[\mathbf{x}-\boldsymbol{\mu}(t)]^T \boldsymbol{\Sigma}_{3D}^{-1}[\mathbf{x}-\boldsymbol{\mu}(t)]}$ [S3, unofficial].
*   Entropy loss: $L_{\text{entropy}} = \frac{1}{N} \sum_{i=1}^N -o_i \log(o_i)$ [S3, unofficial].
*   4D consistency loss: $L_{\text{consistent4D}} = \frac{1}{N} \sum_{i=1}^N \left\| \mathbf{s}_i - \frac{1}{K} \sum_{j \in \Omega_i} \mathbf{s}_j \right\|_1$, where $\mathbf{s}_i$ is the speed term $\mathbf{V}/\mathbf{W}$, $K$ is neighbors, $\Omega_i$ is set of $K$ nearest 4D neighbors [S3, unofficial].
*   Total loss: $L = (1 - \lambda_1)L_1 + \lambda_1 L_{ssim} + \lambda_2 L_{\text{entropy}} + \lambda_3 L_{\text{consistent4D}}$ [S3, unofficial].

### Parameters
*   Learning rates (Adam): positions/times $1.6 \times 10^{-4}$ (decay to $1.6 \times 10^{-6}$ at step 30,000), 3D/time scales $5 \times 10^{-3}$, rotation $1 \times 10^{-3}$, SH low degree $2.5 \times 10^{-3}$, SH high degrees $1.25 \times 10^{-4}$, opacity $0.05$ [S3, unofficial].
*   Optimization steps: 30,000 for Plenoptic, 20,000 for D-NeRF [S3, unofficial].
*   Densification: every 100 steps, steps 500–15,000 [S3, unofficial].
*   Opacity reset: every 3,000 steps [S3, unofficial].

### Edge Cases and Pitfalls
*   Numerical instability in covariance inversion is avoided by using block matrix inversion on $\boldsymbol{\Sigma}_{4D}$ to compute $\boldsymbol{\Sigma}_{3D}$ [S3, unofficial].
*   Entropy loss does not improve PSNR for dense-view reconstruction but helps condense surface for sparse-view [S3, unofficial].
*   4D neighbor calculation requires balancing different dimension scales by dividing with corresponding spatial and temporal scene scales [S3, unofficial].

## Subtopics

### 4D Scaling and Rotation Construction
Constructs the 4D transformation matrix by combining scaling and rotation. Initializes a zero matrix $\mathbf{L}$ of shape $(N, 4, 4)$, sets diagonal elements to scaling factors $s_x, s_y, s_z, s_t$, computes the rotation matrix $\mathbf{R}$ using the rotor normalization and mapping steps, and returns $\mathbf{R} \mathbf{L}$ [S1, unofficial].

### 4D Rotor Normalization
The specific numerical procedure to enforce the Clifford algebra constraints on the 8-component rotor vector. It calculates the squared norm $l^2$ and the constraint violation $\varepsilon$, then applies a gradient-based correction step $\delta$ to satisfy both the unit norm and the pseudo-scalar constraint $ps - \Delta = 0$ [S3, unofficial].

## Operating characteristics
*   **Complexity:** Rendering complexity is $O(N)$ per pixel for blending, with overhead for computing sliced 3D covariance and center per timestamp [S3, unofficial].
*   **Performance:** Achieves real-time rendering speeds comparable to 3DGS when implemented in CUDA [S3, unofficial].
*   **Strengths:** Interpretable separation of spatial and temporal rotations; handles dynamic scenes with appearing/disappearing objects better than deformation-based methods; avoids numerical instability in covariance inversion [S3, unofficial].
*   **Limitations:** Entropy loss does not improve PSNR for dense-view reconstruction (e.g., vanilla 3DGS garden scene) but helps in sparse-view [S3, unofficial].
*   **Metrics:** On D-NeRF dataset, full model PSNR is 33.06. Removing KNN reduces it to 31.91; removing Entropy to 32.11; removing Batch to 32.64 [S3, unofficial].

## Background
4D-Rotor Gaussian Splatting was introduced in 2024 [S3, unofficial]. It builds on 3D Gaussian Splatting [Kerbl et al. 2023] by lifting Gaussians into 4D space. It contrasts with RealTime4DGS [Yang et al. 2024] by using Clifford algebra rotors instead of dual-quaternions for better interpretability and spatial-temporal separability [S3, unofficial]. The method is used for dynamic scene reconstruction from multi-view videos, such as the D-NeRF and Plenoptic Video datasets [S3, unofficial].

## Sources
[S1] LogosIntelligenceLab/4d-gaussian-splatting, https://github.com/LogosIntelligenceLab/4d-gaussian-splatting, fetched 2026-10-27 (unofficial)
[S2] Gaussian Splatting — All Variants Cheat Sheet, https://www.chengjianglong.com/ml/3D-Gaussian_Splatting_SOTA_Updated.html, fetched 2026-10-27 (unofficial)
[S3] 4D-Rotor Gaussian Splatting, https://arxiv.org/abs/2402.03307, fetched 2026-10-27 (unofficial)
[S4] Dynamic Scene Reconstruction: Recent Advance in Real-time Rendering and Streaming, https://doi.org/10.48550/arXiv.2503.08166, fetched 2026-10-29 (unofficial)
