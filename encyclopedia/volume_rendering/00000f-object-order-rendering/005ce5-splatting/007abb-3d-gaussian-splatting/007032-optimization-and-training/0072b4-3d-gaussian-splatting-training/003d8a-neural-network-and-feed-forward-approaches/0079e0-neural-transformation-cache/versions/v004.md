# Neural Transformation Cache


## Overview
The Neural Transformation Cache (NTC) is a compact, efficient, and adaptive neural structure used to model the spatial transformations (translations and rotations) of 3D Gaussians between consecutive timesteps in dynamic scene reconstruction [S1]. It solves the problem of computationally expensive per-frame optimization by replacing direct parameter updates with a learned mapping from previous Gaussian states to current transformation deltas [S1]. Unlike methods that optimize 3D Gaussian parameters directly for every frame, which is prohibitively slow, NTC predicts these deltas using a multi-resolution hash encoding and a shallow MLP, significantly reducing training time and storage requirements [S1].

## How it works
**Inputs and Outputs**
*   **Input:** The mean position $\mu$ of 3D Gaussians from the previous timestep ($i-1$) [S1].
*   **Output:** A 7-dimensional vector containing the translation delta $d\mu$ (3 dimensions) and the rotation delta $dq$ (4 dimensions, represented as a quaternion) [S1].

**Data Structures**
The NTC consists of a multi-resolution hash encoding and a fully-fused Multi-Layer Perceptron (MLP) [S1].
1.  **Multi-Resolution Hash Encoding:**
    *   **Voxel Grids:** The scene is represented by voxel grids at $L$ resolution levels [S1].
    *   **Hash Table:** Each grid level is mapped to a hash table storing learnable feature vectors [S1].
    *   **Feature Vector:** Each entry in the hash table is a $d$-dimensional vector [S1].
    *   **Encoding Calculation:** For a 3D position $x$, the encoding at resolution level $l$, denoted $h(x; l) \in \mathbb{R}^d$, is computed by linearly interpolating the feature vectors at the eight corners of the surrounding grid cell [S1].
    *   **Multi-Resolution Concatenation:** The final input to the MLP is the concatenation of encodings from all $L$ levels: $h(x) = [h(x; 0), h(x; 1), \dots, h(x; L-1)] \in \mathbb{R}^{Ld}$ [S1].
    *   **Normalization:** An axis-aligned bounding box (AABB) enclosing the scene is used to normalize 3D points before hashing [S1]. Points outside this box are discarded to prevent distant landscapes from influencing training [S1].
2.  **MLP:**
    *   **Architecture:** A fully-fused MLP with 2 hidden layers, each containing 64 neurons, using ReLU activation [S1].
    *   **Output Layer:** Produces a 7-dimensional vector [S1].

**Numbered Steps**
1.  **Warm-up Initialization (Timestep 0 only):** After training the initial 3D Gaussians at timestep 0, execute a warm-up phase [S1]. Input noise-augmented means of the initial 3D Gaussians into the NTC [S1]. Optimize NTC parameters for 3000 iterations (approx. 20 seconds) using the warm-up loss [S1]. Store these parameters to initialize the NTC for all subsequent timesteps [S1].
2.  **Transformation Prediction (Timestep $i > 0$):** Take the 3D Gaussians from timestep $i-1$ as input [S1]. Compute the hash encoding $h(\mu)$ for each Gaussian's mean $\mu$ [S1]. Pass $h(\mu)$ through the MLP to obtain $d\mu$ and $dq$ [S1].
3.  **Gaussian Update:** Update the mean via $\mu' = \mu + d\mu$ [S1]. Update the rotation via $q' = \text{norm}(q) \times \text{norm}(dq)$, where $\times$ is quaternion multiplication and $\text{norm}$ denotes normalization [S1]. Update Spherical Harmonic (SH) coefficients to align with the new rotation using SH Rotation [S1].
4.  **NTC Training (Stage 1):** Render the scene using the transformed Gaussians [S1]. Compute the loss $L$ between the rendered image and the ground truth [S1]. Optimize NTC parameters for 150 iterations [S1]. The 3D Gaussians from the previous frame remain frozen during this optimization [S1].
5.  **Adaptive Addition (Stage 2):** Spawn additional frame-specific 3D Gaussians near emerging objects [S1]. Optimize these additional Gaussians for 100 iterations [S1]. Only the transformed Gaussians are carried over to timestep $i+1$; additional Gaussians are discarded [S1].

**Formulas**
*   **NTC Mapping:**
    $$d\mu, dq = MLP(h(\mu))$$
    where $d\mu$ is the translation (first 3 dimensions) and $dq$ is the rotation quaternion (last 4 dimensions) [S1].
*   **NTC Optimization Loss:**
    $$L = (1 - \lambda)L_1 + \lambda L_{D-SSIM}$$
    where $\lambda = 0.2$ [S1].
*   **Warm-up Loss:**
    $$L_{warm-up} = \|d\mu\|_1 - \cos^2(\text{norm}(dq), Q)$$
    where $Q$ is the identity quaternion [S1]. The $L_1$ norm encourages zero translation, and the squared cosine similarity encourages zero rotation while handling quaternion double-covering [S1].

**Parameters**
*   **Learning Rate:** 0.002 [S1].
*   **Hash Table Size:** $2^{15}$ for N3DV dataset; $2^{14}$ for Meet Room dataset [S1].
*   **Feature Vector Dimension ($d$):** 4 [S1].
*   **Resolution Levels ($L$):** 16 [S1].
*   **MLP Hidden Layers:** 2 layers, 64 neurons each [S1].
*   **SH Degree:** 1 (maximum degree) [S1].

**Edge Cases and Pitfalls**
*   **Hash Encoding:** Without multi-resolution hash encoding, the MLP struggles to model transformations effectively [S1].
*   **Warm-up:** Skipping warm-up increases the number of iterations required for convergence and causes error accumulation as the sequence progresses [S1].
*   **Distant Objects:** Points outside the bounding box must be discarded; otherwise, distant landscapes (e.g., beyond windows) can negatively influence training due to structure-from-motion reconstruction artifacts [S1].
*   **Iteration Limits:** Limiting training iterations restricts modeling of drastic motion in Stage 1 and complex emerging objects in Stage 2 [S1].
*   **Initialization Dependency:** The method inherits high dependence on the quality of the initial point cloud reconstruction from 3D Gaussian Splatting [S1].

## Operating characteristics
*   **Time Complexity:** Significantly faster than direct per-frame optimization [S1]. On-the-fly per-frame reconstruction is achieved within 12 seconds, with real-time rendering at 200 FPS [S1].
*   **Memory Complexity:** Reduced storage requirements compared to storing all 3D Gaussians for every frame; only NTC parameters and additional Gaussians need to be stored per frame [S1].
*   **Scaling:** Not given in the sources.
*   **Strengths:** Compactness, efficiency, and adaptivity to dynamic regions [S1]. Handles occlusions and disappearances via translation [S1].
*   **Limitations:** High dependence on the quality of the initial point cloud reconstruction (inherited from 3D Gaussian Splatting) [S1]. Limited by the number of training iterations, which may fail to capture complex emerging objects or drastic motion [S1].
*   **When to use:** For dynamic scene Free-Viewpoint Video (FVV) streaming where per-frame optimization is too slow [S1].
*   **When not to use:** Not given in the sources.

## Background
The Neural Transformation Cache was introduced in the paper "3DGStream: On-the-Fly Training of 3D Gaussians for Efficient Streaming of Photo-Realistic Free-Viewpoint Videos" [S1]. It is designed for Free-Viewpoint Video (FVV) streaming of dynamic scenes, building on [Neural Network and Feed-Forward Approaches](9526-neural-network-and-feed-forward-approaches.md) [S1]. The method addresses the computational bottleneck of optimizing 3D Gaussians for every frame in a video sequence by learning the temporal transformations instead [S1].

## Sources
[S1] 3DGStream: On-the-Fly Training of 3D Gaussians for Efficient Streaming of Photo-Realistic Free-Viewpoint Videos, https://doi.org/10.1109/cvpr52733.2024.01954, fetched 2026-11-01
