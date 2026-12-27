# SelfNeRF

Also called: SelfNeRF: Fast Training NeRF for Human from Monocular Self-rotating Video

## Overview
SelfNeRF is a novel view synthesis method for human performance that trains from scratch using monocular self-rotating video inputs, achieving high-fidelity results in approximately twenty minutes [S1, unofficial]. It distinguishes itself from sibling methods like [MoCo-NeRF](16197-moco-nerf.md) and [A-NeRF](18108-a-nerf.md) by eliminating the need for multi-view inputs or explicit deformation fields (canonical space mapping) [S1, unofficial]. Instead, it employs a surface-relative hash encoding to aggregate inter-frame information directly from a single camera view, enabling rapid convergence [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** A monocular self-rotating video of a human performer consisting of $N_t$ frames.
*   **Output:** A trained neural radiance field model capable of rendering novel views of the human performance.

**Data Structures**
*   **Surface Shape $\{T_t\}$:** A set of point clouds representing the human surface geometry for each frame $t \in \{0, \dots, N_t - 1\}$. These are recovered using external reconstruction methods (e.g., VideoAvatar or SelfRecon) [S1, unofficial].
*   **Body Mask $\{M_t\}$:** Binary masks indicating the human presence for each frame $t$ [S1, unofficial].
*   **Hash Grid:** A multi-resolution hash table storing high-dimensional feature vectors. This replaces positional encoding to accelerate training [S1, unofficial].
*   **NeRF MLP ($F_\omega$):** A multi-layer perceptron with weights $\omega$ that maps encoded features to density $\sigma$ and color $\mathbf{c}$ [S1, unofficial].

**Numbered Steps**
1.  **Preprocessing:** For each frame $t$ in the input video, recover the surface shape $T_t$ and body mask $M_t$ using an existing reconstruction algorithm [S1, unofficial].
2.  **Ray Sampling:** For a camera ray $r$, sample $N$ points $x_i$ along the ray within the bounding volume of the human [S1, unofficial].
3.  **Surface-Relative Representation:** For each sample point $x_i$ at frame $t$:
    a. Identify the $K$-nearest neighbor points on the current frame's point cloud $T_t$ [S1, unofficial].
    b. Calculate the signed distance from $x_i$ to the surface $T_t$ for these neighbors [S1, unofficial].
    c. Map these neighbors and their signed distances to the corresponding points and signed distances in the canonical space (Frame 0) to establish correspondence [S1, unofficial].
    d. Construct a feature vector representing this relative geometric context [S1, unofficial].
4.  **Hash Encoding:** Encode the surface-relative representation using multi-resolution hash encoding to produce a high-dimensional feature vector [S1, unofficial].
5.  **NeRF Query:** Feed the encoded feature vector into the NeRF MLP $F_\omega$ to regress the density $\sigma(x_i)$ and color $\mathbf{c}(x_i, \mathbf{v})$, where $\mathbf{v}$ is the view direction [S1, unofficial].
6.  **Volume Rendering:** Compute the pixel color $C(r)$ for ray $r$ using alpha compositing [S1, unofficial].
7.  **Optimization:** Update model parameters $\omega$ using photometric loss and geometric guidance loss [S1, unofficial].

**Formulas**
The volume rendering equation for a ray $r$ is [S1, unofficial]:
$$ C(r) = \sum_{i=1}^{N} \alpha(x_i) \left( \prod_{j<i} (1 - \alpha(x_j)) \right) \mathbf{c}(x_i, \mathbf{v}) $$
where the transmittance factor $\alpha(x_i)$ is defined as:
$$ \alpha(x_i) = 1 - \exp(-\sigma(x_i) \delta_i) $$
Here, $x_i = o + t_i \mathbf{v}$ are the sample points on the ray, and $\delta_i = u_{i+1} - u_i$ is the distance between adjacent sample points [S1, unofficial].

**Parameters**
*   $N_t$: Total number of frames in the input monocular video [S1, unofficial].
*   $K$: Number of nearest neighbors used to calculate the surface-relative representation [S1, unofficial].
*   Typical Training Time: Approximately 20 minutes [S1, unofficial].

**Edge Cases and Pitfalls**
*   **Reconstruction Dependency:** The method relies on external tools (VideoAvatar/SelfRecon) for initial surface shape recovery. Errors in these tools propagate to the relative representation [S1, unofficial].
*   **Self-Rotation Requirement:** The method assumes the subject performs a self-rotation. Lack of sufficient rotation may lead to incomplete geometry reconstruction and artifacts [S1, unofficial].
*   **Precision:** The hash encoding requires careful tuning of grid resolution and hash table size to balance memory usage and detail preservation [S1, unofficial].

## Subtopics

### Surface-Relative Hash Encoding
A representation that encodes geometric relationships to neighboring surface points rather than absolute coordinates, enabling efficient aggregation of inter-frame information [S1, unofficial].

### Monocular Self-Rotation Video
The specific input modality required, where the subject rotates in place, providing the necessary parallax for 3D reconstruction from a single camera [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Training is significantly faster than multi-view NeRF methods, converging in approximately 20 minutes [S1, unofficial].
*   **Memory Complexity:** Uses multi-resolution hash encoding, which is more memory-efficient than dense voxel grids or high-dimensional positional encodings for large scenes [S1, unofficial].
*   **Strengths:** High-fidelity results from monocular input; rapid training time; no need for explicit deformation fields or canonical space mapping [S1, unofficial].
*   **Limitations:** Requires the subject to perform a self-rotation; dependent on external surface reconstruction tools; may struggle with non-rigid deformations not captured by the surface shape recovery [S1, unofficial].
*   **When to Use:** When high-quality novel view synthesis of a human performer is needed from a single camera, and the subject can perform a self-rotation.
*   **When Not to Use:** When multi-view inputs are available (other methods may be more robust) or when the subject cannot rotate (e.g., seated interviews without movement) [S1, unofficial].

## Background
SelfNeRF was proposed by Bo Peng, Jun Hu, Jingtao Zhou, and Juyong Zhang from the University of Science and Technology of China [S1, unofficial]. It was published on arXiv on October 4, 2022 [S1, unofficial]. The work addresses the challenge of novel view synthesis for human performance, which is important for applications like sports broadcasts, video conferences, and VR/AR [S1, unofficial]. Previous methods often required multi-view inputs and hours of training, limiting practical use [S1, unofficial]. SelfNeRF introduces a surface-relative representation based on multi-resolution hash encoding to improve training speed and aggregate inter-frame information from monocular self-rotating videos [S1, unofficial].

## Sources
[S1] SelfNeRF: Fast Training NeRF for Human from Monocular Self-rotating Video, https://doi.org/10.48550/arxiv.2210.01651, fetched 2026-10-30 (unofficial)
