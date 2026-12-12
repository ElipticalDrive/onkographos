# SelfNeRF
## Overview
SelfNeRF is a novel view synthesis method for human performance that trains from scratch using monocular self-rotating video inputs, achieving high-fidelity results in approximately twenty minutes [S1, unofficial]. It distinguishes itself from sibling methods like [MoCo-NeRF](16197-moco-nerf.md) and [Neural Scene Graphs](17706-neural-scene-graphs.md) by utilizing a surface-relative hash encoding to aggregate inter-frame information, enabling rapid convergence without multi-view inputs [S1, unofficial].
## How it works
**Inputs and Outputs:**
*   **Input:** A monocular self-rotation video of a human performer consisting of $N_t$ frames [S1, unofficial].
*   **Output:** A trained neural radiance field capable of rendering novel views of the human performer [S1, unofficial].
**Data Structures:**
*   **Surface Shape $\{T_t\}$:** A set of point clouds representing the human surface for each frame $t$, where $t = 0, \dots, N_t - 1$ [S1, unofficial]. These are recovered using external reconstruction methods such as VideoAvatar or SelfRecon [S1, unofficial].
*   **Body Mask $\{M_t\}$:** Binary masks for each frame $t$, indicating the human region [S1, unofficial].
*   **Hash Grid:** A multi-resolution hash encoding table storing high-dimensional feature vectors for spatial coordinates [S1, unofficial].
*   **MLP $F_\omega$:** A neural network with learnable weights $\omega$ that takes encoded features as input and outputs density $\sigma$ and color $c$ [S1, unofficial].
**Numbered Steps:**
1.  **Preprocessing:** For each frame $t$ in the input video, recover the surface shape $T_t$ and body mask $M_t$ using an existing reconstruction algorithm [S1, unofficial]. Frame 0 serves as the canonical space [S1, unofficial].
2.  **Ray Sampling:** For a camera ray $r = o + tv$, sample $N$ points $x_i$ along the ray at depth parameters $u_i$ [S1, unofficial].
3.  **Surface-Relative Representation:** For each sample point $x_i$ at frame $t$:
    *   Find the $K$-nearest neighbor points on the current frame's point cloud $T_t$ [S1, unofficial].
    *   Calculate the signed distances from $x_i$ to these neighbors on $T_t$ [S1, unofficial].
    *   Map these neighbors and their signed distances to their corresponding points and signed distances in the canonical space (Frame 0) [S1, unofficial]. This forms the surface-relative representation [S1, unofficial].
4.  **Hash Encoding:** Encode the surface-relative representation using multi-resolution hash encoding to produce a high-dimensional feature vector [S1, unofficial].
5.  **NeRF Prediction:** Feed the encoded feature vector into the MLP $F_\omega$ to regress the density $\sigma(x_i)$ and color $c(x_i, v)$ [S1, unofficial].
6.  **Volume Rendering:** Compute the pixel color $C(r)$ for ray $r$ using the standard volume rendering equation [S1, unofficial]:
    $$ C(r) = \sum_{i=1}^{N} \alpha(x_i) \left( \prod_{j<i} (1 - \alpha(x_j)) \right) c(x_i, v) $$
    where $\alpha(x_i) = 1 - \exp(-\sigma(x_i) \delta_i)$, $x_i = o + t_i v$ are sample points on the ray, and $\delta_i = u_{i+1} - u_i$ are the distances between adjacent sample points [S1, unofficial].
7.  **Optimization:** Train the model by minimizing photometric loss and geometric guidance loss [S1, unofficial].
**Parameters:**
*   $N_t$: Total number of frames in the input monocular video [S1, unofficial].
*   $K$: Number of nearest neighbors used to calculate the surface-relative representation [S1, unofficial].
*   $N$: Number of sample points per ray [S1, unofficial].
**Edge Cases and Pitfalls:**
*   Specific handling for precision, boundaries, and degenerate input is not given in the sources.
## Operating characteristics
*   **Training Time:** Approximately 20 minutes from scratch [S1, unofficial].
*   **Input Requirements:** Monocular video only; no multi-view setup required [S1, unofficial].
*   **Strengths:** Significantly faster training compared to multi-view NeRF methods; high-fidelity results for human performance [S1, unofficial].
*   **Limitations:** Restricted to self-rotating human subjects; requires pre-processing for surface reconstruction [S1, unofficial].
## Background
SelfNeRF was proposed by Bo Peng, Jun Hu, Jingtao Zhou, and Juyong Zhang from the University of Science and Technology of China [S1, unofficial]. It was published on arXiv on October 4, 2022 [S1, unofficial]. The method addresses the challenge of high-fidelity novel view synthesis for human performance using only monocular inputs and short training times, which is valuable for practical applications like sports broadcasts and VR/AR [S1, unofficial].
## Sources
[S1] SelfNeRF: Fast Training NeRF for Human from Monocular Self-rotating Video, https://doi.org/10.48550/arxiv.2210.01651, fetched 2026-10-30 (unofficial)
