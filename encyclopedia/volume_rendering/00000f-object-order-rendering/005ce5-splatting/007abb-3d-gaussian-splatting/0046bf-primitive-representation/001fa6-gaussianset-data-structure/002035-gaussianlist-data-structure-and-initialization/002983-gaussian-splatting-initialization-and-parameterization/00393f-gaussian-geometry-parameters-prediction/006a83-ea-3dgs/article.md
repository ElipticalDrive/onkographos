# EA-3DGS

Also called: Enhanced 3DGS

## Overview
EA-3DGS is a large-scale 3D scene representation method that stabilizes training and reduces memory consumption by initializing Gaussian primitives on an adaptive tetrahedral mesh, applying structure-aware pruning and densification, and compressing attributes via vector quantization [S1, unofficial]. It differs from partition-based large-scale approaches (e.g., CityGaussian, DoGaussian) by training on a single GPU without multi-node synchronization or partition merging, thereby preserving global lighting information [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Multi-view images of a large-scale scene [S1, unofficial].
*   **Output:** A compressed set of 3D Gaussian primitives (centers, covariances, opacities, spherical harmonics coefficients) optimized for differentiable rendering [S1, unofficial].

**Data Structures:**
1.  **Adaptive Tetrahedral Mesh:** Constructed from input multi-view images using COLMAP and Delaunay triangulation to partition the scene volume into tetrahedra and triangular faces [S1, unofficial].
2.  **Gaussian Set:** A fixed set of $N = k \cdot n$ Gaussians, where $n$ is the number of mesh faces and $k$ is the number of Gaussians per face [S1, unofficial]. Each Gaussian stores trainable barycentric coordinates $(\alpha_1, \alpha_2, \alpha_3)$ relative to its host face vertices, plus opacity $\alpha$, covariance $\Sigma$, and color $c$ (spherical harmonics) [S1, unofficial].
3.  **Codebook:** A small lookup table of representative vectors used to quantize Gaussian attributes during compression [S1, unofficial].

**Steps:**
1.  **Mesh Generation:** Generate an adaptive tetrahedral mesh from input multi-view images using COLMAP and Delaunay triangulation to partition the scene volume [S1, unofficial].
2.  **Gaussian Initialization:** For each triangular face $V$ with vertices $v_1, v_2, v_3$, initialize $k$ Gaussian components [S1, unofficial]. Assign each Gaussian trainable barycentric coordinates $(\alpha_1, \alpha_2, \alpha_3)$ constrained by $\alpha_1 + \alpha_2 + \alpha_3 = 1$ [S1, unofficial]. Compute the center position as a convex combination of the face vertices [S1, unofficial]. Initialize opacity, covariance, and color parameters following standard 3DGS conventions, decomposing $\Sigma$ into scaling $S$ and rotation $R$ as $\Sigma = RSS^T R^T$ to ensure positive semi-definiteness [S1, unofficial].
3.  **Rendering:** Project all 3D Gaussians to 2D image space to compute their projected covariance $\Sigma'$ and effective opacity $\alpha'$ [S1, unofficial]. For each pixel, collect overlapping Gaussians into a depth-sorted list $N$ [S1, unofficial]. Compute the pixel color $C$ via alpha compositing over the sorted list [S1, unofficial].
4.  **Pruning and Densification:** During training, evaluate the global importance of each Gaussian based on training observations to identify redundant Gaussians for pruning [S1, unofficial]. Prune Gaussians with low importance to reduce redundancy [S1, unofficial]. To counteract artifacts from over-pruning, apply structure-aware densification that selectively spawns new Gaussians in low-curvature regions of the mesh [S1, unofficial].
5.  **Compression:** After training, apply Vector Quantization (VQ) to the Gaussian attribute vectors [S1, unofficial]. Map the large set of attributes to a smaller codebook of representative vectors, replacing original parameters with codebook indices to reduce memory footprint [S1, unofficial].

**Formulas:**
*   **Gaussian Position:** $P(\alpha_1, \alpha_2, \alpha_3) = \alpha_1 v_1 + \alpha_2 v_2 + \alpha_3 v_3$, where $\alpha_1, \alpha_2, \alpha_3$ are trainable barycentric coordinates constrained by $\alpha_1 + \alpha_2 + \alpha_3 = 1$ [S1, unofficial]. (Note: The source contains a typographical error repeating $\alpha_3 v_3$; the correct convex combination is used here.)
*   **3D Gaussian Function:** $G(\chi) = e^{-\frac{1}{2} \chi^T \Sigma^{-1} \chi}$, where $\chi$ is the position vector centered at the mean $\mu$ and $\Sigma$ is the 3D covariance matrix [S1, unofficial].
*   **Projected 2D Covariance:** $\Sigma' = J W \Sigma W^T J^T$, where $W$ is the view transformation matrix, $\Sigma$ is the 3D covariance matrix, and $J$ is the Jacobian of the affine approximation of the projective transformation [S1, unofficial].
*   **Pixel Color:** $C = \sum_{i \in N} c_i \alpha'_i \prod_{j'=1}^{i-1} (1 - \alpha'_{j'})$, where $c_i$ is the learned color, $\alpha'_i$ is the effective opacity (product of learned opacity $\alpha_i$ and a function of $\Sigma$ and spherical harmonics), and $N$ is the depth-sorted list of overlapping Gaussians for the pixel [S1, unofficial].

**Parameters:**
*   $k$: Number of Gaussian components initialized per mesh face [S1, unofficial]. The total count is fixed at $k \cdot n$ [S1, unofficial].
*   Compression Ratio: EA-3DGS achieves 5.2x compression [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Sparse Initialization Artifacts:** Standard 3DGS adaptive density control relies heavily on initial point cloud quality and fails to grow points in sparse areas, causing blurry or needle-like artifacts [S1, unofficial]. EA-3DGS mitigates this via mesh-based initialization and structure-aware densification [S1, unofficial].
*   **Global Information Loss:** Partitioning methods may lose global information like lighting during multi-node merging [S1, unofficial]. EA-3DGS avoids this by training on a single GPU [S1, unofficial].
*   **Fixed Capacity:** The total Gaussian count $k \cdot n$ is fixed after initialization, which may limit dynamic adaptation compared to standard cloning/splitting in highly heterogeneous scenes [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def generate_tetrahedral_mesh(sparse_point_cloud):
    """Generate adaptive tetrahedral mesh from sparse point cloud using Delaunay triangulation."""
    # [G] Standard 3D Delaunay triangulation on the point cloud yields tetrahedra.
    # Extract triangular faces from the tetrahedra volume.
    tetrahedra = np.array([[0, 1, 2, 3]])  # Placeholder for triangulation output
    triangular_faces = []
    for tet in tetrahedra:
        for i in range(4):
            face_vertices = [tet[j] for j in range(4) if j != i]
            triangular_faces.append(face_vertices)
    return triangular_faces

def initialize_gaussians(triangular_faces, k):
    """Initialize Gaussian components on each mesh face."""
    gaussians = []
    for face in triangular_faces:
        v1, v2, v3 = face
        for _ in range(k):
            alphas = np.random.dirichlet([1, 1, 1])
            position = alphas[0] * v1 + alphas[1] * v2 + alphas[2] * v3
            gaussian = {
                'alphas': alphas, 'vertices': [v1, v2, v3], 'position': position,
                'opacity': 0.5, 'covariance': np.eye(3), 'color': np.zeros(3)
            }
            gaussians.append(gaussian)
    return gaussians

def render_gaussians(gaussians, W, J, height, width):
    """Render scene using alpha compositing over depth-sorted Gaussians."""
    projected = []
    for g in gaussians:
        Sigma_prime = J @ (W @ g['covariance'] @ W.T) @ J.T
        alpha_prime = g['opacity']
        center_3d = g['position']
        center_cam = W @ np.append(center_3d, 1.0)
        depth = center_cam[2]
        center_2d = J @ center_cam[:3]
        projected.append({
            'pos_2d': center_2d, 'cov_2d': Sigma_prime,
            'alpha_prime': alpha_prime, 'color': g['color'], 'depth': depth
        })
    projected.sort(key=lambda x: x['depth'])
    image = np.zeros((height, width, 3))
    for y in range(height):
        for x in range(width):
            pixel_pos = np.array([x, y])
            color = np.zeros(3)
            accumulated_alpha = 0.0
            for g in projected:
                chi = pixel_pos - g['pos_2d']
                g_val = np.exp(-0.5 * chi.T @ np.linalg.inv(g['cov_2d']) @ chi)
                if g_val < 1e-4:
                    continue
                contribution = g['color'] * g['alpha_prime'] * g_val
                color += contribution * (1.0 - accumulated_alpha)
                accumulated_alpha += g['alpha_prime'] * g_val
                if accumulated_alpha > 0.99:
                    break
            image[y, x] = color
    return image

def prune_and_densify(gaussians, importance_scores, triangular_faces):
    """Prune low-importance Gaussians and densify low-curvature regions."""
    threshold = np.percentile(importance_scores, 10)
    pruned = [g for g, s in zip(gaussians, importance_scores) if s > threshold]
    low_curv_faces = [f for f in triangular_faces if np.linalg.norm(f[0] - f[1]) < 0.5]
    for face in low_curv_faces:
        v1, v2, v3 = face
        alphas = np.random.dirichlet([1, 1, 1])
        position = alphas[0] * v1 + alphas[1] * v2 + alphas[2] * v3
        new_g = {
            'alphas': alphas, 'vertices': [v1, v2, v3], 'position': position,
            'opacity': 0.5, 'covariance': np.eye(3), 'color': np.zeros(3)
        }
        pruned.append(new_g)
    return pruned

def vector_quantize(gaussians, codebook_size):
    """Compress Gaussian parameters using Vector Quantization."""
    all_vectors = np.array([np.concatenate([g['position'], [g['opacity']], g['covariance'].flatten(), g['color']]) for g in gaussians])
    # [G] Standard VQ training (e.g., LBG algorithm) iteratively updates the codebook and assignments.
    codebook = all_vectors[np.random.choice(len(all_vectors), codebook_size, replace=False)]
    assignments = np.argmin(np.linalg.norm(all_vectors[:, None, :] - codebook[None, :, :], axis=2), axis=1)
    quantized_gaussians = []
    for i, g in enumerate(gaussians):
        g['codebook_index'] = assignments[i]
        g['quantized_attributes'] = codebook[assignments[i]]
        quantized_gaussians.append(g)
    return quantized_gaussians, codebook
```

## Operating characteristics
*   **Memory:** EA-3DGS achieves 5.2x compression compared to the baseline, reducing scene size from 1.8GB to 345MB [S1, unofficial].
*   **Performance:** PSNR drops from 25.19 (baseline) to 24.82 (EA-3DGS) after compression [S1, unofficial].
*   **Hardware:** Designed for single-GPU training, avoiding the complexity and potential information loss of multi-node/partitioned approaches [S1, unofficial].
*   **Strengths:** Stable training in large-scale scenes; avoids blurry/needle-like artifacts from sparse initialization; efficient memory usage via VQ; no need for complex partition synchronization [S1, unofficial].
*   **Limitations:** Fixed number of Gaussians ($k \cdot n$) may not adapt as dynamically as standard 3DGS cloning/splitting in all scenarios; relies on the quality of the initial tetrahedral mesh [S1, unofficial].

## Background
EA-3DGS was proposed to address the limitations of standard 3DGS in large-scale scenes, specifically the reliance on initial point cloud quality and the high memory cost of storing numerous Gaussian attributes [S1, unofficial]. It builds on the 3DGS rendering pipeline but introduces an adaptive tetrahedral mesh for initialization and structure-aware densification/pruning [S1, unofficial]. The method is particularly suited for outdoor scenes where large-scale representation and efficient compression are critical [S1, unofficial].

## Sources
[S1] EA-3DGS: Efficient and Adaptive 3D Gaussians with Highly Enhanced Quality for outdoor scenes, https://doi.org/10.48550/arXiv.2505.10787, fetched 2026-10-30 (unofficial)
