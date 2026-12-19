# EA-3DGS

Also called: Enhanced 3DGS

## Overview
EA-3DGS is a method for large-scale 3D scene representation that addresses the instability and memory inefficiency of standard 3D Gaussian Splatting (3DGS) by using an adaptive tetrahedral mesh for initialization, structure-aware pruning and densification for stability, and vector quantization for compression [S1, unofficial]. It sets itself apart from partitioning-based large-scale methods (e.g., CityGaussian, DoGaussian) by enabling single-GPU training without complex synchronization or merging of multiple nodes, thereby preserving global information like lighting [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Multi-view images of a large-scale scene [S1, unofficial].
*   **Output:** A compressed set of 3D Gaussian primitives (centers, covariances, opacities, spherical harmonics coefficients) ready for differentiable rendering [S1, unofficial].

**Data Structures:**
1.  **Adaptive Tetrahedral Mesh:** Generated from a sparse point cloud (via COLMAP) using Delaunay triangulation to partition the scene volume [S1, unofficial]. It consists of tetrahedra and triangular faces [S1, unofficial].
2.  **Gaussian Set:** A fixed set of $N = k \cdot n$ Gaussians, where $n$ is the number of mesh faces and $k$ is the number of Gaussians per face [S1, unofficial]. Each Gaussian $i$ has parameters: position $\mu_i$, opacity $\alpha_i$, covariance $\Sigma_i$, and color $c_i$ (represented by spherical harmonics) [S1, unofficial]. Position $\mu_i$ is not stored directly but defined by trainable barycentric coordinates $(\alpha_{1,i}, \alpha_{2,i}, \alpha_{3,i})$ relative to the vertices of the mesh face $V$ it belongs to [S1, unofficial].
3.  **Codebook:** A small set of representative vectors used for Vector Quantization (VQ) of Gaussian attributes to reduce memory usage [S1, unofficial].

**Steps:**

1.  **Mesh Generation:**
    *   Reconstruct a sparse point cloud from input multi-view images using COLMAP [S1, unofficial].
    *   Perform Delaunay triangulation on the point cloud to generate an adaptive tetrahedral mesh covering the scene volume [S1, unofficial].

2.  **Gaussian Initialization:**
    *   For each triangular face $V$ of the tetrahedral mesh with vertices $v_1, v_2, v_3$:
        *   Initialize $k$ Gaussian components [S1, unofficial].
        *   For each Gaussian $j$ on face $V$, define its center position $P$ as a convex combination of the vertex positions:
            $$ P(\alpha_1, \alpha_2, \alpha_3) = \alpha_1 v_1 + \alpha_2 v_2 + \alpha_3 v_3 $$
            where $\alpha_1, \alpha_2, \alpha_3$ are trainable parameters constrained by $\alpha_1 + \alpha_2 + \alpha_3 = 1$ [S1, unofficial].
        *   Initialize other parameters (opacity, covariance, color) similar to standard 3DGS, ensuring $\Sigma$ is decomposed into scaling $S$ and rotation $R$ such that $\Sigma = RSS^T R^T$ for positive semi-definiteness [S1, unofficial].
    *   The total number of Gaussians is fixed at $N = k \cdot n$ [S1, unofficial].

3.  **Rendering:**
    *   For each pixel, project 3D Gaussians to 2D [S1, unofficial]. The projected 2D covariance matrix $\Sigma'$ is calculated as:
        $$ \Sigma' = J W \Sigma W^T J^T $$
        where $W$ is the view transformation matrix, $\Sigma$ is the 3D covariance matrix, and $J$ is the Jacobian of the affine approximation of the projective transformation [S1, unofficial].
    *   Compute the 3D Gaussian function value $G(\chi)$ at position $\chi$ (centered at mean $\mu$):
        $$ G(\chi) = e^{-\frac{1}{2} \chi^T \Sigma^{-1} \chi} $$
    *   Calculate effective opacity $\alpha'_i$ as the product of learned opacity $\alpha_i$ and a function of $\Sigma$ and spherical harmonics [S1, unofficial].
    *   Render pixel color $C$ using alpha compositing over a depth-sorted list of overlapping Gaussians $N$:
        $$ C = \sum_{i \in N} c_i \alpha'_i \prod_{j'=1}^{i-1} (1 - \alpha'_{j'}) $$
        where $c_i$ is the learned color and $\alpha'_i$ is the effective opacity [S1, unofficial].

4.  **Pruning and Densification (Structure-Aware):**
    *   **Pruning:** Assess the global importance of each Gaussian based on training observations (e.g., contribution to loss or gradient magnitude) [S1, unofficial]. Prune Gaussians with low importance to reduce redundancy [S1, unofficial].
    *   **Densification:** To mitigate artifacts from excessive pruning (e.g., blurry regions), apply structure-aware densification [S1, unofficial]. Specifically, increase Gaussian density in low-curvature regions of the mesh or scene [S1, unofficial]. This contrasts with standard 3DGS cloning/splitting which relies heavily on initial point cloud quality and often fails to grow points in sparse areas, leading to needle-like artifacts [S1, unofficial].

5.  **Compression (Vector Quantization):**
    *   Apply Vector Quantization (VQ) to compress Gaussian component parameters [S1, unofficial].
    *   Transform the large set of Gaussian attribute vectors into a smaller codebook of representative vectors [S1, unofficial].
    *   Quantize original vectors by assigning them to the nearest codebook entry, significantly reducing memory usage [S1, unofficial].

**Parameters:**
*   $k$: Number of Gaussian components initialized on each mesh face [S1, unofficial]. Typical values are not explicitly given in the sources, but the total count is $k \cdot n$ [S1, unofficial].
*   Compression Ratio: EA-3DGS achieves 5.2x compression [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Sparse Initialization Artifacts:** Standard 3DGS adaptive density control fails to grow points in areas where the initial point cloud is sparse, resulting in blurry or needle-like artifacts [S1, unofficial]. EA-3DGS mitigates this via mesh-based initialization and structure-aware densification [S1, unofficial].
*   **Global Information Loss:** Partitioning methods may lose global information like lighting during merging [S1, unofficial]. EA-3DGS avoids this by using single-GPU training [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def generate_tetrahedral_mesh(sparse_point_cloud):
    """
    Generate adaptive tetrahedral mesh from sparse point cloud using Delaunay triangulation.
    Returns: list of triangular faces, each face is a list of 3 vertex positions [v1, v2, v3].
    """
    # Uses Delaunay triangulation on sparse_point_cloud to partition volume.
    # Extracts triangular faces from the resulting tetrahedra.
    return triangular_faces

def initialize_gaussians(triangular_faces, k):
    """
    Initialize Gaussian components on each mesh face.
    Args:
        triangular_faces: List of faces, each face is [v1, v2, v3] (3D vectors).
        k: Number of Gaussians per face.
    Returns:
        gaussians: List of Gaussian dictionaries.
    """
    gaussians = []
    for face in triangular_faces:
        v1, v2, v3 = face
        for _ in range(k):
            # Initialize trainable barycentric coordinates
            alphas = np.random.dirichlet([1, 1, 1])
            # Calculate position
            position = alphas[0] * v1 + alphas[1] * v2 + alphas[2] * v3
            # Initialize other parameters (opacity, covariance, color)
            # Covariance Sigma = R S S^T R^T
            # Color c (Spherical Harmonics coefficients)
            gaussian = {
                'alphas': alphas, 'vertices': [v1, v2, v3], 'position': position,
                'opacity': 0.5, 'covariance': np.eye(3), 'color': np.zeros(3)
            }
            gaussians.append(gaussian)
    return gaussians

def render_gaussians(gaussians, W, J, height, width):
    """
    Render scene using alpha compositing.
    Args:
        gaussians: List of Gaussian dictionaries.
        W: View transformation matrix.
        J: Jacobian of affine approximation of projective transformation.
        height, width: Image dimensions.
    Returns:
        image: Rendered pixel colors (H, W, 3).
    """
    projected = []
    for g in gaussians:
        # Sigma' = J W Sigma W^T J^T
        Sigma_prime = J @ (W @ g['covariance'] @ W.T) @ J.T
        # Effective opacity alpha' = alpha * f(Sigma, SH)
        alpha_prime = g['opacity']
        projected.append({
            'pos_2d': np.array([0.0, 0.0]), # Placeholder for standard perspective projection
            'cov_2d': Sigma_prime, 'alpha_prime': alpha_prime, 'color': g['color']
        })
    # Sort by depth (standard 3DGS requires depth sorting)
    projected.sort(key=lambda x: x['depth'])
    image = np.zeros((height, width, 3))
    for y in range(height):
        for x in range(width):
            pixel_pos = np.array([x, y])
            color = np.zeros(3)
            accumulated_alpha = 0.0
            for g in projected:
                chi = pixel_pos - g['pos_2d']
                # G(chi) = exp(-0.5 * chi^T Sigma'^-1 chi)
                g_val = np.exp(-0.5 * chi.T @ np.linalg.inv(g['cov_2d']) @ chi)
                if g_val < 1e-4:
                    continue
                contribution = g['color'] * g['alpha_prime'] * g_val
                color += contribution * (1.0 - accumulated_alpha)
                accumulated_alpha += g['alpha_prime'] * g_val * (1.0 - accumulated_alpha)
                if accumulated_alpha > 0.99:
                    break
            image[y, x] = color
    return image

def prune_and_densify(gaussians, gradients, triangular_faces):
    """
    Prune low-importance Gaussians and densify low-curvature regions.
    Args:
        gaussians: List of Gaussian dictionaries.
        gradients: Accumulated gradients per Gaussian.
        triangular_faces: List of mesh faces.
    Returns:
        Updated list of Gaussians.
    """
    # Calculate importance score from accumulated gradients [G]
    scores = np.linalg.norm(gradients, axis=1)
    threshold = np.percentile(scores, 10) # [G]
    pruned = [g for g, s in zip(gaussians, scores) if s > threshold]
    # Identify low-curvature faces by computing face normal variance or Laplacian [G]
    low_curv_faces = [f for f in triangular_faces if np.linalg.norm(f[0] - f[1]) < 0.5] # [G]
    # Densify by adding new Gaussians on low-curvature faces [G]
    for face in low_curv_faces:
        # Clone existing Gaussians or initialize new ones with random alphas
        pass
    return pruned

def vector_quantize(gaussians, codebook_size):
    """
    Compress Gaussian parameters using Vector Quantization.
    Args:
        gaussians: List of Gaussian dictionaries.
        codebook_size: Number of representative vectors in codebook.
    Returns:
        quantized_gaussians, codebook.
    """
    # Extract attribute vectors (e.g., position, opacity, covariance flattened)
    all_vectors = np.array([np.concatenate([g['position'], [g['opacity']], g['covariance'].flatten(), g['color']]) for g in gaussians])
    # Initialize codebook randomly
    codebook = all_vectors[np.random.choice(len(all_vectors), codebook_size, replace=False)]
    # Assign each vector to nearest codebook entry
    assignments = np.argmin(np.linalg.norm(all_vectors[:, None, :] - codebook[None, :, :], axis=2), axis=1)
    quantized_gaussians = []
    for i, g in enumerate(gaussians):
        g['codebook_index'] = assignments[i]
        g['quantized_attributes'] = codebook[assignments[i]]
        quantized_gaussians.append(g)
    return quantized_gaussians, codebook
```

## Operating characteristics
*   **Memory:** EA-3DGS achieves 5.2x compression compared to baseline 3DGS, reducing scene size from 1.8GB to 345MB [S1, unofficial].
*   **Performance:** PSNR drops from 25.19 (baseline) to 24.82 (EA-3DGS) after compression [S1, unofficial].
*   **Hardware:** Designed for single-GPU training, avoiding the complexity and potential information loss of multi-node/partitioned approaches [S1, unofficial].
*   **Strengths:** Stable training in large-scale scenes; avoids blurry/needle-like artifacts from sparse initialization; efficient memory usage via VQ; no need for complex partition synchronization [S1, unofficial].
*   **Limitations:** Fixed number of Gaussians ($k \cdot n$) may not adapt as dynamically as standard 3DGS cloning/splitting in all scenarios; relies on the quality of the initial tetrahedral mesh [S1, unofficial].

## Background
EA-3DGS was proposed to address the limitations of standard 3DGS in large-scale scenes, specifically the reliance on initial point cloud quality and the high memory cost of storing numerous Gaussian attributes [S1, unofficial]. It builds on the 3DGS rendering pipeline but introduces an adaptive tetrahedral mesh for initialization and structure-aware densification/pruning [S1, unofficial]. The method is particularly suited for outdoor scenes where large-scale representation and efficient compression are critical [S1, unofficial].

## Sources
[S1] EA-3DGS: Efficient and Adaptive 3D Gaussians with Highly Enhanced Quality for outdoor scenes, https://doi.org/10.48550/arXiv.2505.10787, fetched 2026-10-30 (unofficial)
