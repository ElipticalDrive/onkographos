# Exact-NeRF

Also called: Exact Integrated Positional Encoding, EIPE

## Overview
Exact-NeRF is a volumetric parameterization for Neural Radiance Fields that replaces the multivariate Gaussian approximation of Integrated Positional Encoding (IPE) used in mip-NeRF with an exact analytical solution based on square pyramidal frustums [S1]. It solves the degradation of approximation accuracy in highly elongated frustums (distant objects) by providing a precise calculation of the positional encoding integral, resulting in sharper edge reconstruction and cleaner background details in unbounded scenes [S1].

## How it works
**Inputs:** Ray origin $\mathbf{o}$, ray direction $\mathbf{d}$, near/far depth bounds $t_n, t_f$, and a set of sampling depths $t_i$ defining the frustum intervals [S1].
**Outputs:** Exact Integrated Positional Encoding (EIPE) vector $\gamma_E(\mathbf{x}, l; \mathcal{V})$ for each frequency level $l$, and the volume $V$ of the frustum [S1].

**Data Structures:**
*   **Pyramidal Frustum:** Defined by 8 vertices $\mathcal{V} = \{\mathbf{v}_i\}_{i=1}^8$ and 6 quadrilateral faces $\mathcal{F} = \{f_j\}_{j=1}^6$ [S1].
*   **Triangular Faces:** Each quadrilateral face is split into two triangles, resulting in a set of triangular faces $\mathcal{T}$ [S1]. Each triangle $\tau$ is defined by 3 vertices $\mathbf{P}_{\tau,0}, \mathbf{P}_{\tau,1}, \mathbf{P}_{\tau,2}$ [S1].
*   **Vertices:** The vertices of the front and back faces of the frustum are obtained by multiplying the pixel corner coordinates by the sampling depths $t_i$ [S1].

**Numbered Steps:**

1.  **Construct Frustum Vertices:** For each ray interval defined by $t_i$ and $t_{i+1}$, compute the 8 vertices of the square pyramidal frustum [S1]. The front face vertices are $\mathbf{v}_{front} = \text{pixel\_corners} \times t_i$ and the back face vertices are $\mathbf{v}_{back} = \text{pixel\_corners} \times t_{i+1}$ [S1].
2.  **Triangulate Faces:** Decompose the 6 quadrilateral faces of the frustum into 12 triangular faces $\mathcal{T}$ [S1].
3.  **Sort Vertices:** For each triangle $\tau$, sort the vertices $\mathbf{P}_{\tau,0}, \mathbf{P}_{\tau,1}, \mathbf{P}_{\tau,2}$ counter-clockwise such that the normal vector $\mathbf{N}_\tau$ points outside the frustum [S1].
4.  **Compute Edge Vectors:** For each triangle $\tau$, calculate the edge vectors [S1]:
    $$ \mathbf{E}_{\tau,1} = \mathbf{P}_{\tau,1} - \mathbf{P}_{\tau,0} $$
    $$ \mathbf{E}_{\tau,2} = \mathbf{P}_{\tau,2} - \mathbf{P}_{\tau,0} $$
5.  **Compute Normal Vector:** Calculate the normal vector for each triangle [S1]:
    $$ \mathbf{N}_\tau = \mathbf{E}_{\tau,1} \times \mathbf{E}_{\tau,2} $$
6.  **Compute Volume ($V$):** Calculate the volume of the frustum using the divergence theorem [S1]:
    $$ V = \frac{1}{6} \sum_{\tau \in \mathcal{T}} \mathbf{P}_{\tau,0}^\top \mathbf{N}_\tau $$
7.  **Compute EIPE Components:** For each frequency level $l$ and each coordinate $k \in \{x, y, z\}$, compute the sine and cosine integral terms $\sigma_{k,\tau}$ and $\xi_{k,\tau}$ for each triangle $\tau$ [S1].
    *   Let $\mathbf{X}_\tau = [\mathbf{P}_{\tau,0}, \mathbf{P}_{\tau,1}, \mathbf{P}_{\tau,2}]$ be the matrix of vertex coordinates [S1].
    *   Let $\mathbf{e}_k$ be the canonical basis vector for coordinate $k$ [S1].
    *   Let $\mathbf{1} = [1, 1, 1]^\top$ be a vector of ones used in the determinant matrix construction [S1].
    *   Let $(\cdot)^{\circ 2}$ denote element-wise squaring [S1].
    *   Extract the $k$-th coordinate values for the three vertices: $\mathbf{x}_\tau^{(k)} = \mathbf{X}_\tau^\top \mathbf{e}_k$ [S1].
    *   Compute $\sigma_{k,\tau}$ [S1]:
        $$ \sigma_{k,\tau} = \frac{\det([\mathbf{1} \quad \mathbf{x}_\tau^{(k)} \quad \cos(2^l \mathbf{x}_\tau^{(k)})])}{\det([\mathbf{1} \quad \mathbf{x}_\tau^{(k)} \quad (\mathbf{x}_\tau^{(k)})^{\circ 2}])} $$
    *   Compute $\xi_{k,\tau}$ [S1]:
        $$ \xi_{k,\tau} = -\frac{\det([\mathbf{1} \quad \mathbf{x}_\tau^{(k)} \quad \sin(2^l \mathbf{x}_\tau^{(k)})])}{\det([\mathbf{1} \quad \mathbf{x}_\tau^{(k)} \quad (\mathbf{x}_\tau^{(k)})^{\circ 2}])} $$
    *   *Note:* If any coordinate difference in $\mathbf{x}_\tau^{(k)}$ is zero or below a threshold, use l'Hopital's rule to evaluate the limit [S1].
8.  **Aggregate EIPE:** Compute the final EIPE vector $\gamma_E(\mathbf{x}, l; \mathcal{V})$ [S1]:
    $$ \gamma_E(\mathbf{x}, l; \mathcal{V})_k = \frac{6}{2^{3l}} \frac{\sum_{\tau \in \mathcal{T}} \sigma_{k,\tau} (\mathbf{N}_\tau \cdot \mathbf{e}_k)}{\sum_{\tau \in \mathcal{T}} \mathbf{P}_{\tau,0}^\top \mathbf{N}_\tau} $$
    Specifically, the $k$-th component of the numerator sum is $\sum_{\tau \in \mathcal{T}} \sigma_{k,\tau} (\mathbf{N}_\tau \cdot \mathbf{e}_k)$ for sine and $\sum_{\tau \in \mathcal{T}} \xi_{k,\tau} (\mathbf{N}_\tau \cdot \mathbf{e}_k)$ for cosine [S1]. The result is divided by the volume $V$ derived in Step 6 [S1].
9.  **Precision Handling:** Perform all EIPE calculations in double precision (64-bit float) to avoid numerical precision errors with very small coordinate differences, then transform the result back to single precision (32-bit float) [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def compute_eipe(vertices, l, threshold=1e-6):
    """
    Compute Exact Integrated Positional Encoding (EIPE) for a pyramidal frustum.
    
    Args:
        vertices: Array of shape (8, 3) containing the 8 vertices of the frustum.
        l: Frequency level.
        threshold: Threshold for detecting near-zero coordinate differences.
        
    Returns:
        gamma_sin: Array of shape (3,) containing the integrated sine values for x, y, z.
        gamma_cos: Array of shape (3,) containing the integrated cosine values for x, y, z.
    """
    # Define the 6 quadrilateral faces by indices of vertices.
    # Triangulation must maintain counter-clockwise winding for outward normals.
    # Indices are example-based; adjust to match actual vertex ordering.
    triangles = [
        [0, 1, 2], [0, 2, 3], # Front
        [4, 6, 5], [4, 7, 6], # Back
        [0, 5, 1], [0, 4, 5], # Side 1
        [1, 6, 2], [1, 5, 6], # Side 2
        [2, 7, 3], [2, 6, 7], # Side 3
        [3, 4, 0], [3, 7, 4]  # Side 4
    ]
    
    sum_sigma = np.zeros(3, dtype=np.float64) # Sum of sigma terms for x, y, z
    sum_xi = np.zeros(3, dtype=np.float64)    # Sum of xi terms for x, y, z
    volume_sum = 0.0
    
    for tri in triangles:
        P0 = vertices[tri[0]]
        P1 = vertices[tri[1]]
        P2 = vertices[tri[2]]
        
        # Edge vectors
        E1 = P1 - P0
        E2 = P2 - P0
        
        # Normal vector
        N = np.cross(E1, E2)
        
        # Volume contribution
        vol_contrib = np.dot(P0, N)
        volume_sum += vol_contrib
        
        # Compute sigma and xi for each coordinate k
        for k in range(3):
            # Extract k-th coordinate for the three vertices
            x_tau = np.array([P0[k], P1[k], P2[k]], dtype=np.float64)
            
            # Check for near-zero differences to trigger l'Hopital's rule
            if np.max(x_tau) - np.min(x_tau) < threshold:
                # [G] The exact l'Hopital limit formula is not provided in the sources.
                # For degenerate triangles where points coincide, the area is zero,
                # so the contribution to the integral is zero.
                sigma_k, xi_k = 0.0, 0.0
            else:
                # Compute determinants
                # Matrix for denominator: [1, x, x^2]
                denom_mat = np.column_stack([np.ones(3), x_tau, x_tau**2])
                det_denom = np.linalg.det(denom_mat)
                
                # Matrix for sigma numerator: [1, x, cos(2^l x)]
                cos_x = np.cos(2**l * x_tau)
                num_mat_sigma = np.column_stack([np.ones(3), x_tau, cos_x])
                det_num_sigma = np.linalg.det(num_mat_sigma)
                
                # Matrix for xi numerator: [1, x, sin(2^l x)]
                sin_x = np.sin(2**l * x_tau)
                num_mat_xi = np.column_stack([np.ones(3), x_tau, sin_x])
                det_num_xi = np.linalg.det(num_mat_xi)
                
                # Compute terms
                sigma_k = det_num_sigma / det_denom
                xi_k = -det_num_xi / det_denom
            
            # Project normal onto k-th axis
            N_k = np.dot(N, np.eye(3)[k])
            
            sum_sigma[k] += sigma_k * N_k
            sum_xi[k] += xi_k * N_k
            
    # Final EIPE calculation
    if volume_sum == 0:
        return np.zeros(3, dtype=np.float32), np.zeros(3, dtype=np.float32) # [G] Guard against degenerate volume
        
    factor = 6.0 / (2**(3*l))
    
    gamma_sin = (factor * (sum_sigma / volume_sum)).astype(np.float32)
    gamma_cos = (factor * (sum_xi / volume_sum)).astype(np.float32)
    
    return gamma_sin, gamma_cos
```

**Parameters:**
*   $L$: Maximum frequency level [S1]. The formulation is robust to large $L$ because $\gamma_E$ is multiplied by $2^{-3l}$, causing $\gamma_E \to 0$ as $L \to \infty$ [S1].
*   Threshold: $1 \times 10^{-6}$ is used to identify near-zero coordinate differences that trigger the underflow mitigation step (l'Hopital's rule) [S1].

**Edge Cases and Pitfalls:**
*   **Numerical Underflow:** When the difference between two point components $\Delta = x_{\tau,i} - x_{\tau,j}$ approaches zero, the denominator in the EIPE equation explodes [S1]. This is mitigated by using double precision for calculation and clamping differences below $1 \times 10^{-6}$ to zero, applying l'Hopital's rule [S1].
*   **Degenerate Triangles:** Equation (28) fails when a coordinate value repeats in any of the points of a triangle (i.e., $\mathbf{P}_{\tau,i} = \mathbf{P}_{\tau,j}$ for $i \neq j$) [S1]. L'Hopital's rule must be used to evaluate the limit in these cases [S1].
*   **Artifacts:** The square pyramidal parameterization can cause reconstruction artifacts in the form of straight lines, particularly noticeable in depth estimation maps [S1].
*   **Tiny Structures:** Exact-NeRF struggles with tiny vessels or thin structures due to precision loss in the EIPE calculation [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** On the Blender dataset, Exact-NeRF achieved a PSNR of 34.707 and SSIM of 0.9705, compared to mip-NeRF's 34.766 and 0.9706 respectively [S1]. On the unbounded mip-NeRF 360 dataset, Exact-NeRF achieved a PSNR of 27.230 and SSIM of 0.7881, compared to mip-NeRF 360's 27.325 and 0.7942 respectively [S1].
*   **Strengths:** Provides sharper edge reconstruction and cleaner background reconstructions in unbounded scenes compared to mip-NeRF [S1]. It avoids the approximation degradation of Gaussian frustums for distant objects [S1].
*   **Limitations:** Slightly lower PSNR/SSIM metrics on standard benchmarks [S1]. Introduces straight-line artifacts in depth maps [S1]. Struggles with very thin structures (tiny vessels) due to numerical precision issues [S1].
*   **When to use:** When sharp edge reconstruction and accurate distant background rendering are prioritized over marginal gains in PSNR/SSIM, or when dealing with unbounded scenes where Gaussian approximation degrades [S1].
*   **When not to use:** When maximum PSNR/SSIM is required, or when the scene contains very thin structures that may suffer from precision artifacts [S1].

## Background
Exact-NeRF was introduced in the paper "Exact-NeRF: An Exploration of a Precise Volumetric Parameterization for Neural Radiance Fields" [S1]. It builds on the mip-NeRF framework, which approximates the IPE integral using a multivariate Gaussian distribution [S1]. Exact-NeRF was developed to address the limitations of this approximation in highly elongated frustums, providing the first precise analytical solution to the IPE within the NeRF domain using a pyramidal parameterization [S1]. It is implemented using the original code of mip-NeRF, which is based on JAXNeRF [S1].

## Sources
[S1] Exact-NeRF: An Exploration of a Precise Volumetric Parameterization for Neural Radiance Fields, http://arxiv.org/abs/2211.12285v2, fetched 2026-10-27
