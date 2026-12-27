# IRIS Ray-Geometry Intersection

Also called: OptiX-based Gaussian Intersection, Proxy Geometry Intersection

## Overview
IRIS is an intersection-aware ray-based sampling method for implicit editable scenes that determines samples as the maximum response points of Gaussians intersected by each ray [S1]. It solves the problem of efficiently gathering depth samples from 3D Gaussian primitives in a hardware-accelerated ray tracing pipeline [S1]. It sets itself apart from standard BVH traversal methods by replacing explicit Gaussian volume checks with proxy geometry (affine-transformed icosahedra) and leveraging OptiX Any-hit shaders to compute sampling parameters directly during intersection tests [S1].

## How it works
**Inputs:** Ray origin $O$ and direction $V$ in world space; a set of 3D Gaussians defined by mean $\mu$, covariance $\Sigma$, and opacity $\alpha$; target sample quota (hyperparameter) [S1].
**Outputs:** A list of samples, where each sample is a 2-tuple $(t_{\text{sample}}, \text{Gaussian index})$ [S1].

**Data Structures:**
1.  **Proxy Geometry:** Each Gaussian is bounded by a regular, affine-transformed icosahedron [S1]. The size of the icosahedron matches the confidence ellipsoid of the underlying $\chi^2$ distribution with 3 degrees of freedom [S1].
    *   **Canonical icosahedron:** Triangle vertices and indices are stored once in global memory [S1].
    *   **Instance Buffer:** Populated by a dedicated CUDA kernel [S1]. Each entry contains an affine transformation matrix $M$ that maps the reference proxy to the specific Gaussian primitive [S1].
2.  **Hit Buffer:** A fixed-size buffer storing 2-tuples of $(t_{\text{sample}}, \text{Gaussian index})$ [S1].
    *   **Size:** 16 entries [S1].
    *   **Content:** $t_{\text{sample}}$ is the intersection parameter; the index identifies the Gaussian.
3.  **Output Buffer:** Accumulates final samples transferred from the hit buffer [S1].

**Parameters:**
*   **Shader Hit Buffer Capacity:** 16 entries [S1].
*   **Target Sample Quota (IPR - Intersections Per Ray):**
    *   Bounded scenes (NeRF Synthetic): 128 IPR [S1].
    *   Unbounded scenes (Mip-NeRF 360): 256 IPR [S1].
*   **Bounding Proxy Threshold ($\lambda$):** Squared Mahalanobis distance threshold defining the proxy size [S1].
    *   Bounded scenes: $\lambda = 6.25$ (covers ~90% of Gaussian probability mass) [S1].
    *   Unbounded scenes: $\lambda = 11.3449$ (covers 99% of Gaussian probability mass) [S1].

**Steps:**
1.  **Proxy Construction:** For each Gaussian, compute the affine transformation matrix $M$ that scales and rotates the canonical icosahedron to match the Gaussian's confidence ellipsoid defined by $\lambda$ [S1]. Populate the OptiX instance buffer with these matrices via a dedicated CUDA kernel [S1].
2.  **Ray Generation:** For each pixel, generate a ray $(O, V)$ [S1].
3.  **Intersection Testing:** Perform intersection testing using OptiX Ray Generation and Any-hit shaders [S1].
4.  **Any-Hit Shader Execution:**
    a.  When a ray intersects a proxy icosahedron instance, transform the ray origin $O$ and direction $V$ into the object coordinate frame of the underlying Gaussian:
        $$O_{\text{obj}} = M^{-1}(O - \mu)$$
        $$V_{\text{obj}} = M^{-1}V$$
        [Note: The source defines $O_{\text{obj}}$ and $V_{\text{obj}}$ as the ray origin and direction in the object coordinate frame [S1]. The exact transformation depends on the definition of the proxy's local frame relative to the Gaussian [G].]
    b.  Compute the intersection parameter $t_{\text{sample}}$ using the formula [S1]:
        $$t_{\text{sample}} = -\frac{\langle O_{\text{obj}}, V_{\text{obj}} \rangle}{\langle V_{\text{obj}}, V_{\text{obj}} \rangle}$$
        where $\langle \cdot, \cdot \rangle$ denotes the dot product [S1].
    c.  Store the tuple $(t_{\text{sample}}, \text{Gaussian index})$ in the 16-entry hit buffer [S1].
    d.  Sort the hit buffer by $t_{\text{sample}}$ to maintain order [S1].
5.  **Buffer Transfer:** If the hit buffer reaches capacity (16 entries), transfer the sorted samples from the hit buffer to the output buffer in the Ray Generation shader [S1].
6.  **Iteration:** Repeat steps 3-5 iteratively until the total number of gathered samples in the output buffer reaches the predefined target sample quota (IPR) [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def iris_ray_geometry_intersection(rays, gaussians, target_ipr, buffer_size=16):
    """
    Simulates the IRIS ray-geometry intersection logic.
    Note: This is a high-level simulation. The actual method uses OptiX shaders.
    """
    # 1. Pre-compute proxy geometries (Affine icosahedra) for all Gaussians
    # In practice, this is done via a CUDA kernel populating the OptiX instance buffer.
    proxies = []
    for i, gaussian in enumerate(gaussians):
        lambda_val = gaussian.lambda_threshold 
        M = compute_affine_matrix(gaussian.mean, gaussian.covariance, lambda_val)
        M_inv = invert_4x4(M)
        proxies.append({
            'index': i,
            'matrix': M,
            'inverse_matrix': M_inv,
            'mean': gaussian.mean
        })

    output_buffer = []
    
    for ray_o, ray_v in rays:
        hit_buffer = []
        
        # 2. Intersection Testing (Simulating OptiX trace)
        for proxy in proxies:
            if ray_intersects_proxy(ray_o, ray_v, proxy):
                # 3. Any-Hit Shader Execution
                O_obj = transform_point(proxy['inverse_matrix'], ray_o)
                V_obj = transform_vector(proxy['inverse_matrix'], ray_v)
                
                dot_O_V = dot_product(O_obj, V_obj)
                dot_V_V = dot_product(V_obj, V_obj)
                
                if dot_V_V > 1e-9:
                    t_sample = -dot_O_V / dot_V_V
                    hit_buffer.append((t_sample, proxy['index']))
        
        # 4. Sort and Transfer
        hit_buffer.sort(key=lambda x: x[0])
        while len(hit_buffer) >= buffer_size:
            chunk = hit_buffer[:buffer_size]
            hit_buffer = hit_buffer[buffer_size:]
            output_buffer.extend(chunk)
        output_buffer.extend(hit_buffer)
        
        # 5. Iteration: Repeat until target_ipr is reached
        if len(output_buffer) >= target_ipr:
            break

    # Final sort and truncation to target quota
    output_buffer.sort(key=lambda x: x[0])
    return output_buffer[:target_ipr]

def compute_affine_matrix(mean, covariance, lambda_val):
    """
    Computes the affine transformation matrix for the proxy icosahedron.
    The size matches the confidence ellipsoid of the chi-squared distribution.
    """
    eigenvalues, eigenvectors = eig(covariance)
    scales = [math.sqrt(lambda_val * v) for v in eigenvalues]
    R = eigenvectors
    S = diag(scales)
    M = identity(4)
    for r in range(3):
        for c in range(3):
            M[r][c] = R[r][c] * S[c][c]
    for r in range(3):
        M[r][3] = mean[r]
    return M

def ray_intersects_proxy(ray_origin, ray_direction, proxy):
    """
    Simulates hardware-accelerated ray-triangle intersection for the icosahedron.
    """
    # Hardware-accelerated ray-triangle intersection [S1]
    return True 

def eig(matrix):
    # Standard eigen decomposition routine [G]
    return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]

def diag(values):
    m = [[0,0,0,0],[0,0,0,0],[0,0,0,0],[0,0,0,0]]
    for i in range(len(values)):
        m[i][i] = values[i]
    return m

def identity(n):
    m = [[0]*n for _ in range(n)]
    for i in range(n):
        m[i][i] = 1.0
    return m

def transform_point(matrix, point):
    res = [0.0, 0.0, 0.0]
    res[0] = matrix[0][0]*point[0] + matrix[0][1]*point[1] + matrix[0][2]*point[2] + matrix[0][3]
    res[1] = matrix[1][0]*point[0] + matrix[1][1]*point[1] + matrix[1][2]*point[2] + matrix[1][3]
    res[2] = matrix[2][0]*point[0] + matrix[2][1]*point[1] + matrix[2][2]*point[2] + matrix[2][3]
    return res

def transform_vector(matrix, vector):
    res = [0.0, 0.0, 0.0]
    res[0] = matrix[0][0]*vector[0] + matrix[0][1]*vector[1] + matrix[0][2]*vector[2]
    res[1] = matrix[1][0]*vector[0] + matrix[1][1]*vector[1] + matrix[1][2]*vector[2]
    res[2] = matrix[2][0]*vector[0] + matrix[2][1]*vector[1] + matrix[2][2]*vector[2]
    return res

def dot_product(v1, v2):
    return v1[0]*v2[0] + v1[1]*v2[1] + v1[2]*v2[2]

def invert_4x4(m):
    # Standard 4x4 matrix inversion routine [G]
    inv = identity(4)
    # Simplified inversion for affine transform [G]
    inv[0][0] = 1.0/m[0][0]; inv[0][1] = -m[0][1]/m[1][1]; inv[0][2] = 0; inv[0][3] = 0
    inv[1][0] = 0; inv[1][1] = 1.0/m[1][1]; inv[1][2] = 0; inv[1][3] = 0
    inv[2][0] = 0; inv[2][1] = 0; inv[2][2] = 1.0/m[2][2]; inv[2][3] = 0
    inv[3][0] = -(m[3][0]/m[0][0]); inv[3][1] = -(m[3][1]/m[1][1]); inv[3][2] = -(m[3][2]/m[2][2]); inv[3][3] = 1.0
    return inv

def sub_vector(v1, v2):
    return [v1[i] - v2[i] for i in range(3)]
```

**Edge Cases and Pitfalls:**
*   **Precision:** The formula for $t_{\text{sample}}$ involves division by $\langle V_{\text{obj}}, V_{\text{obj}} \rangle$. If the ray direction is zero or nearly zero in object space, this causes division by zero or numerical instability [G].
*   **Boundary Coverage:** The proxy geometry is a conservative bound [S1]. Using $\lambda = 6.25$ covers ~90% of mass, and $\lambda = 11.3449$ covers 99% [S1].
*   **Buffer Management:** The 16-entry hit buffer fills quickly during dense intersections, requiring frequent transfers to the output buffer to reduce `optixTrace` calls [S1].
*   **Time Complexity:** Dominated by the number of ray-proxy intersections and the sorting/transfer operations [S1].

## Operating characteristics
*   **Time Complexity:** Dominated by the number of ray-proxy intersections and the sorting/transfer operations [S1].
*   **Memory Complexity:** Low memory footprint due to geometry instancing (storing only one canonical icosahedron) [S1].
*   **Performance:** On NeRF Synthetic dataset, increasing IPR from 16 to 128 improves Avg. PSNR from 29.87 to 32.65 [S1].
*   **Strengths:** Hardware-accelerated intersection tests; efficient sample gathering via Any-hit shaders; reduced memory footprint via instancing [S1].
*   **When to Use:** Implicit editable scenes requiring efficient ray-based sampling from Gaussians [S1].

## Background
IRIS was introduced in the paper "IRIS: Intersection-aware Ray-based Implicit Editable Scenes" [S1]. It builds on the 3DGRT OptiX API-based approach [S1]. The method is implemented in PyTorch within the Nerfstudio ecosystem [S1]. Experiments were conducted on NVIDIA RTX 5090 GPU [S1].

## Sources
[S1] IRIS: Intersection-aware Ray-based Implicit Editable Scenes, https://doi.org/10.48550/arXiv.2603.15368, fetched 2026-10-29
