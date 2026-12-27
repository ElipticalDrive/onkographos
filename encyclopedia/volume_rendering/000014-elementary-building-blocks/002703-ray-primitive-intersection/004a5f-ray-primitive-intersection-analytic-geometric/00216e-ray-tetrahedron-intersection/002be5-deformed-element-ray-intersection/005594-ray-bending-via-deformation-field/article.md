# Ray Bending via Deformation Field

Also called: Barycentric interpolation ray displacement, Discrete deformation field ray bending

## Overview
Ray Bending via Deformation Field is a technique for rendering deformed radiance fields by correcting the sampling coordinates of rays cast through a deformed tetrahedral mesh [S1]. It enables geometry editing of neural radiance fields by utilizing discrete transformations to bend casting rays and calculate displacement of sampled points via barycentric interpolation [S1]. It builds on [Deformed element ray intersection](5148-deformed-element-ray-intersection.md) to handle the non-linear mapping from standard element shapes to physical space [G].

## How it works
**Inputs:**
- A deformed tetrahedral mesh $T'$ representing the current state of the object [S1].
- A reference (undeformed) tetrahedral mesh $T$ representing the original geometry [S1].
- A correspondence mapping between vertices of $T$ and $T'$ [S1].
- A trained neural network $\zeta$ that maps coordinates and view directions to density $\sigma$ and color $c$ [S1].
- Ray origin $o$ and direction $d$ [G].

**Outputs:**
- Density $\sigma$ and color $c$ for each sample point along the ray [S1].

**Data Structures:**
- **Tetrahedral Mesh ($T, T'$):** Defined by a set of vertices $V$ and a set of tetrahedra [G]. Each tetrahedron is defined by 4 vertex indices [G].
- **Correspondence Mapping:** Stored as a mapping $M: V' \rightarrow V$, where $M(v')$ is the index of the corresponding vertex in the undeformed mesh for a vertex $v'$ in the deformed mesh [S1].
- **Displacement Field:** Implicitly stored as the vector difference between corresponding vertices: $\Delta v = v_{\text{undeformed}} - v_{\text{deformed}}$ [S1].

**Steps:**
1. **Ray Casting:** Cast rays from the camera into the space containing the deformed tetrahedral mesh $T'$ [S1].
2. **Point Location:** For each sampled point $p$ along the ray, determine which tetrahedron $t \in T'$ contains $p$ [S1]. If $p$ is not inside any tetrahedron in $T'$, the point is considered outside the object [S1].
3. **Vertex Displacement Retrieval:** For the tetrahedron $t$ containing $p$, retrieve the four vertices $v'_1, v'_2, v'_3, v'_4$ from the deformed mesh $T'$ [S1]. Using the correspondence mapping, find the corresponding undeformed vertices $v_1, v_2, v_3, v_4$ from mesh $T$ [S1]. Calculate the displacement for each vertex: $\Delta v_i = v_i - v'_i$ [S1].
4. **Barycentric Interpolation:** Calculate the barycentric coordinates $(\lambda_1, \lambda_2, \lambda_3, \lambda_4)$ of point $p$ with respect to the deformed tetrahedron $t$ [G]. Compute the interpolated displacement $\Delta p$:
   $$ \Delta p = \sum_{i=1}^{4} \lambda_i \Delta v_i $$
5. **Coordinate Correction:** Add the displacement to the sampled point coordinate to obtain the corrected coordinate $p_{\text{corr}}$ in the effective space:
   $$ p_{\text{corr}} = p + \Delta p $$
6. **Neural Query:** Query the neural network $\zeta$ with the corrected coordinate and the view direction $d$ to predict density and color:
   $$ (\zeta(p_{\text{corr}}), \zeta(d)) \rightarrow (\sigma, c) $$

**Formula:**
The final prediction for a sample point $p$ with view direction $d$ is given by:
$$ (\zeta(p + \Delta p), \zeta(d)) \rightarrow (\sigma, c) $$
Where:
- $p$ is the sampled point coordinate in the deformed space [S1].
- $\Delta p$ is the interpolated displacement vector [S1].
- $\zeta$ is the neural network (e.g., MLP) [S1].
- $d$ is the view direction [S1].

**Parameters:**
- **Sampling Density:** Number of samples per ray [G].
- **Neural Network Architecture:** Not given in the sources [S1].

**Edge Cases and Pitfalls:**
- **Outside Mesh:** Sampled points that are not within the tetrahedral mesh $T'$ are not moved. The part of the ray outside the tetrahedral mesh will not be bent, and the original coordinate $p$ is used for querying $\zeta$ [S1].
- **Precision:** Barycentric coordinate calculation must be robust to ensure $\sum \lambda_i = 1$ and $\lambda_i \ge 0$ for points inside the tetrahedron [G].
- **Degenerate Tetrahedra:** If the deformed tetrahedron has zero volume (degenerate), barycentric coordinates are undefined [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def ray_bending(p_sample, ray_direction, deformed_mesh, undeformed_mesh, correspondence_map, neural_network):
    """
    Calculate density and color for a sample point using ray bending.
    
    Args:
        p_sample: 3D coordinate of the sample point in deformed space.
        ray_direction: View direction vector.
        deformed_mesh: Tetrahedral mesh T' with vertices V' and tetrahedra.
        undeformed_mesh: Tetrahedral mesh T with vertices V.
        correspondence_map: Dictionary mapping vertex index in T' to vertex index in T.
        neural_network: Function or model to query for (sigma, color).
        
    Returns:
        sigma: Density.
        color: RGB color.
    """
    # Step 1: Ray casting is handled by the caller iterating along the ray.
    # Step 2: Point location (requires spatial acceleration structure like BVH/Grid) [G]
    tet_idx = None
    for i, tet in enumerate(deformed_mesh.tetrahedra):
        if point_in_tetrahedron(p_sample, deformed_mesh.vertices[tet]):
            tet_idx = i
            break
            
    if tet_idx is None:
        # Point is outside the mesh; no bending
        p_corrected = p_sample
    else:
        # Step 3: Vertex displacement retrieval
        v_prime_indices = deformed_mesh.tetrahedra[tet_idx]
        v_primes = [deformed_mesh.vertices[i] for i in v_prime_indices]
        
        v_indices = [correspondence_map[v_idx] for v_idx in v_prime_indices]
        v_undeformed = [undeformed_mesh.vertices[i] for i in v_indices]
        
        # Calculate vertex displacements: v_undeformed - v_deformed
        displacements = [v_u - v_p for v_u, v_p in zip(v_undeformed, v_primes)]
        
        # Step 4: Barycentric interpolation
        lambdas = compute_barycentric_coordinates(p_sample, v_primes)
        
        # Interpolate displacement
        delta_p = sum(l * d for l, d in zip(lambdas, displacements))
        
        # Step 5: Coordinate correction
        p_corrected = p_sample + delta_p
        
    # Step 6: Neural query
    sigma, color = neural_network(p_corrected, ray_direction)
    
    return sigma, color

def point_in_tetrahedron(p, vertices):
    """Check if point p lies inside the tetrahedron defined by 4 vertices."""
    lambdas = compute_barycentric_coordinates(p, vertices)
    return all(l >= -1e-9 for l in lambdas)

def compute_barycentric_coordinates(p, vertices):
    """
    Compute barycentric coordinates of point p relative to a tetrahedron defined by 4 vertices.
    Returns a tuple (lambda0, lambda1, lambda2, lambda3).
    """
    v0, v1, v2, v3 = vertices
    v0p = p - v0
    v0v1 = v1 - v0
    v0v2 = v2 - v0
    v0v3 = v3 - v0
    
    d00 = dot(v0v1, v0v1)
    d01 = dot(v0v1, v0v2)
    d02 = dot(v0v1, v0v3)
    d11 = dot(v0v2, v0v2)
    d12 = dot(v0v2, v0v3)
    d22 = dot(v0v3, v0v3)
    
    dvp0 = dot(v0p, v0v1)
    dvp1 = dot(v0p, v0v2)
    dvp2 = dot(v0p, v0v3)
    
    # Solve 3x3 linear system for barycentric coordinates using Cramer's rule [G]
    det = d00 * (d11 * d22 - d12 * d12) - d01 * (d01 * d22 - d02 * d12) + d02 * (d01 * d12 - d02 * d11)
    l1 = (dvp0 * (d11 * d22 - d12 * d12) - d01 * (dvp1 * d22 - dvp2 * d12) + d02 * (dvp1 * d12 - dvp2 * d11)) / det
    l2 = (d00 * (dvp1 * d22 - dvp2 * d12) - dvp0 * (d01 * d22 - d02 * d12) + d02 * (d01 * dvp2 - d02 * dvp1)) / det
    l3 = (d00 * (d11 * dvp2 - d12 * dvp1) - d01 * (d01 * dvp2 - d02 * dvp1) + dvp0 * (d01 * d12 - d02 * d11)) / det
    l0 = 1.0 - l1 - l2 - l3
    
    return (l0, l1, l2, l3)

def dot(a, b):
    """Standard dot product for 3D vectors."""
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]
```

## Subtopics

### [Tensor Field Ray Bending](23804-tensor-field-ray-bending.md)
Tensor Field Ray Bending is a visualization method where parallel rays are issued toward a tensor field and bent by a transforming force derived from the local tensor value. It differs from Hesselink's hyperstreamline algorithm by not requiring symmetric tensors and by providing flexibility to control path traces via a scaling parameter.

## Operating characteristics
- **Time Complexity:** The method requires finding the containing tetrahedron for each sample point, which is $O(\log N)$ or $O(N)$ depending on the spatial acceleration structure used (e.g., BVH, grid) [G]. Barycentric interpolation is $O(1)$ [G]. Neural network query is $O(D)$ where $D$ is the network depth/width [G].
- **Memory Complexity:** Requires storing the deformed and undeformed tetrahedral meshes and the correspondence map. Memory usage is proportional to the number of vertices and tetrahedra [G].
- **Strengths:** Allows for non-rigid editing of NeRFs by leveraging geometric deformation fields. It maintains the visual quality of the original NeRF while adapting to the new geometry [S1].
- **Limitations:** Only bends rays within the tetrahedral mesh. Points outside the mesh are not bent, which may cause artifacts at the boundaries if the deformation is significant [S1]. The quality depends on the accuracy of the tetrahedral mesh and the correspondence mapping [S1].
- **When to use:** When rendering deformed objects represented by a tetrahedral mesh and a pre-trained NeRF [S1].
- **When not to use:** When the deformation is not well-represented by a tetrahedral mesh or when the object is not enclosed by a mesh [G].

## Background
The method was introduced in "NeRF-Editing: Geometry Editing of Neural Radiance Fields" [S1]. It addresses the challenge of editing NeRFs by incorporating geometric deformations [S1]. The approach utilizes discrete transformations from a deformed tetrahedral mesh to bend casting rays, allowing for the editing of NeRFs of general models [S1]. The method was tested on synthetic data and real scenes, demonstrating its ability to edit objects into different poses and render them under different views [S1].

## Sources
[S1] NeRF-Editing: Geometry Editing of Neural Radiance Fields, https://doi.org/10.1109/cvpr52688.2022.01781, fetched 2026-10-26
