# Conservative Swept Volume Boundary Approximation via Texture Sampling

Also called: Conservative Voxelization via Texture Sampling, Swept Volume Approximation

## Overview
This method approximates the boundary of a swept volume by voxelizing it with a conservative tolerance, then simplifying the resulting mesh while guaranteeing it stays within a specified error bound [S1]. It uses GPU texture sampling of depth buffers to classify points as inside or outside the tolerance volume [S1]. It sets itself apart from [Conservative Voxelization via Depth Range](3129-conservative-voxelization-via-depth-range.md) by explicitly accounting for and bounding the errors introduced by texture sampling and triangle scaling, ensuring the final simplified mesh remains strictly within the conservative tolerance volume [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A swept volume $\mathcal{A}$ defined by a moving mesh; grid resolution $n$; desired global error bound $\epsilon_{global}$.
*   **Output:** A simplified mesh $\mathcal{M}_j$ that is a conservative approximation of the swept volume boundary.

**Data Structures:**
*   **Depth Buffer Textures:** Six 3D textures (or 2D texture arrays) representing the depth buffers for the six faces of the voxelization grid. Each texture stores depth values for the voxel midpoints [S1].
*   **Standard Triangle:** A reference triangle scaled by the length of its longest edge, used to map input triangles for uniform rasterization [S1].

**Parameters:**
*   $n$: Grid resolution.
*   $\epsilon$: Tolerance parameter. Must satisfy $\epsilon > \frac{\sqrt{3}}{2n}$ [S1].
*   $\delta$: Offset radius for conservative voxelization. Must satisfy $\delta > \epsilon + \sigma$ [S1].
*   $\sigma$: Overall maximum sampling error, $\sigma = \frac{\sqrt{2} + \sqrt{3}}{2n}$ [S1].
*   Practical tight bounds: $\epsilon = \frac{\sqrt{3}}{2n}$ and $\delta = \frac{2\sqrt{3} + \sqrt{2}}{2n}$ [S1].

**Steps:**

1.  **Preparation:** Copy the six depth buffer images (representing the 6 faces of the voxelization) to GPU texture memory [S1].
2.  **Triangle Mapping:** For each triangle in the swept volume boundary:
    a.  Determine the length of the longest edge, $L$.
    b.  Map the triangle to a standard triangle scaled by $L$.
    c.  Set texture coordinates for the vertices to their actual positions in $[0, 1]^3$ [S1].
3.  **Rasterization and Sampling:** Pass the mapped triangles to the fragment shader. For each fragment (representing a voxel or sample point $p$):
    a.  Test uniformly distributed sample points in the ball $\mathcal{B}_\epsilon(p)$ [S1].
    b.  Access the six depth buffer textures to check if the ball contains at least one point from the outer (for inner points) or inner (for outer points) region [S1].
    c.  Classify the fragment as inside or outside the conservative tolerance volume. Note: A fragment can be falsely classified as outside, but never falsely as inside [S1].
4.  **Voxelization:** Generate the initial voxelization mesh $\mathcal{M}_S = \partial\mathcal{V}_I$ based on the classification [S1].
5.  **Simplification:** Apply a mesh simplification algorithm to $\mathcal{M}_S$. The algorithm maintains conservativeness by effectively replacing $\epsilon$ with $\epsilon + \sigma$ in the error bounds [S1].

**Formulas:**
*   Maximum error from texture sampling: $\sigma_1 = \frac{\sqrt{3}}{2n}$ [S1].
*   Maximum spatial deviation from triangle scaling: $\sigma_2 = \frac{\sqrt{2}}{2n}$ [S1].
*   Overall maximum sampling error: $\sigma = \sigma_1 + \sigma_2 = \frac{\sqrt{2} + \sqrt{3}}{2n}$ [S1].
*   Hausdorff distance bound for simplified mesh $\mathcal{M}_j$: $h(\mathcal{M}_j, \mathcal{A}) \leq \epsilon + \delta + \sigma$ [S1].
*   Global error: $\epsilon_{global} = \frac{2\sqrt{3} + \sqrt{2}}{n}$ [S1].
*   Required grid resolution for desired $\epsilon_{global}$: $n = \frac{2\sqrt{3} + \sqrt{2}}{\epsilon_{global}}$ [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def conservative_swept_volume_approximation(triangles, n, epsilon_global):
    """
    Approximates the swept volume boundary using conservative voxelization and texture sampling.
    
    Args:
        triangles: List of triangles, each defined by 3 vertices in [0, 1]^3.
        n: Grid resolution.
        epsilon_global: Desired global error bound.
        
    Returns:
        simplified_mesh: A simplified mesh conservatively approximating the swept volume.
    """
    # Calculate parameters
    sigma_1 = sqrt(3) / (2 * n)
    sigma_2 = sqrt(2) / (2 * n)
    sigma = sigma_1 + sigma_2
    
    # Set tight bounds
    epsilon = sigma_1
    delta = (2 * sqrt(3) + sqrt(2)) / (2 * n)
    
    # Verify conditions
    assert epsilon > sigma_1, "Epsilon must be greater than sqrt(3)/(2n)"
    assert delta > epsilon + sigma, "Delta must be greater than epsilon + sigma"
    
    # Step 1: Copy depth buffers to GPU texture memory
    # This is handled by the graphics API, e.g., OpenGL texture upload
    depth_textures = upload_depth_buffers_to_gpu(n)
    
    # Step 2 & 3: Rasterize and classify fragments
    voxelization_mesh = generate_voxelization_mesh(triangles, depth_textures, epsilon, n)
    
    # Step 4: Simplify the mesh
    # The simplification algorithm must maintain conservativeness
    # by accounting for the sampling error sigma
    simplified_mesh = simplify_mesh(voxelization_mesh, epsilon + sigma)
    
    return simplified_mesh

def generate_voxelization_mesh(triangles, depth_textures, epsilon, n):
    """
    Generates the initial voxelization mesh by classifying fragments.
    """
    voxel_grid = create_voxel_grid(n)
    
    for triangle in triangles:
        # Map triangle to standard triangle scaled by longest edge
        longest_edge_length = max(edge_length(triangle.v1, triangle.v2),
                                  edge_length(triangle.v2, triangle.v3),
                                  edge_length(triangle.v3, triangle.v1))
        mapped_triangle = map_to_standard_triangle(triangle, longest_edge_length)
        
        # Set texture coordinates to actual vertex positions in [0, 1]^3
        mapped_triangle.tex_coords = [triangle.v1, triangle.v2, triangle.v3]
        
        # Rasterize mapped triangle
        fragments = rasterize(mapped_triangle, n)
        
        for fragment in fragments:
            p = fragment.position
            # Test uniformly distributed sample points in B_epsilon(p)
            is_inside = False
            for sample_point in sample_ball(p, epsilon, num_samples=10): # [G] num_samples is a practical choice
                # Check if sample_point is inside the swept volume using depth textures
                # This involves checking the 6 depth buffer textures
                if is_point_in_swept_volume(sample_point, depth_textures, n):
                    is_inside = True
                    break
            
            # Classify fragment
            # A fragment can be falsely classified as outside, but never falsely as inside
            if is_inside:
                voxel_grid.set_fragment_inside(fragment)
            else:
                voxel_grid.set_fragment_outside(fragment)
    
    # Generate mesh from voxel grid
    return extract_mesh(voxel_grid)

def is_point_in_swept_volume(point, depth_textures, n):
    """
    Checks if a point is inside the swept volume using depth textures.
    """
    # Access the 6 depth buffer textures
    # This is a simplified representation; actual implementation depends on the graphics API
    depth_values = []
    for texture in depth_textures:
        depth_value = texture.sample(point)
        depth_values.append(depth_value)
    
    # Determine if the point is inside based on depth values
    # This logic is specific to the depth buffer representation
    return check_inside_condition(depth_values, point)

def simplify_mesh(mesh, epsilon_plus_sigma):
    """
    Simplifies the mesh while maintaining conservativeness.
    """
    # Apply simplification algorithm
    # The algorithm must ensure that the Hausdorff distance is bounded by epsilon + delta + sigma
    simplified = decimate_mesh(mesh, epsilon_plus_sigma)
    return simplified
```

**Edge Cases and Pitfalls:**
*   **Texture Sampling Inaccuracies:** An inner sample point can be falsely classified as outside, or an outer sample point as inside, because the midpoint of its containing voxel is flagged incorrectly [S1]. This is handled by ensuring $\delta > \epsilon + \sigma$ [S1].
*   **False Classification:** A fragment can be falsely classified as outside the tolerance volume, but never falsely as inside. This ensures the simplified mesh stays within the tolerance volume (conservativeness) [S1].

## Operating characteristics
*   **Time Complexity:** Not explicitly given in the sources. Practical results show total time ranging from 46 to 268 minutes for scenarios with 9,112 to 27,442 triangles and resolutions of 500 to 1,500 [S1].
*   **Memory Complexity:** The voxelization grows as $n^3$ with $n$ being the grid resolution [S1].
*   **Measured Performance:**
    *   Steering gear (n=1500): 268 min total time, 29,916 final triangles, global error 0.00325 [S1].
    *   Oil pan (n=1200): 78 min total time, 26,390 final triangles, global error 0.00407 [S1].
    *   Engine assembly (n=1500): 68 min total time, 104,880 final triangles, global error 0.00325 [S1].
*   **Strengths:** Guarantees a conservative approximation of the swept volume boundary with a bounded global error [S1].
*   **Limitations:** Computationally expensive for high resolutions and complex models [S1].
*   **When to use:** CAD programs for car manufacturers, demonstrated on steering gear, oil pan, and engine assembly paths [S1].

## Background
*   **Origin:** The method was introduced in the paper "Conservative swept volume boundary approximation" [S1].
*   **History and Development:** The paper demonstrates the method on real-world scenarios involving moving parts in automotive applications [S1].
*   **Usage:** Used in CAD programs for car manufacturers [S1].

## Sources
[S1] Conservative swept volume boundary approximation, https://doi.org/10.1145/1839778.1839804, fetched 2026-10-28
