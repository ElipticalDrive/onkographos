# Parallel Projection Ray Casting

Also called: Volume Rendering with Parallel Projection, Orthographic Ray Casting

## Overview
Parallel projection ray casting is a volume rendering technique where all cast rays are parallel to each other and aligned with a single viewing direction [S1, S4]. It is preferred for scientific visualization because it preserves accurate sizes and relative positions of structures without perspective distortion [S1]. Unlike perspective projection, which requires storing different ray parameters for each pixel, parallel projection assumes a uniform ray direction, simplifying the geometric setup [S4].

## How it works
**Inputs and Outputs**
*   **Input:** A 3D volume dataset (voxels), image resolution $(W, H)$, and viewing angles $(\alpha, \beta, \gamma)$ representing rotations around the Z, Y, and X axes respectively [S1].
*   **Output:** A 2D image where each pixel $(i, j)$ corresponds to a ray traversing the volume [S1].

**Data Structures**
*   **Rotation Matrices:** Three $3 \times 3$ matrices are used to define the viewing direction [S1]:
    $$M_x(\gamma) = \begin{pmatrix} 1 & 0 & 0 \\ 0 & \cos \gamma & -\sin \gamma \\ 0 & \sin \gamma & \cos \gamma \end{pmatrix}$$
    $$M_y(\beta) = \begin{pmatrix} \cos \beta & 0 & \sin \beta \\ 0 & 1 & 0 \\ -\sin \beta & 0 & \cos \beta \end{pmatrix}$$
    $$M_z(\alpha) = \begin{pmatrix} \cos \alpha & -\sin \alpha & 0 \\ \sin \alpha & \cos \alpha & 0 \\ 0 & 0 & 1 \end{pmatrix}$$
    where $\alpha, \beta, \gamma$ are the rotation angles [S1].
*   **Base Plane:** A rectangular plane initially aligned with one of the coordinate planes (XOY, YOZ, or XOZ) passing through the origin [S1]. Points are placed on this plane corresponding to image pixels, scaled by a coefficient determining the distance between rays [S1].

**Steps**
1.  **Initialize Base Plane:** Select a coordinate plane (e.g., XOY) and place sample points on it corresponding to the image resolution $(W, H)$, centered at the origin [S1].
2.  **Compute Viewing Direction:** Apply rotation matrices to the normal vector of the base plane to achieve the desired viewing angle [S1].
3.  **Generate Rays:** For each pixel $(i, j)$, define a ray origin $\mathbf{o}_{i,j}$ on the rotated base plane and a direction $\mathbf{d}$ equal to the rotated normal vector of the base plane [S1]. All rays share the same direction $\mathbf{d}$ [S4].
4.  **Ray Marching:** For each ray, iterate through the volume [S5, unofficial].
5.  **Compositing:** Accumulate color and opacity along the ray using a compositing function until the ray exits the volume or opacity reaches 1.0 [S5, unofficial].
6.  **Render:** Draw the final accumulated color to the pixel $(i, j)$ [S5, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def M_x(gamma):
    return [[1, 0, 0], [0, math.cos(gamma), -math.sin(gamma)], [0, math.sin(gamma), math.cos(gamma)]]

def M_y(beta):
    return [[math.cos(beta), 0, math.sin(beta)], [0, 1, 0], [-math.sin(beta), 0, math.cos(beta)]]

def M_z(alpha):
    return [[math.cos(alpha), -math.sin(alpha), 0], [math.sin(alpha), math.cos(alpha), 0], [0, 0, 1]]

def multiply_matrices(A, B, C):
    def mat_mul(X, Y):
        return [[sum(X[i][k] * Y[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
    return mat_mul(mat_mul(A, B), C)

def mat_vec_mul(M, v):
    return [sum(M[i][j] * v[j] for j in range(3)) for i in range(3)]

def normalize(v):
    mag = math.sqrt(sum(x*x for x in v))
    return [x/mag for x in v]

def inside_volume(pos, bounds):
    return (bounds[0] <= pos[0] <= bounds[1] and
            bounds[2] <= pos[1] <= bounds[3] and
            bounds[4] <= pos[2] <= bounds[5])

def sample_volume(volume, pos):
    # Standard trilinear interpolation or nearest neighbor sampling
    # Not given in the sources. [G]
    return 0.0

def transfer_function(value):
    # Maps voxel value to color and opacity
    # Not given in the sources. [G]
    return [0.0, 0.0, 0.0], 0.0

def parallel_projection_ray_cast(volume, width, height, alpha, beta, gamma, volume_bounds, step_size):
    # 1. Compute combined rotation matrix
    M = multiply_matrices(M_z(alpha), M_y(beta), M_x(gamma))
    
    # 2. Determine viewing direction (normal of initial XOY plane is [0,0,1])
    initial_normal = [0, 0, 1]
    view_direction = normalize(mat_vec_mul(M, initial_normal))
    
    # 3. Initialize output image
    image = [[0.0, 0.0, 0.0] for _ in range(height)]
    
    # 4. Iterate over pixels
    for j in range(height):
        for i in range(width):
            # Compute ray origin on the base plane
            pixel_scale = step_size
            local_x = (i - width / 2.0) * pixel_scale
            local_y = (j - height / 2.0) * pixel_scale
            local_origin = [local_x, local_y, 0.0]
            ray_origin = mat_vec_mul(M, local_origin)
            
            # Initialize compositing state
            color = [0.0, 0.0, 0.0]
            opacity = 0.0
            
            # Ray marching
            t = 0.0
            while True:
                current_pos = [ray_origin[k] + t * view_direction[k] for k in range(3)]
                
                if not inside_volume(current_pos, volume_bounds):
                    break
                
                voxel_value = sample_volume(volume, current_pos)
                voxel_color, voxel_opacity = transfer_function(voxel_value)
                
                # Front-to-back compositing
                alpha_term = voxel_opacity * math.exp(-opacity)
                color = [color[k] + voxel_color[k] * alpha_term for k in range(3)]
                opacity += alpha_term
                
                if opacity >= 1.0:
                    break
                
                t += step_size
            
            image[j][i] = color
            
    return image
```

**Parameters**
*   **Rotation Angles:** $\alpha$ (Z-axis), $\beta$ (Y-axis), $\gamma$ (X-axis) [S1].
*   **Step Size:** Determines the distance between samples along the ray [S1].

**Edge Cases and Pitfalls**
*   **Perspective Projection:** This method does not support perspective projection [S4].
*   **Rounding Errors:** In integer-based ray casting, rounding errors can cause adjacent rays to have different forms despite having the same slope [S5, unofficial].

## Subtopics

### Template-Based Ray Casting with Space-Leaping
A variant that uses integer-based rays and templates to exploit coherence among parallel rays, speeding up rendering of binary voxel models for interactive decision making [S5, S5, unofficial].
*   **Definition:** Uses discrete line algorithms to generate integer rays. The form of the rays is calculated once and stored in a template to avoid re-performing the line algorithm for each pixel due to rounding errors [S5, unofficial].
*   **Base Plane Selection:** Rays are cast from a base plane, which is one of the six volume faces with the largest projection area on the screen and closer to the viewer [S5, unofficial].
*   **Ray Type:** Integer-based rays are used because the volume is binary, voxel values are constant/uniform, and speed is crucial [S5, unofficial].
*   **Template Choice:** A 26-ray template is chosen over a 6-ray template because it contains fewer voxels and samples the voxel space uniformly, ensuring adjacent voxels are joined by a vertex rather than just a face [S5, unofficial].
*   **Comparison:** Integer rays use discrete line algorithms and sample nearest voxels. Floating point rays use continuous generation and higher-order interpolation [S5, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Lower than perspective ray casting because a single direction vector is shared among all rays, rather than storing unique origins and directions for each pixel [S4]. However, template-based methods require additional memory to store ray templates [S5, unofficial].
*   **Strengths:** Preserves accurate sizes and relative positions of structures; no perspective distortion; efficient for scientific visualization where metric accuracy is required [S1].
*   **Limitations:** Cannot represent perspective effects; requires re-traversal of the dataset if the view changes significantly in some implementations (e.g., combined slices) [S4].
*   **When to Use:** Scientific visualization where metric accuracy is required [S1], and interactive design evaluation of binary models [S5, unofficial].
*   **When Not to Use:** Artistic visualization requiring realistic depth cues or perspective distortion [S1].

## Background
Parallel projection is widely supported in visualization toolkits such as ParaView, where it can be enabled via a "Camera Parallel Projection" checkbox [S2, S3]. Variations like template-based ray casting were developed in the 1990s to address performance issues in interactive design environments, specifically for die casting part evaluation [S5, unofficial].

## Sources
[S1] Method of Volume Rendering for Visualization Three-Dimensional Data in X-Ray Computed Tomography, https://doi.org/10.14529/ctcr160401, fetched 2026-10-26
[S2] 4. Displaying data — ParaView Documentation 5.8.1 documentation, https://docs.paraview.org/en/v5.9.1/UsersGuide/displayingData.html, fetched 2026-10-29
[S3] 5. Displaying data — ParaView Documentation 6.2.0 documentation, https://docs.paraview.org/en/latest/UsersGuide/displayingData.html, fetched 2026-10-29
[S4] Online volume rendering of incrementally accumulated LSCEM images for superficial oral cancer detection, https://doi.org/10.5306/wjco.v2.i4.179, fetched 2026-10-30
[S5] Simple visualization techniques for die casting part and die design. Final report, July 1, 1995--September 30, 1997, https://digital.library.unt.edu/ark:/67531/metadc690873/?q=voxelization triangle mesh, fetched 2026-10-28 (unofficial)
