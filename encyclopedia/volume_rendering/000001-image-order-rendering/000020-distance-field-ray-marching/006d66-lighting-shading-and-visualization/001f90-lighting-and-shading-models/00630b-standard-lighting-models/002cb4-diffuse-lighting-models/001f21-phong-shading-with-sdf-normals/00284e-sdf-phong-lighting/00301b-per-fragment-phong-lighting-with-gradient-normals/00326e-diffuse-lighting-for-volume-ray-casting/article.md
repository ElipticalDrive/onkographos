# Diffuse Lighting for Volume Ray Casting
Also called: Gradient Normal Lighting, Gradient-based Lighting in MRT Raycasting

## Overview
Diffuse Lighting for Volume Ray Casting is a shading technique that enhances the visual perception of volume data by simulating diffuse illumination based on the local geometry of the scalar field [S1]. It solves the problem of visual flatness and loss of microstructural detail inherent in unlit volume rendering by calculating surface normals via finite differences and applying a dot-product diffuse model [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A scalar volume field $V$, the current ray position $t_r$, the scalar value at the current sample $s = V(t_r)$, the sample color $C_{in}$, and uniform parameters for light direction, light color, and voxel spacing [S1].
*   **Output:** The shaded sample color $C_{out}$ [S1].

**Data Structures:**
*   **Scalar Field $V$:** A 3D texture or grid where $V(x,y,z)$ returns the scalar value at coordinates $(x,y,z)$ [G].
*   **Uniforms:**
    *   `lightDir`: A 3D vector representing the light direction in eye space [S1].
    *   `diffColor`: A 3D vector representing the diffuse color of the light source [S1].
    *   `voxelJump`: A 3D vector representing the physical distance between voxels (spacing) in the X, Y, and Z dimensions [S1].

**Steps:**
1.  **Sample Neighbors:** Calculate the scalar values at the immediate neighbors of the current sample position $t_r$ along the three principal axes [S1]. The neighbor positions are offset by `voxelJump` [S1].
    *   Right neighbor: $t_r + (dx, 0, 0)$
    *   Up neighbor: $t_r + (0, dy, 0)$
    *   Back neighbor: $t_r + (0, 0, -dz)$
    *   The source code samples the scalar component (`.x`) of the texture fetch [S1].
2.  **Compute Gradient:** Calculate the gradient vector $\mathbf{n}$ using a mixed finite difference approach: forward difference for X and Y, and backward difference for Z [S1].
    *   $n_x = V(t_r + (dx, 0, 0)) - V(t_r)$ [S1]
    *   $n_y = V(t_r + (0, dy, 0)) - V(t_r)$ [S1]
    *   $n_z = V(t_r + (0, 0, -dz)) - V(t_r)$ [S1]
3.  **Normalize:** Normalize the gradient vector to obtain the surface normal $\mathbf{N}$ [S1].
    *   $\mathbf{N} = \text{normalize}(\mathbf{n})$ [S1]
4.  **Calculate Diffuse Factor:** Compute the diffuse lighting factor $D$ using the dot product of the light direction $\mathbf{L}$ and the normal $\mathbf{N}$, clamped to zero to prevent negative lighting [S1].
    *   $D = \max(\mathbf{L} \cdot \mathbf{N}, 0.0)$ [S1]
5.  **Apply Lighting:** Multiply the input sample color $C_{in}$ by the diffuse factor $D$ and the light color `diffColor` to produce the output color [S1].
    *   $C_{out} = C_{in} \times D \times \text{diffColor}$ [S1]

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def diffuse_lighting(samp, t_r, scalar_val, light_dir, diff_color, voxel_jump):
    """
    Calculate diffuse lighting for a volume sample using gradient normals.
    
    Args:
        samp: Current sample color (vec4), modified in-place for xyz
        t_r: Current 3D position (vec3)
        scalar_val: Scalar value V(t_r)
        light_dir: Light direction vector (vec3)
        diff_color: Light diffuse color (vec3)
        voxel_jump: Voxel spacing vector (vec3)
        
    Returns:
        Shaded sample color (vec4)
    """
    # V is the scalar field lookup function [G]
    # Step 1 & 2: Compute gradient components using finite differences
    # X component: Forward difference
    n_x = V(t_r + vec3(voxel_jump.x, 0.0, 0.0)) - scalar_val
    
    # Y component: Forward difference
    n_y = V(t_r + vec3(0.0, voxel_jump.y, 0.0)) - scalar_val
    
    # Z component: Backward difference
    n_z = V(t_r + vec3(0.0, 0.0, -voxel_jump.z)) - scalar_val
    
    # Step 3: Normalize gradient to get surface normal
    normal = normalize(vec3(n_x, n_y, n_z))
    
    # Step 4: Calculate diffuse factor
    diffuse_factor = max(dot(light_dir, normal), 0.0)
    
    # Step 5: Apply lighting
    samp.xyz = samp.xyz * diffuse_factor * diff_color
    return samp
```

**Parameters:**
*   `lightDir`: Uniform vector for the light direction in eye space [S1].
*   `diffColor`: Uniform vector for the diffuse color of the light [S1].
*   `voxelJump`: Uniform vector representing the distance between voxels, used to offset sampling positions for finite differences [S1].

**Edge Cases and Pitfalls:**
*   **Transparent Transfer Functions:** This method is only tested and validated with opaque transfer functions [S1]. When applied to transparent transfer functions, the rendering yields incoherent visual effects [S1].
*   **Boundary Conditions:** Sampling neighbors near the volume boundaries may require clamping or reflection to avoid out-of-bounds access, though the source code does not explicitly detail the boundary handling logic [G].
*   **Noise Amplification:** Finite differences can amplify high-frequency noise in the scalar field, leading to noisy normals and speckled lighting [G].

## Subtopics

### [Per-Point Normal Lighting](14918-per-point-normal-lighting.md)
Per-Point Normal Lighting calculates the surface normal vector at each individual resampling point along the ray and substitutes it directly into the lighting model. This approach preserves the three-dimensional sense and concavity/convexity of the data field by avoiding the visual flatness of methods that interpolate lighting results without per-sample normals. Choose it when accurate microstructural detail and per-sample shading are required.

## Operating characteristics
*   **Time Complexity:** The method adds three texture lookups and vector operations per sample, increasing the computational cost compared to unlit rendering [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Strengths:** Not given in the sources [S1].
*   **Limitations:** Not given in the sources [S1].
*   **When to Use:** Not given in the sources [S1].
*   **When Not to Use:** Not suitable for transparent volume rendering due to incoherent visual effects [S1].

## Background
The technique was described in a 2017 paper comparing GPU-based volume ray casting implementations across fragment shaders, compute shaders, OpenCL, and CUDA [S1]. The authors implemented the diffuse lighting logic in all four environments to test rendering results [S1]. The approach uses standard finite differences to estimate surface normals from a discrete scalar field [S1].

## Sources
[S1] A Comparison between GPU-based Volume Ray Casting Implementations: Fragment Shader, Compute Shader, OpenCL and CUDA, https://www.researchgate.net/publication/321454253_A_Comparison_between_GPU-based_Volume_Ray_Casting_Implementations_Fragment_Shader_Compute_Shader_OpenCL_and_CUDA, fetched 2026-10-26
