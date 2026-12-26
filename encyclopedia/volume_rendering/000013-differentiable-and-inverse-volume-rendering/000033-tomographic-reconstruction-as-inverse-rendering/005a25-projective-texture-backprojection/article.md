# Projective Texture Backprojection

Also called: Projective Texture Method

## Overview
Projective Texture Backprojection is a GPU-accelerated tomographic reconstruction method that simulates projecting a volume slice onto the image plane using projective textures to guide reverse texture mapping [S1, unofficial]. It computes a transformation matrix between the projection plane and the target volume slice, applies it as a texture matrix, and accumulates projection data into two orthogonal slice stacks that are merged at the end [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of 2D projection images and a target 3D volume grid of size $N \times N \times N$ [S1, unofficial].
*   **Output:** A reconstructed 3D volume density field $\mu$ [S1, unofficial].

**Data Structures:**
*   **Volume Slice Stacks:** Two stacks of 2D textures representing orthogonal slice orientations [S1, unofficial].
    *   **X-Stack:** Contains slices aligned with the X-axis [S1, unofficial].
    *   **Z-Stack:** Contains slices aligned with the Z-axis [S1, unofficial].
    *   The Y-axis serves as the rotation axis for the projections [S1, unofficial].

**Discretization Formula:**
The transmissive tomography equation is discretized on the grid as $p_i = \int_0^L \mu(t) dt = \sum_{j=0}^{N-1} \mu_j w_{ij}$ [S1, unofficial].

**Steps:**
1.  **Initialization:** Allocate two stacks of volume slices in GPU memory, one for the X-aligned orientation and one for the Z-aligned orientation [S1, unofficial].
2.  **Projection Classification:** Divide the input projection images into an X-set and a Z-set based on which axis (X or Z) each projection is more perpendicular to [S1, unofficial].
3.  **Transformation Matrix Computation:** For each projection, compute the $4 \times 4$ transformation matrix that maps the projection plane coordinates to the target volume slice coordinates [S1, unofficial].
4.  **Reverse Texture Mapping:** Use the computed transformation matrix as the projective texture matrix to guide reverse texture mapping [S1, unofficial]. This simulates projecting the volume slice onto the image plane and sampling the corresponding projection image [S1, unofficial].
5.  **Accumulation:** Render the projection image onto the corresponding volume slice texture, accumulating the sampled values into the X-Stack for X-set projections and the Z-Stack for Z-set projections [S1, unofficial].
6.  **Merging:** Combine the two stacks of volume slices at the end of the reconstruction pass to produce the final 3D volume [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def projective_texture_backprojection(projections, volume_size):
    # 1. Classify projections into X-set and Z-set based on perpendicularity
    proj_x, proj_z = [], []
    for proj in projections:
        if is_perpendicular_to_axis(proj, 'x'):
            proj_x.append(proj)
        else:
            proj_z.append(proj)

    # 2. Initialize two stacks of volume slices in GPU memory
    stack_x = [create_slice(volume_size) for _ in range(volume_size)]
    stack_z = [create_slice(volume_size) for _ in range(volume_size)]

    # 3. Backproject X-set onto X-stack
    for proj in proj_x:
        T = compute_transformation_matrix(proj, axis='x')
        for slice_idx in range(volume_size):
            # Get slice coordinates in 3D space
            slice_coords = get_slice_coordinates(slice_idx, axis='x')
            # Project slice coordinates to 2D image plane using T
            image_coords = transform_coords_3d_to_2d(slice_coords, T)
            # Sample projection image and accumulate into slice
            accumulate_into_slice(stack_x[slice_idx], proj.image, image_coords)

    # 4. Backproject Z-set onto Z-stack
    for proj in proj_z:
        T = compute_transformation_matrix(proj, axis='z')
        for slice_idx in range(volume_size):
            slice_coords = get_slice_coordinates(slice_idx, axis='z')
            image_coords = transform_coords_3d_to_2d(slice_coords, T)
            accumulate_into_slice(stack_z[slice_idx], proj.image, image_coords)

    # 5. Merge stacks to produce final volume
    return merge_stacks(stack_x, stack_z)

def create_slice(size):
    # [G] Allocates a 2D array of zeros for a volume slice
    return [[0.0] * size for _ in range(size)]

def is_perpendicular_to_axis(proj, axis):
    # [G] Checks if projection normal is closer to axis direction
    return abs(proj.normal[axis]) > abs(proj.normal[1 - axis])

def compute_transformation_matrix(proj, axis):
    # [G] Computes 4x4 matrix mapping projection plane to volume slice coordinates
    # Implementation depends on camera geometry; returns standard projective matrix
    return [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]

def get_slice_coordinates(slice_idx, axis):
    # [G] Returns 3D grid coordinates for all voxels in the specified slice
    coords = []
    for y in range(volume_size):
        for x in range(volume_size):
            if axis == 'x':
                coords.append((slice_idx, y, x))
            else:
                coords.append((x, y, slice_idx))
    return coords

def transform_coords_3d_to_2d(coords_3d, T):
    # [G] Applies 4x4 matrix T to homogeneous 3D coordinates, returns 2D image coords
    coords_2d = []
    for c in coords_3d:
        h = T[0][0]*c[0] + T[0][1]*c[1] + T[0][2]*c[2] + T[0][3]
        u = (T[1][0]*c[0] + T[1][1]*c[1] + T[1][2]*c[2] + T[1][3]) / h
        v = (T[2][0]*c[0] + T[2][1]*c[1] + T[2][2]*c[2] + T[2][3]) / h
        coords_2d.append((u, v))
    return coords_2d

def accumulate_into_slice(slice_data, image, coords_2d):
    # [G] Samples image at coords_2d and adds to slice_data
    for u, v in coords_2d:
        if 0 <= u < image.width and 0 <= v < image.height:
            slice_data[int(v)][int(u)] += image[u, v]

def merge_stacks(stack_x, stack_z):
    # [G] Combines two stacks of volume slices into a single 3D volume
    # Sources do not specify the exact interpolation or weighting logic for overlap
    volume = [[[0.0] * volume_size for _ in range(volume_size)] for _ in range(volume_size)]
    for i in range(volume_size):
        for j in range(volume_size):
            for k in range(volume_size):
                volume[i][j][k] = stack_x[i][j][k] + stack_z[j][k][i]
    return volume
```

**Parameters:**
*   **Volume Resolution ($N$):** The grid size of the reconstructed volume [S1, unofficial].
*   **Projection Sampling:** Requires two orthogonal half-orbits of projections, equally spaced in angle, to satisfy Tuy’s condition for exact 3D reconstruction [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Memory Usage:** The method requires two full copies of the volume slices to remain in GPU memory simultaneously, occupying precious video memory [S1, unofficial].

## Subtopics

### Projective Texture Shuffling
A GPU data transfer operation that swaps partially reconstructed volume data between viewing (V) and support (S) stacks to optimize memory usage [S1, unofficial].
1.  **Rotation:** Rotate volume proxy polygons so one slice set is perpendicular (V-stack) and the other is orthogonal (S-stack) to the viewing vector [S1, unofficial].
2.  **Classification:** Divide projections into a V-set and an S-set based on which stack they are more perpendicular to [S1, unofficial].
3.  **Initial Reconstruction:** Reconstruct the S-stack using projections from the S-set [S1, unofficial].
4.  **Shuffling:** Transfer the partially reconstructed volume from the S-stack to the V-stack by repeatedly rendering different columns of a source texture from one stack to the same column on all target textures from the other stack [S1, unofficial].
5.  **Final Reconstruction:** Use the V-stack to fully accumulate the volume, then shade and composite the result [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Proportional to the number of projections multiplied by the number of volume slices, as each projection is mapped and accumulated onto a subset of slices [S1, unofficial].
*   **Memory Complexity:** High, requiring two full stacks of volume slices to reside in GPU memory simultaneously throughout the reconstruction [S1, unofficial].
*   **Strengths:** Leverages native GPU texture hardware and projective mapping for efficient coordinate transformation and sampling [S1, unofficial].
*   **Limitations:** High video memory consumption; requires a final merge step to combine orthogonal slice stacks [S1, unofficial].

## Background
The method was introduced as part of GPU-accelerated D2VR (Direct 3D Volume Rendering) [S1, unofficial]. It builds on the projective texture technique originally described by [SKv*92] and was extended to cone-beam geometry by [MX06] [S1, unofficial]. The approach aligns with Tuy’s condition for exact 3D reconstruction by requiring two orthogonal half-orbits of equally spaced projections [Tuy83][S1, unofficial]. It is related to parallel-beam texture spreading methods by [CM03] [S1, unofficial].

## Sources
[S1] GPU-Accelerated D2VR, https://doi.org/10.2312/vg/vg06/023-030, fetched 2026-10-26 (unofficial)
