# Fast volume rotation using binary shear-warp factorization

Also called: 3D volume rotation decomposition into shear transformations, Binary shear transformation for rotation, Fast Volume Rotation via Shear-Warp and Super Cells, Fast iso-surface rendering

## Overview
Fast volume rotation using binary shear-warp factorization is a technique to accelerate the rotation of 3D volume data by decomposing the rotation into a sequence of binary shear transformations applied to a binary mask volume [S1, S3, unofficial]. It solves the problem of high computational cost in interactive volume rendering by precisely skipping transparent regions along rays without trading image quality for speed or requiring specialized hardware [S3, unofficial]. Unlike classical shear-warp methods that rely on run-length encoding, this method is surface-oriented and accelerates transfer-function-based ray casting by using bitwise operations on super cells to determine empty regions [S1, unofficial]. It sets itself apart from [Warped Isosurface Extraction (WISE)](1906-warped-isosurface-extraction-wise.md) by focusing on the acceleration of the rotation phase itself through binary mask manipulation rather than isosurface extraction optimization [S1, unofficial].

## How it works
The method operates by maintaining a binary mask of the volume, rotating this mask incrementally using bitwise shears, and using the rotated mask to accelerate ray casting by skipping empty space [S3, unofficial].

### Inputs and Outputs
*   **Input:** A 3D volume dataset of size $X \times Y \times Z$ and a binary opacity function that classifies voxels as transparent or opaque [S1, unofficial].
*   **Output:** A rendered image of the rotated volume [S1, unofficial].
*   **Intermediate Data:** A binary mask volume $B$, super cell structures, and translation arrays [S1, unofficial].

### Data Structures
The core data structure is an extended integer array representing the binary mask, packed to allow bitwise operations on 32 voxels simultaneously [S1, unofficial].

1.  **`mask[depth][height][width]`**: An array of integers storing the binary volume [S1, unofficial].
    *   `depth = (Z + 31) div 32`: The number of 32-bit integers required to store the Z-dimension [S1, unofficial].
    *   `height = Y + Z`: The Y-dimension extended by $Z$ to handle shear boundary conditions [S1, unofficial].
    *   `width = X + Z`: The X-dimension extended by $Z$ to handle shear boundary conditions [S1, unofficial].
    *   **Layout:** The array is extended by $Z/2$ rows filled with zeros along the x-axis and y-axis in both directions to prevent bits from shifting out of bounds during shear operations [S1, unofficial].
2.  **`shift_x[depth]`** and **`shift_y[depth]`**: Integer arrays storing binary vectors of size $Z$ [S1, unofficial]. Each integer in `shift_x` (or `shift_y`) indicates which slices along the z-axis need to be shifted in the current shearing phase for the x (or y) direction [S1, unofficial].
3.  **`trans_x[Z]`** and **`trans_y[Z]`**: Double arrays storing real-valued translations along the x and y axes [S1, unofficial]. These contain the x and y coordinates of the intersection points of the 3D line (connecting the rotated endpoints $p_0$ and $p_1$) with the planes $z = z_k$ [S1, unofficial].

### Algorithm Steps

1.  **Binary Mask Generation**:
    Generate a binary volume mask $B$ indicating the locations of transparent cells [S3, unofficial]. This is done by applying a threshold or transfer function to the input volume [S1, unofficial].
2.  **Super Cell Definition**:
    Divide slices perpendicular to the principal viewing direction (typically the z-axis) into square super cells of size $S \times S$ [S1, unofficial]. A super cell is assigned to the binary volume if at least one voxel within it is opaque [S1, unofficial]. This allows the algorithm to skip entire regions of empty space [S1, unofficial].
3.  **Incremental Rotation Setup**:
    For continuous rotation, use small difference angles such that no slice needs to be shifted by more than one voxel [S1, unofficial]. This enables efficient bitwise operations on neighboring integers [S1, unofficial].
    *   Define the rotation axis (e.g., clockwise rotation around the y-axis) [S1, unofficial].
    *   Translate the endpoints $p_0$ and $p_1$ of the viewing volume accordingly (e.g., $p_0$ translated by -1 along x, $p_1$ by +1 along x) [S1, unofficial].
4.  **Compute Shift Vectors**:
    Before executing a shear, compute the new shift vectors based on the incremental rotation [S1, unofficial].
    *   Update `trans_x[0]` by subtracting 1.0 and `trans_x[Z-1]` by adding 1.0 (for rotation around y) [S1, unofficial].
    *   For each $z$ from 0 to $Z-1$:
        *   Calculate the interpolated x-coordinate: $x = \frac{x_0 \cdot (Z - 1 - z) + x_1 \cdot z}{Z - 1}$, where $x_0$ and $x_1$ are the updated endpoints [S1, unofficial].
        *   Compare `floor(x)` with `floor(trans_x[z])` [S1, unofficial].
        *   If they differ, set the bit corresponding to $z$ in `shift_x[z/32]` [S1, unofficial].
        *   If they are the same, clear the bit [S1, unofficial].
        *   Update `trans_x[z] = x` [S1, unofficial].
5.  **Binary Shear Transformation**:
    Apply the shear transformation to the `mask` array using bitwise operations [S3, unofficial]. The shear direction depends on the rotation direction [S1, unofficial]. For a left shear:
    *   Iterate $k$ from 0 to `depth/2 - 1`:
        *   Iterate $j$ from 0 to `height - 1`:
            *   Iterate $i$ from 0 to `width - 2`:
                *   `mask[k][j][i] = mask[k][j][i] & ~shift_x[k] | mask[k][j][i+1] & shift_x[k]` [S1, unofficial].
            *   `mask[k][j][width-1] &= ~shift_x[k]` [S1, unofficial].
    *   Iterate $k$ from `depth/2` to `depth - 1`:
        *   Iterate $j$ from 0 to `height - 1`:
            *   Iterate $i$ from `width - 1` down to 1:
                *   `mask[k][j][i] = mask[k][j][i] & ~shift_x[k] | mask[k][j][i-1] & shift_x[k]` [S1, unofficial].
            *   `mask[k][j][0] &= ~shift_x[k]` [S1, unofficial].
6.  **Ray Casting with Lookup Table**:
    Accelerate ray casting using the transformed mask and a lookup-table technique to find the first non-transparent cell along each ray [S3, unofficial].
    *   For each pixel, cast a ray through the volume [S1, unofficial].
    *   Use the binary mask to skip transparent regions [S3, unofficial]. The `Depth` routine finds the z-position of the next non-zero bit (opaque voxel) [S1, unofficial].
    *   If super cells are used, the `Depth` routine may return a lower bound, requiring rays to trace further to find non-transparent samples if the super cell is marked opaque but contains transparent voxels [S1, unofficial].
7.  **Rendering**:
    Render pixel-by-pixel [S1, unofficial]. Map each pixel location onto the intermediate image and bilinearly interpolate the color from the four closest pixel values [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_new_shift_x(trans_x, Z):
    """
    Computes the shift_x array based on incremental rotation.
    Assumes trans_x is updated externally for endpoints or passed as mutable.
    """
    # Update endpoints for rotation around y-axis (clockwise example)
    trans_x[0] -= 1.0
    trans_x[Z-1] += 1.0
    
    x0 = trans_x[0]
    x1 = trans_x[Z-1]
    
    shift_x = [0] * ((Z + 31) // 32)
    bit = 0x80000000
    l = Z - 1
    
    for z in range(Z):
        # Linear interpolation of x coordinate at plane z
        x = (x0 * (l - z) + x1 * z) / l
        
        # Check if the integer part of the new x differs from the old
        if int(x) != int(trans_x[z]):
            # Set the bit for this z
            shift_x[z // 32] |= (bit >> (z % 32))
        else:
            # Clear the bit for this z
            shift_x[z // 32] &= ~(bit >> (z % 32))
            
        trans_x[z] = x
        
    return shift_x

def shear_left(mask, shift_x, depth, height, width):
    """
    Performs a left shear on the binary mask volume.
    mask: list of lists of lists of ints [depth][height][width]
    shift_x: list of ints [depth]
    """
    for k in range(depth // 2):
        for j in range(height):
            for i in range(width - 1):
                mask[k][j][i] = (mask[k][j][i] & ~shift_x[k]) | (mask[k][j][i+1] & shift_x[k])
            mask[k][j][width - 1] &= ~shift_x[k]
            
    for k in range(depth // 2, depth):
        for j in range(height):
            for i in range(width - 1, 0, -1):
                mask[k][j][i] = (mask[k][j][i] & ~shift_x[k]) | (mask[k][j][i-1] & shift_x[k])
            mask[k][j][0] &= ~shift_x[k]

def render_volume(intermediate_image, pixel_coords):
    """
    Renders the final image by mapping pixels to the intermediate image
    and bilinearly interpolating colors.
    """
    rendered_image = []
    for u, v in pixel_coords:
        # Map pixel location (u, v) to intermediate image coordinates
        # Standard bilinear interpolation from four closest pixel values
        color = bilinear_interpolate(intermediate_image, u, v)
        rendered_image.append(color)
    return rendered_image

def bilinear_interpolate(image, u, v):
    # Standard bilinear interpolation implementation [G]
    u0, v0 = int(u), int(v)
    u1, v1 = u0 + 1, v0 + 1
    du, dv = u - u0, v - v0
    c00 = image[v0][u0]
    c10 = image[v0][u1]
    c01 = image[v1][u0]
    c11 = image[v1][u1]
    top = c00 * (1 - du) + c10 * du
    bottom = c01 * (1 - du) + c11 * du
    return top * (1 - dv) + bottom * dv
```

### Parameters
*   **Super Cell Size ($S$)**: Integer value (1, 2, 3, 4 tested in sources). Optimal size depends on volume resolution and the desired balance between shear time and rendering time [S1, unofficial].
*   **Rotation Angle**: Small difference angles are used to ensure no slice shifts by more than one voxel, enabling bitwise efficiency [S1, unofficial].

### Edge Cases and Pitfalls
*   **Boundary Conditions**: Bits can be shifted out of the integer array. The mask array must be extended by $Z/2$ rows filled with zeros along the x and y axes in both directions [S1, unofficial].
*   **Super Cell Precision**: Large super cell sizes cause the `Depth` routine to return only a lower bound, forcing rays to trace further to find non-transparent samples, which slows rendering [S1, unofficial].
*   **Low Opacity**: Low opacity transfer functions drastically increase rendering time because alpha-blending semi-transparent segments is computationally expensive after skipping empty regions [S1, unofficial].
*   **Transfer Function Flexibility**: The volume must be classified in advance to generate the binary volume. The opacity function cannot be modified flexibly during rendering without regenerating the mask [S1, unofficial].

## Subtopics

### [Rotation by Shearing](18552-rotation-by-shearing.md)
Rotation by shearing is a technique for rotating a point cloud by decomposing the rotation into a sequence of shear operations. It is described as an 'area-preserving discrete rotation' in 2D that does not introduce holes, but in 3D it requires chaining multiple shears. It sets itself apart from direct matrix multiplication by avoiding floating-point matrix inversion overhead and potentially allowing for a single sequential pass over an array, though it introduces specific rounding error artifacts.

## Operating characteristics
*   **Time Complexity**: The shear transformation is performed in $O(\text{depth} \times \text{height} \times \text{width})$ but with a very small constant factor due to bitwise operations on 32 voxels at once [S1, unofficial]. The rendering time depends on the density of opaque voxels and the super cell size [S1, unofficial].
*   **Memory Complexity**: Requires storage for the binary mask volume, which is $1/32$ the size of the original volume data (plus extension overhead) [S1, unofficial].
*   **Measured Performance**:
    *   On an SGI Indy workstation with a $128 \times 128 \times 113$ CT head:
        *   Cell size 1: 6.87 Hz (0.019s shear, 0.114s render) [S1, unofficial].
        *   Cell size 2: 8.64 Hz (0.005s shear, 0.107s render) [S1, unofficial].
    *   On an SGI Indy workstation with a $256 \times 256 \times 225$ CT head:
        *   Cell size 1: 1.21 Hz (0.160s shear, 0.590s render) [S1, unofficial].
        *   Cell size 2: 1.81 Hz (0.040s shear, 0.492s render) [S1, unofficial].
*   **Strengths**: Provides interactive frame rates without specialized hardware; precisely skips empty regions; suitable for hardware or parallel implementation [S1, S2, unofficial].
*   **Limitations**: Requires pre-classification of the volume; less effective for highly transparent volumes with low opacity transfer functions; super cell size introduces a trade-off between shear speed and rendering precision [S1, unofficial].
*   **When to Use**: Fast previewing of iso-surface rendering with interactive viewing directions; volumes with high-contrast boundaries (e.g., bone in CT scans) [S1, unofficial].
*   **When Not to Use**: Volumes requiring frequent, flexible changes to the transfer function; volumes with low opacity where alpha-blending dominates the cost [S1, unofficial].

## Background
The technique was developed by Balázs Csébfalvi and presented in 1999 [S3, unofficial]. It builds on the shear-warp factorization introduced by Lacroute in 1995 [S3, unofficial]. The method was implemented in C++ on an SGI Indy workstation and used as a fast previewer for iso-surface rendering [S1, unofficial]. It is similar to Cohen-Or and Fleishman's incremental alignment algorithm, which was used to reduce communication overhead in multi-processor architectures [S1, unofficial].

## Sources
[S1] Interactive Volume-Rendering Techniques for Medical Data Visualization, https://doi.org/10.2312/diss.20018138, fetched 2026-10-26 (unofficial)
[S2] Image-based volume rendering, https://openalex.org/W2514442513, fetched 2026-10-26 (unofficial)
[S3] The Perspective Shear-Warp Algorithm in a Virtual Environment., https://www.researchgate.net/publication/220943822_The_Perspective_Shear-Warp_Algorithm_in_a_Virtual_Environment, fetched 2026-10-29 (unofficial)
