# Distributed Convolution with Data Overlap

Also called: Neighbour-based filtering on Transputer network, Slice-based 3D convolution

## Overview
Distributed Convolution with Data Overlap is a method for performing local spatial filtering (convolution) on 3D voxel datasets partitioned across multiple processors in a distributed memory architecture [S1, unofficial]. It solves the problem of computing voxel intensities that depend on neighboring voxels when those neighbors reside on different processing nodes [S1, unofficial]. Unlike methods that rely on frequent inter-processor communication (data swapping), this approach minimizes network traffic by maintaining redundant copies of boundary data (overlap) on each node [S1, unofficial]. It is specifically designed for slice-based data-space parallel distribution, leveraging the typically lower axial correlation in medical imaging to often restrict operations to 2D within slices [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D voxel dataset distributed across processors, where each processor performs image processing on its local data [S1, unofficial]. A convolution kernel $h$.
*   **Output:** A processed 3D voxel dataset where each voxel intensity is updated based on the convolution result [S1, unofficial].

**Data Structures:**
*   **Local Volume:** A 3D array of voxel intensities $f(x,y,z)$ held by each processor [S1, unofficial].
*   **Overlap Buffer:** Additional memory allocated at the boundaries of the local slice subset to store copies of adjacent slices from neighboring processors [S1, unofficial]. The size depends on the dimensions of the convolution matrix $h$ and the slice size [S1, unofficial].
*   **Kernel:** A 3D matrix $h(p,q,r)$ (or 2D $h(p,q)$ if restricted to slice-local operations) [S1, unofficial].

**Steps:**
1.  **Data Distribution:** The 3D volume is partitioned into contiguous 2D slices, and each Transputer performs image processing on its local data [S1, unofficial].
2.  **Overlap Initialization:** To handle neighbor values located on different nodes, each processor allocates extra memory to store overlapping data from adjacent slices [S1, unofficial].
3.  **Convolution Computation:** For each voxel $f(x,y,z)$ in the local domain:
    *   If the kernel is 3D ($3 \times 3 \times 3$), access neighbors in adjacent slices using the overlap data [S1, unofficial].
    *   If the kernel is 2D ($3 \times 3$), access only neighbors within the same slice, which is often sufficient due to low axial correlation in many scanners [S1, unofficial].
    *   Compute the weighted sum using the formula below [S1, unofficial].
4.  **Boundary Handling:** For voxels at the image boundaries that lack neighbors, assign zero values to non-existing neighbors or wrap around to the opposite side of the image [S1, unofficial].
5.  **Result Aggregation:** The processed local slices are combined to form the final volume [S1, unofficial].

**Formula:**
The new intensity $g$ at position $(x,y)$ (or $(x,y,z)$ for 3D) is computed as:
$$ g(x,y) = \sum_{p} \sum_{q} h(p,q) \cdot f(x+p,y+q) $$
Where:
*   $g(x,y)$ is the new intensity [S1, unofficial].
*   $h(p,q)$ is the convolution kernel weight at offset $(p,q)$ [S1, unofficial].
*   $f(x+p,y+q)$ is the original intensity at the neighbor position [S1, unofficial].
*   $(p,q)$ are the kernel offsets. For a 3D extension, a third dimension $r$ is added to the sums and indices [S1, unofficial].

**Parameters:**
*   **Kernel Size:** Typically $3 \times 3$ for 2D operations within a slice [S1, unofficial]. Extends to $3 \times 3 \times 3$ for full 3D operations [S1, unofficial].
*   **Overlap Size:** Determined by the kernel dimensions and the slice size [S1, unofficial].

**Pitfalls:**
*   **Boundary Artifacts:** Voxels at the image boundaries lack neighbors [S1, unofficial]. Improper handling causes edge artifacts; use zero-padding or wrapping [S1, unofficial].
*   **Memory Usage:** The overlap requires additional memory proportional to the kernel size and slice dimensions [S1, unofficial].
*   **Axial Correlation Assumption:** Using 2D kernels assumes low correlation between adjacent slices, which matches the typical lower axial resolution of scanners [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def distributed_convolution(local_slices, overlap_slices, kernel, is_3d=False):
    """
    Performs convolution on local slices with overlap data.
    Args:
        local_slices: 3D list (z, y, x) of voxel intensities for this node.
        overlap_slices: Dictionary with keys 'prev' and 'next' containing 2D lists (y, x) for adjacent slices.
        kernel: 2D or 3D list representing the convolution kernel h.
        is_3d: Boolean flag indicating if 3D kernel (3x3x3) is used.
    Returns:
        processed_slices: 3D list of convolution results.
    """
    if is_3d:
        k_z, k_y, k_x = len(kernel), len(kernel[0]), len(kernel[0][0])
        half_z, half_y, half_x = k_z // 2, k_y // 2, k_x // 2
    else:
        k_y, k_x = len(kernel), len(kernel[0])
        half_z, half_y, half_x = 0, k_y // 2, k_x // 2

    z_max, y_max, x_max = len(local_slices), len(local_slices[0]), len(local_slices[0][0])
    processed_slices = [[[0.0] * x_max for _ in range(y_max)] for _ in range(z_max)]

    for z in range(z_max):
        for y in range(y_max):
            for x in range(x_max):
                sum_val = 0.0
                for dz in range(-half_z, half_z + 1):
                    for dy in range(-half_y, half_y + 1):
                        for dx in range(-half_x, half_x + 1):
                            current_z = z + dz
                            current_y = y + dy
                            current_x = x + dx

                            val = 0.0
                            if 0 <= current_y < y_max and 0 <= current_x < x_max:
                                if 0 <= current_z < z_max:
                                    val = local_slices[current_z][current_y][current_x]
                                elif current_z < 0 and 'prev' in overlap_slices:
                                    val = overlap_slices['prev'][current_y][current_x]
                                elif current_z >= z_max and 'next' in overlap_slices:
                                    val = overlap_slices['next'][current_y][current_x]
                            # Boundary condition: zero-padding for out-of-bounds neighbors [S1, unofficial]

                            if is_3d:
                                sum_val += kernel[dz + half_z][dy + half_y][dx + half_x] * val
                            else:
                                sum_val += kernel[dy + half_y][dx + half_x] * val
                processed_slices[z][y][x] = sum_val

    return processed_slices
```

## Subtopics

### Laplace Filter
A local 3D filter that detects high spatial frequencies along the X, Y, and Z axes [S1, unofficial]. It computes three orthogonal 2D Laplace convolutions (typically on XY, XZ, and YZ planes) and assigns the maximum value among the three results to the center voxel [S1, unofficial]. This is chosen when edge detection or high-frequency feature extraction is required in 3D space [S1, unofficial].

### Minimum and Maximum Filters
Local 3D filters used for automatic thresholding to eliminate illumination variations [S1, unofficial]. They compute the local minimum and maximum values over the neighborhood [S1, unofficial]. These values establish a dynamic threshold that normalizes illumination effects before further processing [S1, unofficial]. They are chosen when adaptive thresholding is needed to handle non-uniform lighting or intensity variations in the volume [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** Not given in the sources.
*   **Strengths:** Reduces communication overhead compared to data-swapping methods by minimizing inter-processor traffic [S1, unofficial]. Suitable for systems with limited network bandwidth [S1, unofficial]. Leverages low axial correlation to simplify computation to 2D in many cases [S1, unofficial].
*   **Limitations:** Increased memory usage due to overlap [S1, unofficial]. Potential accuracy loss if 2D approximation is used on data with high axial correlation [S1, unofficial]. Boundary artifacts if not handled correctly [S1, unofficial].
*   **When to Use:** When processing large 3D volumes on distributed memory systems (e.g., Transputer networks) where communication is expensive and axial resolution is lower than in-plane resolution [S1, unofficial].
*   **When Not to Use:** When high axial correlation exists and 3D convolution is strictly required without overlap overhead; when memory is extremely constrained [S1, unofficial].

## Background
The method was developed for voxel data processing on Transputer networks, a parallel computing architecture popular in the late 1980s and early 1990s [S1, unofficial]. It was described in the report "Voxel Data Processing on a Transputer Network" (DTIC ADA245410) [S1, unofficial]. The approach was motivated by the need to perform image processing operations (such as mean, Laplace, Sobel, Roberts, and median filters) on 3D datasets distributed across multiple processors [S1, unofficial]. The choice of slice-based distribution was influenced by the typical characteristics of medical scanners, which often have higher resolution in the x,y plane than along the z-axis, allowing for effective 2D approximations within slices [S1, unofficial].

## Sources
[S1] DTIC ADA245410: Voxel Data Processing on a Transputer Network, https://archive.org/details/DTIC_ADA245410, fetched 2026-10-26 (unofficial)
