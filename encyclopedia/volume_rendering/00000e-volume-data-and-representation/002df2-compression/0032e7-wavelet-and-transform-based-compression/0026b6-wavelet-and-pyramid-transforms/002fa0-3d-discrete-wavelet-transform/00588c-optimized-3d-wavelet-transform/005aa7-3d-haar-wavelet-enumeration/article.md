# 3D Haar Wavelet Enumeration

Also called: 3D Haar Wavelet Decomposition for Virtual Sculpture, 3D wavelet enumeration, Discrete multiresolution model based on 3D wavelets

## Overview
3D Haar Wavelet Enumeration is a multiresolution representation method that encodes 3D objects as a discrete set of voxels using 3D Haar wavelet decomposition to enable accelerated display and virtual sculpture operations [S1, unofficial]. It solves the problem of high processing and display times associated with uniform spatial enumerations by allowing the extraction of specific levels of detail (LOD) from a most detailed level down to coarser resolutions [S1, unofficial]. Unlike bounding box optimization methods (AABB/OBB) which are expensive in processing time for overlap reduction, this method prioritizes speed through uniform spatial enumeration or octree structures [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** A 3D discrete object defined by a uniform spatial enumeration (voxel grid). Each voxel contains a density value coded on one byte (0 for empty, 255 for full) [S1, unofficial]. The input sequence length $p$ in each dimension must be a power of two (e.g., $p=128=2^7$) [S1, unofficial].
*   **Output:** A hierarchical structure storing wavelet coefficients for each level of detail, allowing reconstruction of the object at any specified resolution [S1, unofficial].

**Data Structures**
The method uses a hierarchical structure proposed by Pinnamaneni [Pin02] (cited in [S1, unofficial]). For each transformation step, the data is split into two blocks:
1.  **Block 'L':** Contains low-resolution coefficients obtained by a low-pass filter [S1, unofficial].
2.  **Block 'H':** Contains detail coefficients obtained by a high-pass filter [S1, unofficial].

The final sequence of coefficients for a level consists of the low-resolution coefficients of the last level of detail and all accumulated detail coefficients [S1, unofficial]. The total size of the coefficient sequence equals the size of the original sequence [S1, unofficial].

**Formulas**
The 1D Haar Wavelet transform maps an input sequence $X^0$ to a low-resolution sequence $X^1$ and a detail sequence $Y^1$ using the following formulas for index $i$:

$$
X^1_i = \frac{X^0_{2i} + X^0_{2i+1}}{2}
$$

$$
Y^1_i = \frac{X^0_{2i} - X^0_{2i+1}}{2}
$$

Where:
*   $X^0_{2i}$ and $X^0_{2i+1}$ are adjacent elements in the input sequence [S1, unofficial].
*   $X^1_i$ is the low-resolution coefficient [S1, unofficial].
*   $Y^1_i$ is the detail coefficient [S1, unofficial].

The inverse transform reconstructs the original sequence:
$$
X^0_{2i} = X^1_i + Y^1_i
$$
$$
X^0_{2i+1} = X^1_i - Y^1_i
$$
[S1, unofficial]

**Algorithm Steps**
1.  **Define Object:** Represent the 3D object as a uniform spatial enumeration of voxels with byte-coded density values [S1, unofficial].
2.  **X-Direction Transform:** Apply the 1D Haar Wavelet transformation in the x-direction to the input data. This splits the data into low-resolution (L) and detail (H) blocks along the x-axis [S1, unofficial].
3.  **Y-Direction Transform:** Apply the 1D Haar Wavelet transformation in the y-direction to the result of the x-step [S1, unofficial].
4.  **Z-Direction Transform:** Apply the 1D Haar Wavelet transformation in the z-direction to the result of the y-step. This completes one level of 3D decomposition [S1, unofficial].
5.  **Recursive Decomposition:** Repeat steps 2-4 recursively on the low-resolution 'L' block to generate subsequent levels of detail [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def haar_1d_forward(data):
    """Performs one level of 1D Haar Wavelet decomposition."""
    n = len(data)
    low = [0.0] * (n // 2)
    high = [0.0] * (n // 2)
    for i in range(n // 2):
        low[i] = (data[2*i] + data[2*i+1]) / 2.0
        high[i] = (data[2*i] - data[2*i+1]) / 2.0
    return low, high

def decompose_3d_haar(grid, max_levels):
    """
    Performs 3D Haar Wavelet decomposition on a 3D voxel grid.
    grid: 3D list/array of shape (Dx, Dy, Dz). All dimensions must be powers of two.
    max_levels: Number of decomposition levels (typically log2(Dx)).
    Returns: List of dicts with 'level', 'L' (low block), and 'H' (detail block).
    """
    coefficients = []
    current = grid

    for level in range(max_levels):
        Dx, Dy, Dz = len(current), len(current[0]), len(current[0][0])
        
        # Step 1: Transform along X
        for y in range(Dy):
            for z in range(Dz):
                line = [current[x][y][z] for x in range(Dx)]
                low_x, high_x = haar_1d_forward(line)
                for i in range(Dx // 2):
                    current[i][y][z] = low_x[i]
                    current[Dx // 2 + i][y][z] = high_x[i]

        # Step 2: Transform along Y
        for x in range(Dx):
            for z in range(Dz):
                line = [current[x][y][z] for y in range(Dy)]
                low_y, high_y = haar_1d_forward(line)
                for i in range(Dy // 2):
                    current[x][i][z] = low_y[i]
                    current[x][Dy // 2 + i][z] = high_y[i]

        # Step 3: Transform along Z
        for x in range(Dx):
            for y in range(Dy):
                line = [current[x][y][z] for z in range(Dz)]
                low_z, high_z = haar_1d_forward(line)
                for i in range(Dz // 2):
                    current[x][y][i] = low_z[i]
                    current[x][y][Dz // 2 + i] = high_z[i]

        # Extract Low (L) and Detail (H) blocks for this level
        L = [[[current[x][y][z] for z in range(Dz // 2)] for y in range(Dy // 2)] for x in range(Dx // 2)]
        H = []
        for x in range(Dx):
            row = []
            for y in range(Dy):
                col = []
                for z in range(Dz):
                    if not (x < Dx//2 and y < Dy//2 and z < Dz//2):
                        col.append(current[x][y][z])
                row.append(col)
            H.append(row)

        coefficients.append({'level': level, 'L': L, 'H': H})

        # Prepare for next level: use the low-resolution block
        current = L

    return coefficients
```

**Parameters and Edge Cases**
*   **Resolution:** Typical example is $128 \times 128 \times 128$ voxels with 6 levels of detail (levels 0 to 5) [S1, unofficial].
*   **Voxel Intensity:** 0 for empty, 255 for full [S1, unofficial].
*   **Constraint:** The input sequence length in each dimension must be a power of two. If not, padding or truncation is required (not specified in sources, but implied by the power-of-two requirement) [G].
*   **Display:** The discrete object can be displayed using the marching cubes algorithm to provide a smooth surface, selecting the appropriate LOD based on distance and frame rate requirements [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Building and extracting times depend only on the number of voxels in the initial uniform spatial enumeration and the desired levels of detail, not on the kind of 3D object [S1, unofficial].
*   **Measured Performance:** Measured on a PC with AMD 3GHz, 1GB RAM, NVIDIA Geforce FX 5200 (128MB VRAM) [S1, unofficial].
    *   Building time (decomposition of $128^3$ voxels): 0.6975 s [S1, unofficial].
    *   Extracting times:
        *   Level 0 ($128^3$): 0.7529 s [S1, unofficial].
        *   Level 1 ($64^3$): 0.0627 s [S1, unofficial].
        *   Level 2 ($32^3$): 0.0019 s [S1, unofficial].
        *   Level 3 ($16^3$): 0.0002 s [S1, unofficial].
*   **Strengths:** Faster than AABB/OBB methods for modeling; suitable for virtual sculpture operations involving addition/subtraction of material; allows efficient LOD management [S1, unofficial].
*   **Limitations:** Relies on uniform spatial enumeration, which requires the input dimensions to be powers of two; non-power-of-two resolutions require padding or truncation [G]. The source mentions an improvement in section 2.3 to reduce times, but details are not provided in the notes [S1, unofficial].

## Background
*   **Origin:** The method was proposed in the context of "Discrete Tools for Virtual Sculpture" [S1, unofficial].
*   **History:** The method extends 1D Haar wavelet decomposition to 3D for multiresolution modeling [S1, unofficial]. It references earlier spatial structure work by Liu (1988) and Hubbard (1995) regarding octrees and spheres, but adapts uniform spatial enumeration for speed [S1, unofficial]. The hierarchical structure is based on Pinnamaneni [Pin02] [S1, unofficial].
*   **Usage:** Used for representing 3D objects to be sculpted, allowing easy handling of material addition/subtraction and accelerated display via LOD [S1, unofficial].

## Sources
[S1] Discrete Tools for Virtual Sculpture, https://www.scitepress.org/PublishedPapers/2006/13546/pdf/index.html, fetched 2026-10-27 (unofficial)
