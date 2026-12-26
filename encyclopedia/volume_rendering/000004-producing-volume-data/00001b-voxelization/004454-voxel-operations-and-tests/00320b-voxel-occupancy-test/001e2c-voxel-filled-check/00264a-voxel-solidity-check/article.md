# Voxel Solidity Check


## Overview
Voxel Solidity Check is a post-sampling validation step that verifies whether a sampled voxel actually contributes to the volume's opacity [S1, unofficial]. It is used to reduce banding and rendering artifacts in raycasting pipelines [S1, unofficial].

## How it works
### Inputs and Outputs
*   **Input:** A voxel grid (8-bit or 16-bit raw volumetric data) and a sampling position within a voxel [S1, unofficial].
*   **Output:** A boolean flag or weighted value indicating if the voxel is solid enough to contribute to the render [S1, unofficial].

### Data Structures
The input is stored as raw volumetric data supporting 8-bit or 16-bit depth [S1, unofficial]. The layout is a 3D array or texture indexed by $(x, y, z)$ coordinates [S1, unofficial].

### Steps
1.  **Sample Voxel Value:** Retrieve the density or occupancy value at the current voxel coordinate $(x, y, z)$ [S1, unofficial].
2.  **Validate Contribution:** Compare the sampled value against a threshold to determine if the voxel contains significant material [S1, unofficial].
3.  **Proceed or Skip:** If the voxel is solid, proceed with raycasting or compositing; otherwise, skip or treat as transparent [S1, unofficial].

### Formulas
No explicit mathematical formula is provided in the sources for the threshold comparison itself [S1, unofficial]. The validation can be conceptually represented as:
$$
\text{Solid} = \begin{cases} 
\text{true} & \text{if } V(x,y,z) > T \\
\text{false} & \text{otherwise}
\end{cases}
$$
Where $V(x,y,z)$ is the voxel value and $T$ is the threshold [S1, unofficial].

### Parameters
*   **Threshold ($T$):** Not given in the sources.
*   **Bit Depth:** 8-bit or 16-bit [S1, unofficial].

### Edge Cases and Pitfalls
*   **Banding:** The primary pitfall this method addresses is banding artifacts [S1, unofficial].
*   **Precision:** Using 16-bit data helps preserve subtle density variations that might be lost in 8-bit formats, reducing artifacts [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def voxel_solidity_check(voxel_grid, x, y, z, threshold):
    """Checks if a voxel at (x, y, z) is solid enough to contribute to rendering.
    
    Args:
        voxel_grid: 3D array of voxel values (8-bit or 16-bit).
        x, y, z: Coordinates of the voxel to check.
        threshold: Minimum value for the voxel to be considered solid.
        
    Returns:
        bool: True if the voxel is solid, False otherwise.
    """
    # Bounds checking should be performed in the calling context [G]
    value = voxel_grid[x][y][z]
    if value > threshold:
        return True
    return False
```

## Subtopics

### Volume Fraction
Volume Fraction is a voxel occupancy determination method where a cell is considered solid if the majority (or a specific cutoff value) of its volume is filled by the object [S2, unofficial]. This method requires calculating the volume of the intersection between the cube and the parametric surface to determine the fill ratio [S2, unofficial]. Alternatively, it can be approximated by choosing a representative or random set of points inside the cube, testing if they are inside the parametric object, and declaring the voxel occupied if a cutoff percentage of points are inside [S2, unofficial]. Binary Marching Cubes is described as a version of this method that specifically chooses the 8 corners of the cube as its test points and includes anti-aliasing [S2, unofficial]. Fractional occupancy varieties can use intermediate cases linked to other cutoff values as an anti-aliasing technique [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Depends on the storage format of the voxel grid (8-bit or 16-bit per voxel) [S1, unofficial].
*   **Strengths:** Effectively reduces banding and rendering artifacts [S1, unofficial].
*   **Limitations:** Not given in the sources.
*   **When to use:** When rendering volumetric data that exhibits banding artifacts or when using raycasting on discrete voxel grids [S1, unofficial].
*   **When not to use:** Not given in the sources.

## Background
The term "Voxel Solidity Check" appears in the context of a C++/OpenGL volume rendering project that loads 8 and 16-bit raw volumetric data and displays it using raycasting [S1, unofficial]. The project lists "voxel's solidity check" as a feature to reduce banding/artifacts, alongside ray jitter, gradient computation, and smoothing [S1, unofficial]. The concept of using volume fraction or point occupancy for voxelization, which underpins the solidity check, was discussed in the context of rasterizing parametric solids in Minecraft voxel space [S2, unofficial].

## Sources
[S1] VolumeRendering, https://github.com/jose-villegas/VolumeRendering, fetched 2026-10-27 (unofficial)
[S2] Rasterizing parametric solids in Minecraft voxel space, https://gamedev.stackexchange.com/questions/72122/rasterizing-parametric-solids-in-minecraft-voxel-space, fetched 2026-10-27 (unofficial)
