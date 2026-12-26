# Nearest Neighbor Sampling

Also called: Nearest Neighbour Interpolation, Nearest Neighbour Sampling, Vizinho mais próximo, Zero-Order Interpolation, Zero-order hold

## Overview
Nearest Neighbor Sampling is a volume rendering interpolation technique that assigns the value of the single grid sample closest to the ray's current position, effectively performing a selection rather than a weighted sum [S1, S6, unofficial][S8, book]. It solves the problem of estimating the continuous scalar field $V(\mathbf{p})$ at arbitrary query points $\mathbf{p}$ along a ray by approximating the field as a piecewise constant function defined by voxel regions [S4, unofficial][S5]. Unlike linear or kernel-based methods that blend multiple samples, this method produces discontinuous, piecewise constant results, distinguishing it from its siblings like [Linear Interpolation](14935-linear-interpolation.md) and [Kernel-based Resampling](16228-kernel-based-resampling.md) by prioritizing computational speed over visual smoothness [S1, unofficial][S5].

## How it works
**Inputs and Outputs**
*   **Input**: A 3D volume dataset $V$ defined on a regular grid with dimensions $D_x \times D_y \times D_z$, where each voxel $V(i, j, k)$ holds a scalar value [S4, unofficial]. A query position $\mathbf{p} = (x, y, z)$ in the volume's local coordinate system [G].
*   **Output**: The interpolated scalar value $f(x, y, z)$ at the query position [S8, book].

**Data Structures**
The volume is stored as a 3D array or texture [G]. In CPU implementations, the grid is a contiguous block of memory indexed by integer coordinates $(i, j, k)$ [S4, unofficial].

**Steps**
1.  **Coordinate Transformation**: Map the ray's world-space or camera-space position to the volume's local coordinate system. Let the resulting coordinates be $(x, y, z)$ [G].
2.  **Rounding**: Compute the integer coordinates of the closest voxel center by rounding each component of $(x, y, z)$ to the nearest integer. This defines the region of constant value surrounding the sample, known as a voxel [S4, unofficial][S8, book].
    $$ i = \text{round}(x) $$
    $$ j = \text{round}(y) $$
    $$ k = \text{round}(z) $$
3.  **Clamping**: Clamp the integer indices $(i, j, k)$ to the valid bounds of the volume grid $[0, D_x-1] \times [0, D_y-1] \times [0, D_z-1]$ to prevent out-of-bounds memory access [G].
4.  **Lookup**: Retrieve the value $V(i, j, k)$ from the volume data structure [S2, unofficial].

**Formula**
The interpolation function $f(x, y, z)$ is defined as:
$$ f(x, y, z) = V(\text{round}(x), \text{round}(y), \text{round}(z)) $$
where $\text{round}(\cdot)$ rounds to the nearest integer [S8, book]. This is equivalent to applying a box filter kernel [S8, book].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def nearest_neighbor_sample(volume_data, x, y, z, Dx, Dy, Dz):
    """
    Samples the volume at position (x, y, z) using nearest neighbor interpolation.
    
    Args:
        volume_data: 3D array of shape (Dx, Dy, Dz) holding scalar values.
        x, y, z: Query coordinates in the volume's local space.
        Dx, Dy, Dz: Dimensions of the volume grid.
        
    Returns:
        The scalar value at the nearest voxel.
    """
    # Step 2: Round to nearest integer
    ix = round(x)
    iy = round(y)
    iz = round(z)
    
    # Step 3: Clamp to valid bounds [0, D-1]
    ix = max(0, min(ix, Dx - 1))
    iy = max(0, min(iy, Dy - 1))
    iz = max(0, min(iz, Dz - 1))
    
    # Step 4: Lookup value
    return volume_data[ix, iy, iz]
```

**Edge Cases and Pitfalls**
*   **Precision**: Floating-point rounding errors near half-integer boundaries (e.g., 0.5, 1.5) can cause discontinuous jumps in value [G].
*   **Boundaries**: Queries outside the volume bounds must be handled via clamping or boundary conditions (e.g., returning a default value) to avoid memory access violations [G].
*   **Degenerate Input**: If the volume is empty or has zero dimensions, the method is undefined [G].

## Subtopics

### Nearest Neighbor Approximation
A variant used in height field ray tracing where one of the four sample values in a cell is chosen as the intersection point, equivalent to nearest neighbor. An intersection is considered to have occurred if the axis-aligned voxel plane is intersected by the ray [S9].

## Operating characteristics
*   **Time Complexity**: $O(1)$ per sample [G]. It requires only rounding and a single memory lookup, making it faster than blending methods [S1, unofficial][S5].
*   **Memory Complexity**: $O(1)$ auxiliary space [G]. No additional buffers for weights or neighbors are required [G].
*   **Measured Performance**: Produces lower quality images compared to trilinear interpolation but requires less execution time [S1, unofficial]. In training scenarios for neural representations, nearest neighbor sampling results in worse performance compared to trilinear [S3]. It excels in speed for real-time applications [S5].
*   **Strengths**: Extreme computational efficiency; suitable for real-time applications where visual artifacts from abrupt changes are acceptable [S5].
*   **Limitations**: Produces low image quality with jagged edges and unpleasant staircasing (aliasing) [S8, book]. It lacks $C^0$ smoothness, leading to a "blobby" structure during magnification [S5][S7, unofficial]. It has the highest interpolation error (measured by mean squared error) in medical imaging upsampling evaluations [S5].
*   **When to use**: Real-time visualization, initial previews, or when the volume resolution is sufficiently high that artifacts are acceptable [S5].
*   **When not to use**: High-quality offline rendering, medical diagnosis requiring smooth transitions, or when magnifying low-resolution volumes [S5][S8, book].

## Background
Nearest Neighbor Sampling is the simplest interpolation function, also known as zero-order interpolation or zero-order hold [S4, unofficial][S8, book]. It has been a fundamental technique in volume rendering since its early days, often cited as the baseline for comparison against higher-order methods like trilinear interpolation [S1, unofficial][S8, book].

## Sources
[S1] A volume exploration approach based on clustering and dimensional reduction to support the definition of multidimensional transfer functions, http://hdl.handle.net/11449/153618, fetched 2026-10-26 (unofficial)
[S2] CSE-333-Computer-Graphics-2020/VolumeRayCasting, https://github.com/CSE-333-Computer-Graphics-2020/VolumeRayCasting, fetched 2026-10-26 (unofficial)
[S3] Interactive Volume Visualization via Multi-Resolution Hash Encoding ..., https://arxiv.org/abs/2207.11620, fetched 2026-10-26
[S4] Volume Rendering, https://www.cs.unh.edu/~cs880/visualization/Celebi-Volume%20Rendering.pdf, fetched 2026-10-26 (unofficial)
[S5] trilinear interpolation, https://grokipedia.com/page/Trilinear_interpolation, fetched 2026-10-26
[S6] Volume Visualization and Volume Rendering Techniques, https://www.cs.unh.edu/~cs880/visualization/Meissner-VolRenderingEGTutorial-rdb.pdf, fetched 2026-10-27 (unofficial)
[S7] Volume visualization and volume rendering techniques, https://vcg.seas.harvard.edu/publications/20000101-volume-visualization-and-volume-rendering-techniques/paper, fetched 2026-10-27 (unofficial)
[S8] PDF Volume Visualization and Volume Graphics, https://www3.cs.stonybrook.edu/~mueller/teaching/cse332/volvisChapter.pdf, fetched 2026-10-28 (book)
[S9] Accelerating the ray tracing of height fields, https://doi.org/10.1145/988834.988878, fetched 2026-10-30
