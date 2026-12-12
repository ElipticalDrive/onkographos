# Voxel Representation

Also called: Sparse Light Probes Grid, Voxel Approach, Voxel Grid Representation

## Overview
Builds on [Explicit Voxel/Grid Representations](12527-explicit-voxel-grid-representations.md) [G]. Voxel representation models a 3D scene as a discrete grid of unit cubes (voxels), where each voxel stores parameters such as occupancy, color, or distance [S1][S3, unofficial]. It solves the problem of variable density distribution and high memory requirements associated with mesh vertices by providing a uniform, approximate spatial representation controlled by grid resolution [S1]. Unlike the cell approach, which assumes values vary between grid points via interpolation, the voxel approach assigns the grid point's value to the entire surrounding area, ensuring that generated images are verified by known data values rather than estimated ones [S2, unofficial]. It differs from its siblings [Explicit Radiance Fields](806-explicit-radiance-fields.md), [Hierarchical Grid Optimization](1414-hierarchical-grid-optimization.md), [Direct Voxel Grid Optimization](4694-direct-voxel-grid-optimization.md), [Canonical Radiance Field with Voxel Grid](8920-canonical-radiance-field-with-voxel-grid.md), [Forward Flow for Novel View Synthesis of Dynamic Scenes](13903-forward-flow-for-novel-view-synthesis-of-dynamic-scenes.md), and [DeepVoxels](16577-deepvoxels.md) by using flat or structured discrete grids to store scene parameters directly, bypassing large implicit neural networks [G].

## Shared principles
The voxel representation defines space using a 3D grid where each voxel is a rectangular cuboid with six faces, twelve edges, and eight corners [S2, unofficial]. The fundamental principle is that the area surrounding a grid point has the same value as the grid point itself [S2, unofficial]. This means no assumptions are made about data behavior between grid points; only known data values are used for image generation [S2, unofficial].

A voxel is parametrized as an N-dimensional vector containing information about the volume occupied in 3D space [S3, unofficial]. Common parameters stored include:
*   **Occupancy/Transparency:** Binary values or non-binary transparency probabilities $P_o \in [p_{\min}, p_{\max}]$ [S3, unofficial].
*   **Distance:** The shortest distance from the voxel center to the object's surface, potentially signed (SDF) or truncated (TSDF) [S3, unofficial].
*   **Appearance:** Diffuse color components ($k_{d}r_p, k_{d}g_p, k_{d}b_p$) and emission color components ($er_p, eg_p, eb_p$) [S1].
*   **Position:** The spatial coordinates $(x_p, y_p, z_p)$ of the voxel [S1].
*   **Identifier:** A Hash ID for spatial indexing [S1].

The gradient issue caused by the displacement of shape primitives (discontinuity) does not occur when rendering voxels because voxel positions are fixed in 3D space [S3, unofficial].

## Subtopics

### [Voxel Occupancy Model](19978-voxel-occupancy-model.md)
represents 3D space by assigning each voxel a discrete material type and a continuous occupancy value. It differs from SDFs by avoiding complex distance clamping and from Hermite data by offering a simpler API. It is chosen for low-end platforms with constrained memory.

## Background
The voxel approach was established as a distinct method from the cell approach in volume visualization literature [S2, unofficial]. The cell approach assumes values vary between grid points using interpolation (e.g., trilinear), resulting in smoother but unverifiable images [S2, unofficial]. The voxel approach, by contrast, uses only known data values, resulting in images that may appear less smooth but are verified by the data [S2, unofficial].

In the context of radiance field reconstruction, voxels are used to approximate the scene's spatial distribution, offering an alternative to mesh vertices which have variable density and high memory costs [S1]. The position correlation in a voxel grid can be encoded using a Hash ID, calculated based on the voxel's position $p$, the grid transform $T$, and the voxel size $\Delta h$ [S1]. The Hash ID formula is:
$$ \text{Hashid} = \left\lfloor \frac{p_x - T_x}{\Delta h_x} \right\rfloor + \left\lfloor \frac{p_y - T_y}{\Delta h_y} \right\rfloor \cdot N_x + \left\lfloor \frac{p_z - T_z}{\Delta h_z} \right\rfloor \cdot N_y \cdot N_z $$
where $N$ is the resolution of the grid axis and $T$ is the grid's outside bound's minimum position [S1].

## Sources
[S1] Reconstruction of radiance field with neural network for real-time rendering, https://doi.org/10.54254/2755-2721/6/20230949, fetched 2026-10-26
[S2] Volume Rendering, https://www.cs.unh.edu/~cs880/visualization/Celebi-Volume%20Rendering.pdf, fetched 2026-10-26 (unofficial)
[S3] Differentiable Rendering: A Survey, https://doi.org/10.48550/arxiv.2006.12057, fetched 2026-10-26 (unofficial)
