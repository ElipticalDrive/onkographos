# Scanline and Geometric Primitives
## Overview
This family covers methods that convert continuous geometric primitives (polygons, lines, planes, implicit surfaces) into discrete volumetric datasets (voxels) for integration with existing volume data [S1, unofficial]. It differs from [Rasterization-based Voxelization](908-rasterization-based-voxelization.md) and [Mesh-to-Voxel Geometry Shader](2800-mesh-to-voxel-geometry-shader.md) by explicitly combining geometric contributions with volumetric data using volume rendering techniques to avoid aliasing artifacts [S1, unofficial]. Unlike 2D rasterization which draws directly to a screen, this process generates a database of discrete digitization rather than a final image [1895-3d-scan-conversion].

## Shared principles
The core mechanism shared by all methods in this family involves mapping 3D geometry to a 3D grid using the GPU's fixed-function rasterizer or programmable shaders [G].

1.  **Projection and Rasterization**: Geometric primitives (triangles) are transformed into clip space and rasterized onto a 2D viewport or a set of 2D slices [G]. The rasterizer determines which pixels (or voxels) are covered by the primitive [G].
2.  **Grid Mapping**: Fragment shader outputs (clip-space coordinates) are scaled and converted into integer grid indices $(i, j, k)$ [G]. This often involves mapping normalized device coordinates (NDC) to the voxel grid resolution [G].
3.  **Depth Handling**: Methods must handle the Z-axis (depth) correctly [G]. Some methods use conservative rasterization or explicit Z-axis intersection tests to ensure all voxels intersected by a triangle along the depth axis are marked, as standard rasterization may miss voxels behind the front-most surface [G].

## Subtopics

### [3D Scan-conversion](1895-3d-scan-conversion.md)
3D scan-conversion converts continuous geometric primitives (typically polygons) into a discrete volumetric dataset so they can be combined with existing volumetric data and rendered using standard volume rendering techniques. It differs from hybrid ray tracing by pre-computing the geometric contribution into the volume buffer, allowing the final rendering pass to treat geometry and volume data uniformly. Unlike 2D rasterization which draws directly to a screen, this process generates a database of discrete digitization rather than a final image. Choose this when integrating polygonal geometry into a scalar field volume for unified rendering.

### [Voxelization of Lines and Planes](2472-voxelization-of-lines-and-planes.md)
This method generates a discrete, topologically correct volumetric representation of 2D lines and 3D planes by defining a "slab" of voxels around the geometric primitive. It solves the problem of ensuring N-separability (preventing N-connected ray paths from penetrating the surface) and N-minimality (excluding unnecessary voxels) for planar primitives. It sets itself apart from standard scanline algorithms by using a distance criterion based on the surface normal and grid geometry to determine voxel inclusion, rather than simple midpoint tests or fixed-width fills. Choose this for topologically correct voxelization of planar primitives.

### [Distance-based Voxelization](3500-distance-based-voxelization.md)
Distance-based Voxelization directly maps geometric primitives (such as spheres, cylinders, or implicit surfaces) into a discrete volumetric grid without an intermediate polygon mesh conversion. It includes a voxel in the representation if the Euclidean distance from the voxel center to the geometric surface $S$ is smaller than a threshold $t$. Unlike sibling methods that rely on polygon conversion or ray-stabbing of polygonal boundaries, this approach operates in object space by directly evaluating distances to geometric primitives, prioritizing efficiency and accuracy. Choose this for implicit surfaces or regular primitives where analytical distance functions are available.

### [Floating-Point Optimal Scanline](10225-floating-point-optimal-scanline.md)
The Floating-Point Optimal Scanline method is a triangle-based voxelization algorithm that fills the interior of a triangle by performing 2D line voxelizations between sliced edges. It distinguishes itself from sibling methods like [3D Scan-conversion](1895-3d-scan-conversion.md) by using an "optimal" distance criterion to determine which scanline endpoints are necessary to guarantee complete coverage without gaps, based on the geometry of the voxel grid. Choose this for high-quality, gap-free voxelization of triangle meshes.

### [Scan-line Clipping Algorithm](10945-scan-line-clipping-algorithm.md)
The Scan-line Clipping Algorithm is a 3D generalization of the classic scan-line algorithm, designed for low-level processor implementation to determine which portions of a volumetric primitive (such as a room or figurine) are visible and should be written to the Compositing Frame Buffer (CFB). It solves the problem of priority-based occlusion culling during voxelization by processing a primitive scan-by-scan, ensuring that higher-priority existing data in the CFB is never overwritten. Unlike window-manager level algorithms that recursively subdivide space, this method explicitly identifies and writes only the visible segments, leaving invisible sections to be handled by the application. Choose this for priority-based occlusion culling in voxel-based environments.

### 3D Scan-Conversion for Geometric/Volumetric Mixing
- Bandlimit the object to the Nyquist frequency in all three dimensions [S1, unofficial].
- Sample the object in a manner that limits losses due to quantization [S1, unofficial].
- Use volume rendering's partial opacity capability to handle the resulting voxel representation and avoid aliasing artifacts common in binary voxel representations [S1, unofficial].

## Background
The concept of integrating geometric primitives with volumetric data was explored in the context of interactive visualization of 3D medical data [S1, unofficial]. The method suggests that polygons can be shaded, filtered, sampled, combined with volumetric data, and the composite dataset rendered using published techniques, producing images free from aliasing artifacts if polygons are sufficiently bandlimited prior to sampling [S1, unofficial].

## Sources
[S1] DTIC ADA208091: Interactive Visualization of 3D Medical Data, https://archive.org/details/DTIC_ADA208091, fetched 2026-10-26 (unofficial)
