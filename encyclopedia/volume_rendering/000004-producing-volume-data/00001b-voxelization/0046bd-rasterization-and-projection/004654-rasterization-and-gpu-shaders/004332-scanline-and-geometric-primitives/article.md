# Scanline and Geometric Primitives


## Overview
This family of methods converts continuous geometric primitives (polygons, lines, planes, implicit surfaces) into a discrete volumetric representation (voxels) suitable for volume rendering [S1, unofficial]. It focuses on mathematical scan-conversion, distance criteria, and priority-based clipping to ensure topological correctness and anti-aliasing in the voxel grid [S1, unofficial].

## Shared principles
All methods in this family map a conceptual or physical source into a discrete or analytic volumetric representation suitable for rendering [G]. The core mechanism involves:
1. **Domain Definition**: Establishing a spatial domain, typically a 3D grid with resolution $(N_x, N_y, N_z)$ and bounding box, or an infinite analytic space [G].
2. **Value Assignment**: Determining the value (density, distance, color) for each point in the domain based on the source method (geometric intersection, function evaluation, or physical state) [G].
3. **Storage/Access**: Either storing the result in a discrete array (voxelization, simulation) or providing an interface to compute it on-the-fly (procedural) [G].

## Subtopics

### [3D Scan-conversion](1895-3d-scan-conversion.md)
Converts continuous geometric primitives (typically polygons) into a discrete volumetric dataset so they can be combined with existing volumetric data and rendered using standard volume rendering techniques. It differs from hybrid ray tracing by pre-computing the geometric contribution into the volume buffer, allowing the final rendering pass to treat geometry and volume data uniformly. Unlike 2D rasterization which draws directly to a screen, this process generates a database of discrete digitization rather than a final image. Choose this when integrating polygonal models into existing volumetric datasets with consistent lighting and opacity handling.

### [Voxelization of Lines and Planes](2472-voxelization-of-lines-and-planes.md)
Generates a discrete, topologically correct volumetric representation of 2D lines and 3D planes by defining a "slab" of voxels around the geometric primitive. It solves the problem of ensuring N-separability (preventing N-connected ray paths from penetrating the surface) and N-minimality (excluding unnecessary voxels) for planar primitives. It sets itself apart from standard scanline algorithms by using a distance criterion based on the surface normal and grid geometry to determine voxel inclusion, rather than simple midpoint tests or fixed-width fills. Choose this for thin structures or planar surfaces where topological correctness (no holes) is critical.

### [Distance-based Voxelization](3500-distance-based-voxelization.md)
Directly maps geometric primitives (such as spheres, cylinders, or implicit surfaces) into a discrete volumetric grid without an intermediate polygon mesh conversion. It includes a voxel in the representation if the Euclidean distance from the voxel center to the geometric surface $S$ is smaller than a threshold $t$. Unlike sibling methods that rely on geometric scan-conversion or ray-stabbing of polygonal boundaries, this approach operates in object space by evaluating distance fields, ensuring topological correctness and smoothness for regular shapes. Choose this for implicit surfaces or primitive shapes where analytical distance functions are available.

### [Floating-Point Optimal Scanline](10225-floating-point-optimal-scanline.md)
A triangle-based voxelization algorithm that fills the interior of a triangle by performing 2D line voxelizations between sliced edges. It distinguishes itself from sibling methods like [3D Scan-conversion](1895-3d-scan-conversion.md) by using an "optimal" distance criterion to determine which scanline endpoints are necessary to guarantee complete coverage without gaps, based on the geometry of the voxel grid. Choose this for high-performance polygonal voxelization where minimizing the number of voxels while maintaining connectivity is required.

### [Scan-line Clipping Algorithm](10945-scan-line-clipping-algorithm.md)
A 3D generalization of the classic scan-line algorithm, designed for low-level processor implementation to determine which portions of a volumetric primitive (such as a room or figurine) are visible and should be written to the Compositing Frame Buffer (CFB). It solves the problem of priority-based occlusion culling during voxelization by processing a primitive scan-by-scan, ensuring that higher-priority existing data in the CFB is never overwritten. Unlike window-manager level algorithms that recursively subdivide space, this method explicitly identifies and writes only the visible segments, leaving invisible sections to be handled by the application. Choose this for hierarchical scene representation with strict priority-based occlusion culling.

### 3D Scan-Conversion for Geometric/Volumetric Mixing
A variant of 3D scan-conversion specifically addressing the integration of geometry and volume data to avoid aliasing [S1, unofficial]. It bandlimits the object to the Nyquist frequency in all three dimensions [S1, unofficial], samples the object in a manner that limits losses due to quantization [S1, unofficial], and uses volume rendering's partial opacity capability to handle the resulting voxel representation and avoid aliasing artifacts common in binary voxel representations [S1, unofficial].

## Background
Kaufman (1986, 1987a) demonstrated that binary voxel representations of polyhedra and parametric surfaces resulted in aliasing artifacts [S1, unofficial]. To mitigate this, the object must be bandlimited to the Nyquist frequency in all three dimensions, then sampled to limit quantization losses [S1, unofficial]. The ability of volume rendering to represent partial opacity makes it suitable for this task, allowing polygons to be shaded, filtered, sampled, and combined with volumetric data before rendering [S1, unofficial]. This approach produces images free from aliasing artifacts without requiring supersampling or special care in the vicinity of sampled geometry [S1, unofficial].

## Sources
[S1] DTIC ADA208091: Interactive Visualization of 3D Medical Data, https://archive.org/details/DTIC_ADA208091, fetched 2026-10-26 (unofficial)
