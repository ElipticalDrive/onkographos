# Polygon-based scan conversion
## Overview
Polygon-based scan conversion is a family of object-order rendering techniques that decompose volumetric cells into bounding polygons and render them using generalized software scan-line algorithms [S1, unofficial]. It solves the problem of rendering irregular, multi-grid, or decimated volumes by treating semi-transparent regions as spaces between polygons rather than projecting cells into ray segments [S1, unofficial]. It differs from [Cell projection](26-cell-projection.md) by avoiding cell projection and re-gridding, instead relying on direct polygon rasterization to handle arbitrary cell types and overlapping grids [S1, unofficial].

## Shared principles
The polygon-based scan conversion family shares the following mechanism, terms, and math:

1.  **Polygon Decomposition:** Any volumetric cell type (hexahedra, tetrahedra, or hybrid/multi-sided cells resulting from decimation) is decomposed into a set of bounding planar polygons [S1, unofficial]. This allows the renderer to be independent of the underlying grid topology [S1, unofficial].
2.  **Scan-Line Rasterization:** The rendering algorithm generalizes traditional polygon scan-line methods to handle semi-transparency [S1, unofficial]. It renders both opaque surfaces and the semi-transparent regions of space between polygons [S1, unofficial].
3.  **Culling:** Polygons are culled if they do not lie within the viewing frustum or if their projected size is smaller than one pixel [S1, unofficial]. Backface culling is performed by computing the dot product of the polygon normal and the view vector; polygons facing away are discarded [S2, unofficial].
4.  **Projection:** Vertices are projected from 3D world/camera space to 2D screen coordinates [S2, unofficial].
5.  **Rendering Time:** The computational cost is determined by the number of polygons remaining after culling [S1, unofficial].

## Subtopics

### [3D Cube Projection and Rasterization](6678-3d-cube-projection-and-rasterization.md)
A software rendering technique that transforms the vertices of a 3D voxel cube into 2D screen coordinates using perspective projection and rasterizes visible faces as filled polygons. It differs from hardware rasterization by performing all transformation and projection in software, and from [2D Raycasting with Z-Buffering](8233-2d-raycasting-with-z-buffering.md) by explicitly drawing polygonal faces rather than casting rays per pixel. It is chosen when a simple, software-only implementation for cube-based data is required. See [3D Cube Projection and Rasterization](6678-3d-cube-projection-and-rasterization.md).

### [Incoherent Projection](7541-incoherent-projection.md)
A cell-by-cell rasterization method for rendering general convex hexahedra that avoids case analysis by determining the 2D projection topology of each cell individually in screen space. It differs from coherent projection, which assumes a uniform topology for all cells in a rectilinear grid, by handling the high number of nondegenerate and degenerate projection topologies inherent in irregular hexahedral grids. It builds on [Polygon-based scan conversion](21074-polygon-based-scan-conversion.md) by applying a sweep-line algorithm to decompose each hexahedron's projection into a planar arrangement of polygons, correctly handling intersection vertices where edge projections cross. See [Incoherent Projection](7541-incoherent-projection.md).

### [3D Scan Conversion Variants for Unstructured Grids](24033-3d-scan-conversion-variants-for-unstructured-grids.md)
Computes cell contributions for unstructured grids by projecting cells and integrating color and opacity between front and back faces. It differs from its siblings, [3D Cube Projection and Rasterization](6678-3d-cube-projection-and-rasterization.md) and [Incoherent Projection](7541-incoherent-projection.md), by leveraging standard polygon rasterization hardware for compositing rather than voxelization or incoherent ray casting. See [3D Scan Conversion Variants for Unstructured Grids](24033-3d-scan-conversion-variants-for-unstructured-grids.md).

### Polygon-Based Volume Rendering
A direct volume rendering system based on generalized software scan conversion of polygons rather than ray-casting, projection, or splatting of cells [S1, unofficial].
- **Definition:** Decomposes any cell type into a set of bounding polygons to render semi-transparent regions of space between polygons as well as opaque surfaces [S1, unofficial].
- **Steps:**
    1. Decompose any cell type into a set of bounding polygons [S1, unofficial].
    2. Render semi-transparent regions of space between polygons, as well as opaque surfaces, using a scan conversion algorithm that generalizes traditional polygon scan-line methods [S1, unofficial].
    3. Cull out polygons that do not lie in the viewing frustum [S1, unofficial].
    4. Cull out polygons smaller than one pixel [S1, unofficial].
- **Parameters:** Rendering time is based on the number of polygons in the volume after culling [S1, unofficial].
- **Pitfalls:** Overlapping cells in multi-grid data sets are handled correctly because the method renders semi-transparent regions between polygons [S1, unofficial]. Grids not made up of simple cell types are handled because the method is completely independent of grid type [S1, unofficial].
- **Comparison:** Unlike ray-casting which is complicated and slow for irregular grids, this method uses scan conversion of polygons. Unlike splatting/cell projection which may require re-gridding, this method works on arbitrary polygons without re-gridding [S1, unofficial].

### Polygon Backface Culling & Projection
A specific implementation detail for polygon-based rendering involving backface culling and projection logic [S2, unofficial].
- **Steps:**
    1. Recompute polygon normal: `this.normal = new Plane(this).normal.normalise()` [S2, unofficial].
    2. Backface culling: compute dot product of normal and vector from first vertex to player position. If `>= 0`, polygon faces away or is parallel; return false [S2, unofficial].
    3. Project center point: `project = this.getCentre().project(player)`. If `project.z > 0.5`, discard polygon [S2, unofficial].
    4. Map center to screen coordinates: `projectC.x = (Window.width/2 - player.viewFocus.x) + project.x * player.zoom`, same for Y, Z unchanged [S2, unofficial].
    5. Loop over vertices: project each to camera space. If `project.z < 0`, discard. Map to screen: `projectX[i] = (int)((Window.width/2 - player.viewFocus.x) + project.x * player.zoom)`, same for Y [S2, unofficial].
- **Layout:** Polygon stores `vertexes` (Vector array), `normal` (Vector), `projectX` (int array), `projectY` (int array), `projectC` (Vector for center), `projectN` (Vector for normal line), `lighting` (double), `distance` (double) [S2, unofficial].

## Background
The method was introduced as a direct volume rendering system based on generalized software scan conversion of polygons [S1, unofficial]. It was motivated by the need to render irregular, overlapping, and intersecting grids without the complexity of ray-casting or the re-gridding requirements of splatting/cell projection [S1, unofficial]. The approach allows for the decimation of volumes into hybrid grids with many-sided cells, which are then rendered efficiently using software scan conversion [S1, unofficial]. The technique is described in the NASA Technical Report "Rapid Decimation for Direct Volume Rendering" [S1, unofficial]. Additional implementation details regarding backface culling and projection for voxel engines are found in the "Voxel-Engine" repository [S2, unofficial].

## Sources
[S1] NASA Technical Reports Server (NTRS) 19990088074: Rapid Decimation for Direct Volume Rendering, https://archive.org/details/NASA_NTRS_Archive_19990088074, fetched 2026-10-26 (unofficial)
[S2] edgorman/Voxel-Engine, https://github.com/edgorman/Voxel-Engine, fetched 2026-10-27 (unofficial)
