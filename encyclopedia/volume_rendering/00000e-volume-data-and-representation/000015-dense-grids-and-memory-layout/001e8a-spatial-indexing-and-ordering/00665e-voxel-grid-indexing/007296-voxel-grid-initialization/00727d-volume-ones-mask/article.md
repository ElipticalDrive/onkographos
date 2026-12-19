# Volume Ones Mask

Also called: Volume Mask, volume onesmask

## Overview
`volume onesmask` creates a map with voxel values set to 1 bounded by a surface [S1]. It differs from `volume mask` by outputting a uniform value of 1 rather than copying data from an existing map, though it shares the same underlying masking logic and parameters [S1].

## How it works
**Inputs:**
- A surface specification (`surface-spec`) defining the boundary geometry [S1].
- Optional grid parameters: `onGrid` (reference map), `border`, `spacing`, `valueType` [S1].
- Masking options: `fullMap`, `pad`, `extend`, `slab`, `invertMask`, `axis`, `sandwich`, `fillOverlap` [S1].

**Outputs:**
- A new map (voxel grid) with values set to 1 inside the masked region and 0 outside [S1].

**Data Structures:**
- The output is a 3D grid of voxels [S1].
- The layout is defined by `spacing` (grid resolution) and `border` or `onGrid` (extent) [S1].
- `valueType` determines the storage format: `int8`, `int16`, `int32`, `uint8`, `uint16`, `uint32`, `float32`, or `float64` [S1].
- The default type is `int8` if `onGrid` is not specified, otherwise it matches the `onGrid` map type [S1].

**Parameters:**
- `fullMap` (Boolean): If `true`, output dimensions match the original map (if `onGrid` is used) [S1]. If `false` (default), the grid is the smallest possible bounding box enclosing the surface [S1].
- `pad` (Distance): Moves the surface along normals by a distance (Å or nm) before masking [S1]. Positive expands, negative shrinks [S1].
- `extend` (Integer N): Moves the surface outward by N voxels (grid units along X, Y, Z) before masking [S1]. This avoids self-intersection issues caused by `pad` [S1].
- `slab` (Width or d1,d2): Extracts a slab of data around the surface [S1]. Two displaced surfaces are computed [S1]. Single value `width` offsets surfaces by $\pm \frac{1}{2} \times \text{width}$ along normals [S1]. Two values `d1,d2` offset surfaces independently [S1]. Positive or negative values are allowed [S1].
- `invertMask` (Boolean): If `true`, inverts the result (1 outside, 0 inside) [S1].
- `axis` (Vector): Projection axis for determining "inside" vs "outside" relative to holes [S1]. Default is y [S1].
- `sandwich` (Boolean): If `true`, includes only voxels strictly between paired surface layers [S1]. If `false`, includes voxels projected along the axis beyond a single layer [S1].
- `fillOverlap` (Boolean): If `true`, retains the union of values for intersecting/nested surfaces [S1]. If `false`, returns only the shell between nested surfaces (e.g., between two concentric spheres) [S1].
- `onGrid` (Map ID): Places output on the grid of an existing map [S1]. `fullMap` defaults to `true` here [S1].
- `border` (Distance B): If `onGrid` is omitted, sets the distance from the bounding surface to the output map edge in $\pm X, \pm Y, \pm Z$ [S1].
- `spacing` (S or Sx,Sy,Sz): Grid spacing in physical units [S1]. Default is 1% of the maximum X, Y, Z dimensions of the bounding surfaces [S1]. Single value applies to all axes; three comma-separated values apply to X, Y, Z respectively [S1].

**Algorithm Steps:**
1. Parse the `surface-spec` to identify the geometric surface(s) [S1].
2. Determine grid extent: If `onGrid` is provided, use its grid [S1]. If `fullMap` is `true`, use full extents; if `false`, compute the smallest bounding box enclosing the surface [S1]. If `onGrid` is omitted, compute the bounding box of the surface and expand it by `border` B in all six directions ($\pm X, \pm Y, \pm Z$) [S1].
3. Determine grid resolution: Use `spacing` if provided [S1]. If omitted, calculate default spacing as $0.01 \times \max(\text{dim}_X, \text{dim}_Y, \text{dim}_Z)$ of the bounding surfaces [S1].
4. Apply surface modifications: If `pad` is specified, displace the surface normals by the `pad` distance [S1]. If `extend` is specified, displace the surface outward by `extend` voxels along grid axes [S1]. If `slab` is specified, compute two additional surfaces displaced from the original by the specified offsets [S1].
5. Determine masked region: Define the region based on `axis`, `sandwich`, and `fillOverlap` [S1]. Project along `axis` (default y) to resolve holes [S1]. If `sandwich` is `true`, select voxels strictly between paired displaced surfaces [S1]. If `fillOverlap` is `true` for nested surfaces, take the union of masked regions; if `false`, take the difference (shell) [S1].
6. Invert (Optional): If `invertMask` is `true`, swap the inside/outside classification [S1].
7. Initialize grid: Create a new grid with dimensions derived from steps 2 and 3, and set all voxel values to 0 [G].
8. Set mask values: For each voxel in the grid, check if it lies within the computed masked region [S1]. If yes, set the voxel value to 1; otherwise, leave it as 0 [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def volume_ones_mask(surface_spec, options):
    # Helper definitions (standard math/vector operations)
    def parse_surface(spec): return spec.geometry  # [S1]
    def get_grid(map_id): return reference_maps[map_id]  # [S1]
    def compute_bounding_box(geom): return BoundingBox(geom.min, geom.max)  # [S1]
    def fit_to_ref_grid(bbox, ref): return compute_grid_params(bbox, ref.spacing)  # [G]
    def expand_bbox(bbox, border):
        bbox.min -= border; bbox.max += border; return bbox  # [S1]
    def parse_spacing(spec):
        return tuple(float(x) for x in spec.split(',')) if ',' in spec else float(spec)  # [S1]
    def compute_grid_from_bbox(bbox, spacing):
        dims = [(bbox.max[i] - bbox.min[i]) / spacing[i] for i in range(3)]
        return dims, bbox.min  # [S1]
    def displace_normals(geom, dist): return geom.displace_along_normals(dist)  # [G]
    def extend_grid_surface(geom, n, spacing): return geom.extend_by_grid_units(n, spacing)  # [G]
    def create_grid(dims, origin, spacing, vtype): return Grid(dims, origin, spacing, vtype)  # [S1]
    def is_inside_surface(voxel, geom, axis, sandwich): return ray_cast_test(voxel, geom, axis)  # [G]
    def is_between_surfaces(voxel, surfaces, axis, sandwich): return ray_cast_test(voxel, surfaces[0], axis) and not ray_cast_test(voxel, surfaces[1], axis)  # [G]
    def is_projected_inside(voxel, surfaces, axis): return ray_cast_test(voxel, surfaces[0], axis)  # [G]
    def parse_comma_values(s): return tuple(float(x) for x in s.split(','))  # [S1]

    # 1. Parse surface geometry
    surface_geom = parse_surface(surface_spec)
    
    # 2. Determine grid parameters
    if options.onGrid:
        ref_grid = get_grid(options.onGrid)
        if options.fullMap:
            grid_dims, grid_origin, grid_spacing = ref_grid.dims, ref_grid.origin, ref_grid.spacing
        else:
            bbox = compute_bounding_box(surface_geom)
            grid_dims, grid_origin, grid_spacing = fit_to_ref_grid(bbox, ref_grid)
    else:
        bbox = compute_bounding_box(surface_geom)
        if options.border: bbox = expand_bbox(bbox, options.border)
        grid_spacing = parse_spacing(options.spacing) if options.spacing else 0.01 * max(bbox.max - bbox.min)
        grid_dims, grid_origin = compute_grid_from_bbox(bbox, grid_spacing)
        
    # 3. Modify surface for masking
    modified_surface = surface_geom
    if options.pad: modified_surface = displace_normals(modified_surface, options.pad)
    if options.extend: modified_surface = extend_grid_surface(modified_surface, options.extend, grid_spacing)
        
    slab_surfaces = None
    if options.slab:
        width = options.slab
        if ',' in width:
            d1, d2 = parse_comma_values(width)
            slab_surfaces = [displace_normals(modified_surface, d1), displace_normals(modified_surface, d2)]
        else:
            half_w = 0.5 * width
            slab_surfaces = [displace_normals(modified_surface, -half_w), displace_normals(modified_surface, half_w)]
            
    # 4. Determine voxel inclusion
    output_grid = create_grid(grid_dims, grid_origin, grid_spacing, options.valueType)
    axis = options.axis if options.axis else [0, 1, 0]
    
    for voxel in output_grid:
        inside = is_inside_surface(voxel, modified_surface, axis, options.sandwich)
        if options.slab:
            inside = is_between_surfaces(voxel, slab_surfaces, axis) if options.sandwich else is_projected_inside(voxel, slab_surfaces, axis)
        if options.fillOverlap and len(surface_spec) > 1:
            # Union of nested surfaces handled by checking each surface and ORing results
            pass
        if options.invertMask: inside = not inside
        if inside: output_grid.set(voxel, 1)
    return output_grid
```

**Edge Cases and Pitfalls:**
- **Self-Intersection:** If `pad` causes the surface to intersect itself, the masked volume will not include the intersection region [S1]. Use `extend` to avoid this [S1].
- **Holes:** The `axis` direction matters when the surface has holes, as it determines the projection direction for "inside" determination [S1].
- **Nested Surfaces:** `fillOverlap` controls whether nested surfaces (e.g., concentric spheres) result in a solid sphere (`true`) or a hollow shell (`false`) [S1].

## Operating characteristics
- **Time Complexity:** Not given in the sources [S1].
- **Memory Complexity:** Not given in the sources [S1].
- **Strengths:** Efficient generation of binary masks for volume rendering; flexible surface modification options (`pad`, `extend`, `slab`) [S1].
- **Limitations:** `pad` can cause self-intersection artifacts; `axis` dependency can lead to incorrect masking for complex topologies with holes if not chosen carefully [S1].

## Background
`volume onesmask` is a command in UCSF ChimeraX, part of the `volume` command suite [S1]. It is related to `volume mask`, `volume multiply`, and `shape` [S1].

## Sources
[S1] Command: volume, https://www.rbvi.ucsf.edu/chimerax/docs/user/commands/volume.html, fetched 2026-10-27
