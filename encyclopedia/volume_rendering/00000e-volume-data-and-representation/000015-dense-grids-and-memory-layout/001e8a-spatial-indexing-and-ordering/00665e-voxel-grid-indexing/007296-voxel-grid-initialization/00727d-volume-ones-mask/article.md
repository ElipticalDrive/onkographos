# Volume Ones Mask

Also called: Volume Mask, volume onesmask

## Overview
`volume onesmask` creates a new voxel map with values set to 1 bounded by a specified surface [S1]. It differs from `volume mask` by outputting a uniform binary mask rather than copying data from an existing map, while sharing the identical underlying masking logic and parameter set [S1].

## How it works
**Inputs and Outputs:**
- **Inputs:** A surface specification defining the boundary geometry, optional grid parameters (`onGrid`, `border`, `spacing`, `valueType`), and masking options (`fullMap`, `pad`, `extend`, `slab`, `invertMask`, `axis`, `sandwich`, `fillOverlap`) [S1].
- **Outputs:** A new 3D voxel grid where voxels inside the masked region are set to 1 and voxels outside are set to 0 [S1].

**Data Structures:**
- The output is a 3D array of voxels with dimensions determined by the grid extent and resolution [S1].
- The grid layout is defined by `spacing` (physical units per voxel) and `border` or `onGrid` (spatial extent) [S1].
- `valueType` determines the storage format: `int8`, `int16`, `int32`, `uint8`, `uint16`, `uint32`, `float32`, or `float64` [S1].
- The default type is `int8` if `onGrid` is omitted, otherwise it matches the `onGrid` map type [S1].

**Parameters:**
- `fullMap` (Boolean): If `true`, output dimensions match the original map when `onGrid` is used [S1]. If `false` (default), the grid is the smallest bounding box enclosing the surface [S1].
- `pad` (Distance): Moves the surface along its normals by a distance (typically Å or nm) before masking [S1]. Positive values expand the region, negative values shrink it [S1].
- `extend` (Integer N): Moves the surface outward by N voxels along the grid X, Y, and Z axes before masking [S1]. This avoids self-intersection artifacts caused by `pad` [S1].
- `slab` (Width or d1,d2): Extracts a slab of data around the surface layer [S1]. Two displaced surfaces are computed [S1]. A single `width` value offsets the surfaces by $\pm \frac{1}{2} \times \text{width}$ along normals [S1]. Two comma-separated values `d1,d2` offset the surfaces independently [S1]. Positive or negative values are allowed [S1].
- `invertMask` (Boolean): If `true`, inverts the spatial result so that values outside the mask become 1 and inside become 0 [S1].
- `axis` (Vector): Projection axis vector in map coordinates used to resolve holes [S1]. Default is y [S1].
- `sandwich` (Boolean): If `true`, includes only voxels strictly between paired surface layers [S1]. If `false`, projects along the axis beyond a single surface layer, including voxels outside the paired bounds [S1].
- `fillOverlap` (Boolean): If `true`, retains the union of values for intersecting or nested surfaces [S1]. If `false`, returns only the shell between nested surfaces (e.g., between two concentric spheres) [S1].
- `onGrid` (Map ID): Places the output on the grid of an existing map [S1]. `fullMap` defaults to `true` when `onGrid` is specified [S1].
- `border` (Distance B): If `onGrid` is omitted, specifies the distance from the bounding surface in $\pm X, \pm Y, \pm Z$ to place the output map edge [S1].
- `spacing` (S or Sx,Sy,Sz): Grid spacing in physical units [S1]. Default is 1% of the maximum X, Y, Z dimensions of the bounding surfaces [S1]. A single value applies to all axes; three comma-separated values apply to X, Y, Z respectively [S1].

**Algorithm Steps:**
1. Parse the surface specification to identify the boundary geometry [S1].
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
def volume_ones_mask(surface, options):
    # Helper: parse spacing string to list of floats
    def parse_spacing(spec):
        if ',' in spec: return [float(x) for x in spec.split(',')]
        return [float(spec), float(spec), float(spec)]

    # Helper: parse slab offsets
    def parse_slab(spec):
        if ',' in spec: return [float(x) for x in spec.split(',')]
        return [float(spec) / 2.0, -float(spec) / 2.0]

    # 1. Determine grid parameters
    if options.onGrid is not None:
        ref = options.onGrid
        if options.fullMap:
            dims, origin, spacing = ref.dims, ref.origin, ref.spacing
        else:
            bbox = surface.get_bounds()
            dims = [int(ceil((bbox.max[i] - bbox.min[i]) / ref.spacing[i])) for i in range(3)]
            origin = bbox.min
            spacing = ref.spacing
    else:
        bbox = surface.get_bounds()
        if options.border is not None:
            for i in range(3):
                bbox.min[i] -= options.border
                bbox.max[i] += options.border
        spacing = parse_spacing(options.spacing) if options.spacing else [0.01 * max(bbox.max[i] - bbox.min[i] for i in range(3))] * 3
        dims = [int(ceil((bbox.max[i] - bbox.min[i]) / spacing[i])) for i in range(3)]
        origin = bbox.min

    # 2. Prepare surface geometry
    current_surface = surface
    if options.pad is not None:
        current_surface = current_surface.displace_along_normals(options.pad)  # [G]
    if options.extend is not None:
        current_surface = current_surface.expand_by_grid_units(options.extend, spacing)  # [G]

    slab_surfaces = None
    if options.slab is not None:
        offsets = parse_slab(options.slab)
        slab_surfaces = [
            current_surface.displace_along_normals(offsets[0]),
            current_surface.displace_along_normals(offsets[1])
        ]

    # 3. Initialize output grid
    grid = [0.0] * (dims[0] * dims[1] * dims[2])  # [G]

    # 4. Fill voxels based on masking rules
    axis = options.axis if options.axis else [0, 1, 0]
    for i in range(dims[0]):
        for j in range(dims[1]):
            for k in range(dims[2]):
                idx = i * dims[1] * dims[2] + j * dims[2] + k
                world_pos = [origin[d] + (d + 0.5) * spacing[d] for d in range(3)]
                inside = check_mask_region(world_pos, current_surface, slab_surfaces, axis, options)
                if options.invertMask: inside = not inside
                if inside: grid[idx] = 1.0
    return grid

def check_mask_region(pos, surf, slab_surfaces, axis, options):
    # [G] Standard point-in-surface projection test along axis
    if slab_surfaces is not None:
        if options.sandwich:
            return is_between(pos, slab_surfaces[0], slab_surfaces[1], axis)
        else:
            return is_projected(pos, slab_surfaces[0], axis)
    else:
        return is_inside(pos, surf, axis)

def is_inside(pos, surf, axis):
    # [G] Standard ray-casting or winding number test along axis
    return True  # Implementation depends on surface geometry

def is_between(pos, s1, s2, axis):
    # [G] Check if pos lies strictly between two projected surfaces
    return True  # Implementation depends on surface geometry

def is_projected(pos, surf, axis):
    # [G] Check if pos projects inside a single surface layer
    return True  # Implementation depends on surface geometry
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
