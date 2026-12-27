# Sum Compositing
## Overview
Sum compositing (alias `comp_sum`) creates a new volume grid by summing the values of two or more input maps at corresponding grid points [S2]. It solves the problem of combining multiple scalar fields into a single unified representation [S2]. It is distinguished from [Max Compositing](8121-max-compositing.md) by preserving additive intensity rather than peak values, and from [Multiply Compositing](8122-multiply-compositing.md) by avoiding multiplicative attenuation [G]. It builds on [Multi-Grid Merging](7905-multi-grid-merging.md) by defining the specific arithmetic operation for the merge [G].
## How it works
**Inputs:** Two or more volume maps (grids) [S2].
**Outputs:** A new volume map [S2].

**Data Structures:**
The implementation relies on a target grid defined by `onGrid` (or `gridmap`) [S2]. The target grid has dimensions $D_x \times D_y \times D_z$, spacing $S_x, S_y, S_z$, and origin $O$ [G]. Each voxel stores a value of type `valueType` [S2].

**Steps:**
1. **Initialize Target Grid:** Determine the output grid geometry using `onGrid`, `spacing`, `boundingGrid`, `gridStep`, and `gridSubregion` [S2].
2. **Resample Inputs:** For each input map $M_i$, resample its values onto the target grid using trilinear interpolation [S2].
3. **Apply Multipliers:** Scale each resampled map by a factor $k_i$ specified by `scaleFactors` [S2].
4. **Accumulate:** Sum the scaled values at each target grid point to create the new map [S2].
5. **Type Conversion:** Cast the resulting floating-point sums to `valueType` [S2].

**Formulas:**
The output value at grid point $(x, y, z)$ is computed as:
$$ V_{out}(x, y, z) = \sum_{i} k_i \cdot \text{trilinear}(M_i, x, y, z) $$
where $k_i$ is the multiplier for map $M_i$ [S2]. If `fromlevels` is used, $k_i = 1 / L_i$, where $L_i$ is the highest surface threshold of map $M_i$ [S2]. Otherwise, $k_i$ is the user-provided scalar [S2].

**Parameters:**
*   `scaleFactors`: Multipliers for each map. Comma-separated values (no spaces) or the keyword `fromlevels` [S2].
*   `onGrid`: Model number preceded by `#` of the map whose grid is used for the output. Defaults to the first map in `volume-spec` [S2].
*   `spacing`: Grid spacing for the output. Single value applies to all axes; three comma-separated values apply to X, Y, Z respectively [S2].
*   `boundingGrid`: Boolean to adjust the grid of `gridmap` to bound the input maps. Default is `true` when adding maps without specifying a `gridmap`, otherwise `false` [S2].
*   `gridStep`: Integer subsample step size (default 1). Single value for all axes; three comma-separated values for X, Y, Z [S2].
*   `gridSubregion`: Subregion of `gridmap` to use. `all` (default) or grid indices $i1–i2$ (X), $j1–j2$ (Y), $k1–k2$ (Z). Indices are integers starting at zero [S2].
*   `valueType`: Output data type. Defaults to current type of `onGrid` map or first map [S2]. Options: `int8`, `int16`, `int32`, `uint8`, `uint16`, `uint32`, `float32`, `float64` [S2].

**Pitfalls:**
*   **Memory Limit:** The whole new map must fit in memory. The command may fail for lack of memory if the map is large (e.g., a whole tomogram) [S2].
*   **Resolution Loss:** Resampling causes some loss in resolution [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def sum_compositing(input_maps, scale_factors, on_grid_map=None, 
                    spacing=None, bounding_grid=True, grid_step=1,
                    grid_subregion='all', value_type='float32'):
    # 1. Determine output grid geometry
    if on_grid_map is None:
        base_map = input_maps[0]
    else:
        base_map = on_grid_map

    base_dims = base_map.grid.dimensions
    base_spacing = base_map.grid.spacing
    base_origin = base_map.grid.origin

    if spacing is not None:
        out_spacing = (spacing, spacing, spacing) if isinstance(spacing, (int, float)) else tuple(spacing)
    else:
        out_spacing = base_spacing

    if bounding_grid:
        min_coords = [float('inf')] * 3
        max_coords = [float('-inf')] * 3
        for m in input_maps:
            b = m.grid.bounds
            for i in range(3):
                min_coords[i] = min(min_coords[i], b.min[i])
                max_coords[i] = max(max_coords[i], b.max[i])
        out_dims = tuple(int(round((max_coords[i] - min_coords[i]) / out_spacing[i])) + 1 for i in range(3))
        out_origin = min_coords
    else:
        out_origin = base_origin
        out_dims = base_dims

    if grid_step > 1:
        step_tuple = (grid_step, grid_step, grid_step) if isinstance(grid_step, int) else grid_step
        out_dims = tuple(d // gs for d, gs in zip(out_dims, step_tuple))

    if grid_subregion != 'all':
        i1, i2, j1, j2, k1, k2 = grid_subregion
        out_dims = (i2 - i1 + 1, j2 - j1 + 1, k2 - k1 + 1)
        out_origin = (base_origin[0] + i1 * out_spacing[0],
                      base_origin[1] + j1 * out_spacing[1],
                      base_origin[2] + k1 * out_spacing[2])

    # 2. Initialize output buffer
    out_buffer = [0.0] * (out_dims[0] * out_dims[1] * out_dims[2])

    # 3. Determine scale factors
    if scale_factors == 'fromlevels':
        factors = []
        for m in input_maps:
            level = m.highest_surface_threshold  # Implementation-specific field [G]
            if level == 0:
                raise ValueError("Map has no surface with nonzero highest threshold")
            factors.append(1.0 / level)
    else:
        factors = scale_factors

    # 4. Resample and accumulate
    for i, m in enumerate(input_maps):
        k = factors[i]
        for x in range(out_dims[0]):
            for y in range(out_dims[1]):
                for z in range(out_dims[2]):
                    wx = out_origin[0] + x * out_spacing[0]
                    wy = out_origin[1] + y * out_spacing[1]
                    wz = out_origin[2] + z * out_spacing[2]
                    val = trilinear_sample(m, wx, wy, wz)
                    idx = x + y * out_dims[0] + z * out_dims[0] * out_dims[1]
                    out_buffer[idx] += k * val

    # 5. Type conversion
    def cast_value(v, vt):
        if vt == 'float32': return float(v)
        if vt == 'float64': return float(v)
        if vt == 'int8': return max(-128, min(127, int(v)))
        if vt == 'int16': return max(-32768, min(32767, int(v)))
        if vt == 'int32': return max(-2147483648, min(2147483647, int(v)))
        if vt == 'uint8': return max(0, min(255, int(v)))
        if vt == 'uint16': return max(0, min(65535, int(v)))
        if vt == 'uint32': return max(0, min(4294967295, int(v)))
        return v

    result_data = [cast_value(v, value_type) for v in out_buffer]
    return result_data, out_dims, out_origin, out_spacing

def trilinear_sample(volume_map, x, y, z):
    gx = (x - volume_map.grid.origin[0]) / volume_map.grid.spacing[0]
    gy = (y - volume_map.grid.origin[1]) / volume_map.grid.spacing[1]
    gz = (z - volume_map.grid.origin[2]) / volume_map.grid.spacing[2]

    if gx < 0 or gx >= volume_map.grid.dimensions[0] - 1 or \
       gy < 0 or gy >= volume_map.grid.dimensions[1] - 1 or \
       gz < 0 or gz >= volume_map.grid.dimensions[2] - 1:
        return 0.0

    ix, iy, iz = int(gx), int(gy), int(gz)
    fx, fy, fz = gx - ix, gy - iy, gz - iz

    def get_val(dx, dy, dz):
        return volume_map.data[ix+dx, iy+dy, iz+dz]

    c000 = get_val(0, 0, 0)
    c100 = get_val(1, 0, 0)
    c010 = get_val(0, 1, 0)
    c110 = get_val(1, 1, 0)
    c001 = get_val(0, 0, 1)
    c101 = get_val(1, 0, 1)
    c011 = get_val(0, 1, 1)
    c111 = get_val(1, 1, 1)

    c00 = c000 * (1-fx) + c100 * fx
    c01 = c001 * (1-fx) + c101 * fx
    c10 = c010 * (1-fx) + c110 * fx
    c11 = c011 * (1-fx) + c111 * fx

    c0 = c00 * (1-fy) + c10 * fy
    c1 = c01 * (1-fy) + c11 * fy

    return c0 * (1-fz) + c1 * fz
```
## Operating characteristics
Not given in the sources.
## Background
Sum compositing is a standard operation in volume data processing, implemented as the `volume add` command in UCSF ChimeraX [S2] and utilized in Julia-based volume rendering workflows like Lyr.jl [S1, unofficial]. It is fundamental to multi-grid merging strategies where multiple resolution levels or modalities are combined [G].
## Sources
[S1] tobiasosborne/Lyr.jl, https://github.com/tobiasosborne/Lyr.jl, fetched 2026-10-26 (unofficial)
[S2] Command: volume, https://www.rbvi.ucsf.edu/chimerax/docs/user/commands/volume.html, fetched 2026-10-27
