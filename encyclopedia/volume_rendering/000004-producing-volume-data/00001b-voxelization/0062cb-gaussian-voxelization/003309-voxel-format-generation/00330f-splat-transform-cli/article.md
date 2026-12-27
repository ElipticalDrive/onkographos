# Splat Transform CLI

Also called: Splat Transform Voxelizer

## Overview
A command-line utility for converting between various Gaussian splat formats (PLY, SPLAT, KSPLAT, SOG, HTML) and generating voxel/collision data for downstream processing [S1]. It focuses on format translation and spatial data generation rather than in-memory scene rendering [S1].

## How it works
**Inputs and Outputs:**
- **Inputs:** Source splat files (PLY, SPLAT, KSPLAT, SOG, HTML) and optional configuration parameters [S1].
- **Outputs:** Converted splat formats (CSV, compressed PLY, standalone/unbundled HTML), `.voxel.json` (metadata), `.voxel.bin` (binary voxel data), and optionally `.collision.glb` (mesh) [S1].

**Data Structures:**
- **Voxel Grid:** A 3D occupancy grid defined by `--voxel-size` and `--voxel-opacity` [S1]. Voxel inclusion is determined by the opacity threshold [S1].
- **Collision Mesh:** A GLB file representing navigable space, optionally smoothed [S1].

**Parameters:**
- `--voxel-size <n>`: Voxel size for `.voxel.json` output. Default: `0.05` [S1].
- `--voxel-opacity <n>`: Voxel opacity threshold for `.voxel.json`. Default: `0.1` [S1].
- `--voxel-floor-fill [size]`: Fills columns upward from the bottom until hitting solid geometry for exterior scenes. Patches XZ areas surrounded by floor within `2*size`. Default size: `1.6` [S1].
- `--voxel-carve [h,r]`: Carves navigable space using capsule flood fill from the seed position. Default: height=`1.6`, radius=`0.2` [S1].
- `--seed-pos <x,y,z>`: Seed position for voxel fill/carve and `--filter-cluster`. Default: `0,0,0` [S1].
- `--collision-mesh [smooth|faces]`: Generates collision mesh (`.collision.glb`). Default: `smooth` [S1].

**Steps:**
1. **Input Parsing:** Read the source splat file and extract format-specific data [S1].
2. **Voxelization:** Project splats onto a 3D grid. Determine voxel occupancy based on `--voxel-opacity` [S1].
3. **External Fill Logic:** Use `--seed-pos` to verify volume enclosure. If the seed position is reachable from outside the voxel volume, the fill operation is skipped [S1].
4. **Floor Fill (Optional):** If `--voxel-floor-fill` is specified, fill columns upward from the bottom of the grid until solid geometry is encountered, patching XZ areas surrounded by floor within `2*size` [S1].
5. **Carving (Optional):** If `--voxel-carve` is specified, perform a capsule flood fill from `--seed-pos` with the given height and radius to carve out navigable space [S1].
6. **Collision Mesh Generation (Optional):** If `--collision-mesh` is specified, generate a GLB mesh from the voxel data, optionally smoothing the surface [S1].
7. **Output:** Write `.voxel.json` and `.voxel.bin` [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def splat_transform_cli(input_file, output_dir, args):
    splats = read_splat_file(input_file)  # [G] Standard parser for PLY/SPLAT/KSPLAT/SOG/HTML formats

    voxel_size = args.get('voxel_size', 0.05)
    voxel_opacity = args.get('voxel_opacity', 0.1)
    seed_pos = args.get('seed_pos', (0.0, 0.0, 0.0))
    floor_fill_size = args.get('voxel_floor_fill', 1.6)
    carve_h, carve_r = args.get('voxel_carve', (1.6, 0.2))
    collision_mode = args.get('collision_mesh', 'smooth')

    # 2. Voxelization: project splats onto 3D grid, filter by opacity threshold
    voxel_grid = {}
    for s in splats:
        grid_coords = (int(s.position.x / voxel_size), int(s.position.y / voxel_size), int(s.position.z / voxel_size))
        if s.opacity >= voxel_opacity:
            voxel_grid[grid_coords] = s

    # 3. External fill logic: verify volume enclosure
    min_x, max_x = min(c[0] for c in voxel_grid), max(c[0] for c in voxel_grid)
    min_y, max_y = min(c[1] for c in voxel_grid), max(c[1] for c in voxel_grid)
    min_z, max_z = min(c[2] for c in voxel_grid), max(c[2] for c in voxel_grid)
    boundary = {(x, y, z) for x, y, z in voxel_grid if x in (min_x, max_x) or y in (min_y, max_y) or z in (min_z, max_z)}
    queue = list(boundary)
    visited = set(queue)
    while queue:
        curr = queue.pop(0)
        for dx, dy, dz in [(-1,0,0),(1,0,0),(0,-1,0),(0,1,0),(0,0,-1),(0,0,1)]:
            nxt = (curr[0]+dx, curr[1]+dy, curr[2]+dz)
            if nxt in voxel_grid and nxt not in visited:
                visited.add(nxt)
                queue.append(nxt)
    if seed_pos not in visited:
        queue = [seed_pos]
        fill_visited = set(queue)
        while queue:
            curr = queue.pop(0)
            for dx, dy, dz in [(-1,0,0),(1,0,0),(0,-1,0),(0,1,0),(0,0,-1),(0,0,1)]:
                nxt = (curr[0]+dx, curr[1]+dy, curr[2]+dz)
                if nxt not in voxel_grid and nxt not in fill_visited:
                    fill_visited.add(nxt)
                    voxel_grid[nxt] = None
                    queue.append(nxt)

    # 4. Floor fill (optional)
    if 'voxel_floor_fill' in args:
        columns = {}
        for x, y, z in voxel_grid:
            columns.setdefault((x, z), []).append(y)
        for (x, z), ys in columns.items():
            fill_y = min(ys)
            while fill_y < min(ys) + floor_fill_size:
                if (x, fill_y, z) not in voxel_grid:
                    voxel_grid[(x, fill_y, z)] = None
                else:
                    break
                fill_y += 1

    # 5. Carving (optional)
    if 'voxel_carve' in args:
        carve_queue = [seed_pos]
        carve_visited = set([seed_pos])
        carve_region = set()
        while carve_queue:
            curr = carve_queue.pop(0)
            carve_region.add(curr)
            for dx, dy, dz in [(-1,0,0),(1,0,0),(0,-1,0),(0,1,0),(0,0,-1),(0,0,1)]:
                nxt = (curr[0]+dx, curr[1]+dy, curr[2]+dz)
                if nxt not in carve_visited:
                    dist = ((nxt[0]-seed_pos[0])**2 + (nxt[1]-seed_pos[1])**2 + (nxt[2]-seed_pos[2])**2)**0.5
                    if dist <= carve_r or (nxt[1] >= seed_pos[1] and nxt[1] <= seed_pos[1] + carve_h and dist <= carve_r):
                        carve_visited.add(nxt)
                        carve_queue.append(nxt)
        for c in carve_region:
            voxel_grid.pop(c, None)

    # 6. Collision mesh generation (optional)
    if 'collision_mesh' in args:
        mesh = voxel_grid_to_mesh(voxel_grid, collision_mode)  # [G] Standard Marching Cubes or voxel-to-mesh conversion
        save_file(output_dir + '/collision.glb', mesh)

    # 7. Output voxel data
    save_file(output_dir + '/voxel.json', {'voxel_size': voxel_size, 'voxel_opacity': voxel_opacity})
    save_file(output_dir + '/voxel.bin', voxel_grid)

    # 8. Format conversion (if requested)
    if 'convert_to' in args:
        for fmt in args['convert_to']:
            save_file(output_dir + '/output.' + fmt, convert_format(splats, fmt))  # [G] Standard format serializer
```

## Subtopics

### [Out-of-Core PLY to RAD LOD Conversion](17079-out-of-core-ply-to-rad-lod-conversion.md)
A file conversion pipeline that processes large PLY Gaussian splat files into tiled, chunked RAD LOD format using an out-of-core bucketed builder to avoid RAM exhaustion. It distinguishes itself from in-memory converters by dynamically selecting a streaming architecture based on estimated memory footprint, ensuring scalability for datasets exceeding available system RAM.

## Operating characteristics
- **Time Complexity:** Not given in the sources [S1].
- **Memory Complexity:** Not given in the sources [S1].
- **Measured Performance:** Not given in the sources [S1].
- **Scaling:** Not given in the sources [S1].
- **Strengths:** Supports multiple input/output formats, voxel generation, and collision mesh creation [S1].
- **Limitations:** Not given in the sources [S1].
- **When to Use:** When converting between splat formats or generating voxel/collision data for Gaussian splats [S1].
- **When Not to Use:** Not given in the sources [S1].

## Background
Origin and development details are not given in the sources [S1]. The tool is used for converting and processing Gaussian splat data for downstream applications [S1].

## Sources
[S1] playcanvas/splat-transform, https://github.com/playcanvas/splat-transform, fetched 2026-10-27
