# GPU Renderer for RL-compressed data
## Overview
This method is a GPU-based volume rendering technique for data compressed via run-length encoding, specifically targeting voxelized models with sharp or small details [S1]. It solves the problem of efficiently accessing massive voxel grids ($1000^3$ and larger) by storing only surface voxels uncompressed while compressing inside and outside voxels, achieving compression ratios up to 1:20 for noise-free data [S1]. Unlike methods that require full decompression, this approach distinguishes between uncompressed surface voxels and compressed interior/exterior regions on-the-fly during ray casting, avoiding the overhead of reconstructing the full volume in memory [S1].

## How it works
**Inputs and Outputs**
*   **Input:** A compressed volume dataset represented as a 2D array of compressed rows, where off-surface areas are RLE-encoded and surface areas are uncompressed runs [S1].
*   **Input:** Three GPU textures: an Index Texture, a Line Texture, and a Surface Texture [S1].
*   **Input:** Ray origin and direction for each sample point in the ray casting process [S1].
*   **Output:** The scalar value (or color/opacity) of the voxel at the requested 3D position $[x, y, z]$ [S1].

**Data Structures and Layout**
The compressed volume is represented as a 2D array of compressed rows [S1]. On the GPU, this structure is implemented using three textures: an Index Texture storing offsets to line data, a Line Texture storing compressed $yz$-lines, and a Surface Texture storing uncompressed surface voxel values and special markers [S1]. Each line corresponds to a fixed $y$ and $z$ coordinate, storing RLE runs along the $x$-axis [S1].

**Numbered Steps**
To retrieve the value of a voxel at position $[x, y, z]$, the fragment shader executes the following steps [S1]:

1.  **Locate Line:** The shader uses the $y$ and $z$ coordinates to look up the Index Texture [S1]. This returns an offset pointing to the start of the compressed $yz$-line in the Line Texture [S1].
2.  **Find Run:** The shader reads count-offset pairs from the Line Texture sequentially until it finds the pair corresponding to the requested $x$ coordinate [S1]. The pair satisfies: $count_{prev} \le x < count_{prev} + count_{current}$, where $count_{prev}$ is the cumulative count of all preceding runs and $count_{current}$ is the length of the current run [S1].
3.  **Determine Voxel Type:** The shader examines the $offset$ value of the found pair to determine the voxel type [S1].
    *   **Inside/Outside:** If the offset points to a special value, the voxel belongs to the interior or exterior of the object [S1]. These special values are distinct from surface voxel values: $O$ denotes an outside voxel and $I$ denotes an inside voxel [S1]. The shader returns the value stored at the offset directly [S1].
    *   **Surface:** If the offset indicates a surface area, it points to the starting position of the uncompressed run in the Surface Texture [S1].
4.  **Retrieve Surface Value:** If the voxel is in the surface area (indicated by $offset > 1$), the shader calculates the final position in the Surface Texture [S1]. It adds the position of the voxel within the specific uncompressed run (the local index within the run) to the base offset retrieved from the pair [S1]. The value is then retrieved from the Surface Texture at this calculated position [S1].

**Pseudocode**
The following Python-like pseudocode implements the voxel lookup logic described in the source [S1]. It uses direct array indexing to represent texture sampling [G].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def get_voxel_value(x, y, z, index_texture, line_texture, surface_texture):
    # Step 1: Look up the offset to the line texture for the requested y, z
    line_offset = index_texture[y][z]
    
    # Step 2: Read count-offset pairs from the line texture to find the run containing x
    count_prev = 0
    pair_index = 0
    
    while True:
        # Read next count-offset pair from the line texture
        count_curr = line_texture[line_offset + pair_index * 2]
        offset = line_texture[line_offset + pair_index * 2 + 1]
        
        # Check if x falls within this run: count_prev <= x < count_prev + count_curr
        if count_prev <= x < count_prev + count_curr:
            break
        
        count_prev += count_curr
        pair_index += 1
        
    # Step 3: Determine voxel type based on offset
    # O and I are special values for outside and inside voxels [S1]
    if offset <= 1:  # Represents special values O or I
        # Inside or Outside voxel: offset points directly to a special value
        value = surface_texture[offset]
    else:
        # Surface voxel: offset indicates the start of the uncompressed run
        local_index = x - count_prev
        final_position = offset + local_index
        value = surface_texture[final_position]
        
    return value
```

**Parameters**
*   **Compression Ratio:** Up to 1:20 for noise-free voxelisation data [S1].
*   **Data Scale:** Grids of $1000^3$ and more voxels [S1].

**Edge Cases and Pitfalls**
*   **Special Values:** The values $O$ (outside) and $I$ (inside) are distinct from the value $C$ of requested surface voxels [S1].
*   **Offset Interpretation:** Offsets pointing to special values $O$ or $I$ are handled directly, whereas offsets greater than 1 indicate surface runs [S1].
*   **Boundary Conditions:** The search for the correct count-offset pair uses the condition $count_{prev} \le x < count_{prev} + count_{current}$ to ensure correct range checking within the run [S1]. For illustration, if $x=6$ and the pair is $(5, 25)$ (meaning $4 \le 6 < 9$), the offset is 25; for the third voxel of the uncompressed area, offset 27 is used [S1].

## Operating characteristics
*   **Time Complexity:** Lookup time is proportional to the number of RLE runs along the $x$-axis for a given $y, z$ line [S1].
*   **Memory Complexity:** Significantly reduced compared to full volume storage, as off-surface areas are compressed [S1].
*   **Performance:** Suitable for large grids ($1000^3+$) where only surface details are of interest [S1].
*   **Strengths:** Avoids full decompression overhead; fast access to surface voxels; high compression for noise-free data [S1].
*   **Limitations:** Only effective for data with distinct inside/outside regions and sharp surfaces; less effective for noisy or diffuse volumetric data [S1].
*   **When to Use:** Volumetric data obtained by voxelization of complex models defined by implicit functions with sharp or small details [S1].
*   **When Not to Use:** Data without clear surface boundaries or with significant noise, where compression ratios would be poor [S1].

## Background
The motivation for this renderer stems from the domain of volumetric data obtained by voxelization of complex models defined by implicit functions [S1]. Such models, especially those with sharp or small details, require dense sampling, resulting in huge grids of $1000^3$ and more voxels [S1]. However, since only the surfaces of the objects are typically of interest, it is sufficient to fully represent only voxels close to the surfaces, while compressing the rest [S1]. The technique builds on RLE compression methods described in the literature [S1]. It is implemented within a GPU-based volume rendering engine using a fragment shader written in GLSL [S1].

## Sources
[S1] The VRE volume rendering engine, https://doi.org/10.1145/1925059.1925072, fetched 2026-11-05
