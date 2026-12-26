# Tiled 2D Texture Volume Representation

Also called: 2D texture tiling for 3D data, Channel tiling

## Overview
Tiled 2D Texture Volume Representation is a technique for storing and sampling 3D volumetric data within a 2D texture by tiling the spatial dimensions (x, y) across the texture's width and height, and mapping the depth dimension (z) to the RGB color channels [S1, unofficial]. It solves the problem of rendering 3D volumes on hardware or APIs that lack native 3D texture support by flattening the volume into a 2D format [S1, unofficial].

## How it works
**Inputs:**
*   `dataTexture`: A 2D RGBA texture containing the tiled 3D volume data [S1, unofficial].
*   `firstPassTexture`: A 2D texture storing the back-face depth/position of the volume bounding box for ray casting [S1, unofficial].
*   `dataShape`: A `vec3` representing the dimensions of the original 3D volume $(N_x, N_y, N_z)$ [S1, unofficial].
*   `textureShape`: A `vec2` representing the dimensions of the 2D texture tiles $(T_x, T_y)$ [S1, unofficial].
*   `alphaCorrection`: A scalar uniform to convert raw data values to alpha [S1, unofficial].
*   `steps`: The number of ray marching steps [S1, unofficial].

**Outputs:**
*   Final composited color and alpha for each pixel [S1, unofficial].

**Data Structures:**
The 2D texture is organized into tiles where each tile covers a sub-region of the $x$ and $y$ dimensions [S1, unofficial]. The $z$ dimension is mapped to the RGB channels [S1, unofficial]. Specifically, z-slice 0 is stored in the Red channel, z-slice 1 in the Green channel, and z-slice 2 in the Blue channel [S1, unofficial]. The source code implies a column-major tiling order for x, followed by row-major for y, then channel [S1, unofficial].

**Parameters:**
*   `MAX_STEPS`: 512 [S1, unofficial].
*   `dataShape`: Example `vec3(99, 93, 330)` [S1, unofficial].
*   `textureShape`: Example `vec2(1024, 1024)` [S1, unofficial].

**Algorithm:**

1.  **Calculate Tile Grid:**
    Determine the number of tiles in x and y:
    $$ nTiles.x = \lfloor T_x / N_x \rfloor $$
    $$ nTiles.y = \lfloor T_y / N_y \rfloor $$
    Calculate tiles per layer (z-slice group):
    $$ tilesPerLayer = nTiles.x \times nTiles.y $$
    Calculate tile dimensions in normalized texture space (0-1):
    $$ tileDim.x = 1.0 / (T_x / N_x) $$
    $$ tileDim.y = 1.0 / (T_y / N_y) $$

2.  **Determine Z-Tile Index:**
    For a normalized position $pos.z \in [0, 1]$, calculate the index of the z-tile group:
    $$ thisTileN = \lfloor (N_z - 1.0) \times pos.z \rfloor $$
    $$ thisTileNp1 = \min(thisTileN + 1.0, N_z) $$

3.  **Calculate Spatial Tile Indices:**
    For a given `thisTileN`, calculate the x and y tile indices within the 2D texture grid:
    $$ zTile = \lfloor thisTileN / tilesPerLayer \rfloor $$
    $$ yTile = \lfloor (thisTileN - (zTile \times tilesPerLayer)) / nTiles.x \rfloor $$
    $$ xTile = \text{mod}(thisTileN - (zTile \times tilesPerLayer), nTiles.x) $$

4.  **Calculate Texture Coordinates:**
    Calculate the 2D texture coordinates for the current spatial position within the identified tile:
    $$ thisPoint.x = (xTile + pos.x) \times tileDim.x $$
    $$ thisPoint.y = (yTile + pos.y) \times tileDim.y $$

5.  **Sample Z-Slices:**
    Retrieve the data values from the Red, Green, and Blue channels of the tile at `thisPoint` [S1, unofficial]. Note: The source code only handles $zTile \in \{0, 1, 2\}$ explicitly, implying a limitation for larger z-depths or multi-texture handling not fully detailed in the snippet [S1, unofficial].
    $$ datumN = \text{Channel}(texture2D(dataTexture, thisPoint), zTile) $$
    $$ datumNp1 = \text{Channel}(texture2D(dataTexture, thisPoint), zTile + 1) $$
    Where $\text{Channel}(tex, 0) = R$, $\text{Channel}(tex, 1) = G$, $\text{Channel}(tex, 2) = B$ [S1, unofficial].

6.  **Interpolate Z:**
    Calculate the fractional distance within the z-tile:
    $$ zDiff = \text{mod}((N_z - 1.0) \times pos.z, 1.0) $$
    Interpolate the value:
    $$ value = (1.0 - zDiff) \times datumN + zDiff \times datumNp1 $$

7.  **Ray Marching:**
    *   Transform projected coordinates to texture space:
        $$ firstPassTexCoord.x = \frac{(projectedCoords.x / projectedCoords.w) + 1.0}{2.0} $$
        $$ firstPassTexCoord.y = \frac{(projectedCoords.y / projectedCoords.w) + 1.0}{2.0} $$
    *   Get back position:
        $$ backPos = texture2D(firstPassTexture, firstPassTexCoord).xyz $$
    *   Get front position from vertex shader:
        $$ frontPos = worldSpaceCoords $$
    *   Calculate ray direction and length:
        $$ dir = backPos - frontPos $$
        $$ rayLength = \text{length}(dir) $$
    *   Initialize state:
        $$ currentPosition = frontPos $$
        $$ accumulatedColor = (0, 0, 0) $$
        $$ accumulatedAlpha = 0.0 $$
    *   Loop for $i$ from 0 to `steps`:
        *   Sample data:
            $$ sample = getRGBAfromDataTex(dataTexture, currentPosition, dataShape, textureShape) $$
        *   Composite:
            $$ accumulatedColor += (1.0 - accumulatedAlpha) \times sample.rgb \times sample.a $$
            $$ accumulatedAlpha += sample.a $$
        *   Advance:
            $$ delta = 1.0 / steps $$
            $$ deltaDirection = \text{normalize}(dir) \times delta $$
            $$ currentPosition += deltaDirection $$
        *   Break if $accumulatedAlpha \ge 1.0$ [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def sample_texture(tex, uv):
    # Standard 2D texture fetch returning RGBA values [G]
    return tex.fetch(uv)

def get_rgba_from_data_tex(data_texture, pos, data_shape, texture_shape, alpha_correction):
    Nx, Ny, Nz = data_shape
    Tx, Ty = texture_shape
    n_tiles_x = math.floor(Tx / Nx)
    n_tiles_y = math.floor(Ty / Ny)
    tiles_per_layer = n_tiles_x * n_tiles_y
    tile_dim_x = 1.0 / (Tx / Nx)
    tile_dim_y = 1.0 / (Ty / Ny)

    this_tile_n = math.floor((Nz - 1.0) * pos.z)
    this_tile_n_p1 = min(this_tile_n + 1.0, float(Nz))

    z_tile = math.floor(this_tile_n / tiles_per_layer)
    y_tile = math.floor((this_tile_n - (z_tile * tiles_per_layer)) / n_tiles_x)
    x_tile = math.fmod(this_tile_n - (z_tile * tiles_per_layer), n_tiles_x)

    tex_x = (x_tile + pos.x) * tile_dim_x
    tex_y = (y_tile + pos.y) * tile_dim_y

    tile_sample = sample_texture(data_texture, (tex_x, tex_y))

    # Source implementation only handles zTile 0, 1, 2 per tile [S1, unofficial]
    if z_tile == 0:
        datum_n = tile_sample.r
        datum_n_p1 = tile_sample.g
    elif z_tile == 1:
        datum_n = tile_sample.g
        datum_n_p1 = tile_sample.b
    elif z_tile == 2:
        datum_n = tile_sample.b
        datum_n_p1 = 0.0
    else:
        datum_n = 0.0
        datum_n_p1 = 0.0

    z_diff = math.fmod((Nz - 1.0) * pos.z, 1.0)
    value = (1.0 - z_diff) * datum_n + z_diff * datum_n_p1

    if value == 9999.9999:
        color = (1.0, 0.0, 0.0)
    else:
        color = (1.0, 1.0, 1.0)
    alpha = value * alpha_correction
    return (color, alpha)

def render_tiled_volume(data_texture, first_pass_texture, front_pos, back_pos, data_shape, texture_shape, alpha_correction, steps):
    dir = (back_pos.x - front_pos.x, back_pos.y - front_pos.y, back_pos.z - front_pos.z)
    ray_length = math.sqrt(dir.x**2 + dir.y**2 + dir.z**2)
    if ray_length == 0:
        return (0.0, 0.0, 0.0, 0.0)

    current_pos = front_pos
    accumulated_color = (0.0, 0.0, 0.0)
    accumulated_alpha = 0.0
    delta = 1.0 / steps
    dir_len = math.sqrt(dir.x**2 + dir.y**2 + dir.z**2)
    delta_direction = (dir.x / dir_len * delta, dir.y / dir_len * delta, dir.z / dir_len * delta)

    for _ in range(steps):
        sample_color, sample_alpha = get_rgba_from_data_tex(data_texture, current_pos, data_shape, texture_shape, alpha_correction)
        accumulated_color = (
            accumulated_color[0] + (1.0 - accumulated_alpha) * sample_color[0] * sample_alpha,
            accumulated_color[1] + (1.0 - accumulated_alpha) * sample_color[1] * sample_alpha,
            accumulated_color[2] + (1.0 - accumulated_alpha) * sample_color[2] * sample_alpha
        )
        accumulated_alpha += sample_alpha
        current_pos = (current_pos.x + delta_direction[0], current_pos.y + delta_direction[1], current_pos.z + delta_direction[2])
        if accumulated_alpha >= 1.0:
            break

    return (accumulated_color[0], accumulated_color[1], accumulated_color[2], accumulated_alpha)
```

**Edge Cases and Pitfalls:**
*   **Z-Depth Limitation:** The method maps z-slices to RGB channels [S1, unofficial]. A single 2D texture tile can only represent 3 z-slices [S1, unofficial]. If the volume depth $N_z$ is large, this method as described requires either multiple 2D textures or a different indexing scheme not detailed in the source [S1, unofficial]. The source code explicitly checks for `zTile` 0, 1, 2, suggesting it is designed for very shallow volumes or a specific multi-texture setup [S1, unofficial].
*   **Viewing Artifacts:** Viewing rays entering from sides other than the face-on x,y planes cause a "weird haze effect" that blocks the volume [S1, unofficial]. Looking directly along the z-planes (edge-on to tiles) causes rendering to become "really messed up" [S1, unofficial].
*   **Boundary Condition:** When $pos.z = 1.0$, `thisTileN` reaches $N_z-1$ and `thisTileNp1` reaches $N_z$, which exceeds the maximum valid channel index and returns zeroed data [S1, unofficial].

## Subtopics

### Channel Tiling
A specific variant where the z-dimension is mapped directly to color channels (R, G, B, A) of a 2D texture [S1, unofficial]. It is chosen when hardware lacks 3D texture support and the volume depth is small enough to fit within the available color channels per tile [S1, unofficial]. It differs from spatial tiling by packing depth into color rather than spatial coordinates [S1, unofficial]. Link: Tiled 2D Texture Volume Representation.

### Spatial Tiling (Bricking)
A method where the 3D volume is divided into 3D bricks, which are then flattened into 2D textures or stored in a hierarchy [S1, unofficial]. It is chosen for larger volumes where channel mapping is insufficient [S1, unofficial]. It differs from channel tiling by using spatial coordinates for all dimensions [S1, unofficial]. Link: [Window/Level Volume Raycasting with Bricking](2775-window-level-volume-rendering-with-bricking.md).

## Operating characteristics
*   **Time Complexity:** Sampling is $O(1)$ per ray step, but requires multiple texture lookups and arithmetic operations to calculate tile indices and interpolate [S1, unofficial]. Ray marching is $O(N)$ where $N$ is the number of steps [S1, unofficial].
*   **Memory Complexity:** $O(N_x \times N_y \times N_z)$ for the raw data, but stored in 2D textures [S1, unofficial]. The source uses `vec2(1024, 1024)` tiles, which may pad the data [S1, unofficial].
*   **Performance:** The source does not provide measured performance metrics. The method is limited by the maximum 2D texture size (e.g., 4096x4096) and the number of available textures if multi-texturing is used for deeper volumes [S1, unofficial].
*   **Strengths:** Compatible with 2D-only texture hardware. Simple indexing logic [S1, unofficial].
*   **Limitations:** Severe artifacts when viewing from non-face-on angles. Limited depth per tile (3 slices) without complex extensions [S1, unofficial]. Hardcoded dimensions in the source example suggest poor generalizability without modification [S1, unofficial].
*   **When to use:** Legacy WebGL environments or hardware without 3D texture support, for small-depth volumes [S1, unofficial].
*   **When not to use:** Applications requiring view-independent quality or arbitrary viewing angles, as non-face-on rays cause severe tiling artifacts [S1, unofficial].

## Background
The method originates from a Stack Overflow question discussing WebGL volume rendering artifacts [S1, unofficial]. The author describes tiling 3D data to a 2D texture by tiling laterally and along RGB channels to render a synthetic sphere [S1, unofficial]. The technique is a workaround for the lack of 3D texture support in WebGL 1.0 [S1, unofficial]. The source code is provided as a complete shader implementation [S1, unofficial].

## Sources
[S1] Volume rendering artefacts when looking along the z-plane, https://stackoverflow.com/questions/28604226/volume-rendering-artefacts-when-looking-along-the-z-plane, fetched 2026-10-27 (unofficial)
