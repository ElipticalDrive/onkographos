# World-coord-keyed canonical encoding via bidirectional UVW↔RGB atlas

Also called: Bidirectional UVW↔RGB atlas, Byte-perfect identity encoding, Canonical-pass, Position-Color Encoding (RGBUVQXYZ), UVW Mode, UVW↔RGB Atlas Bijection, World-coord-keyed canonical encoding

## Overview
This method collapses spatial identity and color identity into a single coordinate system, mapping 3D voxel coordinates $(u, v, w)$ directly to 2D texture coordinates $(x, y)$ and RGB color values such that the pixel color at any rendered position directly represents the voxel's world coordinates [S1, unofficial]. It solves the problem of complex coordinate transformations during raymarching, picking, or conditioning by enabling $O(1)$ bidirectional lookup between screen-space pixels and world-space voxels without storing an explicit mapping table [S1, unofficial]. Unlike standard voxel engines that separate occupancy, material identity, and geometry, this technique unifies them into coordinate identity, allowing the renderer to perform `position -> color` instead of `voxel -> material -> texture lookup -> color` [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D voxel grid with dimensions $256 \times 256 \times 256$ (total $16,777,216$ voxels) [S1, unofficial].
*   **Output:** A 2D texture atlas of size $4096 \times 4096$ (total $16,777,216$ texels) in RGBA8 format, where each texel's RGB channels encode the voxel coordinates [S1, unofficial].

**Data Structures:**
The atlas is organized into a $16 \times 16$ tile layout [S1, unofficial]. Each tile is a $256 \times 256$ slice representing a constant $w$-value [S1, unofficial]. The tiles are arranged 16-wide across the 4096-wide atlas [S1, unofficial].
*   **Voxel Coordinate:** $(u, v, w)$ where $u, v \in [0, 255]$ and $w \in [0, 255]$ [S1, unofficial].
*   **Atlas Coordinate:** $(x, y)$ where $x, y \in [0, 4095]$ [S1, unofficial].
*   **Color Channel:** Each channel is 8-bit unsigned integer (0–255) [S1, unofficial].

**Formulas:**
The mapping relies on the mathematical coincidence that $256^3 = 4096^2 = 16,777,216$ [S1, unofficial].

Forward mapping (Voxel to Atlas):
$$x = ((w \ \&\ 15) \ll 8) \ |\ u$$
$$y = ((w \gg 4) \ll 8) \ |\ v$$

Inverse mapping (Atlas to Voxel):
$$u = x \ \&\ 255$$
$$v = y \ \&\ 255$$
$$w = (y \gg 8) \times 16 + (x \gg 8)$$

**Parameters:**
*   **Atlas Format:** RGBA8. One byte per axis allows $256^3$ voxels [S1, unofficial].
*   **Color Space:** LinearSRGBColorSpace is used in the canonical pass to skip linear-to-sRGB conversion, ensuring byte-faithful display of voxel coordinates [S1, unofficial].
*   **Tone Mapping:** NoToneMapping is required to prevent filmic curves from shifting the canonical-pass bytes [S1, unofficial].
*   **Frustum Culling:** `frustumCulled` is set to `false` on `InstancedMesh` because computing bounds costs more than the cull saves at voxel counts [S1, unofficial].
*   **Pixel Ratio:** Capped at $\min(\text{devicePixelRatio}, 2)$ to avoid unnecessary supersampling on high-DPI displays [S1, unofficial].

**Execution Steps:**
1. Initialize the renderer with `scene.background = null` and hide the grid so non-voxel pixels remain $(0, 0, 0, 0)$ [S1, unofficial].
2. On mouse movement, compute WebGL pixel coordinates while handling the origin flip [S1, unofficial].
3. Call the synchronous one-pixel readback function `readRenderTargetPixels(rt, x, y, 1, 1, buf)` [S1, unofficial].
4. Extract bytes $(r, g, b)$ from the buffer; these directly represent the voxel coordinates $(u, v, w)$ [S1, unofficial].
5. Perform a hash map lookup using the key `u | (v << 8) | (w << 16)` to retrieve the summary entry [S1, unofficial].

**Pitfalls and Edge Cases:**
*   **Chromatic Convergence:** If XYZ directly encodes RGB space, large spatial regions may unintentionally converge chromatically, causing visible coordinate-gradient artifacts [S1, unofficial]. Mitigation strategies include nonlinear coordinate warping, perceptual transforms, spectral perturbation layers, or remapped color manifolds [S1, unofficial].
*   **Resolution Specificity:** The bijection is specific to the $256^3$ resolution [S1, unofficial]. For other resolutions $\le 256$, the tile layout is recomputed, and any resolution $\le 256$ packs cleanly into $\le 4096^2$ with 1-byte-per-axis identity [S1, unofficial].
*   **Readback Performance:** Synchronous readback causes a GPU stall [S1, unofficial]. It is suitable for inspect-mode UI but causes performance issues for continuous tracking [S1, unofficial]. Asynchronous readback via `PIXEL_PACK_BUFFER` is recommended for production [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def voxel_to_atlas(u: int, v: int, w: int) -> tuple[int, int]:
    """Maps a 3D voxel coordinate (u, v, w) to 2D atlas coordinates (x, y)."""
    x = ((w & 15) << 8) | u
    y = ((w >> 4) << 8) | v
    return x, y

def atlas_to_voxel(x: int, y: int) -> tuple[int, int, int]:
    """Maps 2D atlas coordinates (x, y) back to 3D voxel coordinates (u, v, w)."""
    u = x & 255
    v = y & 255
    w = (y >> 8) * 16 + (x >> 8)
    return u, v, w

def render_canonical_pass(scene, renderer, target):
    """Renders the 'identity atlas' where pixel color equals voxel coordinates."""
    scene.background = (0, 0, 0, 0)
    renderer.render(scene, target)

def decode_voxel_from_pixel(renderer, target, screen_x, screen_y):
    """Reads a single pixel from the framebuffer and decodes voxel coordinates."""
    buf = [0] * 4
    renderer.read_framebuffer_pixel(target, screen_x, screen_y, 1, 1, buf)
    r, g, b, a = buf
    return r, g, b, a

def check_occupancy(occupancy_bitmap: list[list[int]], atlas_x: int, atlas_y: int) -> bool:
    """Checks 1-bit occupancy mask packed 8-voxels-per-byte along X-axis."""
    byte_idx = atlas_x >> 3
    bit_offset = atlas_x & 7
    byte_val = occupancy_bitmap[byte_idx][atlas_y]
    return ((byte_val >> bit_offset) & 1) != 0
```

## Subtopics

### [Byte-depth ladder scaling](24553-byte-depth-ladder-scaling.md)
A strategy that increases the addressable world volume by widening the bit-depth of the RGB color channels, allowing the system to jump from meter-scale to planetary-scale environments while maintaining the "color-is-address" property.

## Operating characteristics
*   **Time Complexity:** Both forward and inverse mappings are $O(1)$, purely arithmetic, and branch-free [S1, unofficial].
*   **Memory Complexity:** The $256^3$ voxel grid fits into a single $4096^2$ RGBA8 texture, requiring approximately 64–100 MB of VRAM [S1, unofficial].
*   **Performance:** Estimated FPS is vsync-locked on any GPU made after 2018, and solid 90 Hz on Quest 3 [S1, unofficial].
*   **Strengths:** Eliminates the need for complex coordinate transformations, sparse-tree traversal, or inverse projection matrices [S1, unofficial]. It reduces metadata overhead by unifying occupancy, material identity, and geometry into coordinate identity [S1, unofficial].
*   **Limitations:** The bijection is hard-coded to specific resolutions (e.g., $256^3$) [S1, unofficial]. Synchronous readback is a bottleneck for continuous tracking [S1, unofficial]. Chromatic artifacts may occur in large spatial regions if not mitigated [S1, unofficial].
*   **When to use:** Ideal for inspect-mode UI, stereoscopic VR output (where left/right eye passes use offset camera origins), and conditioning ControlNet with clean $(u, v, w)$ channels instead of warped RGB [S1, unofficial].
*   **When not to use:** Not suitable for continuous high-frequency tracking without asynchronous readback implementation, or for resolutions that do not fit the $256^3$ to $4096^2$ bijection without modification [S1, unofficial].

## Background
This method is an architectural proposal filed against NVIDIA Toronto's Lyra 2 repo (RFC #61) in 2026, shifting canonical-coord conditioning from frame-keyed to a bidirectional world-coord ↔ RGB atlas [S1, unofficial]. It builds on three older graphics primitives: the G-buffer position pass (deferred shading, Crassin et al. 2008), space-filling-curve volume packing (GigaVoxels et al.), and color-as-ID picking buffers (OpenGL 1.x era) [S1, unofficial]. It is closely related to Lyra 2.0's "warped canonical coordinate" trick but is more general, allowing persistent bidirectional lookup [S1, unofficial].

## Sources
[S1] RFC: World-coord-keyed canonical encoding via bidirectional UVW↔RGB atlas (alternative to frame-keyed Sparse3DCache), https://github.com/nv-tlabs/lyra/issues/60, fetched 2026-10-25 (unofficial)
