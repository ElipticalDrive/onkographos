# WebGL Volume Ray Casting (Slice Tiling)

Also called: 2D slice tiling volume rendering, Mosaic Volume Rendering, Volume Ray Casting in WebGL, Volume Ray Casting with Mosaic Texture and Post-Classification

## Overview
WebGL Volume Ray Casting (Slice Tiling) is a direct volume rendering method adapted for web browsers that replaces native 3D volume textures with a 2D tiling map of volume slices to simulate 3D data while preserving tri-linear interpolation [S1, book]. It solves the problem of rendering volumetric data in environments lacking hardware support for 3D textures by running entirely on the client side, leveraging the GPU's accelerated graphics pipeline while avoiding server-side rendering overhead [S1, book].

## How it works
The method builds on [Direct volume ray casting](19-direct-volume-ray-casting.md) but modifies the data structure and sampling mechanism to accommodate WebGL's texture limitations [S1, book].

**Inputs and Outputs**
*   **Input**: A 3D scalar volume dataset $V$ of dimensions $W \times H \times D$, a 2D tiling map texture $T_{tile}$ constructed from the slices of $V$, camera parameters (origin $\mathbf{o}$, direction $\mathbf{d}$), transfer function $T(V) \rightarrow (\mathbf{c}, \alpha)$, mosaic dimensions (total slices $S$, images per row $M_x$, rows $M_y$), and step count $S$ [S1, book].
*   **Output**: A 2D image buffer containing the composited color $\mathbf{C}_{out}$ and opacity $\alpha_{out}$ for each pixel [S1, book].

**Data Structures**
1.  **2D Tiling Map ($T_{tile}$)**: A 2D texture where the volume slices are arranged in a matrix configuration [S1, book]. Typical sizes are $4096 \times 4096$ for PC and $1024 \times 1024$ for handheld devices [S1, book].
2.  **Ray Parameters**: For each pixel, the entry $t_{near}$ and exit $t_{far}$ parameters of the ray intersecting the volume bounding box, extracted from a two-pass color cube render [S1, book].

**Numbered Steps**
1.  **Data Preprocessing**: Tile all slices of the 3D volume dataset beside each other in a matrix configuration to form a single 2D texture object [S1, book]. Medical datasets are typically reduced to 8 bits per pixel to match WebGL format limitations [S1, book].
2.  **Ray Coordinate Identification (Geometry Pass)**: Render a unit cube with coordinates $(0,0,0)$ to $(1,1,1)$ representing the volume boundary in two passes with modified depth functions [S1, book]. The first pass captures the closest region to the camera (ray start), and the second captures the far region (ray end) [S1, book]. Coordinates are stored in the $r, g, b$ color components of each pixel as 24-bit RGB values [S1, book].
3.  **Ray Generation**: Extract the start and end positions of the ray for each pixel from the previous render passes [S1, book]. Divide the ray interval into $S$ equi-parametric steps [S1, book].
4.  **Volume Value Interpolation**: For each sample point, calculate the slice indices and fractional parts to map the 3D coordinate to the 2D tiling map texture coordinates [S1, book]. Sample the two adjacent slices and perform linear interpolation between them [S1, book].
5.  **Transfer Function Application (Post-Classification)**: Apply the transfer function to the interpolated raw scalar value to obtain color $\mathbf{V}_{rgb}$ and opacity $S_a$ [S1, book]. Post-classification interpolates raw data first, then applies the transfer function, which is considered correct for continuous scalar fields despite higher computational cost [S1, book].
6.  **Compositing and Early Termination**: Accumulate the color and opacity using the front-to-back composition function [S1, book]. The ray is interrupted when the composition reaches the end of the cube or the accumulated alpha $A_a$ reaches its maximum value of 1 [S1, book].

**Formulas**
The algorithm complexity is:
$$
O(M \times S)
$$
where $M$ is the number of pixels to be drawn (resolution width $\times$ height) and $S$ is the number of steps of the ray that traverses the volume [S1, book].

Slice index and coordinate mapping:
$$
s_1 = \lfloor z \cdot S \rfloor, \quad s_2 = s_1 + 1
$$
$$
dx_1 = \text{fract}(s_1/M_x), \quad dy_1 = \text{fract}(s_1/M_y)
$$
$$
dx_2 = \text{fract}(s_2/M_x), \quad dy_2 = \text{fract}(s_2/M_y)
$$
$$
tx_1 = dx_1 + x/M_x, \quad ty_1 = dy_1 + y/M_y
$$
$$
tx_2 = dx_2 + x/M_x, \quad ty_2 = dy_2 + y/M_y
$$
where $x, y$ are the normalized coordinates within the slice ($0 \le x, y \le 1$), and $\text{fract}(\cdot)$ returns the fractional part [S1, book].

Texture sampling and scalar interpolation:
$$
v_1 = \text{tex2D}(tx_1, ty_1), \quad v_2 = \text{tex2D}(tx_2, ty_2)
$$
$$
V_a(x,y,z) = \text{mix}(v_1, v_2, (z \cdot S) - s_1)
$$
where the source notation uses $(x \cdot S) - s_1$ but $x$ corresponds to the slice coordinate $z$ in this context [S1, book].

Accumulation and transfer function:
$$
S_a = V_a \cdot O_f, \quad S_{rgb} = V_{rgb} \cdot S_a \cdot L_f
$$
$$
A_{rgb}^k = A_{rgb}^{k-1} + (1 - A_a^{k-1}) \cdot S_{rgb}
$$
$$
A_a^k = A_a^{k-1} + S_a
$$
where $O_f$ and $L_f$ are general opacity and light factors, and the final pixel alpha $A_a$ is set to 1 at the end of the render process [S1, book].

**Parameters**
*   $M$: Number of pixels to be drawn. Typical resolutions tested: 512px, 1024px, 2048px, 4096px [S1, book].
*   $S$: Number of ray steps. Typical values tested: 30, 80, 140, 200 [S1, book].
*   Texture Size: $4096 \times 4096$ for PC, $1024 \times 1024$ for handheld devices [S1, book].
*   Bit Depth: 8 bits per pixel [S1, book].
*   Mosaic Dimensions: Total slices $S$, images per row $M_x$, rows $M_y$ [S1, book].

**Pitfalls and Edge Cases**
*   **Precision**: Storing ray coordinates in 24-bit RGB color components provides sufficient precision for ray coordinates despite the seemingly small range, due to color interpolation [S1, book].
*   **Shader Compilation Limits**: Browser shader compilers may fail to compile larger shader programs due to inadequate or restricted shader language implementations [S1, book].
*   **Interpolation Overhead**: The use of 2D slice tiling introduces a slight interpolation overhead compared to native 3D textures, though it is minimal and imperceptible in browser environments [S1, book].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def intersect_ray_box(o, d, box_min, box_max):
    # o, d, box_min, box_max are tuples/lists of 3 floats
    t_min = [(box_min[i] - o[i]) / d[i] for i in range(3)]
    t_max = [(box_max[i] - o[i]) / d[i] for i in range(3)]
    t1 = [min(t_min[i], t_max[i]) for i in range(3)]
    t2 = [max(t_min[i], t_max[i]) for i in range(3)]
    t_near = max(t1)
    t_far = min(t2)
    if t_near > t_far:
        return None
    return t_near, t_far

def get_slice_coords(x, y, z, S, Mx, My):
    s1 = int(z * S)
    s2 = s1 + 1
    dx1 = (s1 / Mx) % 1.0
    dy1 = (s1 / My) % 1.0
    dx2 = (s2 / Mx) % 1.0
    dy2 = (s2 / My) % 1.0
    tx1 = dx1 + x / Mx
    ty1 = dy1 + y / My
    tx2 = dx2 + x / Mx
    ty2 = dy2 + y / My
    return (tx1, ty1), (tx2, ty2)

def sample_2D(texture, u, v):
    # Standard 2D texture lookup with tri-linear interpolation
    return texture.lookup(u, v)

def render_webgl_volume(ray_origin, ray_direction, volume_bounds, t_tile, transfer_function, num_steps, S, Mx, My):
    t_near, t_far = intersect_ray_box(ray_origin, ray_direction, volume_bounds.min, volume_bounds.max)
    if t_near is None:
        return (0.0, 0.0, 0.0), 1.0

    step_size = (t_far - t_near) / num_steps
    acc_color = (0.0, 0.0, 0.0)
    acc_alpha = 0.0

    for i in range(num_steps):
        t = t_near + i * step_size
        p = tuple(ray_origin[k] + ray_direction[k] * t for k in range(3))
        x, y, z = p

        # Clamp z to [0, 1] to prevent out-of-bounds slice indices
        z = max(0.0, min(1.0, z))
        
        coords1, coords2 = get_slice_coords(x, y, z, S, Mx, My)
        u1, v1 = coords1
        u2, v2 = coords2

        v1_val = sample_2D(t_tile, u1, v1)
        v2_val = sample_2D(t_tile, u2, v2)
        frac_z = (z * S) - int(z * S)
        Va = mix(v1_val, v2_val, frac_z)

        color, alpha = transfer_function(Va)

        weight = alpha * (1.0 - acc_alpha)
        acc_color = tuple(acc_color[k] + weight * color[k] for k in range(3))
        acc_alpha = acc_alpha + alpha

        if acc_alpha >= 1.0:
            break

    return acc_color, 1.0
```

## Operating characteristics
*   **Time Complexity**: $O(M \times S)$, where $M$ is the number of pixels and $S$ is the number of ray steps [S1, book].
*   **Memory Complexity**: Proportional to the size of the 2D tiling map, which stores $W \times H \times D$ pixels in 2D texture memory [S1, book].
*   **Measured Performance**: Achieved approximately 2 to 3 frames per second on Samsung Galaxy Tab and Galaxy S smartphones using the Fennec mobile browser with a half-resolution Aorta dataset [S1, book].
*   **Strengths**: Runs entirely in the client browser, avoiding server-side rendering overhead and allowing more simultaneous clients [S1, book].
*   **Limitations**: Requires more powerful client hardware. Browser shader compilers may fail to compile larger shader programs. Performance is sensitive to browser implementation details [S1, book].
*   **When to Use**: Web-based volume rendering systems for medical (e.g., Aorta) and radar datasets where server-side rendering is not feasible or desirable [S1, book].

## Background
The method was described by Congote et al. in a 2012 publication [S1, book]. It was implemented in a web-based volume rendering system for medical (Aorta) and radar datasets, tested on the Mozilla Firefox/Fennec mobile browser [S1, book]. The work demonstrated the possibility of rendering volume datasets on handheld devices using web standard technology, re-igniting interest in visualization functions previously reserved for high-end desktop applications [S1, book].

## Sources
[S1] Volume Ray Casting in WebGL, https://www.vicomtech.org/upload/download/publicaciones/20120330_JohnEdgarCongote_ComputerG_inbook_14.pdf, fetched 2026-10-29 (book)
