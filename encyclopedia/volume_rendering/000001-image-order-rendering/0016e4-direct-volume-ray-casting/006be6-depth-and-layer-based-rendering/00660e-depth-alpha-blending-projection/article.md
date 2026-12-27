# Depth Alpha Blending Projection

Also called: Depth-8 Alpha Blending Projection, Depth-aware RGB projection, Two-half alpha blending

## Overview
Depth Alpha Blending Projection renders a 2D projection of a 3D volume by alpha blending voxel values along rays, assuming pre-multiplied alpha [S1, unofficial]. It offers two variants: a grayscale "Depth-8" mode that outputs a single channel, and an RGB mode that splits the ray into two halves for accumulation to approximate depth-aware color blending [S1, unofficial]. It is distinguished from its siblings by its explicit two-half accumulation structure in the RGB variant [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D volume texture, a transformation matrix $T$ defining the ray origin and direction, and loop counts $n_x$ and $n_y$ [S1, unofficial].
*   **Output:** A 2D image buffer [S1, unofficial].

**Data Structures:**
*   **Volume:** Accessed via trilinear interpolation [S1, unofficial]. For RGB, data is accessed via a packed lookup `lut[256*iz + trilinear(x1, y1, z1)]` [S1, unofficial].
*   **Transform Matrix $T$:** A $4 \times 4$ matrix. The relevant components are $T.m[i][j]$ [S1, unofficial].

**Parameters:**
*   $n_z$: The depth dimension used in loop bounds [S1, unofficial].

**Algorithm Steps:**

The method consists of two distinct modes. Both iterate over the image pixels $(x, y)$ [S1, unofficial].

### 1. Depth-8 Alpha Blending Projection (Grayscale)

1.  **Initialize Ray:** For each pixel $y$ in $0 \dots n_y-1$:
    *   Calculate start point $p_0$ at $(0, y, (n_z-1)/2.0)$ using transform $T$ [S1, unofficial].
    *   Extract initial coordinates $x_0, y_0, z_0$ from $p_0$ [S1, unofficial].
    *   Extract forward step vector $(dx, dy, dz)$ from $T.m[0][0], T.m[1][0], T.m[2][0]$ [S1, unofficial].
    *   Extract backward step vector $(dxd, dyd, dzd)$ from $-T.m[0][2], -T.m[1][2], -T.m[2][2]$ [S1, unofficial].
2.  **Accumulate Backwards:**
    *   Initialize `alpha = 1.0`, `gray = 0.0` [S1, unofficial].
    *   Set current position $x_1 = x_0, y_1 = y_0, z_1 = z_0$ [S1, unofficial].
    *   Loop $i_z$ from $0$ to $n_z-1$:
        *   Get voxel value `here` = trilinear interpolation at $(x_1, y_1, z_1)$ divided by $255.0$ [S1, unofficial].
        *   Compute effective alpha: $h_{alpha} = \sqrt{here}$ [S1, unofficial].
        *   Update gray value: $gray = here \cdot h_{alpha} + gray \cdot (1 - h_{alpha})$ [S1, unofficial].
        *   Increment position: $x_1 \leftarrow x_1 + dxd$, $y_1 \leftarrow y_1 + dyd$, $z_1 \leftarrow z_1 + dzd$ [S1, unofficial].
3.  **Write Output:**
    *   Compute final intensity: $val = 255.99 \cdot gray / alpha$ [S1, unofficial].
    *   Write `lut[uint8_t(val)]` to `dest` [S1, unofficial].
    *   Increment ray start: $x_0 \leftarrow x_0 + dx$, $y_0 \leftarrow y_0 + dy$, $z_0 \leftarrow z_0 + dz$ [S1, unofficial].

### 2. Depth Alpha Blending Projection (RGB)

1.  **Initialize Ray:** For each pixel $y$ in $0 \dots n_y-1$:
    *   Calculate start point $p_0$ at $(0, y, (n_z-1)/2.0)$ using transform $T$ [S1, unofficial].
    *   Extract initial coordinates $x_0, y_0, z_0$ from $p_0$ [S1, unofficial].
    *   Extract forward step vector $(dx, dy, dz)$ from $T.m[0][0], T.m[1][0], T.m[2][0]$ [S1, unofficial].
    *   Extract backward step vector $(dxd, dyd, dzd)$ from $-T.m[0][2], -T.m[1][2], -T.m[2][2]$ [S1, unofficial].
2.  **Accumulate First Half (Front):**
    *   Initialize $a=0, r=0, g=0, b=0$ [S1, unofficial].
    *   Set current position $x_1 = x_0, y_1 = y_0, z_1 = z_0$ [S1, unofficial].
    *   Loop $i_z$ from $0$ to $n_z/2$ (first half):
        *   Get `herergb` from `lut[256*i_z + trilinear(x1, y1, z1)]` [S1, unofficial].
        *   Extract normalized RGB channels $r_h, g_h, b_h$ [S1, unofficial].
        *   Compute effective alpha: $a_h = b_h \cdot b_h$ [S1, unofficial].
        *   Update color and alpha:
            $$r = r_h \cdot a_h + r \cdot (1 - a_h)$$
            $$g = g_h \cdot a_h + g \cdot (1 - a_h)$$
            $$b = b_h \cdot a_h + b \cdot (1 - a_h)$$
            $$a = a_h + a \cdot (1 - a_h)$$
        *   Increment position: $x_1 \leftarrow x_1 + dxd$, etc. [S1, unofficial].
3.  **Accumulate Second Half (Back):**
    *   Loop $i_z$ from $n_z/2+1$ to $n_z-1$ (second half):
        *   Get `herergb` [S1, unofficial].
        *   Extract $r_h, g_h, b_h$ [S1, unofficial].
        *   Compute effective alpha: $a_h = b_h \cdot b_h$ [S1, unofficial].
        *   Update color and alpha using the standard front-to-back blending formula with the accumulated front alpha:
            $$r = r + r_h \cdot a_h \cdot (1 - a)$$
            $$g = g + g_h \cdot a_h \cdot (1 - a)$$
            $$b = b + b_h \cdot a_h \cdot (1 - a)$$
            $$a = a + a_h \cdot (1 - a)$$
        *   Increment position: $x_1 \leftarrow x_1 + dxd$, etc. [S1, unofficial].
4.  **Write Output:**
    *   Convert accumulated $r, g, b$ to 8-bit integers: $r_1 = \lfloor 255.99 \cdot r \rfloor$, etc. [S1, unofficial].
    *   Write result as 32-bit integer: `0xff000000u + b1 + 256u*g1 + 65536u*r1` to `dest` [S1, unofficial].
    *   Increment ray start: $x_0 \leftarrow x_0 + dx$, etc. [S1, unofficial].

**Formulas:**
The core blending equation for the RGB mode's second half is:
$$outA = frontA + backA \cdot (1 - frontA)$$
$$outRGB = frontRGB + backRGB \cdot (1 - frontA)$$
where $frontA$ is the accumulated alpha from the first half, and $backA, backRGB$ are the contributions from the current voxel in the second half [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Alpha Definition:** The method assumes the volume's alpha channel (or the 4th component in RGB lookup) represents density/transmittance [S1, unofficial].
*   **Half-Split Boundary:** The split occurs at index $n_z/2$ for the first half and $n_z/2+1$ for the second half [S1, unofficial].
*   **Precision:** Accumulation is done in floating point. Final conversion uses `255.99` to handle rounding correctly for 8-bit output [S1, unofficial].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def trilinear(volume, x, y, z):
    # Returns 0.0 for out-of-bounds coordinates
    if not (0 <= x < volume.shape[2] and 0 <= y < volume.shape[1] and 0 <= z < volume.shape[0]):
        return 0.0
    x0, y0, z0 = int(math.floor(x)), int(math.floor(y)), int(math.floor(z))
    x1, y1, z1 = min(x0 + 1, volume.shape[2] - 1), min(y0 + 1, volume.shape[1] - 1), min(z0 + 1, volume.shape[0] - 1)
    sx, sy, sz = x - x0, y - y0, z - z0
    v00 = volume[z0][y0][x0] * (1 - sx) + volume[z0][y0][x1] * sx
    v01 = volume[z0][y1][x0] * (1 - sx) + volume[z0][y1][x1] * sx
    v10 = volume[z1][y0][x0] * (1 - sx) + volume[z1][y0][x1] * sx
    v11 = volume[z1][y1][x0] * (1 - sx) + volume[z1][y1][x1] * sx
    v0 = v00 * (1 - sy) + v01 * sy
    v1 = v10 * (1 - sy) + v11 * sy
    return v0 * (1 - sz) + v1 * sz

def extract_rgb(packed):
    rh = ((packed >> 16) & 0xFF) / 255.0
    gh = ((packed >> 8) & 0xFF) / 255.0
    bh = (packed & 0xFF) / 255.0
    return rh, gh, bh

def depth_alpha_blending_grayscale(volume, transform, nx, ny, nz, lut):
    dest = [0] * (nx * ny)
    dx, dy, dz = transform.m[0][0], transform.m[1][0], transform.m[2][0]
    dxd, dyd, dzd = -transform.m[0][2], -transform.m[1][2], -transform.m[2][2]

    for iy in range(ny):
        p0 = transform.apply(0, iy, (nz - 1) / 2.0)
        x0, y0, z0 = p0.x, p0.y, p0.z
        for ix in range(nx):
            alpha = 1.0
            gray = 0.0
            x1, y1, z1 = x0, y0, z0
            for iz in range(nz):
                here = trilinear(volume, x1, y1, z1) / 255.0
                halpha = math.sqrt(here)
                gray = here * halpha + gray * (1.0 - halpha)
                x1 += dxd
                y1 += dyd
                z1 += dzd
            dest[iy * nx + ix] = lut[int(255.99 * gray / alpha)]
            x0 += dx
            y0 += dy
            z0 += dz
    return dest

def depth_alpha_blending_rgb(volume, transform, nx, ny, nz, lut):
    dest = [0] * (nx * ny)
    dx, dy, dz = transform.m[0][0], transform.m[1][0], transform.m[2][0]
    dxd, dyd, dzd = -transform.m[0][2], -transform.m[1][2], -transform.m[2][2]

    for iy in range(ny):
        p0 = transform.apply(0, iy, (nz - 1) / 2.0)
        x0, y0, z0 = p0.x, p0.y, p0.z
        for ix in range(nx):
            a, r, g, b = 0.0, 0.0, 0.0, 0.0
            x1, y1, z1 = x0, y0, z0
            half = nz // 2
            for iz in range(half + 1):
                val = trilinear(volume, x1, y1, z1)
                packed = (iz << 8) | int(val)
                rh, gh, bh = extract_rgb(packed)
                ah = bh * bh
                r = rh * ah + r * (1.0 - ah)
                g = gh * ah + g * (1.0 - ah)
                b = bh * ah + b * (1.0 - ah)
                a = ah + a * (1.0 - ah)
                x1 += dxd; y1 += dyd; z1 += dzd
            for iz in range(half + 1, nz):
                val = trilinear(volume, x1, y1, z1)
                packed = (iz << 8) | int(val)
                rh, gh, bh = extract_rgb(packed)
                ah = bh * bh
                r = r + rh * ah * (1.0 - a)
                g = g + gh * ah * (1.0 - a)
                b = b + bh * ah * (1.0 - a)
                a = a + ah * (1.0 - a)
                x1 += dxd; y1 += dyd; z1 += dzd
            r1 = int(255.99 * r)
            g1 = int(255.99 * g)
            b1 = int(255.99 * b)
            dest[iy * nx + ix] = 0xff000000 | b1 | (g1 << 8) | (r1 << 16)
            x0 += dx; y0 += dy; z0 += dz
    return dest
```

## Operating characteristics
*   **Time Complexity:** $O(N_x \cdot N_y \cdot N_z)$ for both variants, as every voxel along every ray is visited [G].
*   **Memory Complexity:** $O(1)$ auxiliary space per pixel, excluding the volume storage [G].
*   **Strengths:** Simple to implement; provides a depth-aware projection without full ray marching; the two-half split allows for different weighting of front vs. back surfaces [S1, unofficial].
*   **Limitations:** The square root alpha assumption is non-standard and may require pre-processing of volume data; the hard split at $N_z/2$ is arbitrary and may not align with semantic object boundaries; no shadowing or lighting calculations [S1, unofficial].

## Background
The method is documented in the provided source notes [S1, unofficial]. It is a specific instance of layer-based rendering, building on the principles of [Depth and Layer-Based Rendering](20975-depth-and-layer-based-rendering.md).

## Sources
[S1] wagenadl/gvox, https://github.com/wagenadl/gvox, fetched 2026-10-28 (unofficial)
