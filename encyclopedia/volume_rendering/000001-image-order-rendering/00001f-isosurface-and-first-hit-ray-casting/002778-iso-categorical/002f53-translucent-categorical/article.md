# translucent_categorical

Also called: isosurface rendering for labels

## Overview
Translucent categorical is a volume rendering method for categorical label data that applies surface-based diffuse lighting to make labels appear as solid surfaces, distinct from the default flat translucent rendering [S2, unofficial]. It shares the improved ray traversal logic of [iso_categorical](4049-iso-categorical.md)—which fixes cut surfaces and depth ordering across scales—but differs in shading by treating the label volume as a binary surface for normal estimation rather than using label values directly for color [S1, unofficial][S2, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A 3D integer label map stored as a floating-point texture in the range $[0, 1]$, a lighting configuration (light position and color), and rendering parameters [S2, unofficial].
- Output: A rendered image with shaded, opaque-looking label surfaces [S2, unofficial].

**Data Structures:**
- The label data is normalized to a float texture in $[0, 1]$ [S2, unofficial].
- `u_threshold`: A uniform setting the background level (iso level), defaulting to $0$ [S2, unofficial].
- `u_equality_threshold`: A uniform with a pre-defined value of $0.0001$, used for float equality checks [S2, unofficial].

**Steps:**
1. **Ray Traversal:** Cast a ray through the volume using the shared traversal logic of `iso_categorical` [S1, unofficial]. The ray is shortened by a tiny margin at both ends to prevent rounding errors from reading neighboring voxels when a plane starts exactly on a voxel boundary [S1, unofficial].
2. **Surface Detection:** Treat the image as a binary image by checking if the sampled value `val` differs from the background level [S2, unofficial]. If `u_threshold` is $0$, check `val > 0` [S2, unofficial]. For non-zero backgrounds, use a tolerance check: `abs(val - background_value) < u_equality_threshold` [S2, unofficial].
3. **Normal Estimation:** Calculate the surface normal by computing the gradient of the binary image (foreground $1$, background $0$) at the hit point [S2, unofficial]. Gradient calculation on binary images is difficult and results in poor normal estimation for small protruding blocks [S2, unofficial].
4. **Shading (Diffuse):** Compute diffuse illumination based on the dot product of the estimated normal and the light direction [S2, unofficial].
   - *Hack for Protrusions:* To correct dim diffusive lighting on edges caused by bad normal estimation, a hack detects voxels that protrude into the background [S2, unofficial]. This involves checking neighboring axes: if a neighbor is darker (background) relative to the current value, increment a counter `n_dark_axes` [S2, unofficial]. If `n_dark_axes` indicates a protrusion, adjust the illumination [S2, unofficial].
5. **Shading (Specular):** Specular illumination is excluded because bad normal estimation leads to large sections of surfaces having the same normal, causing them to become overly reflective "big reflectors" [S2, unofficial].
6. **Color Mapping:** The label value is mapped to a color using a colormap [S2, unofficial]. Since the texture is float-based, interpolated values result in weird colors, making interpolated versions difficult to implement correctly [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_translucent_categorical(ray_origin, ray_direction, label_texture, texture_shape, colormap, light_dir, u_threshold=0.0, u_equality_threshold=0.0001, step_size=0.8, t_max=1.0):
    margin = 1e-6
    t = margin
    hit_found = False
    hit_pos = None
    hit_val = None

    # 1. Ray Traversal (shared with iso_categorical)
    while t <= t_max - margin:
        pos = [ray_origin[i] + t * ray_direction[i] for i in range(3)]
        x, y, z = int(pos[0]), int(pos[1]), int(pos[2])
        if 0 <= x < texture_shape[0] and 0 <= y < texture_shape[1] and 0 <= z < texture_shape[2]:
            val = label_texture[x, y, z]
            # 2. Surface Detection
            if abs(val - u_threshold) >= u_equality_threshold:
                hit_found = True
                hit_pos = pos
                hit_val = val
                break
        t += step_size

    if not hit_found:
        return [0.0, 0.0, 0.0, 0.0]

    # 3. Normal Estimation (gradient on binary image)
    grad = [0.0, 0.0, 0.0]
    for axis in range(3):
        pos_p = hit_pos.copy()
        pos_p[axis] += 1.0
        pos_m = hit_pos.copy()
        pos_m[axis] -= 1.0
        px, py, pz = max(0, min(texture_shape[0]-1, int(pos_p[0]))), max(0, min(texture_shape[1]-1, int(pos_p[1]))), max(0, min(texture_shape[2]-1, int(pos_p[2])))
        mx, my, mz = max(0, min(texture_shape[0]-1, int(pos_m[0]))), max(0, min(texture_shape[1]-1, int(pos_m[1]))), max(0, min(texture_shape[2]-1, int(pos_m[2])))
        grad[axis] = label_texture[px, py, pz] - label_texture[mx, my, mz]

    norm_len = (grad[0]**2 + grad[1]**2 + grad[2]**2)**0.5
    if norm_len > 0:
        grad = [g / norm_len for g in grad]
    else:
        grad = [0.0, 0.0, 1.0]

    # 4. Shading (Diffuse) & Protrusion Hack
    n_dark_axes = 0
    for axis in range(3):
        neighbor_pos = hit_pos.copy()
        neighbor_pos[axis] -= 1.0
        nx, ny, nz = max(0, min(texture_shape[0]-1, int(neighbor_pos[0]))), max(0, min(texture_shape[1]-1, int(neighbor_pos[1]))), max(0, min(texture_shape[2]-1, int(neighbor_pos[2])))
        if label_texture[nx, ny, nz] < u_threshold:
            n_dark_axes += 1

    if n_dark_axes > 0:
        grad = [g + 1.0 for g in grad]
        norm_len = (grad[0]**2 + grad[1]**2 + grad[2]**2)**0.5
        if norm_len > 0:
            grad = [g / norm_len for g in grad]

    light_len = (light_dir[0]**2 + light_dir[1]**2 + light_dir[2]**2)**0.5
    light_dir_n = [l / light_len for l in light_dir]
    diffuse = max(0.0, grad[0]*light_dir_n[0] + grad[1]*light_dir_n[1] + grad[2]*light_dir_n[2])
    ambient = 0.2

    # 5. Specular is excluded [S2, unofficial]
    specular = 0.0

    # 6. Color Mapping
    label_idx = int(hit_val * (len(colormap) - 1))
    color = colormap[label_idx]

    return [color[0] * (diffuse + ambient), color[1] * (diffuse + ambient), color[2] * (diffuse + ambient), 1.0]
```

**Parameters:**
- `u_threshold`: Background level (iso level). Default $0$ [S2, unofficial].
- `u_equality_threshold`: Tolerance for float comparison. Default $0.0001$ [S2, unofficial].

**Edge Cases and Pitfalls:**
- **Non-zero background:** Requires tolerance-based comparison `abs(val - background_value) < tolerance` [S2, unofficial].
- **Interpolation:** Casting integer labels to float texture $[0,1]$ and interpolating results in weird colors, making interpolated versions difficult [S2, unofficial].
- **Small protrusions:** Bad normal estimation causes dim diffusive lighting on small protruding blocks [S2, unofficial].

## Subtopics

### [Segmentation Overlay Rendering](15607-segmentation-overlay-rendering.md)
Segmentation Overlay Rendering converts a 3D integer label map into a translucent RGBA volume to composite discrete semantic information over primary anatomical data. Unlike its parent [translucent_categorical](6031-translucent-categorical.md), which shades the first-hit voxel based on categorical properties during ray traversal, this method pre-computes a static overlay volume that is blended in post-compositing or as a secondary pass, allowing the underlying intensity or volume rendering to remain visible through the label boundaries.

## Operating characteristics
- **Performance:** Frame time increases range from $1.1\times$ to $1.8\times$ depending on scene density and view angle [S1, unofficial].
- **Scaling:** The new traversal cost does not depend on step size, unlike the old method which grew with $1/\text{step}$ [S1, unofficial]. Compared to a fine-step old method (step $0.4$), this method is as fast or faster ($0.66\times$ to $1.0\times$) [S1, unofficial]. Dense labels, where rays stop almost immediately, render in under $1$ ms either way [S1, unofficial].
- **Strengths:** Fixes cut surfaces and depth ordering across scales; provides surface-like appearance with diffuse shading [S1, unofficial][S2, unofficial].
- **Limitations:** Poor normal estimation on binary gradients leads to lighting artifacts on small features; specular highlights are excluded due to these artifacts; interpolation is problematic [S2, unofficial].

## Background
This method was introduced in a pull request to add isosurface rendering to the Labels layer in 3D, aiming to make labels look more like real surfaces using lighting [S2, unofficial]. It was developed as part of the napari project [S2, unofficial]. The traversal improvements were later refined in a separate pull request to fix cut surfaces and depth ordering issues in `iso_categorical`, which translucent categorical shares [S1, unofficial].

## Sources
[S1] Fix sawtooth edges and depth of iso_categorical labels rendering, https://github.com/napari/napari/pull/9674, fetched 2026-10-25 (unofficial)
[S2] Add isosurface rendering to Labels, https://github.com/napari/napari/pull/3006, fetched 2026-10-26 (unofficial)
