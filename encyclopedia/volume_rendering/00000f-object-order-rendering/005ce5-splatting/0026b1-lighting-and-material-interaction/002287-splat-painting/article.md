# Splat Painting

Also called: Interactive Splat Editing, Splat Brushing

## Overview
Splat Painting is a direct manipulation technique for editing the appearance of Gaussian Splatting models by applying color changes via a 3D brush [S1]. It solves the problem of post-hoc recolorization, such as restoring faded pigments or adding shadows, without requiring full scene re-optimization [S1]. Unlike methods that reoptimize primitive colors (which preserves texture but may alter shading) or direct painting (which erases shading and texture), Splat Painting achieves sharper boundaries by updating only the parameters of the albedo Gaussians while keeping the shading and residual Gaussians untouched [S2].

## How it works
**Inputs:** A set of 3D Gaussian primitives (centers, covariances, colors, opacities); a spherical brush defined by center, radius, and target color [S1].
**Outputs:** Modified Gaussian primitives with updated color values [S1].

**Data Structures:**
*   **Gaussian Primitive:**
    *   `center`: 3D vector $(x, y, z)$.
    *   `color`: 16-bit per channel (RGB) to support smooth falloff and low opacity brushes [S1].
    *   `opacity`: Scalar.
    *   `covariance`: 3x3 matrix (or quaternion/scale representation).
*   **Brush:**
    *   `center`: 3D vector.
    *   `radius`: Scalar.
    *   `target_color`: 16-bit RGB vector.

**Algorithm:**
1.  **Selection:** Iterate through all Gaussian primitives [S1]. For each primitive $i$ with center $c_i$, calculate the Euclidean distance $d$ to the brush center $b$:
    $$ d = \| c_i - b \|_2 $$
2.  **Intersection Check:** Check whether a splat center intersects with the brush's sphere; if $d \leq \text{radius}$, the primitive is selected for editing [S1].
3.  **Color Update:** Adjust the primitive's color [S1].
    *   *Basic Mode:* Replace the color with the target color [S1].
    *   *Hue/Saturation Mode:* Adjust only hue and saturation to the target color, preserving the original value/brightness to retain texture and ambient occlusion [S1].
    *   *Albedo-Only Mode (Variant):* Update only the parameters of the albedo Gaussians while keeping the shading and residual Gaussians untouched [S2].
4.  **Falloff (Optional):** For smooth edges, apply a falloff function based on $d$ to blend the original color with the target color. The sources note the use of 16-bit channels to support this smooth falloff and low opacity [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def rgb_to_hsv(rgb):
    r, g, b = rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0
    max_c, min_c = max(r, g, b), min(r, g, b)
    l = (max_c + min_c) / 2.0
    if max_c == min_c:
        h = s = 0.0
    else:
        d = max_c - min_c
        s = d / (2.0 - max_c - min_c) if l > 0.5 else d / (max_c + min_c)
        if max_c == r: h = (g - b) / d + (6.0 if g < b else 0.0)
        elif max_c == g: h = (b - r) / d + 2.0
        else: h = (r - g) / d + 4.0
        h /= 6.0
    return (h, s, l)

def hsv_to_rgb(hsv):
    h, s, l = hsv
    if s == 0:
        r = g = b = l
    else:
        max_c = l + s - l * s if l >= 0.5 else l * (1.0 + s)
        min_c = 2.0 * l - max_c
        v = (max_c - min_c) / s
        h = h * 6.0
        sector = int(h)
        f = h - sector
        p = min_c
        q = min_c + f * v
        t = min_c + (1.0 - f) * v
        if sector == 0: r, g, b = max_c, t, p
        elif sector == 1: r, g, b = q, max_c, p
        elif sector == 2: r, g, b = p, max_c, t
        elif sector == 3: r, g, b = p, q, max_c
        elif sector == 4: r, g, b = t, p, max_c
        else: r, g, b = max_c, p, q
    return (int(r * 255), int(g * 255), int(b * 255))

def splat_paint(primitives, brush_center, brush_radius, target_color, mode="basic"):
    """
    primitives: list of Gaussian objects with attributes .center, .color
    brush_center: tuple (x, y, z)
    brush_radius: float
    target_color: tuple (r, g, b) with 16-bit precision
    mode: "basic", "hue_sat", or "albedo_only"
    """
    for prim in primitives:
        dx = prim.center.x - brush_center[0]
        dy = prim.center.y - brush_center[1]
        dz = prim.center.z - brush_center[2]
        distance_sq = dx*dx + dy*dy + dz*dz
        
        if distance_sq <= brush_radius * brush_radius:
            if mode == "basic":
                prim.color = target_color
            elif mode == "hue_sat":
                orig_h, orig_s, orig_v = rgb_to_hsv(prim.color)
                tgt_h, tgt_s, _ = rgb_to_hsv(target_color)
                prim.color = hsv_to_rgb((tgt_h, tgt_s, orig_v))
            elif mode == "albedo_only":
                # [G] Assumes intrinsic decomposition stores albedo separately
                prim.albedo = target_color
            # [G] Smooth falloff blending based on distance is supported by 16-bit channels [S1]
            # Exact falloff function not specified in sources
```

**Edge Cases and Pitfalls:**
*   **Sparse Geometry:** Splat models are sparse; painting detailed features (text, lines) is difficult because individual splats are visible and undersampling occurs [S1].
*   **Clean Surfaces:** Models from images focus splats on high-frequency regions. Clean, single-colored surfaces (e.g., walls) use few splats, preventing detailed color changes [S1].
*   **Color Leaks:** In reconstructions with non-opaque surfaces, splats may contribute to multiple surface parts. Changing appearance can cause color leaks into differently colored areas [S1].

## Subtopics

### Albedo-Only Gaussian Editing
This variant modifies only the albedo parameters of the Gaussian primitives while leaving shading and residual Gaussians untouched [S2]. It is chosen when the goal is to change surface color without altering existing lighting effects (shadows, ambient occlusion) [S2]. It achieves sharper boundaries around the edited area compared to methods that reoptimize all color channels [S2].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of primitives $N$ for the selection phase ($O(N)$) [G]. Basic Splat Painting and SplatShop perform direct updates without optimization, enabling interactive speed [S1, S2].
*   **Memory Complexity:** $O(N)$ to store the primitive data [G]. Undo/redo history poses memory challenges, requiring compact storage of differences to avoid VR stutters [S1].
*   **Strengths:** Interactive speed (no optimization required for direct painting); preserves shading if using intrinsic decomposition [S2].
*   **Limitations:** Cannot create detailed features due to sparse geometry; color leaks on non-opaque surfaces; limited to modifying existing primitives rather than generating new geometry [S1].
*   **When to use:** Quick recolorization, fading restoration, or shadow addition where shading preservation is desired [S1, S2].
*   **When not to use:** When detailed texture addition is required or when the underlying reconstruction is too sparse to support the desired brush strokes [S1].

## Background
Splat Painting originated as a feature within Gaussian Splatting editing tools, specifically discussed in the context of *Splatshop* and intrinsic decomposition methods [S1, S2]. It addresses the limitation of standard Gaussian Splatting, which lacks native editing capabilities for appearance [S1]. The method distinguishes itself from *ReCoGS* (which reoptimizes colors under a mask) and *SplatShop* (which paints directly but erases shading) by offering a middle ground, particularly through albedo-only updates [S2].

## Sources
[S1] Splatshop: Efficiently Editing Large Gaussian Splat Models, https://doi.org/10.1111/cgf.70214, fetched 2026-10-31
[S2] Intrinsic decomposition and editing of 3D Gaussian splats, https://doi.org/10.1145/3804495, fetched 2026-10-27
