# Line Capsule Primitive

Also called: Capsule Splat, Line Capsule, Screen-Space Capsule Primitive

## Overview
The Line Capsule Primitive renders vector segments as rotationally symmetric splats in screen space, defined by the 2D point-to-segment distance [S1, unofficial]. It serves as the primary geometric primitive for line-based data (such as streamlines or vector fields) in splatting pipelines, offering a balance between visual fidelity and performance [S1, unofficial]. It is preferred over exact volumetric primitives (closed-form 3D Gaussian convolution) because it matches or exceeds visual quality, including in near-axial cases, while costing significantly less per frame [S1, unofficial].

## How it works
**Inputs:**
- Segment endpoints in world space: $\mathbf{p}_1, \mathbf{p}_2$.
- Segment radius (thickness) $r$.
- Opacity $\alpha$ and color $C$ for the segment.
- Camera projection matrix $M_{proj}$ and view matrix $M_{view}$.

**Outputs:**
- A set of screen-space pixels $(u,v)$ with accumulated color and opacity contributions.

**Data Structures:**
The primitive is defined by the screen-space projection of the segment.
1. **Screen-Space Projection:** Transform endpoints $\mathbf{p}_1, \mathbf{p}_2$ using MVP matrix and perspective division to obtain screen coordinates $\mathbf{s}_1, \mathbf{s}_2$.
2. **Bounding Box:** Compute the Axis-Aligned Bounding Box (AABB) covering the segment and its radius $r$ in screen space.
3. **Footprint Function:** For each pixel $(u,v)$ in the AABB, calculate the squared distance $d^2$ to the line segment $\mathbf{s}_1\mathbf{s}_2$.

**Formulas:**
The footprint function $F(u,v)$ is based on the 2D point-to-segment distance $d(u,v)$:
$$ d(u,v) = \min_{t \in [0,1]} \| (u,v) - (\mathbf{s}_1 + t(\mathbf{s}_2 - \mathbf{s}_1)) \| $$
The weight $w$ at pixel $(u,v)$ is determined by the radial profile. For a standard Gaussian-like splat:
$$ w(u,v) = \exp\left(-\frac{d(u,v)^2}{2\sigma^2}\right) $$
where $\sigma$ is related to the radius $r$. The effective opacity and color contribution are:
$$ \alpha_{splat} = \alpha \cdot w(u,v) $$
$$ C_{splat} = C \cdot w(u,v) $$

**Joints and Corners:**
When rendering multiple connected segments (e.g., streamlines), joints are composed using a **deficit rule** [S1, unofficial]. This rule ensures that at corners, the brightness is not doubled (avoiding overexposure) and no gaps appear between segments. The deficit rule adjusts the weight $w$ near the endpoints to compensate for the overlap or separation inherent in simple capsule rasterization.

**Size Policy:**
A per-node size policy determines whether to use the Line Capsule Primitive or a screen-space quad [S1, unofficial].
- **Effective Segment Load:** Calculated as the authored segment count scaled by the on-screen width of the widest segment at the opening framing.
- **Threshold:** If the effective segment load exceeds **2 million**, a screen-space quad is used instead [S1, unofficial].
- **Default:** The capsule is used throughout otherwise.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_capsule_segment(p1_world, p2_world, radius, alpha, color, mvp_matrix):
    # 1. Project endpoints to screen space
    s1 = project_to_screen(p1_world, mvp_matrix)
    s2 = project_to_screen(p2_world, mvp_matrix)
    
    # 2. Compute bounding box
    min_u = min(s1.u, s2.u) - radius
    max_u = max(s1.u, s2.u) + radius
    min_v = min(s1.v, s2.v) - radius
    max_v = max(s1.v, s2.v) + radius
    
    # 3. Rasterize footprint
    for v in range(floor(min_v), ceil(max_v)):
        for u in range(floor(min_u), ceil(max_u)):
            # Calculate distance from pixel center to segment
            d = distance_point_to_segment(u, v, s1, s2)
            
            # Calculate weight (Gaussian profile)
            # sigma is typically radius / sqrt(2) for 1-sigma cutoff
            sigma = radius / 1.414 
            weight = exp(-(d * d) / (2 * sigma * sigma))
            
            # Apply deficit rule for joints if near endpoints
            # (Implementation detail: adjust weight based on proximity to s1/s2)
            if is_near_joint(u, v, s1, s2, radius):
                weight = apply_deficit_rule(weight, s1, s2, u, v)
            
            # 4. Compositing
            alpha_splat = alpha * weight
            color_splat = color * weight
            
            # Front-to-back blending
            # C_out = C_in * (1 - alpha_splat) + C_splat * alpha_splat
            # alpha_out = alpha_in * (1 - alpha_splat) + alpha_splat
            composite_pixel(u, v, alpha_splat, color_splat)

def project_to_screen(point, mvp_matrix):
    # Standard MVP transformation and perspective division
    clip = mvp_matrix * point
    if clip.w == 0: return None
    ndc = clip / clip.w
    # Convert NDC [-1,1] to screen coordinates
    return ScreenCoord(ndc.x, ndc.y)

def distance_point_to_segment(px, py, s1, s2):
    # Vector from s1 to s2
    dx = s2.u - s1.u
    dy = s2.v - s1.v
    # Vector from s1 to point
    fx = px - s1.u
    fy = py - s1.v
    
    # Project point onto line, clamped to [0,1]
    len_sq = dx*dx + dy*dy
    if len_sq == 0: return sqrt(fx*fx + fy*fy)
    t = max(0, min(1, (fx*dx + fy*dy) / len_sq))
    
    # Closest point on segment
    closest_u = s1.u + t * dx
    closest_v = s1.v + t * dy
    
    return sqrt((px - closest_u)**2 + (py - closest_v)**2)
```

## Subtopics

### [Streamline Rendering (Lines)](7718-streamline-rendering-lines.md)
Streamline Rendering (Lines) visualizes vector fields by rendering streamlines as fully modeled cylindrical tubes to represent 3-D structure. It distinguishes itself from basic line rendering by providing volumetric appearance and depth cues, though it incurs higher rendering costs compared to simpler line representations.

### Vector Text Rendering via Strokes
Vector Text Rendering via Strokes renders text by mapping each character to a set of 2D line segments (strokes) in a 1x1 unit square, then transforming them to 3D space and drawing as capsules [S2, unofficial]. It supports 6 orientations and cursor offset for spacing [S2, unofficial].
- **Definition:** Characters are decomposed into hardcoded line segments in a 1x1 grid [S2, unofficial].
- **Steps:**
    1. Initialize `cursorOffset = 0.0f` [S2, unofficial].
    2. For each character `c` in text:
       a. Convert to uppercase [S2, unofficial].
       b. Map 2D stroke coordinates $(x_1,y_1)$ to $(x_2,y_2)$ using `addLine` lambda [S2, unofficial].
       c. `mapCoords` applies scale $s$, offset `cursorOffset`, and orientation transform [S2, unofficial].
       d. `addLine` creates `CapsuleGeometry` and calls `drawCapsule` [S2, unofficial].
       e. Increment `cursorOffset += 1.5f` [S2, unofficial].
- **Layout:**
    - `TextGeometry`: Contains `size` (float), `thickness` (float), `pos` (Vec3), `orientation` (enum), `text` (string) [S2, unofficial].
    - `TextOrientation`: Enum with values `POS_Z`, `NEG_Z`, `POS_X`, `NEG_X`, `POS_Y`, `NEG_Y`, `default` [S2, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
- Time complexity is proportional to the number of pixels in the bounding box of the capsule, which scales with the segment length and radius in screen space.
- Memory complexity is minimal, storing only the segment endpoints and attributes.

**Measured Performance:**
- The capsule primitive differs from the screen-space quad by **1.04–1.11×** on an Apple GPU [S1, unofficial].
- On thin lines on a discrete NVIDIA GPU, the difference is approximately **1.5×** [S1, unofficial].
- The exact volumetric primitive (closed-form convolution) costs **2.7–5×** the screen-space quad per frame [S1, unofficial].

**Strengths and Limitations:**
- **Strengths:** High visual fidelity, including near-axial cases; efficient joint handling via deficit rule; adaptive switching to quads for high load.
- **Limitations:** Refuses volumetric blending because triangles (and by extension, the underlying mesh geometry often associated with these primitives) have zero thickness, presenting no path length for absorption [S1, unofficial]. Refuses additive ladder over arbitrary face order because a prefix is a surface with holes, not a coarser surface [S1, unofficial].

**When to Use:**
- Use for line-based data (streamlines, edges) where visual quality is critical and performance allows.
- Use when the effective segment load is below 2 million.

**When Not to Use:**
- Do not use for volumetric blending or absorption calculations.
- Do not use if the effective segment load exceeds 2 million; switch to screen-space quad.

## Background
The Line Capsule Primitive is part of the geometry primitives and mesh shading system described in the Luxar viewer documentation [S1, unofficial]. It was developed to provide scalable interactive web visualization of multidimensional scientific data, specifically for microscopy and vector fields [S1, unofficial]. The method was chosen over exact volumetric primitives based on blinded visual comparisons and performance benchmarks [S1, unofficial].

## Sources
[S1] Luxar: Gaussian splatting for microscopy and scalable interactive web visualisation of multidimensional scientific data, https://doi.org/10.64898/2026.09.22.753676, fetched 2026-10-26 (unofficial)
[S2] quertzuiop/Volumetric-display, https://github.com/quertzuiop/Volumetric-display, fetched 2026-10-26 (unofficial)
