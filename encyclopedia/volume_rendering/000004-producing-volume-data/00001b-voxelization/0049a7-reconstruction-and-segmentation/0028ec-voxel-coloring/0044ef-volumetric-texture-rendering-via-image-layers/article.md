# Volumetric Texture Rendering via Image Layers

Also called: Image layers representation, Rendering by using the new model of volumetric texture, Texel-based volumetric rendering, Volumetric Texture Rendering with Multi-Directional Slicing, Volumetric Textures Representation Based on Image Layers

## Overview
Volumetric Texture Rendering via Image Layers is a real-time rendering method that represents 3D volumetric textures (texels) as stacks of 2D transparent image layers projected onto polygonal surfaces [S1][S2, book]. It solves the performance bottleneck of traditional ray-casted volumetric textures by exploiting standard graphics hardware (Z-buffer) to composite pre-calculated lighting and shadows, enabling interactive frame rates for complex repetitive scenes [S1][S2, book].

## How it works
### Inputs and Outputs
**Inputs:**
1.  **Reference Volume:** A 3D volumetric texture defined by $N$ layers of size $X \times Y$ [S1]. This volume can be derived from:
    *   If derived from **polygons**: Perform a two-pass fill. First, mark the interior of the object. Second, fill the marked pixels with the correct color [S2, book].
    *   If derived from **implicit surfaces**: Evaluate the implicit function at every voxel of the volume [S2, book].
    *   If derived from **height fields**: Start with a 2D grayscale image $[0-255]$ [S2, book].
2.  **Surface Geometry:** A mesh of boxes defining the surface where texels are mapped [S1]. Each box is defined by $2N$ points: $N$ points for the base and $N$ points for the top [S1].
3.  **View Direction:** The camera view vector $V$ [S1][S2, book].

**Outputs:**
*   A 2D image plane with the final composited scene, rendered in real-time [S1][S2, book].

### Data Structures
**Texel Structure:**
A texel is a stack of $N$ transparent textured polygons (slices) [S2, book].
*   **Layer Format:** Each layer is a 2D image of size $X \times Y$ in RGBA format (Red, Green, Blue, Alpha transparency) [S1].
*   **Content:** The volume contains precalculated colors. Reflectance information is not stored; shading and lighting are fixed during construction [S1].
*   **Height Vectors:** The stack is controlled by height vectors defined at each vertex of the underlying surface polygon [S2, book].

**Box Structure:**
Each box comprises the geometry for one texel instance [S1].
*   **Points:** $2N$ points total [S1].
    *   Base points: $A_0, B_0, C_0$ (and others depending on polygon topology, typically 4 for a quad, but the source generalizes to $N$ points for base/top) [S1].
    *   Top points: $A_{n-1}, B_{n-1}, C_{n-1}$ [S1].
*   **Coordinates:** Each point has space coordinates $(X, Y, Z)$ and texture coordinates $(U, V)$ [S1].
*   **Directions:** Each texel has three orthogonal directions: Normal ($NR$), Tangent ($T$), and Bi-normal ($B$) [S1].

### Numbered Steps

1.  **Construct Reference Volume:**
    *   If derived from **polygons**: Perform a two-pass fill. First, mark the interior of the object. Second, fill the marked pixels with the correct color [S2, book].
    *   If derived from **implicit surfaces**: Evaluate the implicit function at every voxel of the volume. No interior fill phase is needed as implicit surfaces are inherently solid [S2, book].
    *   If derived from **height fields**: Start with a 2D grayscale image $[0-255]$. Calculate normals from the height image gradient (or directly from the analytic Perlin noise function if used) [S2, book]. Use a second image containing pre-calculated lighting to build the texel [S2, book].

2.  **Convert to Image Layers:**
    *   Transform the 3D reference volume into a set of $N$ 2D images (layers) of size $X \times Y$ in RGBA format [S1].
    *   These layers are treated as transparent textures [S1].

3.  **Define Box Geometry:**
    *   For each box, define the base points $(A_0, B_0, C_0)$ and top points $(A_{n-1}, B_{n-1}, C_{n-1})$ [S1].
    *   Calculate the coordinates for section $i$ (where $i$ ranges from $0$ to $n-1$) via linear interpolation:
        $$ A_i = A_0 + \frac{i}{n} (A_{n-1} - A_0) $$
        $$ B_i = B_0 + \frac{i}{n} (B_{n-1} - B_0) $$
        $$ C_i = C_0 + \frac{i}{n} (C_{n-1} - C_0) $$
        *Note: The source text contains a typo stating $A_i = A_0$ in the formula block, but the surrounding context and standard linear interpolation logic confirm the formula above [S1].*

4.  **Select Slice Direction (Grazing Angle Handling):**
    *   To prevent visible gaps between horizontal slices at grazing view angles, store three directions of slices (Normal, Tangent, Bi-normal) [S1][S2, book].
    *   Calculate the dot product (scalar product) between the view direction $V$ and the three texel directions ($NR, T, B$) [S1].
    *   Choose the direction with the largest absolute scalar product [S1].
    *   *Alternative:* Select the direction that minimizes a quality criterion value [S2, book].

5.  **Optimize with Level of Detail (LOD):**
    *   Determine the minimum number of sections $n$ required to maintain constant visual quality based on distance $d$ and vision angle $\alpha$ [S1].
    *   Criterion 1: $H \times \tan(\alpha) < d_0$, where $H$ is the texel height and $d_0$ is a threshold distance [S1]. This implies $n > \frac{H \times \tan(\alpha)}{d_0}$ [S1].
    *   Criterion 2: Define spacing between layers to ensure visual continuity [S1].
    *   If the required number of slices is less than the actual number, perform 3D MIP-mapping: combine two images into one containing the sum of their information to reduce slice count while preserving visual quality [S2, book].

6.  **Render (Projection and Composition):**
    *   For each box $i$:
        *   For each section $n$ (layer) in the box:
            *   Load the texture for the section (using `glBindTexture` and `glTexImage2D` in OpenGL context) [S1].
            *   Project the layer onto the image plane using the Z-buffer [S1].
            *   Compose the projected layer with the preceding result, taking into account the density (alpha) of each pixel [S1].
    *   **Alpha Compositing Formula:**
        When displaying a point on a transparent face:
        $$ C_{screen} = \alpha_{point} \times C_{point} + (1 - \alpha_{point}) \times C_{screen} $$
        Where $C_{screen}$ is the current color in the buffer, $\alpha_{point}$ is the alpha of the point, and $C_{point}$ is the color of the point [S1].
    *   **Z-Buffer Rejection:**
        If the depth of the point is further away from the eye than the Z-buffer value AND the Z-buffer point belongs to a completely opaque polygon, reject the point [S1]. Otherwise, apply the compositing formula [S1].
    *   **Opaque Semi-Polygons:**
        Compose colors by displaying faces back-to-front, respecting depth order relative to the viewpoint [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def dot(v1, v2):
    return sum(a * b for a, b in zip(v1, v2))

def lerp(p0, p1, t):
    return [p0[k] + t * (p1[k] - p0[k]) for k in range(len(p0))]

def project_to_screen(vertices, view_dir, cam_params):
    # [G] Standard projection step
    projected = []
    for v in vertices:
        x, y, z = v
        if z == 0: z = 1e-6
        scale = cam_params.focal_length / z
        sx = (x * scale) + cam_params.cx
        sy = (y * scale) + cam_params.cy
        projected.append((sx, sy, z))
    return projected

def is_opaque(alpha):
    return alpha >= 255.0

def calculate_required_slices(texel_height, alpha_angle, distance, d0):
    """Criterion 1: n > (H * tan(alpha)) / d0"""
    n = math.ceil((texel_height * math.tan(alpha_angle)) / d0)
    return max(1, min(n, texel_height)) # Clamp to valid range

def combine_layers(layer_a, layer_b):
    """3D MIP-mapping: combine two images into one containing the sum of their information."""
    return [(layer_a[i][j][0] + layer_b[i][j][0], 
             layer_a[i][j][1] + layer_b[i][j][1], 
             layer_a[i][j][2] + layer_b[i][j][2], 
             max(layer_a[i][j][3], layer_b[i][j][3])) 
            for i in range(len(layer_a)) for j in range(len(layer_a[0]))]

def render_volumetric_texture(scene_boxes, view_direction, camera_params, d0):
    """
    Renders a scene composed of volumetric texture boxes using image layers.
    """
    width, height = camera_params.screen_width, camera_params.screen_height
    z_buffer_depth = [[-float('inf')] * width for _ in range(height)]
    z_buffer_alpha = [[0.0] * width for _ in range(height)]
    color_buffer = [[(0, 0, 0, 0)] * width for _ in range(height)]

    for box in scene_boxes:
        # 1. Determine best slice direction based on view angle
        scores = [abs(dot(view_direction, box.normal)),
                  abs(dot(view_direction, box.tangent)),
                  abs(dot(view_direction, box.bnormal))]
        best_idx = scores.index(max(scores))
        best_direction = [box.normal, box.tangent, box.bnormal][best_idx]

        # 2. Determine LOD (number of slices to render)
        required_slices = calculate_required_slices(box.height, camera_params.alpha, camera_params.distance, d0)
        total_layers = box.total_layers

        # 3. Render each slice of the box (back-to-front relative to view)
        for i in range(required_slices):
            # Interpolate box vertices for section i
            t = i / total_layers
            vertices = [lerp(box.base_points[k], box.top_points[k], t) for k in range(len(box.base_points))]
            
            # Project to screen
            screen_coords = project_to_screen(vertices, view_direction, camera_params)
            
            # Rasterize and Compose
            for sx, sy, depth in screen_coords:
                if not (0 <= sx < width and 0 <= sy < height): continue
                
                # Get layer data for this pixel (simplified sampling)
                alpha = box.layers[i][int(sy)][int(sx)][3]
                color = box.layers[i][int(sy)][int(sx)][0:3]
                
                # Z-buffer rejection logic per source
                if depth > z_buffer_depth[sx][sy] and is_opaque(z_buffer_alpha[sx][sy]):
                    continue
                
                # Alpha compositing: C_screen = alpha * C_point + (1 - alpha) * C_screen
                current_color = color_buffer[sx][sy]
                new_color = (alpha * color[0] + (1 - alpha) * current_color[0],
                             alpha * color[1] + (1 - alpha) * current_color[1],
                             alpha * color[2] + (1 - alpha) * current_color[2])
                color_buffer[sx][sy] = new_color + (alpha,)
                z_buffer_depth[sx][sy] = depth
                z_buffer_alpha[sx][sy] = alpha

    return color_buffer
```

### Parameters
*   **LOD (Level of Detail):** Accounts for the distance of the observer and the vision angle [S1].
*   **Texel Size:** Typical sizes mentioned are $64 \times 256 \times 256$ [S2, book].
*   **Resolution:** Screen resolution $768 \times 576$ (video resolution) [S2, book].

### Pitfalls
*   **Grazing View Angles:** Horizontal slices cause visible gaps, allowing the viewer to see through the texel [S2, book]. Mitigated by switching to alternative slice directions (Normal, Tangent, Bi-normal) or reducing slice count via MIP-mapping [S2, book].
*   **Fixed Lighting:** Since the volume contains precalculated colors, lighting and shading are fixed during construction [S1].

## Operating characteristics
*   **Time Complexity:** Rendering is significantly faster than ray-casting each voxel along a ray [S1]. The projection of a layer is faster than calculating projection for each voxel along a ray, providing an appreciable time benefit [S1].
*   **Memory Complexity:** Depends on the number of texels and their resolution [S2, book]. A texel of size $64 \times 256 \times 256$ requires storing 64 layers of $256 \times 256$ RGBA images [S2, book]. MIP-mapping increases memory slightly but improves performance [S2, book].
*   **Measured Performance:**
    *   Rendering 96 texels on a sphere (resolution $768 \times 576$) at 3 fps on an SGI O2 [S2, book]. The scene cost 64x2 textured polygons, whereas pure polygons would cost 96,000 polygons [S2, book].
    *   Rendering 16 instances of a bush (3500 triangles, texel size $64 \times 256 \times 256$) at 7 fps on an SGI O2 [S2, book].
    *   Rendering 96 texels on a sphere (196 triangles, Perlin noise height field, texel size $64 \times 256 \times 256$) at ~2 fps on an SGI O2 [S2, book]. This represents a polygon complexity gain of approximately 1000x compared to direct representation [S2, book].
*   **Strengths:**
    *   Real-time performance for complex repetitive scenes [S1].
    *   Exploits graphics hardware capacities (Z-buffer, texture mapping) [S1].
    *   Significant reduction in polygon count compared to direct mesh representation [S2, book].
    *   Supports Level of Detail (LOD) for adaptive quality [S1].
*   **Limitations:**
    *   Lighting and shadows are pre-calculated and fixed; no dynamic lighting interaction within the volume [S1][S2, book].
    *   Quality is lower than ray-traced volumetric textures due to fixed lighting [S2, book].
    *   Requires careful handling of grazing angles to avoid artifacts [S2, book].
*   **When to Use:** Interactive applications requiring realistic rendering of repetitive complex scenes (e.g., fur, grass, foliage) where dynamic lighting within the volume is not critical [S1][S2, book].
*   **When Not to Use:** Scenes requiring dynamic volumetric lighting, shadows cast by the volume onto itself, or non-repetitive, unique volumetric structures [S1][S2, book].

## Background
*   **Origin:** The method was presented by Hemidi Djallel and Djedi Noureddine in 2006 [S1]. It integrates the voxel coloring reconstruction technique into volumetric textures [S1].
*   **History:** Volumetric textures were initially introduced by Kajiya and Kay in 1989 for fur rendering [S1]. The image layers representation adapts the ray-tracing based volumetric texture model (Ney, 1995) to the Z-buffer [S2, book].
*   **Usage:** Used in real-time applications and virtual reality to increase visual complexity of scenes with repetitive elements [S1][S2, book].

## Sources
[S1] Integration of Voxel Colouring Technique in the Volumetric Textures Representation Based on Image Layers, https://doi.org/10.3844/jcssp.2006.600.606, fetched 2026-10-26
[S2] Interactive Volumetric Textures, https://doi.org/10.1007/978-3-7091-6453-2_15, fetched 2026-10-28 (book)
