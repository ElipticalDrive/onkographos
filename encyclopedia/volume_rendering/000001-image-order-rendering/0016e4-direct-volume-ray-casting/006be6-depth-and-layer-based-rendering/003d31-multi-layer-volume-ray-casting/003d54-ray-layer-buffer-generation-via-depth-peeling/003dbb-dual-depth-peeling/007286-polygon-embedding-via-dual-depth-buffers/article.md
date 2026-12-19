# Polygon Embedding via Dual Depth Buffers

Also called: Dual Depth Buffer Polygon Embedding

## Overview
Polygon Embedding via Dual Depth Buffers is a technique for integrating opaque or translucent polygonal geometry into volume rendering by inserting polygon images pixel-by-pixel between volume samples along rays [S1]. It uses two depth buffers to define a specific depth interval $[D_0, D_1)$ for volume sampling, effectively "slicing" the volume ray to leave gaps for polygon layers [S1].

## How it works
**Inputs:**
- Volume dataset [S1].
- Sequence of polygon layers, each represented by a color buffer and a depth buffer [S1].
- Initial foreground depth $D_{fg}$ [S1].

**Outputs:**
- Final composite image with polygons embedded within the volume [S1].

**Data Structures:**
- Two depth buffers, $D_0$ and $D_1$, of size matching the screen resolution [S1].
- Color buffers for storing polygon images and the accumulating volume result [S1].

**Parameters:**
- Depth range $[D_0, D_1)$: $D_0$ is the back depth (start of volume sampling), $D_1$ is the front depth (end of volume sampling) [S1].

**Steps:**
1. **Initialization:** Set $D_0$ to the depth of the foreground. Load the depth buffer of the first polygon layer into $D_1$ [S1].
2. **Volume Rendering:** Render the volume for the current depth range $[D_0, D_1)$. Samples $(x_s, y_s, z_s)$ are included if they satisfy the depth test:
   $$ D_0[x_s, y_s] \leq D(x_s, y_s, z_s) < D_1[x_s, y_s] $$
   where $D_0[x_s, y_s]$ and $D_1[x_s, y_s]$ are the values in the depth buffers at pixel $(x_s, y_s)$, and $D(x_s, y_s, z_s)$ is the depth of the volume sample [S1].
3. **Blending:** Blend the color buffer of the current polygon layer behind the image produced by the volume-rendering pass [S1].
4. **Iteration:** For subsequent layers, replace $D_0$ with the contents of $D_1$. Load the depth buffer of the next polygon layer into $D_1$. Initialize the rays for the next volume pass to the blended image from the previous pass [S1].
5. **Repeat:** Steps 2–4 are repeated for each polygon layer [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def polygon_embedding(volume_data, polygon_layers, screen_width, screen_height, foreground_depth):
    # Initialize depth buffers D0 and D1
    D0 = [[foreground_depth] * screen_width for _ in range(screen_height)]
    D1 = [[0.0] * screen_width for _ in range(screen_height)]

    # Initialize accumulated color buffer
    current_image = [[(0.0, 0.0, 0.0, 0.0)] * screen_width for _ in range(screen_height)]

    for poly_color, poly_depth in polygon_layers:
        # Load next polygon depth into D1
        D1 = [row[:] for row in poly_depth]

        # Render volume for range [D0, D1)
        # For each pixel, cast ray and include sample at depth d only if D0[y][x] <= d < D1[y][x]
        volume_image = cast_rays_with_depth_test(current_image, volume_data, D0, D1)

        # Blend polygon color behind the volume result
        blended_image = alpha_composite_behind(poly_color, volume_image)

        # Update current image for next pass
        current_image = blended_image

        # Update D0 for next iteration
        D0 = [row[:] for row in D1]

    return current_image

def cast_rays_with_depth_test(initial_image, volume_data, D0, D1):
    # Standard volume ray casting: for each pixel, step through volume samples.
    # Accumulate color/opacity along the ray.
    # Skip samples where depth d fails D0[y][x] <= d < D1[y][x].
    # The sources do not provide the exact accumulation loop; standard ray casting applies [G]
    return initial_image

def alpha_composite_behind(src, dst):
    # Standard over operator: dst is blended behind src
    return [(s[0]*s[3] + d[0]*(1-s[3]), s[1]*s[3] + d[1]*(1-s[3]), s[2]*s[3] + d[2]*(1-s[3]), 1.0)
            for row_s, row_d in zip(src, dst) for s, d in zip(row_s, row_d)]
```

**Edge Cases and Pitfalls:**
- The process must be repeated for every change in view direction, model transformation, or other parameters affecting depth [S1].
- Precision issues may arise if depth buffers do not have sufficient resolution to distinguish between volume samples and polygon depths [G].
- The method assumes polygon layers are sorted by depth [G].

## Operating characteristics
- **Time Complexity:** Linear in the number of polygon layers $N$, as each layer requires a separate volume rendering pass and blending step [S1].
- **Memory Complexity:** Requires storage for two depth buffers and color buffers for intermediate results [S1].
- **Strengths:** Simple to implement if the volume renderer supports depth-based sample culling; allows arbitrary polygon geometry to be embedded [S1].
- **Limitations:** Requires $N$ passes for $N$ layers; sensitive to depth precision; must be re-executed for every view change [S1].
- **When to use:** When integrating a small number of polygonal objects into a volume render, and the volume renderer supports efficient depth-based skipping [S1].

## Background
The technique is described in the context of the VolumePro 1000 hardware renderer, which supports dual depth buffers and flexible depth tests [S1].

## Sources
[S1] Shear-image order ray casting volume rendering, https://doi.org/10.1145/641480.641510, fetched 2026-10-31
