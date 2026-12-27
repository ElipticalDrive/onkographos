# Decomposition


## Overview
Decomposition is a volume rendering technique that converts a volumetric dataset into geometric primitives, such as spheres or slices, which are placed in space, scaled, and colored based on a data-to-attribute mapping [S1][S2, unofficial]. It is classified among image-order volume rendering methods alongside MIP, X-Ray, and Iso-surface rendering [S1][S2, unofficial]. It differs from [Circle Splat Rendering](2981-circle-splat-rendering.md) and [Voxel Splat Rendering](3730-voxel-splat-rendering.md) by explicitly constructing intermediate geometric representations rather than relying on fixed footprint functions or voxel grids [S1][S2, unofficial].

## How it works
**Inputs:** A volumetric dataset and a mapping function that assigns geometric parameters (position, scale, color) to data values [S1][S2, unofficial].
**Outputs:** A rasterized image composed of accumulated geometric primitives [G].
**Data Structures:** A list of primitives $P_i$, each defined by position $\mathbf{p}_i$, shape parameters (e.g., radius for spheres, dimensions for slices), and attributes (color $C_i$, opacity $\alpha_i$) [G].
**Steps:**
1. **Data Sampling:** Iterate through the volumetric dataset to identify data points that will form primitives [G].
2. **Primitive Generation:** Convert selected data points into geometric primitives, typically spheres or slices [S1][S2, unofficial].
3. **Attribute Mapping:** Apply the mapping to assign position, scale, color, and opacity to each primitive based on the underlying data value [S1][S2, unofficial].
4. **Placement and Scaling:** Position the primitives in 3D space according to their source coordinates and scale them according to the mapping [S1][S2, unofficial].
5. **Rasterization and Compositing:** Rasterize the primitives into an image buffer. Slices are commonly rendered as pseudo-colored textures or height maps [S1][S2, unofficial]. Contributions are accumulated using front-to-back alpha blending:
   $$ C_{out} = C_{in} \cdot (1 - \alpha_{splat}) + C_{splat} \cdot \alpha_{splat} $$
   $$ \alpha_{out} = \alpha_{in} \cdot (1 - \alpha_{splat}) + \alpha_{splat} $$
   where $\alpha_{splat} = \alpha_i \cdot F(u,v)$ and $C_{splat} = C_i \cdot F(u,v)$ [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def decompose_render(volume_data, mapping, width, height):
    primitives = []
    for voxel in volume_data:
        value = voxel.intensity
        position = voxel.coordinates
        # Mapping assigns scale, color, and opacity based on data value [S1][S2, unofficial]
        scale, color, opacity = mapping(value)
        primitives.append({'position': position, 'scale': scale, 'color': color, 'opacity': opacity})
    # Initialize image buffer with transparent background [G]
    image = [[(0.0, 0.0, 0.0, 0.0) for _ in range(width)] for _ in range(height)]
    for p in primitives:
        # Project primitive to screen space and iterate over bounding box [G]
        for u, v in screen_projection(p, width, height):
            # Evaluate spatial footprint weight at pixel (u,v) [G]
            footprint = evaluate_footprint(p, u, v)
            alpha_splat = p['opacity'] * footprint
            c_splat = p['color'] * footprint
            c_in, a_in = image[v][u]
            # Front-to-back alpha compositing [G]
            image[v][u] = (
                c_in[0]*(1-alpha_splat) + c_splat[0],
                c_in[1]*(1-alpha_splat) + c_splat[1],
                c_in[2]*(1-alpha_splat) + c_splat[2],
                a_in*(1-alpha_splat) + alpha_splat
            )
    return image
```

**Edge Cases:** Not given in the sources.

## Subtopics

### [Curve-Skeleton Decomposition](8486-curve-skeleton-decomposition.md)
Represents a volumetric object as a 1D line-like structure (skeleton or centerline) to enable bend, move, re-pose, and sweep transformations. It separates the geometric abstraction from the rendering, enabling fast, minimum-geometric-processing manipulation compared to direct volume deformation. Choose it when interactive manipulation of volumetric data is required.

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Strengths:** Allows for post-processing of the geometric representation (e.g., segmentation) [S1][S2, unofficial].
- **Limitations:** Not given in the sources.

## Background
Decomposition methods were identified as one of the five main image-order volume rendering techniques in early surveys of interactive volume rendering [S1][S2, unofficial]. They are often contrasted with MIP, X-Ray, and Iso-surface rendering [S1][S2, unofficial].

## Sources
[S1] Interactive Volume Rendering with Ray Tracing, https://doi.org/10.2312/egst.20061055, fetched 2026-10-24
[S2] Interactive Volume Rendering Techniques, https://www.scribd.com/document/479714183/Interactive-Volume-Rendering-with-Ray-Tracing, fetched 2026-10-25 (unofficial)
