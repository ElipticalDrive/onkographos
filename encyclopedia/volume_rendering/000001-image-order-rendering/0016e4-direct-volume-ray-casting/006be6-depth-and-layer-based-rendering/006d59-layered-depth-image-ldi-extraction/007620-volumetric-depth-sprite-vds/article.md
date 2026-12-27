# Volumetric Depth Sprite (VDS)

Also called: Layered Depth Image (LDI) representation

## Overview
Volumetric Depth Sprite (VDS) is an image-based representation of a solid shape's volume, designed to enable fast point-in-volume tests on arbitrary 3D solids [S1]. It extends the Layered Depth Image (LDI) concept by storing depth values along viewing rays aligned towards the negative z-axis within a 3D texture [S1]. Unlike standard LDI extraction which focuses on view-dependent rendering, VDS is optimized for volumetric parity testing, allowing a point to be classified as inside or outside a volume by counting depth layer crossings [S1]. The pre-processing creation of a VDS is offline, while the subsequent parity test executes in real-time [S1].

## How it works
### Inputs and Outputs
**Input:** A static 3D mesh $S$ defined in world coordinates [S1].
**Output:** A Volumetric Depth Sprite structure $VDS_S$ containing the sprite's position, transformation matrix, layered depth image data, and depth complexity [S1].

### Data Structures
The VDS structure is defined as:
$$ VDS_S = (P_S, M_S, LDI_S, d_S) $$

*   $P_S \in \mathbb{R}^3$: The position of the sprite in world coordinates [S1].
*   $M_S$: A matrix representing linear transformations (rotation and scaling) of the VDS [S1].
*   $LDI_S$: The layered depth image data, stored as a 3D texture [S1].
*   $d_S \in \mathbb{N} \setminus \{0, 1\}$: The depth complexity of shape $S$, representing the maximum number of intersections any ray parallel to the z-axis makes with the mesh [S1].

**3D Texture Layout:**
*   **Dimensions:** Width $w$, Height $h$, Depth $d_S$ [S1].
*   **Format:** Luminance texture format with a single 32-bit floating-point channel [S1].
*   **Interpolation:** Nearest neighbor [S1].
*   **Border:** Set to 1 for each color component [S1].
*   **Wrap Mode:** Clamp to border [S1].

### Pre-processing Steps
The VDS is generated via a pre-processing step using multipass Render-to-Texture (RTT) [S1].

1.  **Transformation:** Transform the shape $S$ into the unit volume $[0, 1]^3$ [S1]. Set up an orthogonal projection covering this unit volume and adjust the near and far clipping planes accordingly [S1].
2.  **Texture Setup:** Determine the depth complexity $d_S$ of the shape [S1]. Create a 3D texture with dimensions $w \times h \times d_S$ [S1]. Configure nearest neighbor interpolation, set the texture border to 1, and set the wrap mode to clamp to border [S1]. Use the luminance format with a single 32-bit floating-point channel to bound texture size [S1].
3.  **Depth Peeling:** Perform depth peeling on the solid $S$ using RTT [S1]. For each slice $i$ of the 3D texture (where $0 \le i < d_S$), render the $i$-th depth layer [S1]. Linearize the depth values using an inverse W-buffer before storing them in the texture [S1].

### Sampling and Ray Marching
To obtain a depth value $d_i \in [0, 1] \subset \mathbb{R}$, $0 \le i \le d_S - 1$ in the $i$-th depth layer for the 2D point $(s, t)$, we sample the 3D texture in LDI texture space with the coordinate $(s, t, (1/d_S) \cdot i)$ [S1].

The Volumetric Parity Test (VPT) classifies a point $P \in \mathbb{R}^3$ relative to the volume [S1]. In the ray-marching implementation, the parity of the test swaps if the ray passes a depth layer [S1]. This enables efficient point-in-volume classification on programmable pipeline stages [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def identity_matrix():
    return [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]

def transform_point(matrix, point):
    # [G] Standard 4x4 matrix-vector multiplication for affine transformation
    return (matrix[0][0]*point.x + matrix[0][1]*point.y + matrix[0][2]*point.z + matrix[0][3],
            matrix[1][0]*point.x + matrix[1][1]*point.y + matrix[1][2]*point.z + matrix[1][3],
            matrix[2][0]*point.x + matrix[2][1]*point.y + matrix[2][2]*point.z + matrix[2][3])

def generate_vds(mesh, width=1024, height=1024):
    # Step 1: Transform shape to unit volume [0, 1]^3
    unit_mesh = mesh.transform_to_unit_volume() # [G] Scale and translate mesh vertices to [0,1]^3
    projection = {"type": "orthogonal", "near": 0.0, "far": 1.0}

    # Step 2: Determine depth complexity d_S and create 3D texture
    d_S = mesh.compute_max_z_intersections() # [G] Count maximum intersections along viewing ray
    if d_S < 2:
        d_S = 2 # [G] Fallback to avoid degenerate texture, though evidence specifies d_S >= 2
    texture = {"width": width, "height": height, "depth": d_S, "format": "luminance_32bit_float", "data": [[[0.0]*width for _ in range(height)] for _ in range(d_S)]}
    texture["interpolation"] = "nearest"
    texture["border"] = 1.0
    texture["wrap_mode"] = "clamp_to_border"

    # Step 3: Depth peeling via Render-to-Texture
    # [G] The source does not provide rasterization code. Standard depth peeling renders each slice i using RTT.
    for i in range(d_S):
        # [G] Placeholder for GPU depth peeling pass; outputs linearized depth values in [0,1]
        texture["data"][i] = [[0.0]*width for _ in range(height)]

    return {"position": (0.0, 0.0, 0.0), "matrix": identity_matrix(), "ldi_data": texture, "depth_complexity": d_S}

def volumetric_parity_test(vds, point_world):
    # Transform point to LDI texture space
    point_local = transform_point(vds["matrix"], point_world)
    s, t = point_local.x, point_local.y
    if not (0 <= s <= 1 and 0 <= t <= 1):
        return 0 # OUTSIDE

    parity = 0
    d_S = vds["depth_complexity"]
    # Iterate over each depth layer slice
    for i in range(d_S):
        # Sample depth at (s, t, (1/d_S) * i) as specified in the evidence
        z_coord = i / d_S
        layer_idx = int(z_coord * d_S)
        if layer_idx < d_S:
            # Sample texture; border value is 1.0
            depth_val = vds["ldi_data"]["data"][layer_idx][int(t * vds["ldi_data"]["height"])][int(s * vds["ldi_data"]["width"])]
            if depth_val != 1.0:
                parity ^= 1 # Parity swaps if the ray passes a depth layer
    return 1 if parity == 1 else 0 # 1: INSIDE, 0: OUTSIDE
```

### Parameters and Edge Cases
*   **Texture Resolution:** $1024^2$ pixels is recommended for fairly high quality [S1]. Lower resolutions like $128^2$ may fail for complex non-convex solids [S1].
*   **Undersampling Artifacts:** Planes nearly parallel to the LDI direction (z-axis) produce fuzzy edges [S1]. Mitigation involves applying multisampling to increase the number of samples [S1].
*   **Static Mesh Limitation:** The approach is limited to static meshes [S1]. Animated shapes require re-computation of the VDS, which cannot be done in real-time for complex shapes with high texture resolution [S1].
*   **Precision:** The accuracy of the volume test depends on the texture resolution, but larger texture resolution does not improve the quality significantly [S1].

## Subtopics

### [Volumetric Parity Test](23789-volumetric-parity-test.md)
A real-time algorithm that classifies a 3D point as inside or outside a solid volume represented by a VDS. It solves pixel-precise clipping against multiple arbitrary-shaped meshes in a single pass, avoiding expensive multi-pass image-based CSG approaches. Unlike siblings, it performs classification via a parity-swap ray march through the VDS's layered depth layers, enabling efficient implementation in programmable pipeline stages. Choose it for real-time point-in-volume tests on static meshes.

## Operating characteristics
*   **Time Complexity:** VDS creation takes up to two seconds per shape, depending on depth complexity and texture dimension [S1]. This pre-processing time is significant and prevents real-time updates for animated meshes [S1].
*   **Memory Complexity:** The space complexity is high, proportional to $w \times h \times d_S$ [S1]. For $1024^2$ resolution and high depth complexity, this can be substantial [S1].
*   **Performance:** Once generated, the Volumetric Parity Test (VPT) can be implemented efficiently on modern GPU hardware (Shader Model 3.0 compliant) for real-time point-in-volume tests [S1].
*   **Strengths:** Fast real-time volumetric tests for arbitrary 3D solids; efficient GPU implementation [S1].
*   **Limitations:** High space complexity; limited to static meshes; undersampling artifacts for parallel planes; precision depends on texture resolution [S1].

## Background
The concept of Layered Depth Images (LDIs) was introduced by Seidel et al. [SGwHS98], representing a scene from a single camera view with multiple pixels along each line of sight [S1]. The size of the representation grows linearly with the observed depth complexity [S1]. Depth peeling for order-independent transparency was introduced by Cabral et al. [Cas01] [S1]. The Volumetric Depth Sprite (VDS) extends these concepts to perform real-time volumetric tests, as presented in [S1].

## Sources
[S1] Real-Time Volumetric Tests Using Layered Depth Images, https://doi.org/10.2312/egs.20081019, fetched 2026-10-26
