# Front-to-Back Ray Casting with Iso-value Thresholding

Also called: RayCastSimplePS, Simple Volume Ray Casting, Standard Ray Casting with Iso-value Thresholding

## Overview
Front-to-Back Ray Casting with Iso-value Thresholding is a direct volume rendering technique that accumulates color and opacity along a ray, restricting contribution to samples where the scalar density exceeds a specific iso-value threshold [S3, unofficial]. Unlike standard ray casting which blends all samples, this method acts as a density filter, rendering only structures above the threshold [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input**: A 3D scalar volume texture $V$, a 1D transfer function texture $T$, 2D precomputed front/back intersection textures $F$ and $B$, camera parameters (pixel position, ray direction), and rendering parameters: `IsoValue`, `SampleDist`, `Iterations`, `BaseSampleDist`, and `ActualSampleDist` [S3, unofficial].
*   **Output**: Final pixel color and accumulated opacity [S3, unofficial].

**Data Structures**
1.  **Volume Texture ($V$)**: 3D texture with linear filtering and border address mode using border color $(1, 0, 0, 1)$ [S3, unofficial].
2.  **Transfer Function Texture ($T$)**: 1D texture with linear filtering and clamp address mode, mapping scalar density to $(\mathbf{c}, \alpha)$ [S3, unofficial].
3.  **Front/Back Textures ($F, B$)**: 2D textures with linear filtering and border address mode using border color $(0, 0, 0, 0)$, storing the entry and exit points of the ray through the volume bounding box for each pixel [S3, unofficial].
4.  **Accumulator (`dst`)**: RGBA vector initialized to $(0, 0, 0, 0)$ [S3, unofficial].

**Parameters**
*   **IsoValue**: The threshold density value for rendering. Typical value: $0.0$ (compared against `value.a * 255.0`) [S3, unofficial].
*   **SampleDist**: Distance between samples along the ray. Typical value: $0.5$ [S3, unofficial].
*   **Iterations**: Maximum number of samples per ray [S3, unofficial].
*   **BaseSampleDist**: Reference sample distance used for opacity correction. Not given in the sources.
*   **ActualSampleDist**: Actual physical distance between samples, derived from view geometry. Not given in the sources.

**Steps**
1.  **Ray Setup**: For each pixel, calculate projective texture coordinates: $\text{texC} = \text{input.pos.xy} / \text{input.pos.w}$, $\text{texC}.x = 0.5 \cdot \text{texC}.x + 0.5$, $\text{texC}.y = -0.5 \cdot \text{texC}.y + 0.5$ [S3, unofficial].
2.  **Intersection Retrieval**: Retrieve front and back intersection points from 2D textures: $\mathbf{p}_{\text{front}} = F.\text{sample}(\text{texC}).xyz$, $\mathbf{p}_{\text{back}} = B.\text{sample}(\text{texC}).xyz$ [S3, unofficial].
3.  **Direction Calculation**: Compute normalized ray direction $\mathbf{d} = \text{normalize}(\mathbf{p}_{\text{back}} - \mathbf{p}_{\text{front}})$ [S3, unofficial].
4.  **Initialization**: Set current position $\mathbf{p} = \mathbf{p}_{\text{front}}$, accumulator $\text{dst} = (0, 0, 0, 0)$, and step vector $\mathbf{s} = \mathbf{d} \cdot \text{SampleDist}$ [S3, unofficial].
5.  **Sampling Loop**: For $i = 0$ to $\text{Iterations} - 1$:
    a.  **Sample Volume**: Retrieve value $v = V.\text{sample\_level}(\mathbf{p}, 0)$ [S3, unofficial].
    b.  **Threshold Check**: If $v.a \cdot 255.0 < \text{IsoValue}$, skip blending and proceed to step 5f [S3, unofficial].
    c.  **Transfer Function**: Sample transfer function $\text{src} = T.\text{sample\_level}(v.a, 0)$ [S3, unofficial].
    d.  **Opacity Correction**: Adjust opacity $\text{src}.a = 1 - |1 - \text{src}.a|^{\text{ActualSampleDist} / \text{BaseSampleDist}}$ [S3, unofficial].
    e.  **Front-to-Back Blending**: Update accumulator: $\text{dst} = (1.0 - \text{dst}.a) \cdot \text{src} + \text{dst}$ [S3, unofficial].
    f.  **Advance Position**: $\mathbf{p} \leftarrow \mathbf{p} + \mathbf{s}$ [S3, unofficial].
    g.  **Termination**: If $\text{dst}.a \ge 0.95$ or $\mathbf{p}.x > 1.0$ or $\mathbf{p}.y > 1.0$ or $\mathbf{p}.z > 1.0$, break loop [S3, unofficial].
6.  **Output**: Return $\text{dst}$ as final pixel color and opacity [S3, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_pixel_front_to_back_iso_threshold(pixel_pos, volume_tex, transfer_tex, front_tex, back_tex, iso_value, sample_dist, iterations, base_sample_dist, actual_sample_dist):
    # 1. Ray Setup
    tex_c = pixel_pos.xy / pixel_pos.w
    tex_c.x = 0.5 * tex_c.x + 0.5
    tex_c.y = -0.5 * tex_c.y + 0.5
    
    # 2. Intersection Retrieval
    front_point = front_tex.sample_linear(tex_c).xyz
    back_point = back_tex.sample_linear(tex_c).xyz
    
    # 3. Direction Calculation
    ray_dir = normalize(back_point - front_point)
    
    # 4. Initialization
    current_pos = front_point
    dst = (0.0, 0.0, 0.0, 0.0)  # RGBA accumulator
    step_vec = ray_dir * sample_dist
    
    # 5. Sampling Loop
    for i in range(iterations):
        # a. Sample Volume
        sample_val = volume_tex.sample_level_linear(current_pos, 0)
        density = sample_val.a
        
        # b. Threshold Check
        if density * 255.0 < iso_value:
            current_pos += step_vec
            continue
            
        # c. Transfer Function
        src = transfer_tex.sample_level_linear(density, 0)
        
        # d. Opacity Correction
        src_a = 1.0 - abs(1.0 - src.a) ** (actual_sample_dist / base_sample_dist)
        
        # e. Front-to-Back Blending
        # dst = (1.0 - dst.a) * src + dst (component-wise)
        dst = (
            (1.0 - dst.a) * src.r + dst.r,
            (1.0 - dst.a) * src.g + dst.g,
            (1.0 - dst.a) * src.b + dst.b,
            (1.0 - dst.a) * src.a + dst.a
        )
        
        # f. Advance Position
        current_pos += step_vec
        
        # g. Termination
        if dst.a >= 0.95:
            break
        if current_pos.x > 1.0 or current_pos.y > 1.0 or current_pos.z > 1.0:
            break
            
    return dst[:3], dst[3]
```

**Edge Cases and Pitfalls**
*   **Precision**: The opacity correction formula uses absolute values and powers, which can introduce numerical instability if $\text{src}.a$ is very close to 1 or 0 [S3, unofficial].
*   **Boundaries**: The termination condition checks against the unit cube bounds ($1.0$). If the volume bounding box is not normalized to $[0,1]^3$, this check will fail to terminate rays correctly [S3, unofficial].
*   **Thresholding**: If the IsoValue is set too high, no samples may contribute, resulting in a black image [S3, unofficial].

## Operating characteristics
*   **Time Complexity**: $O(N)$ per pixel, where $N$ is the number of iterations (samples) per ray [S3, unofficial].
*   **Performance**: The method is computationally intensive due to the fixed number of iterations and texture lookups per sample [S3, unofficial]. The threshold check can skip blending, but sampling and transfer function lookup still occur [S3, unofficial].
*   **Strengths**: Simple to implement; effective for isolating specific structures within a volume [S1, unofficial].
*   **When to Use**: When the goal is to visualize only high-density structures and performance is not the primary constraint [S1, unofficial].

## Background
The technique is described in early online resources as a "reasonable introduction to simple raycasting" [S1, unofficial]. It is implemented in the Digital Volume Library (DVL) by Mihai Popescu, which uses cubic splines for transfer functions and a fixed-step ray casting loop with iso-value thresholding [S3, unofficial].

## Sources
[S1] Simple volume ray casting, https://stackoverflow.com/questions/4188060/simple-volume-ray-casting, fetched 2026-10-26 (unofficial)
[S2] 3 Simple volume ray casting, https://stackoverflow.com/questions/4188060/simple-volume-ray-casting?rq=4, fetched 2026-10-26 (unofficial)
[S3] mihaipopescu/DigitalVolumeLibrary, https://github.com/mihaipopescu/DigitalVolumeLibrary, fetched 2026-10-27 (unofficial)
