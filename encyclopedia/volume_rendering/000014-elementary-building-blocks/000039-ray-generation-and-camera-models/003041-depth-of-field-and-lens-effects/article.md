# Depth of Field and Lens Effects

Also called: Camera Blur, Depth of Field (DoF) Shader, Depth of Field Effect, Focal Depth, Focal Depth / Camera Blur

## Overview
Depth of Field (DoF) and Lens Effects simulate optical phenomena to enhance depth perception and realism in volume rendering by blurring regions outside a specific focal plane or applying physical camera properties [S1, unofficial][S8]. Unlike pinhole camera models that render the entire scene in sharp focus, these methods introduce defocus blur for objects at distances other than the focal plane, leveraging the fact that human vision uses blur cues to judge depth [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Inputs:** Camera parameters including focal distance ($u\_distance$), circle of confusion factor ($circleOfConf$), focal length ($f$), and screen resolution ($u\_screen\_size$) [S2, unofficial][S7]. Scene data includes a volume texture ($u\_volume$), volume dimensions ($u\_size$), transfer function ($u\_transfer$), and depth threshold ($u\_threshold$) [S2, unofficial]. A previous frame buffer ($u\_prev$) is used for temporal accumulation or as the blur source [S2, unofficial].
*   **Outputs:** A 2D image where pixels outside the focal plane are blurred according to the computed blur radius, while those inside contribute to a sharp source image [S2, unofficial].

**Data Structures**
*   **Ray Bundle:** For ray-based methods, each pixel emits a small bundle of rays sampled over an aperture and averages their returned colors [S9, unofficial].
*   **Aperture Sample:** A 2D coordinate representing the lens shape, which can be a unit disk or an $N$-sided polygon [S6, unofficial].
*   **Shader Uniforms:** `u_volume` (sampler3D), `u_prev` (sampler2D), `u_size` (vec3), `u_screen_size` (vec2), `u_distance` (float), `circleOfConf` (float), `u_threshold` (float), `u_front_to_back` (bool) [S2, unofficial].

**Numbered Steps and Formulas**
1.  **Compute Blur Scale:** Calculate a scaling factor $new\_c$ based on the focal distance and circle of confusion:
    $$new\_c = 2.0 \cdot \tan\left(\frac{\text{radians}(10.0 / 2.0)}{2.0}\right) \cdot u\_distance \cdot circleOfConf \cdot 0.01$$ [S2, unofficial].
2.  **Transform Coordinates:** Construct a homogeneous vector $C = \text{vec4}(new\_c, new\_c, u\_distance, 1.0)$ and transform it by the projection matrix $M_{proj}$:
    $$M_{proj} = \begin{bmatrix} 0.5 & 0.0 & 0.0 & 0.5 \\ 0.0 & 0.5 & 0.0 & 0.5 \\ 0.0 & 0.0 & 0.5 & 0.5 \\ 0.0 & 0.0 & 0.0 & 1.0 \end{bmatrix}$$
    $$C_t = \text{vec2}(C.x / C.w, C.y / C.w)$$ [S2, unofficial].
3.  **Sample Volume:** Compute texture coordinates from fragment position and screen size:
    $$\text{texCoord2} = \text{gl\_FragCoord.xy} / u\_screen\_size$$
    $$\text{volume\_sample} = \text{texture}(u\_volume, (\text{frag\_pos.xyz} + u\_size / 2.0) / u\_size)$$ [S2, unofficial].
4.  **Generate Source:** Determine if the sample contributes to the sharp image based on the threshold:
    $$\text{source} = \begin{cases} \text{vec4}(\text{volume\_sample.r}) \cdot 0.1 & \text{if } \text{volume\_sample.r} > u\_threshold \\ \text{vec4}(0.0) & \text{otherwise} \end{cases}$$ [S2, unofficial].
5.  **Apply Blur:** Compute horizontal and vertical blur passes using a 9-tap kernel (`blur9`) scaled by $C_t$:
    $$\text{blur\_h} = \text{blur9}(u\_prev, \text{texCoord2}, u\_screen\_size, \text{vec2}(0, C_t.x \cdot u\_screen\_size.y))$$
    $$\text{blur\_v} = \text{blur9}(u\_prev, \text{texCoord2}, u\_screen\_size, \text{vec2}(C_t.y \cdot u\_screen\_size.x, 0))$$
    $$\text{blurred} = (\text{blur\_h} + \text{blur\_v}) / 2.0$$ [S2, unofficial].
6.  **Composite:** Blend source and blurred images based on the front-to-back flag:
    $$\text{outColor} = \begin{cases} \text{source} + \text{blurred} \cdot (1.0 - \text{source.a}) & \text{if } u\_front\_to\_back \\ \text{source} \cdot (1.0 - \text{blurred.a}) + \text{blurred} & \text{otherwise} \end{cases}$$ [S2, unofficial].

**Parameters**
*   $u\_distance$: Focal plane distance (float) [S2, unofficial].
*   $circleOfConf$: Circle of confusion factor controlling blur intensity (float) [S2, unofficial].
*   $u\_threshold$: Minimum volume sample value to contribute to the sharp source (float) [S2, unofficial].
*   $u\_front\_to\_back$: Blending direction flag (bool) [S2, unofficial].
*   $f$: Eyepiece focal length (float) [S7].
*   $z_{slm}$: Distance from eyepiece to image plane (float) [S7].

**Edge Cases and Pitfalls**
*   **Eyepiece Depth Calculation:** When viewing through an eyepiece, apparent depth follows $z_{world} = \frac{f \cdot z_{slm}}{f - z_{slm}}$ [S7]. If $z_{world} < 0$, the image appears behind the viewer (converging illumination) and is invisible [S7]. If $z_{world}$ is too close (e.g., < 18.28 cm), many adults cannot accommodate, making the image blurry [S7]. Shorter focal lengths $f$ exaggerate distances between replicas, potentially spreading them beyond the accommodation range [S7].
*   **Precision and Boundaries:** Ray-based methods increase total frame workload because they submit multiple rays per pixel compared to pinhole throughput [S9, unofficial]. Post-processing methods may introduce ghosting artifacts if temporal accumulation is not properly synchronized [S2, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_dof_shader(u_distance, circleOfConf, u_size, u_screen_size, u_volume, u_prev, u_threshold, u_front_to_back, frag_pos, gl_FragCoord):
    # 1. Compute blur scale
    new_c = 2.0 * tan(radians(10.0 / 2.0)) * u_distance * circleOfConf * 0.01
    
    # 2. Transform coordinates
    C = [new_c, new_c, u_distance, 1.0]
    # Apply projection matrix M_proj
    C = transform_by_proj_matrix(C)
    C_t = [C[0] / C[3], C[1] / C[3]]
    
    # 3. Sample volume
    texCoord2 = [gl_FragCoord[0] / u_screen_size[0], gl_FragCoord[1] / u_screen_size[1]]
    volume_sample = texture(u_volume, (frag_pos + u_size / 2.0) / u_size)
    
    # 4. Generate source
    if volume_sample.r > u_threshold:
        source = [volume_sample.r, 0.0, 0.0, 0.0] * 0.1
    else:
        source = [0.0, 0.0, 0.0, 0.0]
        
    # 5. Apply blur
    blur_h = blur9(u_prev, texCoord2, u_screen_size, [0.0, C_t[0] * u_screen_size[1]])
    blur_v = blur9(u_prev, texCoord2, u_screen_size, [C_t[1] * u_screen_size[0], 0.0])
    blurred = (blur_h + blur_v) / 2.0
    
    # 6. Composite
    if u_front_to_back:
        outColor = source + blurred * (1.0 - source.a)
    else:
        outColor = source * (1.0 - blurred.a) + blurred
    return outColor
```

## Subtopics

### [Lens Shift](1851-lens-shift.md)
Distributes rays over a finite aperture using a scaling factor and Jacobian to efficiently reuse random samples, differing from standard thin lens models by explicit transformation of lens interaction points.

### [Thin Lens Depth of Field](4922-thin-lens-depth-of-field.md)
Simulates optical blur (bokeh) by sampling rays from random points on a lens disk, introducing defocus blur for objects outside the focal plane while remaining simpler than thick-lens models.

### [Magnifier](6754-magnifier.md)
A focus+context technique that magnifies regions of interest by modifying ray directions to pass through a virtual focal point, using a transition region to compress context, distinct from methods that only blur or vary ray density.

### [Perfect Lens (Thin Lens Approximation)](21363-perfect-lens-thin-lens-approximation.md)
Models a thin lens using the paraxial approximation, explicitly calculating geometric intersection paths through the lens center to determine final ray direction, ensuring precise focus control based on magnification and numerical aperture.

### [Depth of Field for Bitrate Control](22291-depth-of-field-for-bitrate-control.md)
Controls video bitrate in cloud rendering by dynamically adjusting the camera's aperture to vary the depth of field, treating aperture as a compression control knob rather than solely an optical parameter.

### Depth of Field Ray Tracing
Generates DOF rays by transforming offsets from a noise buffer to world space and calculating new ray directions and origins based on distance to focus and AABB intersection [S5, unofficial].

### Polygonal Aperture Glare/Star Burst
A post-processing effect simulating polygonal aperture diffraction patterns (star burst) using exponentially weighted line kernels [S6, unofficial].

### Eyepiece Depth Replica Location Calculation
Calculates the apparent world depth of an image plane viewed through an eyepiece using the thin lens equation, with pitfalls regarding negative depth and accommodation limits [S7].

### Physical Camera Properties Modeling
Models sophisticated camera properties including aperture, exposure, and shutter speed to enhance natural and physically accurate presentation [S8].

### Ray-Based Camera Effects
A rendering interface where camera effects (DoF, fisheye, rolling shutter) are expressed by changing the rays supplied to the renderer, allowing shared traversal and compositing code [S9, unofficial].

## Operating characteristics
*   **Time Complexity:** Ray-based DoF scales linearly with the number of samples per pixel ($N$), increasing the total frame workload compared to pinhole rendering [S9, unofficial]. Post-processing DoF scales with the cost of the blur kernel and volume sampling [S2, unofficial].
*   **Memory Complexity:** Ray-based methods require storing the volume data. Post-processing methods require additional frame buffers for the blur passes and previous frame accumulation [S2, unofficial].
*   **Performance:** Ray-based DoF increases the total frame workload significantly because it submits multiple rays per pixel [S9, unofficial]. Post-processing DoF can be optimized using temporal accumulation, but may introduce ghosting if not handled correctly [S2, unofficial].
*   **Strengths:** Enhances depth perception and realism; allows for artistic control over focus; can be used for bitrate reduction in streaming [S1, unofficial][S8].
*   **Limitations:** Ray-based methods are computationally expensive; post-processing methods may lack optical accuracy and can introduce artifacts if depth information is inaccurate or unavailable [S9, unofficial][S2, unofficial].
*   **When to Use:** Use ray-based DoF for high-quality offline rendering or when optical accuracy is critical. Use post-processing DoF for real-time applications or when performance is constrained [S9, unofficial][S2, unofficial].

## Background
Early implementations focused on enhancing depth perception in medical and scientific visualization by blurring distant structures [S1, unofficial]. The technique was later refined with the advent of physically-based rendering, incorporating thin lens models and aperture sampling to simulate realistic bokeh [S4, unofficial]. Modern implementations leverage GPU parallelism to perform ray-based DoF in real-time, while also exploring novel applications such as bitrate control in cloud rendering [S1, unofficial][S9, unofficial]. The integration of DoF with other camera effects like fisheye distortion and rolling shutter has led to unified ray-based rendering interfaces [S9, unofficial].

## Sources
[S1] Enhanced perception in volume visualization, https://doi.org/10.5821/dissertation-2117-94929, fetched 2026-10-26 (unofficial)
[S2] Pointifix/Vis2_Schott2010, https://github.com/Pointifix/Vis2_Schott2010, fetched 2026-10-26 (unofficial)
[S3] Chapter 7 - Advanced Computer Graphics - VTK, https://examples.vtk.org/site/VTKBook/07Chapter7/, fetched 2026-10-29 (book)
[S4] 348B Project Report, http://www-graphics.stanford.edu/courses/cs348b-competition/cs348b-02/ong/, fetched 2026-10-30 (unofficial)
[S5] Linyou/taichi-ngp-renderer, https://github.com/Linyou/taichi-ngp-renderer, fetched 2026-10-27 (unofficial)
[S6] Add volumetric rendering, advanced materials, and imager effects, https://github.com/MihrimatriX/photon-engine/pull/3, fetched 2026-10-28 (unofficial)
[S7] Simultaneous Color Computer Generated Holography, https://doi.org/10.48550/arxiv.2303.11287, fetched 2026-10-30
[S8] Cinematic rendering – an alternative to volume rendering for 3D computed tomography imaging, https://doi.org/10.1007/s13244-016-0518-1, fetched 2026-10-26
[S9] Differentiable Voronoi Ray Tracing Beyond Rasterization Speeds, https://arxiv.org/abs/2608.17682, fetched 2026-10-27 (unofficial)
