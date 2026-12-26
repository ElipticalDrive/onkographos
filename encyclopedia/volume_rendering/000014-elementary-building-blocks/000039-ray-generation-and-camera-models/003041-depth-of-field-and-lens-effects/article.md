# Depth of Field and Lens Effects

Also called: Camera Blur, Depth of Field (DoF) Shader, Depth of Field Effect, Focal Depth, Focal Depth / Camera Blur

## Overview
Depth of Field (DoF) and Lens Effects simulate optical phenomena to enhance depth perception and visual realism in volume rendering by blurring regions outside a focal plane or applying lens-specific distortions [S1, unofficial][S8]. Unlike the pinhole camera model which renders all scene depths in sharp focus, these methods introduce defocus blur for objects outside the focal region, thereby improving the viewer's ability to distinguish spatial relationships [S1, unofficial][S2, unofficial]. They differ from sibling techniques like [Sky Gradient](1262-sky-gradient.md) or [Viewing Plane Distance Adjustment](2876-viewing-plane-distance-adjustment.md) by explicitly manipulating ray origins or post-processing pipelines to simulate aperture-based optical behavior rather than simple geometric scaling or color mapping [S9, unofficial].

## How it works
Depth of Field and Lens Effects are implemented via ray-based generation or post-processing blur approaches [S4, unofficial][S9, unofficial]. The following sections detail the primary ray-based method and the post-processing blur method, both of which are documented in the sources.

### Inputs and Outputs
**Inputs:**
*   Camera parameters: Focal length ($f$), focal plane distance ($u\_distance$), and screen resolution ($u\_screen\_size$) [S2, unofficial][S7].
*   Scene data: Volume texture ($u\_volume$), transfer function ($u\_transfer$), and volume dimensions ($u\_size$) [S2, unofficial].
*   Depth information: Distance to the focal plane or per-pixel depth buffer [S1, unofficial][S5, unofficial].

**Outputs:**
*   Rendered image with defocus blur, bokeh, or lens distortion [S1, unofficial][S6, unofficial].

### Data Structures
*   **Camera State:** Contains focal length, focal distance, and projection matrix [S2, unofficial][S7].
*   **Volume Texture:** 3D texture ($u\_volume$) storing scalar or vector field values [S2, unofficial].
*   **Frame Buffer:** 2D texture ($u\_prev$) storing the current or previous frame for temporal accumulation or blur source [S2, unofficial].
*   **Ray Bundle:** For ray-based DoF, a set of rays originating from different points on the lens aperture [S9, unofficial].

### Numbered Steps (Ray-Based Thin Lens DoF)
This method simulates optical blur by sampling rays from a finite aperture [S1, unofficial][S2, unofficial].

1.  **Initialize Camera:** Set the focal point and focal disk (aperture) parameters [S3, book].
2.  **Generate Base Ray:** For each pixel, compute the primary ray direction $\mathbf{d}_{base}$ from the camera center to the pixel center in world space [S9, unofficial].
3.  **Sample Aperture:** Generate an offset using a noise buffer and length parameter, then transform it to world space [S5, unofficial].
4.  **Compute Ray Origin & Direction:** Calculate the new ray direction and origin based on the distance to focus and the transformed offset [S5, unofficial].
5.  **Trace Ray:** Perform volume rendering (ray marching) along the new direction to compute the color $C$ [S9, unofficial].
6.  **Accumulate Samples:** Repeat steps 3-5 for multiple samples per pixel and average the returned colors [S9, unofficial].

### Pseudocode (Post-Processing Blur DoF)
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_dof_postprocess(frag_pos, u_volume, u_size, u_screen_size, u_prev, u_distance, circleOfConf, u_threshold, u_front_to_back, transProjMatrix):
    # Compute blur offset magnitude
    new_c = 2.0 * tan(radians(10.0 / 2.0)) * u_distance * circleOfConf * 0.01
    
    # Compute target coordinate for blur offset
    C = vec4(new_c, new_c, u_distance, 1.0)
    C = transProjMatrix @ C
    C_t = vec2(C.x / C.w, C.y / C.w)
    
    # Sample volume
    volume_sample = texture(u_volume, (frag_pos.xyz + u_size / 2.0) / u_size)
    
    # Compute texture coordinates
    texCoord2 = vec2(gl_FragCoord.x, gl_FragCoord.y) / u_screen_size
    
    # Apply blur (horizontal and vertical passes)
    blur_h = blur9(u_prev, texCoord2, u_screen_size, vec2(0.0, C_t.x * u_screen_size.y))
    blur_v = blur9(u_prev, texCoord2, u_screen_size, vec2(C_t.y * u_screen_size.x, 0.0))
    blurred = (blur_h + blur_v) / 2.0
    
    # Compute source based on threshold
    if volume_sample.r > u_threshold:
        source = vec4(volume_sample.r) * 0.1
    else:
        source = vec4(0.0)
        
    # Blend source and blurred
    if u_front_to_back:
        outColor = source + blurred * (1.0 - source.a)
    else:
        outColor = source * (1.0 - blurred.a) + blurred
        
    return outColor
```

### Formulas
*   **Thin Lens Equation (for Eyepiece/Replica Depth):**
    $$ z_{world} = \frac{f z_{slm}}{f - z_{slm}} $$
    where $f$ is the focal length, $z_{slm}$ is the distance from the eyepiece to the image plane, and $z_{world}$ is the apparent distance [S7].
*   **Circle of Confusion Offset:**
    $$ new\_c = 2.0 \times \tan\left(\text{radians}(10.0 / 2.0)\right) \times u\_distance \times circleOfConf \times 0.01 $$
    [S2, unofficial].

### Parameters
*   $u\_distance$: Float, focal plane distance [S2, unofficial].
*   $circleOfConf$: Float, circle of confusion factor [S2, unofficial].
*   $u\_size$: Vec3, volume dimensions [S2, unofficial].
*   $u\_screen\_size$: Vec2, screen resolution [S2, unofficial].
*   $u\_volume$: Sampler3D, volume texture [S2, unofficial].
*   $u\_prev$: Sampler2D, previous frame buffer [S2, unofficial].
*   $u\_transfer$: Sampler2D, transfer function texture [S2, unofficial].
*   $u\_front\_to\_back$: Bool, blending direction flag [S2, unofficial].
*   $u\_threshold$: Float, minimum volume sample value to contribute to source [S2, unofficial].
*   $f$: Focal length of the lens/eyepiece [S7].
*   $z_{slm}$: Distance from eyepiece to image plane [S7].

### Edge Cases and Pitfalls
*   **Negative Apparent Depth:** If $z_{world}$ is negative (calculated via the thin lens equation), the apparent image is behind the viewer (converging illumination), which eyes cannot focus on, making the replica invisible [S7].
*   **Accommodation Limits:** If $z_{world}$ is too close (e.g., 18.28 cm), many adults cannot accommodate to focus on it, rendering the effect ineffective for some viewers [S7].
*   **Short Focal Lengths:** Shorter eyepiece focal lengths exaggerate small distances between replicas, spreading them further apart and making them harder to accommodate [S7].
*   **Performance:** Depth of Field and motion blur submit multiple rays per pixel, increasing the total frame workload compared to pinhole throughput [S9, unofficial].

## Subtopics

### [Lens Shift](1851-lens-shift.md)
Lens shift is a ray generation technique that distributes rays over a finite aperture to blur the image outside a focal region, thereby improving depth perception. It differs from standard thin lens models by explicitly transforming a base lens interaction point to a target aperture using a scaling factor and Jacobian, allowing for efficient reuse of random samples.

### [Thin Lens Depth of Field](4922-thin-lens-depth-of-field.md)
The Thin Lens Depth of Field method simulates optical blur (bokeh) by modeling a camera with a finite aperture, where rays originate from random points on a lens disk rather than a single pinhole. It differs from the pinhole camera by introducing defocus blur for objects outside the focal plane, while remaining simpler than thick-lens models that account for lens thickness and principal planes.

### [Magnifier](6754-magnifier.md)
The Magnifier is a focus+context technique for volume rendering that magnifies regions of interest by modifying ray directions to pass through a virtual focal point, while using a transition region to compress context and prevent loss of spatial information. It solves the problem of isolating details without clipping or losing the surrounding spatial relationship by taking screen area from peripheral regions to dedicate to focal regions. Unlike sibling methods such as [Thin Lens Depth of Field](4922-thin-lens-depth-of-field.md) which blur based on depth, or [Sampling-rate-based lens](6758-sampling-rate-based-lens.md) which varies ray density without changing direction, the Magnifier explicitly alters ray geometry to form a cone of interest.

### [Perfect Lens (Thin Lens Approximation)](21363-perfect-lens-thin-lens-approximation.md)
The Perfect Lens method models a thin lens using the paraxial approximation, mapping incident rays to a plane of focus and then to a camera plane based on magnification and focal length.

### [Depth of Field for Bitrate Control](22291-depth-of-field-for-bitrate-control.md)
This method controls video bitrate in cloud rendering by dynamically adjusting the camera's aperture to vary the depth of field (DoF). A narrow depth of field blurs the background, reducing image detail and entropy, which lowers the encoded video bitrate and file size. It is distinct from standard optical DoF techniques because it treats aperture as a compression control knob rather than solely an artistic or optical parameter, leveraging the server-side 3D scene knowledge to simulate blur before streaming.

### Depth of Field Ray Tracing
Generates DoF rays by getting the camera-to-world matrix and original direction, generating an offset using a noise buffer and length, transforming the offset to world space, and calculating the new ray direction and origin based on the distance to focus and offset. It then performs AABB intersection [S5, unofficial].

### Polygonal Aperture Glare/Star Burst
A post-processing effect that simulates polygonal aperture diffraction patterns (star burst) using exponentially weighted line kernels [S6, unofficial]. It applies these kernels to simulate diffraction [S6, unofficial].

### Eyepiece Depth Replica Location Calculation
Calculates the apparent world depth of an image plane viewed through an eyepiece, governed by the thin lens equation [S7]. If the calculated apparent distance is negative, the image is behind the viewer and invisible [S7]. If it is too close, many adults cannot accommodate to focus on it [S7].

### Physical Camera Properties Modeling
Models sophisticated camera properties including aperture, exposure, and shutter speed to enhance natural and physically accurate presentation [S8].

### Ray-Based Camera Effects
A rendering interface where camera effects are expressed by changing the rays supplied to the renderer, rather than modifying projection, sorting, or splatting pipelines [S9, unofficial]. This allows fisheye, rolling shutter, depth of field, and motion blur to be supported by the same traversal, appearance lookup, and compositing code [S9, unofficial]. Fisheye and rolling shutter retain one ray per pixel, whereas depth of field and motion blur submit multiple rays per pixel, increasing the total frame workload [S9, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. Ray-based methods increase the total frame workload compared to pinhole throughput because they submit multiple rays per pixel [S9, unofficial]. Post-processing methods depend on the blur kernel size and resolution [S2, unofficial].
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Not given in the sources.
*   **Scaling:** Ray-based methods scale with the number of samples per pixel [S9, unofficial]. Post-processing methods scale with screen resolution and blur kernel size [S2, unofficial].
*   **Strengths:** Enhances depth perception [S1, unofficial]; simulates realistic optical effects [S8]; supports ray-based interfaces that reuse traversal and compositing code [S9, unofficial].
*   **Limitations:** Increases computational cost due to multiple rays per pixel [S9, unofficial]; requires careful parameter tuning to avoid accommodation issues [S7]; post-processing methods may require temporal accumulation for clean images [S2, unofficial].
*   **When to Use:** When realistic optical blur is desired [S1, unofficial]; when depth perception needs enhancement [S1, unofficial].
*   **When Not to Use:** When real-time performance is critical and multiple samples per pixel are too expensive [S9, unofficial]; when all scene elements must be in sharp focus [S1, unofficial].

## Background
Depth of Field and Lens Effects have been used in computer graphics to enhance the realism of rendered images [S4, unofficial][S8]. The thin lens model is a common approximation for simulating DoF [S1, unofficial][S2, unofficial]. The technique has been implemented in various rendering systems, including VTK, where it is used to illustrate focal depth [S3, book]. The use of physically based camera properties, including aperture and shutter speed, has been shown to enhance depth and shape perception in medical imaging [S8]. DoF is also supported in ray-based rendering interfaces that allow effects to be expressed by changing the rays supplied to the renderer [S9, unofficial].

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
