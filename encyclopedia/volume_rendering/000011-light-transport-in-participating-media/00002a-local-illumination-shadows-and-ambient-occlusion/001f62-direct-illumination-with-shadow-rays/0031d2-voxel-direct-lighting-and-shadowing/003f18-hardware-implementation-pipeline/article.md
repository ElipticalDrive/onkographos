# Hardware Implementation Pipeline

Also called: Single Scattering Rendering Pipeline, Shadow planes rendering, Volumetric Shadow Rendering via Stencil Buffer, Volumetric Shadow Volume Method

## Overview
The Hardware Implementation Pipeline is a real-time technique for rendering single scattering and volumetric shadows in participating media using standard GPU shaders and the stencil buffer, avoiding the high texture memory costs of volume rendering [S2, unofficial]. It distinguishes itself from voxel-based approaches by using exact shadow planes to eliminate aliasing artifacts, making it suitable for integration into traditional polygonal graphics engines [S1, S2, unofficial].

## How it works
The method implements a 5-step pipeline that must be repeated for each light source [S2, unofficial]. It assumes a homogeneous participating medium and isotropic point lights [S1, unofficial]. An initialization stage is required to obtain ambient lighting and the first depth map before the main steps [S2, unofficial].

**Inputs:**
*   Scene geometry (triangles) [S2, unofficial].
*   Light source positions (static or moving) [S2, unofficial].
*   Camera position [S1, unofficial].
*   Medium extinction coefficient $k_t$ [S2, unofficial].

**Outputs:**
*   Final image with direct illumination, indirect single scattering, and volumetric/surfacic shadows [S1, S2, unofficial].

**Data Structures:**
*   **Stencil Buffer:** Stores integer values representing lit/shadowed states, initialized to 0 [S1, unofficial].
*   **Shadow Planes:** Quads representing the boundary between lit and shadowed volumes, generated from object silhouettes [S1, unofficial].

**Numbered Steps:**

1.  **CPU: Compute Silhouettes.** Compute the silhouettes of every moving shadow caster. If the light source is moving, every silhouette must be recomputed [S2, unofficial].
2.  **GPU: Render Scene (Lit Areas).** Render the scene using conventional polygonal rendering to obtain direct illumination and indirect single scattering [S2, unofficial]. Use shadow planes algorithms for surface shadows [S2, unofficial]. The stencil buffer now contains lit areas of the scene [S2, unofficial]. Add an ambient fog to account for absorption and multiple scattering [S2, unofficial].
3.  **GPU: Render Scene (Direct Single Scattering).** Render the scene once more [S2, unofficial]. Compute direct single scattering for each vertex [S2, unofficial]. Set depth test to equality [S2, unofficial]. Only render lit parts of the scene using the stencil buffer [S2, unofficial].
4.  **CPU: Sort Shadow Planes.** Sort the shadow planes determined by the object's silhouettes in back-to-front order [S2, unofficial].
5.  **GPU: Render Shadow Planes.** Render shadow planes in the sorted order [S2, unofficial]. Depth test accepts only planes closer to the camera [S2, unofficial]. Front-facing planes add their contribution; back-facing planes subtract their contribution [S1, unofficial]. Stencil function allows fragments if stencil is 1 for front-facing planes and 0 for back-facing ones [S1, unofficial]. Front-facing planes decrement the stencil buffer; back-facing planes increment it [S2, unofficial]. A custom depth test is performed in the pixel shader because the stencil test occurs before the depth test in the hardware pipeline [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def hardware_implementation_pipeline(scene, lights, camera):
    # Initialization stage: obtain ambient lighting and first depth map [S2, unofficial]
    # [G] Standard ambient light and depth map computation assumed.
    ambient_light = compute_ambient_light(scene)
    depth_map = compute_depth_map(scene, camera)

    for light in lights:
        # Step 1 (CPU): Compute silhouettes of every moving shadow caster [S2, unofficial]
        # [Comment] Sources do not specify silhouette extraction algorithm.
        silhouettes = []
        for caster in scene.shadow_casters:
            silhouettes.append(compute_silhouette(caster, light))

        # Step 2 (GPU): Render scene using conventional polygonal rendering [S2, unofficial]
        clear_stencil_buffer(0)
        render_scene_conventional(scene, light, ambient_light)
        # Stencil buffer now contains lit areas of the scene [S2, unofficial]

        # Step 3 (GPU): Render scene once more for direct single scattering [S2, unofficial]
        set_depth_test(mode='EQUAL')
        set_stencil_test(func='EQUAL', ref=1, mask=0xFF)
        render_scene_direct_single_scattering(scene, light)

        # Step 4 (CPU): Sort shadow planes determined by silhouettes in back-to-front order [S2, unofficial]
        # [Comment] Sources do not specify plane generation algorithm.
        shadow_planes = generate_shadow_planes(silhouettes, light, camera)
        shadow_planes.sort(key=lambda p: p.distance_to_camera, reverse=True)

        # Step 5 (GPU): Render shadow planes in sorted order [S2, unofficial]
        set_depth_test(mode='LESS')
        for plane in shadow_planes:
            if plane.is_front_facing(camera):
                set_stencil_test(func='EQUAL', ref=1, mask=0xFF)
                set_stencil_op(fail='KEEP', zfail='DECR', zpass='DECR')
                set_blend_mode(mode='ADD')
            else:
                set_stencil_test(func='EQUAL', ref=0, mask=0xFF)
                set_stencil_op(fail='KEEP', zfail='INCR', zpass='INCR')
                set_blend_mode(mode='SUBTRACT')
            # Custom depth test in pixel shader because stencil test occurs before depth test [S1, unofficial]
            render_shadow_plane(plane, custom_depth_test=True)
```

**Parameters:**
*   Resolution: 800x600 pixels [S1, unofficial].
*   Hardware: 2.6 GHz processor and ATI 9800 PRO graphics card [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Stencil/Depth Order:** The stencil test is executed before the depth test in the graphics pipeline. This necessitates a manual depth test in the pixel shader to avoid rendering planes that are occluded [S1, unofficial].
*   **Camera Position:** The strategy assumes the camera is in the light. A slightly different strategy is required when the camera is in shadow, though the philosophy remains the same [S1, unofficial].
*   **Aliasing:** Unlike volume rendering techniques, this method does not create aliasing effects because it uses exact shadow planes [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** The algorithm renders a complex scene with ~100,000 triangles and two point lights (one moving) at more than 30 fps [S1, unofficial].
*   **Measured Performance:** On an ATI 9800 PRO at 800x600 resolution:
    *   31 FPS for 14,785 triangles (with shadows) [S1, unofficial].
    *   10.5 FPS for 110,014 triangles [S1, unofficial].
    *   7.6 FPS for 136,266 triangles [S1, unofficial].
*   **Memory:** Does not require a lot of texture memory compared to volume rendering approaches [S1, unofficial].
*   **Strengths:** Real-time performance, easy integration into traditional graphics engines, no aliasing from volumetric discretization [S1, S2, unofficial].
*   **Limitations:** Assumes homogeneous medium and isotropic point lights [S1, unofficial]. Performance degrades with triangle count [S1, unofficial].

## Background
The method was presented in papers by [S1, unofficial] and [S2, unofficial] as a complete single scattering illumination model implementation. It builds on the shadow volume algorithm strategy, using only shaders and textures [S2, unofficial]. It is used in real-time rendering of participating media with single scattering and volumetric shadows [S1, unofficial].

## Sources
[S1] Real Time Single Scattering Effects, https://hal.science/hal-00622215v1, fetched 2026-10-26 (unofficial)
[S2] Single Scattering Effects for Computer Games, https://hal.science/hal-00681726v1, fetched 2026-10-26 (unofficial)
