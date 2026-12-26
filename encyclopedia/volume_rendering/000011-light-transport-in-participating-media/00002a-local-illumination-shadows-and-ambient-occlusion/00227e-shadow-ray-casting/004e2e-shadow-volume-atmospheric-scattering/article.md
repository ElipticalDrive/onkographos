# Shadow Volume Atmospheric Scattering

Also called: Real Time Atmospheric Scattering with Volumetric Shadows, Rendering Algorithm for Participating Media with Shadows

## Overview
A real-time rendering method for atmospheric light scattering and volumetric shadows that computes the direct contribution of a participating medium on any surface using an analytical expression of the light transport equation, avoiding precomputation and texture memory [S1, unofficial]. It differs from volume rendering methods (e.g., shadow maps) by not requiring texture memory and avoiding sampling artifacts for sharp edges like light shafts, and differs from other direct representation methods by integrating volumetric shadows [S1, unofficial].

## How it works
**Inputs:**
*   Scene geometry (triangular meshes, 2-manifold with connectivity) [S1, unofficial].
*   One or several static or moving point light sources [S1, unofficial].
*   Participating media definitions (homogeneous, constant extinction coefficient $k_t$) [S1, unofficial].
*   Camera position [G].

**Outputs:**
*   Final image with atmospheric scattering and volumetric shadows [S1, unofficial].

**Data Structures:**
*   **Shadow Plane Mesh:** A mesh generated from object silhouettes relative to the light [S1, unofficial]. Vertices store the analytical medium contribution value [S1, unofficial]. The mesh is finer near the light and coarser far away based on radial distribution [S1, unofficial].
*   **Stencil Buffer:** Used to track lit/shadowed regions and manage shadow-in-shadow artifacts [S1, unofficial].
*   **Loop List:** Stores linked silhouette edges for each shadow caster [S1, unofficial].

**Formulas:**
The total luminance $L(O)$ of a point $O$ seen from a point $P$ in a homogeneous medium is:
$$ L(O) = L(P)e^{-k_t d} + L_m(P) $$
where $L_m(P)$ is the medium contribution [S1, unofficial].

For a non-directional point light, $L_m(P)$ is computed in constant time using an angular formulation [S1, unofficial]. Let $h$ be the distance from the light to the view ray, and $t$ be the projection of the light on the ray [S1, unofficial]. The variable change is $r = \sqrt{h^2 + (x - t)^2}$ [S1, unofficial]. The kernel is approximated by a 4th-degree polynomial base:
$$ p(\theta + \pi/2) \approx c_0(k_t, h) + c_1(k_t, h)\theta + \dots $$
The final analytical solution for $L_m(P)$ is:
$$ L_m(P) = \frac{k_t e^{-k_t t} \Omega}{4\pi h} \left[ c_0(k_t, h)[\theta]_{\theta_0}^{\theta_d} + c_1(k_t, h)\left[\frac{\theta^2}{2}\right]_{\theta_0}^{\theta_d} + \dots \right] $$
where $\Omega$ is the solid angle, and $\theta_0, \theta_d$ are the angular bounds of the ray segment [S1, unofficial].

For bounded media, $r$ and $x$ in exponentials are distances to the medium boundary [S1, unofficial]. The method approximates $r$ to the average distance $R$ between a point on the boundary and a point in the medium [S1, unofficial].

**Numbered Steps:**

1.  **Compute Silhouettes:** For every moving shadow caster, determine all edges common to a front-facing triangle (regarding the light) and one back-facing triangle [S1, unofficial]. Link these edges into a loop list [S1, unofficial].
2.  **Render Scene (Surface + Ambient + Hard Shadows):** Render the scene classically with light attenuation due to absorption and scattering [S1, unofficial]. The luminance of a surface point $P$ is:
    $$ L(P) = \rho_P \frac{I(\omega_P) \cos(\theta_P)}{\pi r_P^2} e^{-k_t r_P} $$
    where $\rho_P$ is reflectivity, $I$ is light intensity, $\theta_P$ is the angle between normal and light direction, and $r_P$ is distance to light [S1, unofficial]. Add ambient fog for absorption/multiple scattering [S1, unofficial]. Compute hard shadows using a stencil algorithm [S1, unofficial]. Disable lighting at the end of this stage [S1, unofficial]. The stencil buffer now contains lit areas (value 1) and shadowed areas (value 0) [S1, unofficial].
3.  **Render Scene (Medium Contribution):** Render the scene once more to add medium contribution for each vertex using additive blending and the analytical expression $L_m(P)$ (Equation 2) [S1, unofficial]. Set depth test to equality [S1, unofficial]. Use the stencil buffer to render only lit parts of the scene (stencil function allows fragments if stencil equals 1) [S1, unofficial].
4.  **Sort Shadow Planes:** Generate shadow planes from the silhouettes computed in Step 1 [S1, unofficial]. Sort the shadow planes back-to-front [S1, unofficial]. The sorting metric is the cosine of the angle between vectors $\vec{SO}$ (camera to light) and $\vec{SP}$ (camera to silhouette edge center) [S1, unofficial]. Remove planes that do not cut the medium bounding box to avoid unnecessary computation [S1, unofficial].
5.  **Render Shadow Planes:** Render shadow planes in the sorted order [S1, unofficial]. Depth test accepts only fragments closer to the camera [S1, unofficial]. **Front-facing planes:** Add their contribution [S1, unofficial]. Stencil function allows fragments if stencil equals 1 [S1, unofficial]. Increment stencil buffer by +1 [S1, unofficial]. **Back-facing planes:** Subtract their contribution [S1, unofficial]. Stencil function allows fragments if stencil equals 0 [S1, unofficial]. Decrement stencil buffer by -1 [S1, unofficial]. Render the simple quad with stencil function set to 'always' to work around hardware limitations regarding stencil increment/decrement [S1, unofficial]. For multiple bounded media, set stencil to 255 when rendering back-facing triangles of the medium boundary to avoid further rendering in that area [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_Lm(t, h, kt, omega, c0, c1, theta_0, theta_d):
    return (kt * math.exp(-kt * t) * omega / (4 * math.pi * h)) * \
           (c0 * (theta_d - theta_0) + c1 * ((theta_d**2 - theta_0**2) / 2))

def cosine_sort_metric(cam_pos, light_pos, point):
    vec_so = (light_pos[0] - cam_pos[0], light_pos[1] - cam_pos[1], light_pos[2] - cam_pos[2])
    vec_sp = (point[0] - cam_pos[0], point[1] - cam_pos[1], point[2] - cam_pos[2])
    dot = sum(a*b for a,b in zip(vec_so, vec_sp))
    mag_so = math.sqrt(sum(a**2 for a in vec_so))
    mag_sp = math.sqrt(sum(a**2 for a in vec_sp))
    return dot / (mag_so * mag_sp)

def render_shadow_volume_atmospheric_scattering(scene, lights, camera, media):
    # Stage 1: Compute Silhouettes
    silhouette_loops = []
    for caster in scene.shadow_casters:
        loop_list = []
        for edge in caster.edges:
            if is_silhouette_edge(edge, caster, lights):
                loop_list.append(edge)
        link_edges(loop_list)
        silhouette_loops.append(loop_list)

    # Stage 2: Render Scene (Surface + Ambient + Hard Shadows)
    clear_framebuffer()
    for light in lights:
        for mesh in scene.meshes:
            if mesh not in scene.shadow_casters:
                render_mesh(mesh)
        render_ambient_fog(media)
        render_hard_shadows(silhouette_loops, light, camera)
        disable_lighting()

    # Stage 3: Render Scene (Medium Contribution on Lit Areas)
    set_depth_test('EQUAL')
    set_stencil_test(ref=1, func='EQUAL')
    set_blend_mode('ADDITIVE')
    for mesh in scene.meshes:
        if mesh not in scene.shadow_casters:
            for vertex in mesh.vertices:
                vertex.value = compute_Lm(vertex.t, media.h, media.kt, media.omega, media.c0, media.c1, vertex.theta_0, vertex.theta_d)
            render_mesh(mesh)

    # Stage 4: Sort Shadow Planes
    shadow_planes = []
    for loop in silhouette_loops:
        plane = generate_shadow_plane(loop, lights[0], camera)
        shadow_planes.append(plane)
    shadow_planes.sort(key=lambda p: cosine_sort_metric(camera.pos, lights[0].pos, p.center))
    shadow_planes = [p for p in shadow_planes if cuts_box(p, media.bounding_box)]

    # Stage 5: Render Shadow Planes
    set_depth_test('LESS')
    for plane in shadow_planes:
        front = is_front_facing(plane, camera)
        if front:
            set_stencil_test(ref=1, func='EQUAL')
            set_stencil_op(fail='KEEP', zfail='KEEP', zpass='INCR')
            set_blend_mode('ADDITIVE')
            render_mesh(plane)
            set_stencil_test(ref=0, func='ALWAYS')
            render_simple_quad(plane)
        else:
            set_stencil_test(ref=0, func='EQUAL')
            set_stencil_op(fail='KEEP', zfail='KEEP', zpass='DECR')
            set_blend_mode('SUBTRACTIVE')
            render_mesh(plane)
            set_stencil_test(ref=0, func='ALWAYS')
            render_simple_quad(plane)

    # Multiple bounded media handling
    for boundary in media.boundaries:
        if boundary.is_back_facing:
            set_stencil_test(ref=255, func='ALWAYS')
            render_mesh(boundary)
```

**Pitfalls:**
*   Approximation errors occur when the ray passes close to the source (contribution is so high) or when the observer is far from the source (contribution is so small); these errors remain unnoticeable [S1, unofficial].
*   For bounded media, coefficients $r$ and $x$ in exponentials must be distances to the medium boundary [S1, unofficial]. The method approximates $r$ to the average distance $R$ between a point on the boundary and a point in the medium [S1, unofficial].
*   Shadow-in-shadows artifacts occur if shadow planes are not rendered in back-to-front order or if stencil is not used to skip shadowed planes; prevented by sorting planes and using stencil to reject shadowed shadow planes [S1, unofficial].
*   Framebuffer clamping causes darkening if medium contribution exceeds 1 and is later subtracted; avoided by choosing reasonable light intensities or using float textures (though blending in float buffers was not supported at the time) [S1, unofficial].

## Subtopics

### Real-Time Single Scattering Algorithm with Exact Shadow Planes
A real-time algorithm computing single scattering for one or several participating media, utilizing exact shadow planes to avoid sampling aliasing artifacts for both surface and volumetric shadows [S1, unofficial]. It differs from the main method by performing the participating medium contributions and shadow plane ordering in software, while deferring GPU shader implementation for future work [S1, unofficial]. It is chosen when avoiding sampling aliasing is critical and software precomputation is acceptable [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Constant time per ray for the scattering contribution calculation (no numerical integration) [S1, unofficial].
*   **Measured Performance:** 120 FPS at 800x600 resolution with 32 shadow planes on a 2.6 GHz processor and ATI 9800 graphic card [S1, unofficial]. Comparison: Dobashi's algorithm achieved 12.5 FPS at 450x300 resolution for the same test scene, mainly due to texture rendering accumulation and high fill rate [S1, unofficial].
*   **Workload Distribution:** For Fig 7 left: Stage 1 (1%), Stage 2 (8.7%), Stage 3 (21.7%), Stage 4 (9.6%), Stage 5 (59%) [S1, unofficial]. For Fig 7 right: Stage 1 (1.7%), Stage 2 (14%), Stage 3 (33.6%), Stage 4 (16%), Stage 5 (34.7%) [S1, unofficial].
*   **Strengths:** Real-time performance for complex scenes; no texture memory cost; no sampling aliasing artifacts for sharp edges like light shafts; supports moving lights and objects [S1, unofficial].
*   **Limitations:** Single scattering only (multiple scattering approximated by constant ambient); homogeneous medium assumption; framebuffer clamping causes darkening if medium contribution exceeds 1 and is later subtracted (avoided by reasonable light intensities or float textures, though float blending was not supported at the time) [S1, unofficial].
*   **When to use:** Real-time rendering of atmospheric effects and volumetric shadows in scenes where sharp light shafts are important and texture memory is limited [S1, unofficial].
*   **When not to use:** Scenes requiring multiple scattering or inhomogeneous media [S1, unofficial].

## Background
Originated in the paper "Real Time Rendering of Atmospheric Scattering and Volumetric Shadows" [S1, unofficial]. It was developed to address the difficulty of achieving realistic lighting effects, specifically volumetric shadows, in real-time computer graphics [S1, unofficial]. It builds on shadow volume techniques [He91] and shadow plane algorithms [AA03] [S1, unofficial]. It is used in the paper's proposed algorithm for real-time rendering of atmospheric effects and volumetric shadows [S1, unofficial].

## Sources
[S1] Real Time Rendering of Atmospheric Scattering and Volumetric Shadows, https://hal.science/hal-00681568v1, fetched 2026-10-26 (unofficial)
