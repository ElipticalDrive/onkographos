# Raymarching with Depth Buffer Occlusion

Also called: Depth-buffered Raymarching, Raymarching with Mesh Interaction, Volumetric Ray Marching with Depth Buffer Occlusion, Z-Buffer Occlusion

## Overview
This method integrates raymarched Signed Distance Field (SDF) objects with standard rasterized mesh geometry by using the scene's depth buffer to terminate the raymarching loop early [S2, unofficial][S3, unofficial]. It solves the problem where raymarched objects, which lack inherent depth information relative to the camera's rasterization pipeline, incorrectly render on top of opaque meshes [S3, unofficial]. By comparing the ray's traveled distance against the depth of the nearest mesh surface, the method ensures correct occlusion, allowing raymarched volumes to be hidden behind or hide standard geometry [S2, unofficial][S3, unofficial].

## How it works
The method extends the sphere tracing algorithm [Parent](21-distance-field-ray-marching.md) by introducing a depth-aware termination condition. It requires access to the camera's depth buffer and the ability to reconstruct world-space ray directions.

**Inputs and Outputs:**
*   **Input:** Camera position, normalized ray direction, scene SDF function, and the scene's depth buffer texture.
*   **Output:** Final pixel color, blending the raymarched volume color with the background mesh color.

**Data Structures:**
*   **Depth Buffer Texture:** A 2D texture (e.g., `_CameraDepthTexture` in Unity) storing per-pixel depth values [S2, unofficial][S3, unofficial].
*   **Ray Structure:** Contains `origin` (camera position) and `direction` (normalized world-space vector) [S2, unofficial][S3, unofficial].

**Steps:**

1.  **Ray Direction Normalization (Vertex Shader):**
    In the vertex shader, compute the ray direction from the camera to the pixel. To facilitate depth reconstruction, normalize this direction vector such that its z-component is exactly 1.0 (in eyespace). Let $r_d$ be the raw ray direction in eyespace. The normalized vector $r_n$ is:
    $$ r_n = \frac{r_d}{|r_d.z|} $$
    The absolute value $|r_d.z|$ is used because in standard eyespace coordinates, the forward direction is negative z ($z < 0$); dividing by a negative value would flip the ray direction [S3, unofficial]. Transform $r_n$ from eyespace to worldspace using the inverse view matrix:
    $$ r_{world} = M_{view}^{-1} \cdot r_n $$
    Pass $r_{world}$ to the fragment shader [S3, unofficial].

2.  **Depth Retrieval and Scaling (Fragment Shader):**
    Sample the depth buffer texture at the current pixel's UV coordinates to obtain the linear eyespace depth $d$ [S2, unofficial][S3, unofficial]. Convert the raw depth value to linear eyespace depth using a function like `LinearEyeDepth()` [S3, unofficial].
    Calculate the true Euclidean distance from the camera to the mesh surface, $|r|$, by scaling the eyespace depth $d$ by the length of the z-normalized ray vector in worldspace:
    $$ |r| = d \times |r_{world}| $$
    This leverages similar triangles: the ratio of the true distance to the eyespace z-depth is equal to the ratio of the ray's length to its z-component (which is 1.0) [S3, unofficial].

3.  **Raymarching Loop with Occlusion Check:**
    Initialize the traveled distance $t = 0$. Iterate through the SDF evaluation steps:
    *   Evaluate the SDF at the current ray position $\mathbf{p} = \mathbf{o} + t \mathbf{d}$ to get distance $s_{sdf}$ [Parent](21-distance-field-ray-marching.md).
    *   **Occlusion Check:** If $t \ge |r|$, the ray has passed the nearest mesh surface. Terminate the loop and return a transparent color (or the background color) to let the mesh show through [S3, unofficial].
    *   **SDF Termination:** If $s_{sdf} < \epsilon$ (hit surface) or $t > t_{max}$ (escaped), handle as per standard sphere tracing [Parent](21-distance-field-ray-marching.md).
    *   **Step:** Advance $t \leftarrow t + s_{sdf}$ [Parent](21-distance-field-ray-marching.md).

4.  **Color Blending:**
    If the raymarch loop hits an SDF surface, compute the color $C_{vol}$ and alpha $\alpha_{vol}$ [S2, unofficial]. Blend this with the background color $C_{bg}$ (sampled from the scene color texture) using the alpha value:
    $$ C_{final} = C_{bg} \times (1.0 - \alpha_{vol}) + C_{vol} \times \alpha_{vol} $$
    [S2, unofficial][S3, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Vertex Shader
v2f vert(appdata v):
    v2f o
    # Calculate ray direction in eyespace
    o.ray_eyes = normalize(v.vertex - _WorldSpaceCameraPos)
    # Normalize z-component to 1.0 for depth scaling
    o.ray_eyes /= abs(o.ray_eyes.z)
    # Transform to worldspace
    o.ray_world = mul(_CameraInvViewMatrix, float4(o.ray_eyes, 0.0)).xyz
    return o

# Fragment Shader
fixed4 frag(v2f i):
    # 1. Get Depth
    float depth_raw = tex2D(_CameraDepthTexture, i.uv).r
    float depth_eye = LinearEyeDepth(depth_raw)
    
    # 2. Scale Depth to True Distance
    float dist_to_mesh = depth_eye * length(i.ray_world)
    
    # 3. Raymarch
    float3 ro = _WorldSpaceCameraPos
    float3 rd = normalize(i.ray_world) # Note: rd is normalized, but dist_to_mesh uses the un-normalized length logic from vert
    # Correction: The formula |r| = d * |rn| assumes rn is the vector passed from vert.
    # In the loop, we use the normalized rd for stepping, but compare t against dist_to_mesh.
    
    float t = 0.0
    fixed4 vol_color = fixed4(0, 0, 0, 0)
    bool hit = false
    
    for (int i = 0; i < 64; i++):
        if (t >= dist_to_mesh):
            # Ray passed the mesh, stop marching
            break
            
        float3 p = ro + t * rd
        float d = SDF(p)
        
        if (d < 0.001):
            hit = true
            vol_color = ComputeColor(p, d) # Placeholder for shading logic
            break
        elif (t > 100.0): # Max distance
            break
            
        t += d
        
    # 4. Blend
    fixed3 bg_color = tex2D(_MainTex, i.uv).rgb
    if (hit):
        return fixed4(bg_color * (1.0 - vol_color.a) + vol_color.rgb * vol_color.a, 1.0)
    else:
        return fixed4(bg_color, 1.0)
```

**Parameters:**
*   `_CameraDepthTexture`: Sampler for the scene depth buffer [S3, unofficial].
*   `maxstep`: Maximum number of raymarching iterations (e.g., 64) [S3, unofficial].
*   `epsilon`: Convergence threshold for SDF hit detection (e.g., 0.001) [Parent](21-distance-field-ray-marching.md).

**Edge Cases and Pitfalls:**
*   **Ray Direction Flip:** In eyespace, $z < 0$ is forward. Failing to use `abs()` when normalizing the z-component causes the ray direction to flip, rendering the scene inverted [S3, unofficial].
*   **Precision:** Depth buffer precision (typically 16-bit or 24-bit) can cause artifacts for objects very close to the camera or very far away. Using linear eye depth helps mitigate this [S3, unofficial].
*   **Transparent Meshes:** This method assumes the depth buffer contains the nearest *opaque* surface. Transparent meshes may not write to the depth buffer correctly, leading to incorrect occlusion of raymarched objects [G].

## Subtopics

### Radii Scaling for Sphere-Cone Occlusion
A technique to compute a scaling factor for sphere-cone radii to guarantee correct occlusion in the depth buffer for scale-invariant integral surfaces [S4]. It identifies the worst-case skeleton configuration (two segment primitives aligned with direction $-\mathbf{v}$, both having radius $\tau$ at point $q$) and exploits surface scale invariance to restrict the scaling factor computation to a unit radius case [S4]. The scaling factor is computed numerically as the distance from $q$ to the isosurface in direction $\mathbf{v}$ [S4]. The worst-case configuration is independent of the actual skeleton layout [S4].

### Multipass Depth-Based Ray Marching
An extension to the Holistic UOI pipeline that uses multipass rendering to support 3D object intersections and classic triangle rasterization integration [S5]. Each scene SDF component is defined as an independent virtual scene equation and rendered in a separate pass [S5]. A custom-made depth buffer (second floating-point render target) stores the minimum distance values from previous passes [S5]. During subsequent passes, an additional check compares the current ray distance against the depth buffer value to handle occlusion [S5]. This solves the limitation of single-pass rendering which could not support intersections between scene SDF components [S5].

### Occlusion Handling via Depth Buffer Write
A technique used in interval shading splatting (e.g., for tetrahedron particles) to ensure particles are occluded by preceding geometry [S6, unofficial]. The pixel shader computes the pixel depth as the depth of the near point of the interval ($z_{min}$) and writes this depth to the depth buffer using DirectX's `SV_Depth` semantic [S6, unofficial]. This overcomes the limitation where splatted particles would otherwise ignore the depth buffer [S6, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(N \cdot M)$, where $N$ is the number of pixels and $M$ is the maximum number of raymarching steps. The depth buffer lookup is $O(1)$ per pixel.
*   **Memory Complexity:** $O(W \cdot H)$ for the depth buffer texture, where $W, H$ are screen dimensions.
*   **Performance:** The method adds minimal overhead to the raymarching loop (one depth texture sample and one comparison per pixel). However, it requires the scene to be rendered to a depth buffer first, adding a render pass or requiring the depth buffer to be available from previous opaque geometry rendering [S2, unofficial][S3, unofficial].
*   **Strengths:** Simple to implement; correctly handles occlusion between raymarched and rasterized geometry; works in real-time [S2, unofficial][S3, unofficial].
*   **Limitations:** Does not handle transparency in the depth buffer correctly; limited by depth buffer precision; raymarched objects cannot occlude each other if they are part of the same volume without additional logic [G].

## Background
The technique is widely used in real-time graphics engines (e.g., Unity) to integrate procedural SDF objects with standard mesh-based scenes [S2, unofficial][S3, unofficial]. It addresses the fundamental incompatibility between raymarching (which is view-dependent and lacks a fixed depth) and rasterization (which relies on a depth buffer for occlusion) [S3, unofficial]. The specific method of scaling depth by the ray vector length is detailed in Adrian Bociaga's tutorial on raymarching distance fields [S3, unofficial]. Variations like multipass depth-based marching extend this to support complex SDF intersections [S5].

## Sources
[S1] Как Я Заставил Esp8266 Рисовать 3d, Стрелять И Летать: Полный ..., https://habr.com/ru/articles/1097380/, fetched 2026-10-26 (unofficial)
[S2] Kobakat/VolumetricRayCasting, https://github.com/Kobakat/VolumetricRayCasting, fetched 2026-10-26 (unofficial)
[S3] Raymarching Distance Fields: Concepts and Implementation ..., https://adrianb.io/2016/10/01/raymarching.html, fetched 2026-10-27 (unofficial)
[S4] Fast Ray Tracing of Scale‐Invariant Integral Surfaces, https://doi.org/10.1111/cgf.14208, fetched 2026-10-26
[S5] Real-time visualization of Dynamic Unlimited Objects Instancing, https://doi.org/10.24132/csrn.2018.2802.4, fetched 2026-10-26
[S6] PDF Volumetric Rendering of Particle, https://jysandy.github.io/Sandilya-Jandhyala-Dissertation.pdf, fetched 2026-10-29 (unofficial)
