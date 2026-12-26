# Voxel Shading Pipeline

Also called: Block Shading, Shading and Lighting, Voxel Lighting

## Overview
The Voxel Shading Pipeline computes the final color of a voxel hit by a ray by combining sampled albedo, Lambertian diffuse lighting, rim lighting, indirect illumination, and specular highlights [S1, unofficial]. It distinguishes itself from simpler models by integrating a compact microfacet specular term and specific emissive handling directly into the shading equation, rather than relying on pre-computed lightmaps or complex global illumination [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Input:** Ray origin $O$, ray direction $V$, hit position $P_{hit}$, hit cell coordinates $C_{cell}$ (integer), hit face normal $N_{face}$, block type $B$, time $t$, and light direction $L_{dir}$ [S1, unofficial].
- **Output:** Final pixel color $C_{final}$ [S1, unofficial].

**Data Structures:**
- `hitCell`: 3D integer vector $(x, y, z)$ identifying the voxel grid cell [S1, unofficial].
- `hitFaceNormal`: 3D float vector, normalized, representing the surface normal at the hit point [S1, unofficial].
- `albedo`: 3D float vector sampled from a texture or block definition [S1, unofficial].

**Steps:**

1.  **Calculate Local Position:**
    Compute the local position within the voxel by subtracting the integer cell coordinates from the hit position and applying the fract function [S1, unofficial]:
    $$ P_{local} = \text{fract}(P_{hit} - C_{cell}) $$
    [S1, unofficial]

2.  **Sample Albedo:**
    Sample the block's albedo texture using $C_{cell}$ and $P_{local}$ [S1, unofficial]. Let the result be $A_{base}$ [S1, unofficial].

3.  **Compute Lighting Vectors:**
    - Normalize the hit face normal: $N = \text{normalize}(N_{face})$ [S1, unofficial].
    - Define the view vector: $V = \text{normalize}(rayDir)$ [S1, unofficial].
    - Define the light direction: $L = \text{normalize}(L_{dir})$ [S1, unofficial].
    - Compute the half vector: $H = \text{normalize}(L - V)$ [S1, unofficial].

4.  **Compute Diffuse and Rim Terms:**
    - Lambertian diffuse term:
      $$ nDotL = \max(0.0, N \cdot L) $$
      $$ \text{lambert} = nDotL $$
      [S1, unofficial]
    - Rim lighting:
      $$ \text{rim} = \text{pow}(1.0 - \max(0.0, N \cdot V), 2.2) \times 0.12 $$
      [S1, unofficial]

5.  **Compute Shadow:**
    Cast a shadow ray from $P_{hit} + N \times 0.01$ in direction $L$. If the ray hits a voxel, $shadow = 0.0$; otherwise, $shadow = 1.0$ [S1, unofficial].

6.  **Compute Direct and Indirect Light:**
    - Define light color: $C_{light} = (1.0, 0.96, 0.85)$ [S1, unofficial].
    - Define ambient: $C_{ambient} = (0.12, 0.14, 0.18)$ [S1, unofficial].
    - Direct light:
      $$ C_{direct} = C_{light} \times \text{lambert} $$
      [S1, unofficial]
    - Indirect light:
      $$ C_{indirect} = 0.25 \times A_{base} $$
      [S1, unofficial]
    - If the block type is emissive ($B = \text{BLOCK\_EMISSIVE}$):
      - Get emission color $C_{emission}$ and intensity [S1, unofficial].
      - Update indirect light:
        $$ C_{indirect} \leftarrow C_{indirect} + 0.35 \times C_{emission} $$
        [S1, unofficial]
      - Update direct light:
        $$ C_{direct} \leftarrow C_{direct} + 0.5 \times C_{emission} $$
        [S1, unofficial]

7.  **Compute Absorption Color:**
    Sample or compute an absorption color $C_{absorp}$ based on the block properties and light direction [S1, unofficial].

8.  **Combine Lighting (Lit Color):**
    Calculate the intermediate lit color $C_{lit}$ using the following formula [S1, unofficial]:
    $$ C_{lit} = (shadow \times C_{direct} + C_{ambient}) \times (A_{base} \times C_{absorp}) + (C_{indirect} \times C_{absorp}) + (\text{rim} \times 0.6 \times C_{absorp}) $$
    [S1, unofficial]

9.  **Add Specular Highlight:**
    Apply a compact microfacet specular term (GGX-like) [S1, unofficial]:
    - Parameters: roughness $r = 0.54$, $F_0 = 0.14$, $\alpha = r^2$ [S1, unofficial].
    - Geometric term components:
      $$ \alpha_{sqr} = \alpha^2 $$
      $$ \text{denom} = (N \cdot H)^2 (\alpha_{sqr} - 1.0) + 1.0 $$
      $$ D = \frac{\alpha_{sqr}}{\pi \times \text{denom}^2 + 10^{-6}} $$
      [S1, unofficial]
    - Fresnel term:
      $$ F = F_0 + (1.0 - F_0) \times \text{pow}(1.0 - L \cdot H, 5.0) $$
      [S1, unofficial]
    - Specular contribution:
      $$ k = 0.5 \times \alpha $$
      $$ k_2 = k^2 $$
      $$ \text{specular} = \frac{(N \cdot L) \times D \times F}{\max(10^{-6}, (L \cdot H)^2 (1.0 - k_2)) + k_2} $$
      [S1, unofficial]
    - Add to lit color:
      $$ C_{lit} \leftarrow C_{lit} + shadow \times \text{specular} \times C_{absorp} \times C_{lit} $$
      [S1, unofficial]
    - Modulate by shadow:
      $$ C_{lit} \leftarrow C_{lit} \times \max(0.7, shadow) $$
      [S1, unofficial]

10. **Tone Mapping:**
    Apply Reinhard-like tone mapping to produce the final color [S1, unofficial]:
    $$ C_{final} = 1.0 - \exp(-2.0 \times C_{lit}) $$
    [S1, unofficial]

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def voxel_shading_pipeline(hit_position, hit_cell, hit_face_normal, ray_dir, block_type, time, sun_vec):
    # 1. Local Position
    local_pos = fract(hit_position - vec3(float(hit_cell.x), float(hit_cell.y), float(hit_cell.z)))
    
    # 2. Albedo
    albedo = sample_block_albedo(hit_cell, local_pos)
    
    # 3. Vectors
    N = normalize(hit_face_normal)
    V = normalize(ray_dir)
    L = normalize(sun_vec)
    H = normalize(L - V)
    
    # 4. Diffuse and Rim
    nDotL = max(0.0, dot(N, L))
    rim = pow(1.0 - max(0.0, dot(N, V)), 2.2) * 0.12
    
    # 5. Shadow
    shadow = 1.0
    if ENABLE_SHADOW:
        sh = trace_voxel(hit_position + N * 0.01, L)
        if sh.hit:
            shadow = 0.0
            
    # 6. Direct and Indirect Light
    light_color = vec3(1.0, 0.96, 0.85)
    ambient = vec3(0.12, 0.14, 0.18)
    
    direct_light = light_color * nDotL
    indirect_light = 0.25 * albedo
    
    if block_type == BLOCK_EMISSIVE:
        emission = get_emissive_color(hit_cell) * get_emissive_intensity(hit_cell)
        indirect_light += 0.35 * emission
        direct_light += 0.5 * emission
        
    # 7. Absorption Color (Placeholder for complex function)
    absorp_color = compute_absorption_color(hit_position, L)
    
    # 8. Combine Lighting
    diff_albedo = albedo * absorp_color
    lit = (shadow * direct_light + ambient) * diff_albedo + (indirect_light * absorp_color) + (rim * 0.6 * absorp_color)
    
    # 9. Specular
    roughness = 0.54
    F0 = 0.14
    alpha = roughness * roughness
    alpha_sqr = alpha * alpha
    
    dot_NH = max(0.0, dot(N, H))
    dot_LH = max(0.0, dot(L, H))
    dot_NL = max(0.0, dot(N, L))
    
    denom = dot_NH * dot_NH * (alpha_sqr - 1.0) + 1.0
    D = alpha_sqr / (PI * denom * denom + 1e-6)
    F = F0 + (1.0 - F0) * pow(1.0 - dot_LH, 5.0)
    
    k = 0.5 * alpha
    k2 = k * k
    
    specular = (dot_NL * D * F) / (max(1e-6, dot_LH * dot_LH * (1.0 - k2)) + k2)
    
    lit += shadow * specular * absorp_color * lit
    lit *= max(0.7, shadow)
    
    # 10. Tone Mapping
    final_color = 1.0 - exp(-2.0 * lit)
    
    return final_color
```

## Subtopics

### Per-Block Lighting with Per-Pixel Adjustment
A lighting optimization that computes illumination per voxel block rather than per pixel, then applies per-pixel modifiers to retain shading detail [S3, unofficial]. It calculates base lighting values for an entire voxel block and applies per-pixel adjustments to the block lighting to prevent uniform shading and maintain surface variation [S3, unofficial].

## Operating characteristics
- **Time Complexity:** $O(1)$ per hit voxel, assuming constant-time texture sampling and shadow ray tracing [S1, unofficial].
- **Memory Complexity:** $O(1)$ auxiliary memory per shading call [S1, unofficial].
- **Strengths:** Provides visually rich results with diffuse, specular, rim, and emissive components in a single pass [S1, unofficial]. The use of hard shadows and simple indirect light keeps performance high [S1, unofficial].
- **Limitations:** The shadow ray adds a secondary traversal cost [S1, unofficial]. The specular term is an approximation and may not match physically based rendering accuracy [S1, unofficial].
- **When to use:** Real-time voxel rendering where visual fidelity is prioritized over physical accuracy [S1, unofficial].
- **When not to use:** Scenes requiring accurate global illumination or soft shadows [S1, unofficial].

## Background
The method originates from community-driven voxel shader implementations, specifically the "Voxel-World-Shader" project [S1, unofficial]. It builds on custom shading models [G] and incorporates techniques from ray-marched voxel simulations [S2, unofficial]. The approach was developed to provide interactive lighting in voxel worlds without the overhead of traditional rasterization or complex volumetric path tracing [S1, unofficial][S2, unofficial].

## Sources
[S1] GitHub - razzle-reinizu/Voxel-World-Shader: A GLSL voxel-world shader ..., https://github.com/razzle-reinizu/Voxel-World-Shader, fetched 2026-10-25 (unofficial)
[S2] Ray-Marched Voxel Simulation - Joris Rijsdijk, https://www.jorisar.nl/blog/VoxelPlayground/, fetched 2026-10-25 (unofficial)
[S3] Smooth terrain with voxel DDA raymarching, https://www.youtube.com/watch?v=CxoC0E7inUg, fetched 2026-10-25 (unofficial)
