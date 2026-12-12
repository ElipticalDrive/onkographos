# Per-Splat Relighting
## Overview
Per-Splat Relighting computes a lighting multiplier for a Gaussian splat based on its geometric properties (normal), ambient occlusion, and confidence, allowing for dynamic illumination of splat clouds [S1, unofficial]. It differs from [Photon Splatting](2832-photon-splatting.md) by calculating lighting analytically per splat rather than storing photon densities, and from [Splat Painting](2839-splat-painting.md) by explicitly modeling light interaction rather than treating color as a static attribute [S1, unofficial].
## How it works
**Inputs:**
- `splat_lighting`: A buffer or texture containing packed lighting records for each splat [S1, unofficial].
- `splat_index`: The index of the current splat being processed [S1, unofficial].
- `world_position`: The 3D world position of the splat center [S1, unofficial].
- `light_rig`: A flat array of light parameters, organized in chunks of 4 vectors per light [S1, unofficial].
- `ambient`: A `vec3` representing ambient light color/intensity [S1, unofficial].
- `unlit_level`: A `vec3` representing the base color of the splat without lighting [S1, unofficial].
- `gain`: A scalar multiplier for the lighting contribution [S1, unofficial].

**Outputs:**
- `color`: The final lit color of the splat [S1, unofficial].

**Data Structures:**
The lighting record is unpacked from `splat_lighting[splat_index]` into a structure with the following fields: `rg` stores the octahedral normal representation, `b` stores the ambient occlusion value, and `a` stores the confidence value [S1, unofficial].

**Steps:**
1. **Unpack Lighting Record:** Extract the normal, AO, and confidence from the packed splat lighting data [S1, unofficial].
2. **Normalize Normal:** Convert the octahedral normal to a 3D vector. If the length is zero, default to `(0, 0, 1)` [S1, unofficial].
3. **Compute Direct Lighting:** Initialize `direct` to zero. Iterate over each light in `light_rig`: extract light direction, attenuation parameters, and type; calculate the vector to the light and its distance; apply attenuation based on distance and light type (omni or spot); compute the diffuse contribution using the dot product of the normal and light direction; accumulate the tinted, attenuated direct lighting [S1, unofficial].
4. **Compute Irradiance:** Combine ambient lighting (scaled by AO) and direct lighting (scaled by confidence) [S1, unofficial].
5. **Return Result:** Add the weighted irradiance to the `unlit_level` scaled by `gain` [S1, unofficial].

**Formulas:**
- **Omni Attenuation:**
  $$ \text{omni\_attenuation}(dist, inv\_range, decay) = \max(1.0 - (dist \cdot inv\_range)^4, 0)^2 \cdot dist^{-decay} $$
  Where:
  - $dist$: Distance to the light.
  - $inv\_range$: Inverse of the light's range.
  - $decay$: Exponential decay factor.

- **Spot Light Attenuation:**
  $$ \text{rim} = \frac{1.0 - \max(\text{dot}(-\text{to\_light}, \text{spot\_direction}), \text{setup}.b)}{\max(1e-4, 1.0 - \text{setup}.b)} $$
  $$ \text{attenuation} *= 1.0 - \text{pow}(\text{clamp}(\text{rim}, 0, 1), \text{setup}.a) $$

- **Final Color:**
  $$ \text{irradiance} = \text{ambient} \cdot \text{ao} + \text{direct} \cdot \text{confidence} $$
  $$ \text{color} = \text{unlit\_level} + \text{gain} \cdot \text{irradiance} $$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def per_splat_relighting(splat_lighting, splat_index, world_position, light_rig, ambient, unlit_level, gain):
    # Step 1: Unpack lighting record
    record = splat_lighting[splat_index]
    oct_normal = vec2(record.r, record.g)
    ao = record.b
    confidence = record.a

    # Step 2: Normalize normal
    world_normal = oct_to_vec3(oct_normal)
    normal_length = length(world_normal)
    if normal_length > 0:
        world_normal = world_normal / normal_length
    else:
        world_normal = vec3(0, 0, 1)

    # Step 3: Loop over lights
    direct = vec3(0, 0, 0)
    num_lights = len(light_rig) // 4
    
    for i in range(num_lights):
        base_idx = i * 4
        light_dir_vec = light_rig[base_idx + 0] # vec4
        tint = light_rig[base_idx + 1]           # vec4
        setup = light_rig[base_idx + 2]          # vec4
        spot_dir = light_rig[base_idx + 3]       # vec4
        
        to_light = light_dir_vec.xyz
        attenuation = 1.0
        
        light_type = int(tint.a + 0.5)
        
        if light_type != 0:
            relative = to_light - world_position
            dist = length(relative)
            if dist < 1e-6:
                continue
            to_light = relative / dist
            attenuation = omni_attenuation(dist, setup.r, setup.g)
            
            if light_type == 2: # Spot light
                cone_cosine = max(dot(-to_light, spot_dir.xyz), setup.b)
                rim = (1.0 - cone_cosine) / max(1e-4, 1.0 - setup.b)
                attenuation *= 1.0 - pow(clamp(rim, 0, 1), setup.a)
        
        direct += tint.rgb * attenuation * max(dot(world_normal, to_light), 0)

    # Step 4: Compute irradiance
    irradiance = ambient * ao + direct * confidence
    
    # Step 5: Return result
    return unlit_level + gain * irradiance

def omni_attenuation(dist, inv_range, decay):
    return max(1.0 - (dist * inv_range)**4, 0)**2 * dist**(-decay)

def oct_to_vec3(oct_normal):
    # Standard octahedral normal decoding [G]
    v = vec3(oct_normal.x, oct_normal.y, 1.0 - abs(oct_normal.x) - abs(oct_normal.y))
    if v.z < 0:
        v.xy = (1.0 - abs(v.y)) * sign(v.x) * vec2(1.0, 1.0) + (1.0 - abs(v.x)) * sign(v.y) * vec2(1.0, 1.0)
    return normalize(v)
```
## Subtopics

### [Metal Gaussian Splat Relighting](18908-metal-gaussian-splat-relighting.md)
Adds PBR materials and dynamic indirect lighting to Gaussian Splatting, solving the limitation that standard SH-based splatting lacks material definitions for realistic light interaction. It distinguishes itself from sibling methods by using explicit material properties and environment maps rather than pre-computed sprite lighting. Choose it when physically based dynamic relighting is required.

### [Soft-Lit Sphere Sprite Generator](21588-soft-lit-sphere-sprite-generator.md)
Generates a 2D RGBA sprite representing a softly lit sphere with a restrained rough-plastic highlight, optimized for CPU-based point-cloud rendering without external renderer dependencies. It distinguishes itself from sibling methods by serving as a lightweight visual primitive for the relighting pipeline rather than computing lighting analytically [G]. Choose it when CPU-only rendering or simple sprite-based illumination is needed [G].

## Operating characteristics
Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] ReconWorldLab/godot-gaussian-splatting, https://github.com/ReconWorldLab/godot-gaussian-splatting, fetched 2026-10-27 (unofficial)
