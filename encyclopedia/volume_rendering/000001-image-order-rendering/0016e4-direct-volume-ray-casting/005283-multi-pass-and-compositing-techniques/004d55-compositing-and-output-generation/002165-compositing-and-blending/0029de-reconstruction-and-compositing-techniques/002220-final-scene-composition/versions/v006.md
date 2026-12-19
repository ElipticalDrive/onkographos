# Final Scene Composition
## Overview
Final Scene Composition is a post-processing technique that integrates pre-computed volumetric data into a standard rasterized scene [S1, unofficial]. It applies accumulated volumetric data during the post-processing or forward-lighting pass, avoiding full per-pixel ray-marching [S1, unofficial]. It differs from iterative compositing methods by sampling a pre-integrated 3D texture once per fragment and relying on hardware trilinear interpolation for performance [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Input 1:** Linear depth of the opaque scene fragment from the depth buffer [S1, unofficial].
- **Input 2:** Scene color from the opaque scene pass [S1, unofficial].
- **Input 3:** Pre-integrated 3D texture containing transmittance and in-scattered light [S1, unofficial].
- **Output:** Final composited pixel color [S1, unofficial].

**Data Structures:**
- **3D Texture:** A volume texture where each texel stores the accumulated volumetric contribution for a specific ray segment, specifically transmittance and in-scattered light [S1, unofficial]. The exact channel layout is Not given in the sources [S1, unofficial].

**Steps:**
1. **Retrieve Depth:** For each fragment in the opaque scene pass, retrieve the linear depth $d$ from the scene's depth buffer [S1, unofficial].
2. **Compute 3D Coordinates:** Convert the fragment's screen coordinates $(u, v)$ and linear depth $d$ into 3D texture coordinates $(u, v, w)$ using an exponential depth equation [S1, unofficial].
3. **Sample Volume:** Sample the pre-integrated 3D texture at $(u, v, w)$ using hardware trilinear interpolation (`GL_LINEAR`) to retrieve the volumetric contribution [S1, unofficial].
4. **Composite:** Apply the sampled transmittance to attenuate the scene color and add the in-scattered light [S1, unofficial].

**Formula:**
$$
\text{Final Color} = \text{Scene Color} \times \text{Transmittance} + \text{InScattered Light}
$$
Where:
- $\text{Scene Color}$ is the color from the opaque scene pass [S1, unofficial].
- $\text{Transmittance}$ is the sampled opacity/transmittance factor from the 3D texture [S1, unofficial].
- $\text{InScattered Light}$ is the sampled volumetric lighting contribution from the 3D texture [S1, unofficial].

**Pseudocode:**
```python
def final_scene_composition(scene_color, linear_depth, screen_coords, volume_texture, near, far):
    """
    Composites pre-integrated volumetric data onto the opaque scene.
    
    Args:
        scene_color: vec3, the color of the opaque fragment.
        linear_depth: float, the linear depth of the fragment from the depth buffer.
        screen_coords: vec2, the fragment's screen coordinates (u, v).
        volume_texture: 3D texture object, containing transmittance and in-scattered light.
        near: float, camera near plane.
        far: float, camera far plane.
        
    Returns:
        vec3, the final composited color.
    """
    # 1. Convert screen coordinates and linear depth to 3D texture coordinates
    # The source specifies using an exponential depth equation to map linear depth to w [S1, unofficial].
    # [G] Standard OpenGL exponential depth mapping for texture coordinates:
    u, v = screen_coords
    w = (2.0 * near * far) / (far + near - linear_depth * (far - near))
    
    # 2. Sample the pre-integrated 3D texture using hardware trilinear interpolation
    # [G] Hardware trilinear interpolation computes the weighted average of the 8 surrounding texels.
    transmittance, in_scattered_light = hardware_trilinear_sample(volume_texture, u, v, w)
    
    # 3. Composite
    final_color = scene_color * transmittance + in_scattered_light
    return final_color

def hardware_trilinear_sample(texture, u, v, w):
    """
    Simulates hardware trilinear interpolation to fetch transmittance and in-scattered light [G].
    In practice, this is handled by the GPU's texture unit (GL_LINEAR) [S1, unofficial].
    """
    # Implementation detail: The GPU interpolates between the 8 nearest texels 
    # based on fractional coordinates of (u, v, w).
    # Returns (transmittance, in_scattered_light)
    pass # Hardware call; exact interpolation weights depend on GPU architecture [G].
```

## Subtopics

### Volumetric Lighting Composition
A variant where the final image composition combines direct surface illumination, volumetric shadows, and caustic buffers [S2]. It specifically renders surface caustics to a separate render target to allow for low-pass filtering before composition, ensuring plausible lighting for participating media [S2].

## Operating characteristics
- **Time Complexity:** Not given in the sources [S1, unofficial].
- **Memory Complexity:** Not given in the sources [S1, unofficial].
- **Strengths:** Leverages hardware trilinear interpolation for sampling [S1, unofficial].
- **Limitations:** Not given in the sources [S1, unofficial].

## Background
This method is described in the context of implementing volumetric fog using 3D textures in OpenGL [S1, unofficial]. It is also related to techniques for real-time volume caustics, where volumetric lighting composition is used to combine various lighting terms [S2].

## Sources
[S1] Volumetric Fog Using 3D Textures in OpenGL - opengl, https://salivity.github.io/opengl/article/volumetric-fog-using-3-d-textures-in-open-gl, fetched 2026-10-27 (unofficial)
[S2] Real-time volume caustics with adaptive beam tracing, https://doi.org/10.1145/1944745.1944753, fetched 2026-10-28
