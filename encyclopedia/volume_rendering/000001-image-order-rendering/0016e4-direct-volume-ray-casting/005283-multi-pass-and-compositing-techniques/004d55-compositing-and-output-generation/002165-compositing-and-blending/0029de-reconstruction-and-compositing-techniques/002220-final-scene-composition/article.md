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
- **3D Texture:** A volume texture where each texel stores the accumulated volumetric contribution for a specific ray segment, specifically transmittance and in-scattered light [S1, unofficial].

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
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def final_scene_composition(scene_color, linear_depth, screen_coords, volume_texture, near, far):
    """
    Composites pre-integrated volumetric data onto the opaque scene.
    Args:
        scene_color: tuple of 3 floats, the color of the opaque fragment.
        linear_depth: float, the linear depth of the fragment from the depth buffer.
        screen_coords: tuple of 2 floats, the fragment's screen coordinates (u, v).
        volume_texture: 3D list of tuples, containing transmittance and in-scattered light.
        near: float, camera near plane.
        far: float, camera far plane.
    Returns:
        tuple of 3 floats, the final composited color.
    """
    # 1. Convert screen coordinates and linear depth to 3D texture coordinates
    # [G] Standard perspective depth mapping inverse to compute w coordinate.
    u, v = screen_coords
    w = (2.0 * near * far) / (far + near - linear_depth * (far - near))
    
    # 2. Sample the pre-integrated 3D texture using hardware trilinear interpolation
    transmittance, in_scattered_light = trilinear_sample(volume_texture, u, v, w)
    
    # 3. Composite
    final_color = (
        scene_color[0] * transmittance + in_scattered_light[0],
        scene_color[1] * transmittance + in_scattered_light[1],
        scene_color[2] * transmittance + in_scattered_light[2]
    )
    return final_color

def trilinear_sample(texture, u, v, w):
    """
    Performs trilinear interpolation on a 3D texture to fetch transmittance and in-scattered light [G].
    """
    # [G] Standard trilinear interpolation implementation
    x0, y0, z0 = int(u), int(v), int(w)
    x1, y1, z1 = x0 + 1, y0 + 1, z0 + 1
    dx, dy, dz = u - x0, v - y0, w - z0
    
    # Fetch 8 texels (assuming texture is a 3D list of (transmittance, in_scattered_light) tuples)
    t000 = texture[x0][y0][z0]
    t100 = texture[x1][y0][z0]
    t010 = texture[x0][y1][z0]
    t110 = texture[x1][y1][z0]
    t001 = texture[x0][y0][z1]
    t101 = texture[x1][y0][z1]
    t011 = texture[x0][y1][z1]
    t111 = texture[x1][y1][z1]
    
    # Interpolate along x
    t00 = lerp(t000, t100, dx)
    t10 = lerp(t010, t110, dx)
    t01 = lerp(t001, t101, dx)
    t11 = lerp(t011, t111, dx)
    
    # Interpolate along y
    t0 = lerp(t00, t10, dy)
    t1 = lerp(t01, t11, dy)
    
    # Interpolate along z
    result = lerp(t0, t1, dz)
    return result

def lerp(a, b, t):
    return (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]))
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
