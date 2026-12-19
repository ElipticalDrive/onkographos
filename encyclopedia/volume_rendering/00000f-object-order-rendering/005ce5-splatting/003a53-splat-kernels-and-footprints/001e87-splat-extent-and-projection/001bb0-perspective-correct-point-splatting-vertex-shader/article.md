# Perspective-Correct Point Splatting Vertex Shader

Also called: Point Splatting with Perspective Correction, Point Sprite Sizing

## Overview
This method renders point clouds as splats with size attenuation based on perspective projection, ensuring the visual size of points corresponds to their world-space radius [S1, unofficial]. It solves the problem of points appearing incorrectly sized in perspective views, where naive fixed-size point sprites fail to account for depth-dependent scaling [S3, unofficial].

## How it works
**Inputs:**
- `in_position`: 3D world-space position of the point (vec3) [S1, unofficial].
- `in_color`: Color of the point (vec3) [S1, unofficial].
- `particle_radius`: World-space radius of the point splat (float) [S1, unofficial].
- `view_proj_matrix`: Combined view and projection matrix (mat4) [S1, unofficial].
- `viewport_height`: Viewport height, corresponding to `viewport_size[1]` (float) [S1, unofficial].
- `fov_y`: Vertical field of view in radians (float) [S1, unofficial].

**Outputs:**
- `gl_Position`: Clip-space position (vec4) [S1, unofficial].
- `gl_PointSize`: Screen-space size of the point (float) [S1, unofficial].
- `VertOut`: Output struct containing `particle_radius` and `in_color` passed to the fragment shader [S1, unofficial].

**Data Structures:**
- `VertOut`:
  - `float particle_radius`
  - `vec3 in_color`

**Steps:**
1. Transform the input position `in_position` to clip space using the `view_proj_matrix` and assign to `gl_Position` [S1, unofficial].
2. Calculate `gl_PointSize` using the perspective scaling formula [S1, unofficial]:
   $$ gl\_PointSize = viewport\_height \times \left(\frac{1}{\tan(fov\_y / 2)}\right) \times \frac{particle\_radius}{gl\_Position.w} $$
   This scales the point size inversely with depth (`gl_Position.w`) [S1, unofficial].
3. Pass the `particle_radius` and `in_color` to the fragment shader via the output struct `VertOut` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def vertex_shader(in_position: vec3, in_color: vec3, particle_radius: float,
                  view_proj_matrix: mat4, viewport_height: float, fov_y: float):
    # Step 1: Transform to clip space
    gl_Position = view_proj_matrix * vec4(in_position, 1.0)

    # Step 2: Calculate perspective-correct point size
    cot_fov_half = 1.0 / tan(fov_y / 2.0)
    gl_PointSize = viewport_height * cot_fov_half * particle_radius / gl_Position.w

    # Step 3: Pass data to fragment shader
    VertOut = {
        'particle_radius': particle_radius,
        'in_color': in_color
    }
    return gl_Position, gl_PointSize, VertOut
```

**Parameters:**
- `fov_y`: The vertical field of view in radians, used to calculate perspective scaling [S1, unofficial].
- `viewport_height`: The dimensions of the viewport, specifically `viewport_size[1]` (height) is used for scaling [S1, unofficial].
- `particle_radius`: The world-space radius of the point splat [S1, unofficial].
- Typical values: Not given in the sources [S1, S3, unofficial].

**Alternative Implementation:**
Some implementations compute the projected corner X and W components using projection matrix rows, yielding `gl_PointSize = uScreenWidth * 0.5 * projectedCornerX * 2.0 / projectedCornerW * smoothstep(0., 1., data.a / 4.)` or `pow(data.a / 4., 0.1)` for opacity control [S2, unofficial].

**Edge Cases and Pitfalls:**
- Precision issues may arise if `gl_Position.w` is very small or zero, leading to undefined point sizes [G].
- The formula assumes a standard perspective projection matrix where `gl_Position.w` corresponds to view-space depth [G].

## Subtopics

### [Particle Sprite Rendering](14226-particle-sprite-rendering.md)
Particle Sprite Rendering displays 3D data points as members of a particle system without surface fitting or interpolation, using animation for depth cues. It differs from surface rendering by not mapping data points onto a surface, avoiding surface fitting overhead and interpolation bias.

### Point Scaling via OpenGL Point Parameter
A technique to scale points automatically according to distance from the eye point using the OpenGL point parameter extension, overcoming the limitation of standard `glPointSize` which does not support perspective scaling [S3, unofficial]. The point parameter extension scales according to distance $d$, not z-coordinate [S3, unofficial]. Using a lower bound for $z$ ensures the point size is never smaller than the true size, preventing holes [S3, unofficial].

**Formula:**
- Lower bound for $z^2$:
  $$ z^2 \ge d^2 \times k $$
  where $d$ is the distance to the eye, and $k = (1 + 2\tan^2(\theta/2))^{-1}$ [S3, unofficial].
- Conservative point diameter:
  $$ D = \frac{H}{2 \sqrt{2} d k \tan(\theta/2)} $$
  where $H$ is the viewport height [S3, unofficial].
- OpenGL point size formula:
  $$ D = D_0 \sqrt{\frac{1}{a + b d + c d^2}} $$
  where $D_0$ is user-defined diameter, $a,b,c$ are constants, and $d$ is distance to eye [S3, unofficial].

**Parameters:**
- To match the derived diameter $D$, set $D_0 = 1$, $a = 0$, $b = 0$, and $c = \frac{2 k \tan^2(\theta/2)}{H^2}$ [S3, unofficial].

**Pitfall:**
- The point parameter extension scales according to distance $d$, not z-coordinate [S3, unofficial]. Using a lower bound for $z$ ensures the point size is never smaller than the true size, preventing holes [S3, unofficial].

## Operating characteristics
- **Time Complexity:** $O(1)$ per vertex for the vertex shader calculations [G].
- **Memory Complexity:** $O(1)$ additional memory per vertex for the output struct [G].
- **Measured Performance:** Hardware accelerated point rendering using OpenGL is often faster than Marching Cubes for isosurface rendering [S3, unofficial].
- **Scaling:** Not given in the sources [S1, S3, unofficial].
- **Strengths:** Not given in the sources [S1, S3, unofficial].
- **Limitations:** Not given in the sources [S1, S3, unofficial].
- **When to Use:** Not given in the sources [S1, S3, unofficial].
- **When Not to Use:** Not given in the sources [S1, S3, unofficial].

## Background
It was developed to address the limitations of standard `glPointSize` in perspective views, where points do not scale correctly with depth [S3, unofficial].

## Sources
[S1] arminkz/PointCloudRendering, https://github.com/arminkz/PointCloudRendering, fetched 2026-10-28 (unofficial)
[S2] GitHub - zk8085454/VolumeParticleShadows: Half angle slicing technique ..., https://github.com/zk8085454/VolumeParticleShadows/, fetched 2026-10-28 (unofficial)
[S3] Hardware Accelerated Point Rendering of Isosurfaces, http://wscg.zcu.cz/wscg2003/Papers_2003/J61.pdf, fetched 2026-10-26 (unofficial)
