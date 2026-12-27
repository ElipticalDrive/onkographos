# Perspective-Correct Point Splatting Vertex Shader

Also called: Point Splatting with Perspective Correction, Point Sprite Sizing

## Overview
This method renders point clouds as splats with size attenuation based on perspective projection, ensuring the visual size of points corresponds to their world-space radius [S1, unofficial]. It solves the problem of points appearing incorrectly sized in perspective views, where naive fixed-size point sprites fail to account for depth-dependent scaling [S3, unofficial].

## How it works
**Inputs:**
- `in_position`: 3D world-space position of the point (vec3) [S1, unofficial].
- `particle_radius`: World-space radius of the point splat (float) [S1, unofficial].
- `view_proj_matrix`: Combined view and projection matrix (mat4) [S1, unofficial].
- `viewport_size`: Viewport dimensions, specifically `viewport_size[1]` (height) [S1, unofficial].
- `fov_y`: Vertical field of view in radians (float) [S1, unofficial].

**Outputs:**
- `gl_Position`: Clip-space position (vec4) [S1, unofficial].
- `gl_PointSize`: Screen-space size of the point (float) [S1, unofficial].

**Steps:**
1. Transform `in_position` to clip space using `view_proj_matrix` and assign to `gl_Position` [S1, unofficial].
2. Calculate `gl_PointSize` using the perspective scaling formula [S1, unofficial]:
   $$ gl\_PointSize = viewport\_size[1] \times \left(\frac{1}{\tan(fov\_y / 2)}\right) \times \frac{particle\_radius}{gl\_Position.w} $$
   This scales the point size inversely with depth (`gl_Position.w`) [S1, unofficial].
3. Pass `particle_radius` to the fragment shader [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def vertex_shader(in_position, particle_radius, view_proj_matrix, viewport_size, fov_y):
    # Standard vector/matrix operations [G]
    gl_Position = view_proj_matrix * vec4(in_position, 1.0)
    
    # Perspective scaling: cotangent of half vertical FOV
    cot_fov_half = 1.0 / tan(fov_y / 2.0)
    
    # Inverse depth scaling for correct perspective size
    gl_PointSize = viewport_size[1] * cot_fov_half * particle_radius / gl_Position.w
    
    return gl_Position, gl_PointSize
```

**Parameters:**
- `fov_y`: Vertical field of view in radians, used to calculate perspective scaling [S1, unofficial].
- `viewport_size[1]`: Viewport height used for scaling [S1, unofficial].
- `particle_radius`: World-space radius of the point splat [S1, unofficial].
- Typical values: Not given in the sources.

**Alternative Implementation:**
Some implementations compute projected corner components using projection matrix rows, yielding `gl_PointSize = uScreenWidth * 0.5 * projectedCornerX * 2.0 / projectedCornerW * smoothstep(0., 1., data.a / 4.)` or `pow(data.a / 4., 0.1)` for opacity control [S2, unofficial].

**Edge Cases and Pitfalls:**
- Division by zero occurs if `gl_Position.w` is zero or near-zero, requiring a depth clamp or epsilon guard [G].
- The formula assumes `gl_Position.w` correctly represents view-space depth in a standard perspective projection [G].

## Subtopics

### [Particle Sprite Rendering](14226-particle-sprite-rendering.md)
Particle Sprite Rendering displays 3D data points as members of a particle system without surface fitting or interpolation, using animation for depth cues. It differs from surface rendering by not mapping data points onto a surface, avoiding surface fitting overhead and interpolation bias.

### Point Scaling via OpenGL Point Parameter
A technique to scale points automatically according to distance from the eye point using the OpenGL point parameter extension, overcoming the limitation of standard `glPointSize` which does not support perspective scaling [S3, unofficial]. The extension scales according to distance $d$, not the $z$-coordinate [S3, unofficial]. Using a lower bound for $z$ ensures the point size is never smaller than the true size, preventing holes [S3, unofficial].

**Formula:**
- Lower bound for $z^2$: $z^2 \ge d^2 \times k$, where $d$ is the distance to the eye, and $k = (1 + 2\tan^2(\theta/2))^{-1}$ [S3, unofficial].
- Conservative point diameter: $D = \frac{H}{2 \sqrt{2} d k \tan(\theta/2)}$, where $H$ is the viewport height [S3, unofficial].
- OpenGL point size formula: $D = D_0 \sqrt{\frac{1}{a + b d + c d^2}}$, where $D_0$ is user-defined diameter, $a,b,c$ are constants, and $d$ is distance to eye [S3, unofficial].

**Parameters:**
- To match the derived diameter $D$, set $D_0 = 1$, $a = 0$, $b = 0$, and $c = \frac{2 k \tan^2(\theta/2)}{H^2}$ [S3, unofficial].

**Pitfall:**
- The extension scales by distance $d$, not $z$-coordinate [S3, unofficial]. Using a lower bound for $z$ ensures conservative sizing and prevents holes [S3, unofficial].

## Operating characteristics
- **Time Complexity:** $O(1)$ per vertex for the vertex shader calculations [G].
- **Memory Complexity:** $O(1)$ additional memory per vertex [G].
- **Measured Performance:** Hardware accelerated point rendering using OpenGL is often faster than Marching Cubes for isosurface rendering [S3, unofficial].
- **Scaling:** Not given in the sources.
- **Strengths:** Error from drawing points as viewport-parallel discs is tolerable; hardware acceleration provides significant speedups over software marching cubes [S3, unofficial].
- **Limitations:** Standard `glPointSize` lacks perspective scaling; the extension scales by distance $d$ rather than $z$, requiring conservative bounds that may overestimate size [S3, unofficial].
- **When to Use:** When perspective-correct point sizing is required and the OpenGL point parameter extension is available, particularly for isosurfaces or particle systems [S3, unofficial].
- **When Not to Use:** Not given in the sources.

## Background
It was developed to address the limitations of standard `glPointSize` in perspective views, where points do not scale correctly with depth, and to leverage the OpenGL point parameter extension for automatic distance-based scaling [S3, unofficial].

## Sources
[S1] arminkz/PointCloudRendering, https://github.com/arminkz/PointCloudRendering, fetched 2026-10-28 (unofficial)
[S2] GitHub - zk8085454/VolumeParticleShadows: Half angle slicing technique ..., https://github.com/zk8085454/VolumeParticleShadows/, fetched 2026-10-28 (unofficial)
[S3] Hardware Accelerated Point Rendering of Isosurfaces, http://wscg.zcu.cz/wscg2003/Papers_2003/J61.pdf, fetched 2026-10-26 (unofficial)
