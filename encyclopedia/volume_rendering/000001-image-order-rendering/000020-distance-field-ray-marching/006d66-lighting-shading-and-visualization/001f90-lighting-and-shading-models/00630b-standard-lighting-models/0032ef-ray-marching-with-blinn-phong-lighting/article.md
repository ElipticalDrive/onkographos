# Ray Marching with Blinn-Phong Lighting

Also called: GPU Ray Marching with Signed Distance Fields

## Overview
This method renders scenes defined by implicit surfaces (Signed Distance Fields) by casting rays from a camera and iteratively stepping along them until a surface is hit, then shading the intersection point using a Blinn-Phong reflectance model [S1, unofficial]. It differs from analytical ray tracing by using iterative distance estimation to handle complex, non-analytic geometry, and it differs from pure diffuse models by including a specular highlight component [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Camera position (`u_camPos`), inverse projection matrix (`u_camInvProjMat`), world transformation matrix (`u_camToWorldMat`), maximum ray distance (`u_maxDis`), light direction (`u_lightDir`), light color (`u_lightColor`), diffuse intensity (`u_diffIntensity`), specular intensity (`u_specIntensity`), shininess exponent (`u_shininess`), ambient intensity (`u_ambientIntensity`), and background color (`u_clearColor`) [S1, unofficial].
*   **Outputs:** A fragment color (`gl_FragColor`) with alpha 1.0 [S1, unofficial].

**Data Structures:**
*   **Shaders:** The implementation uses two shader programs. The vertex shader (`vertCode`) and fragment shader (`fragCode`) are stored as string variables and passed to a shader material [S1, unofficial]. The fragment shader contains uniform declarations, scene definition functions (`scene`, `rayMarch`, `sceneCol`, `normal`), and the `main` function [S1, unofficial].
*   **Ray Data:** A ray is defined by an origin $\mathbf{ro}$ and a direction $\mathbf{rd}$, both 3D vectors [G].

**Numbered Steps:**
1.  **Ray Generation:** Obtain the normalized screen coordinate $\mathbf{uv}$ (typically from the vertex shader, mapped to $[-1, 1]$) [S1, unofficial]. Calculate the ray origin $\mathbf{ro}$ from the uniform `u_camPos` [S1, unofficial]. Calculate the ray direction $\mathbf{rd}$ by transforming the screen coordinate through the inverse projection and world matrices:
    $$ \mathbf{rd}_{temp} = \text{u\_camInvProjMat} \times \begin{bmatrix} \mathbf{uv} \times 2 - 1 \\ 0 \\ 1 \end{bmatrix} $$
    $$ \mathbf{rd} = \text{u\_camToWorldMat} \times \begin{bmatrix} \mathbf{rd}_{temp}.xyz \\ 0 \end{bmatrix} $$
    $$ \mathbf{rd} = \text{normalize}(\mathbf{rd}) $$
    [S1, unofficial].

2.  **Ray Marching:** Call the `rayMarch(ro, rd)` function to find the total distance traveled along the ray until it intersects the scene geometry defined by the SDF [S1, unofficial]. Let this distance be $d_{travelled}$ [S1, unofficial].

3.  **Hit Point Calculation:** Compute the hit point position $\mathbf{hp}$:
    $$ \mathbf{hp} = \mathbf{ro} + d_{travelled} \times \mathbf{rd} $$
    [S1, unofficial].

4.  **Normal Estimation:** Compute the surface normal $\mathbf{n}$ at $\mathbf{hp}$ using the `normal(hp)` function [S1, unofficial]. As per the parent article's shared principles, this is typically the normalized gradient of the SDF:
    $$ \mathbf{n} = \frac{\nabla f(\mathbf{hp})}{\|\nabla f(\mathbf{hp})\|} $$
    [S1, unofficial][G].

5.  **Occlusion/Visibility Check:** If $d_{travelled} \ge \text{u\_maxDis}$, the ray did not hit any object within the visible range [S1, unofficial]. Output the background color:
    $$ \text{gl\_FragColor} = \text{vec4}(\text{u\_clearColor}, 1.0) $$
    [S1, unofficial].

6.  **Lighting Calculation (Blinn-Phong):** If a hit occurred, calculate the lighting components [S1, unofficial]:
    *   **Diffuse Term:** Calculate the dot product between the normal $\mathbf{n}$ and the light direction $\mathbf{u\_lightDir}$, clamp to 0, and scale by intensity:
        $$ \text{diff} = \max(\text{dot}(\mathbf{n}, \text{u\_lightDir}), 0.0) \times \text{u\_diffIntensity} $$
        [S1, unofficial].
    *   **Specular Term:** Calculate the specular term by raising the diffuse term to the power of shininess and multiplying by specular intensity:
        $$ \text{spec} = \text{pow}(\text{diff}, \text{u\_shininess}) \times \text{u\_specIntensity} $$
        [S1, unofficial].
    *   **Ambient Term:** Retrieve the ambient intensity:
        $$ \text{ambient} = \text{u\_ambientIntensity} $$
        [S1, unofficial].

7.  **Color Accumulation:** Retrieve the base scene color at the hit point $\mathbf{hp}$ using `sceneCol(hp)` [S1, unofficial]. Compute the final color:
    $$ \text{color} = \text{u\_lightColor} \times (\text{sceneCol}(\mathbf{hp}) \times (\text{spec} + \text{ambient} + \text{diff})) $$
    [S1, unofficial]. Output the result:
    $$ \text{gl\_FragColor} = \text{vec4}(\text{color}, 1.0) $$
    [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Fragment Shader Logic (GLSL-like)

# Uniforms
u_camPos: vec3
u_camInvProjMat: mat4
u_camToWorldMat: mat4
u_maxDis: float
u_clearColor: vec3
u_lightDir: vec3
u_diffIntensity: float
u_shininess: float
u_specIntensity: float
u_ambientIntensity: float
u_lightColor: vec3

# Helper: Scene SDF evaluation (Implementation specific to the scene)
def scene(p: vec3) -> float:
    # Returns the signed distance from point p to the nearest surface.
    # Implementation depends on the specific SDF scene being rendered. [G]
    pass

# Helper: Normal estimation via finite differences
def normal(p: vec3) -> vec3:
    eps: float = 0.001
    h: float = scene(p)
    n: vec3 = vec3(
        scene(p + vec3(eps, 0, 0)) - h,
        scene(p + vec3(0, eps, 0)) - h,
        scene(p + vec3(0, 0, eps)) - h
    )
    return normalize(n)

# Helper: Scene color retrieval
def sceneCol(p: vec3) -> vec3:
    # Returns the base color of the material at point p.
    # Implementation depends on the specific SDF scene being rendered. [G]
    pass

# Helper: Ray Marching
def rayMarch(ro: vec3, rd: vec3) -> float:
    dist: float = 0.0
    max_steps: int = 100 # Not given in sources, typical value [G]
    for i in range(max_steps):
        p: vec3 = ro + rd * dist
        d: float = scene(p)
        if d < 1e-4: # Standard convergence threshold [G]
            return dist
        if dist > u_maxDis:
            return u_maxDis
        dist += d
    return u_maxDis

# Main Function
def main(uv: vec2):
    # 1. Ray Generation
    ro: vec3 = u_camPos
    rd_temp: vec4 = u_camInvProjMat * vec4(uv * 2.0 - 1.0, 0.0, 1.0)
    rd: vec3 = normalize((u_camToWorldMat * vec4(rd_temp.xyz, 0.0)).xyz)
    
    # 2. Ray Marching
    dis_travelled: float = rayMarch(ro, rd)
    
    # 3. Hit Point
    hp: vec3 = ro + dis_travelled * rd
    
    # 4. Normal
    n: vec3 = normal(hp)
    
    # 5. Visibility Check
    if dis_travelled >= u_maxDis:
        return vec4(u_clearColor, 1.0)
    
    # 6. Lighting
    dot_nl: float = dot(n, u_lightDir)
    diff: float = max(dot_nl, 0.0) * u_diffIntensity
    spec: float = pow(diff, u_shininess) * u_specIntensity
    ambient: float = u_ambientIntensity
    
    # 7. Color Accumulation
    scene_color: vec3 = sceneCol(hp)
    final_color: vec3 = u_lightColor * (scene_color * (spec + ambient + diff))
    
    return vec4(final_color, 1.0)
```

**Parameters:**
*   `u_camPos`: Camera position uniform. [S1, unofficial]
*   `u_camInvProjMat`: Inverse camera projection matrix uniform. [S1, unofficial]
*   `u_camToWorldMat`: Camera to world transformation matrix uniform. [S1, unofficial]
*   `u_maxDis`: Maximum ray marching distance threshold. [S1, unofficial]
*   `u_clearColor`: Background color uniform. [S1, unofficial]
*   `u_lightDir`: Light direction uniform. [S1, unofficial]
*   `u_diffIntensity`: Diffuse lighting intensity multiplier. [S1, unofficial]
*   `u_shininess`: Specular shininess exponent. [S1, unofficial]
*   `u_specIntensity`: Specular lighting intensity multiplier. [S1, unofficial]
*   `u_ambientIntensity`: Ambient lighting intensity. [S1, unofficial]
*   `u_lightColor`: Light color uniform. [S1, unofficial]

**Edge Cases and Pitfalls:**
*   **No Hit:** If the ray travels beyond `u_maxDis`, the method outputs the clear color [S1, unofficial].
*   **Shininess Calculation:** The source code uses `pow(diff, u_shininess)` for the specular term [S1, unofficial].
*   **Normal Estimation:** The normal is estimated via finite differences [S1, unofficial]. This can be noisy for complex SDFs or if the step size `eps` is not chosen carefully relative to the scene scale [G].

## Subtopics

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of ray march steps [G].
*   **Memory Complexity:** Low. Only requires storing the ray state and uniforms [G].
*   **Strengths:** Can render complex, smooth, and boolean-combinable geometry without explicit mesh data [S1, unofficial].
*   **Limitations:** No native support for soft shadows or reflections without additional ray marches [G].
*   **When to use:** Real-time rendering of implicit surfaces in WebGL/Three.js contexts [S1, unofficial].

## Background
This technique is widely used in real-time graphics, particularly in WebGL environments like Three.js, to render complex geometric shapes using Signed Distance Fields [S1, unofficial]. It was popularized by blogs and tutorials demonstrating GPU ray marching techniques, such as those by Nabil Mansour [S1, unofficial].

## Sources
[S1] Ray Marching with Three.js Guide, https://www.scribd.com/document/882338593/Ray-Marching-in-Three-js, fetched 2026-10-28 (unofficial)
