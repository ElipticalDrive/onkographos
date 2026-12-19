# Raycasting with Transfer Function and Shading

Also called: Front-to-back volume raycasting with gradient-based diffuse shading

## Overview
This method performs direct volume ray casting by sampling a 3D texture and a 1D transfer function texture, applying gradient-based diffuse shading and jittered ray stepping to render a volume defined by 3D textures [S1, unofficial]. It distinguishes itself from standard raycasting by using an isovalue threshold to gate the transfer function lookup and opacity correction, and by decoding pre-sampled gradient vectors for lighting calculations [S1, unofficial]. It builds on [Volumetric Raycasting](3462-volumetric-raycasting.md) by replacing on-the-fly gradient computation with texture lookups and adding isovalue-based selection logic [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Inputs**:
    *   `position`: `vec4` representing the fragment's screen-space position [S1, unofficial].
    *   `cubeFront`: `sampler2D` (binding 0) used to sample the front face position for ray direction computation [S1, unofficial].
    *   `cubeBack`: `sampler2D` (binding 1) used to sample the back face position for ray direction computation [S1, unofficial].
    *   `volume`: `sampler3D` (binding 2) storing the scalar field data [S1, unofficial].
    *   `gradients`: `sampler3D` (binding 3) storing encoded normal vectors [S1, unofficial].
    *   `transferFunction`: `sampler1D` (binding 4) mapping scalar values to RGBA color and opacity [S1, unofficial].
    *   `bakedNoise`: `sampler2D` (binding 5) storing pre-computed noise for jittering [S1, unofficial].
    *   `ciModelMatrixInverseTranspose`: `mat3` for transforming normals from object to view space [S1, unofficial].
    *   `light`: Struct containing `direction`, `ambient`, and `diffuse` color components [S1, unofficial].
    *   `threshold`: `ivec2` defining the inclusive range of iso values (0-255) to render [S1, unofficial].
    *   `stepSize`: `vec3` defining the step size in each dimension [S1, unofficial].
    *   `iterations`: `int` defining the maximum number of ray marching steps [S1, unofficial].
    *   `diffuseShading`: `bool` flag to enable/disable gradient-based shading [S1, unofficial].
    *   `stepScale`: `float` parameter used in opacity correction [S1, unofficial].
*   **Outputs**:
    *   `oColor`: `vec4` (location 0) containing the final composited color with alpha 1.0 [S1, unofficial].
    *   `oNormal`: `vec3` (location 1) containing the normal of the last sampled point [S1, unofficial].

**Data Structures**
The method relies on standard GLSL sampler types and uniform structs [S1, unofficial]. The `light` struct is defined with `direction`, `ambient`, and `diffuse` vec3 fields [S1, unofficial]. The gradient texture stores normals in a compressed 2D spheremap format to save memory, requiring decoding during the ray march [S1, unofficial].

**Steps**
1.  **Ray Setup**: Convert the screen position to texture coordinates, adjust them for cube map sampling, and sample the front and back faces to compute the ray direction [S1, unofficial]. Initialize the ray position, destination color buffer, source color buffer, and sampled value to zero [S1, unofficial]. Compute the step vector and jitter the start position using baked noise [S1, unofficial].
2.  **Ray Marching Loop**: Iterate up to the maximum number of steps [S1, unofficial]. Set the homogeneous coordinate to zero and sample the volume scalar field [S1, unofficial]. Compute the integer iso value and check if it falls within the rendering threshold [S1, unofficial]. If inside the threshold, sample the transfer function and apply opacity correction [S1, unofficial]. If diffuse shading is enabled, sample and decode the gradient, transform the normal, compute the Lambertian factor, and apply shading to the source color [S1, unofficial]. Perform front-to-back blending and break if accumulated opacity exceeds 0.95 [S1, unofficial]. Advance the ray position and break if it exceeds the 1.0 boundary in any dimension [S1, unofficial].
3.  **Output**: Assign the final color, output normal, and depth buffer value [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def raycast(position, cubeFront, cubeBack, volume, gradients, transferFunction, bakedNoise, ciModelMatrixInverseTranspose, light, threshold, stepSize, iterations, diffuseShading, stepScale):
    # Ray setup [S1, unofficial]
    texC = position.xy / position.w [S1, unofficial]
    texC.x = 0.5 * texC.x + 0.5 [S1, unofficial]
    texC.y = 0.5 * texC.y - 0.5 [S1, unofficial]
    front = texture(cubeFront, texC).xyz [S1, unofficial]
    back = texture(cubeBack, texC).xyz [S1, unofficial]
    dir = normalize(back - front) [S1, unofficial]
    pos = vec4(front, 0.0) [S1, unofficial]
    dst = vec4(0.0) [S1, unofficial]
    src = vec4(0.0) [S1, unofficial]
    value = vec4(0.0) [S1, unofficial]
    step = dir * stepSize [S1, unofficial]
    pos.xyz += step * texture(bakedNoise, gl_FragCoord.xy / 256.0).x [S1, unofficial]

    # Ray marching loop [S1, unofficial]
    for i in range(iterations):
        pos.w = 0.0 [S1, unofficial]
        value.a = texture(volume, pos.xyz).x [S1, unofficial]
        isoValue = int(255.0 * value.a) [S1, unofficial]
        if threshold.x <= isoValue <= threshold.y:
            src = texture(transferFunction, value.a) [S1, unofficial]
            src.a = 1.0 - (1.0 - src.a) ** (stepScale / 0.5) [S1, unofficial]
            if diffuseShading:
                enc = texture(gradients, pos.xyz).xy [S1, unofficial]
                n_z = dot(enc, enc) * 2.0 - 1.0 [S1, unofficial]
                n_xy = normalize(enc.xy) * sqrt(1.0 - n_z * n_z) [S1, unofficial]
                value.xyz = vec3(n_xy, n_z) [S1, unofficial]
                normal = normalize(ciModelMatrixInverseTranspose @ value.xyz) [S1, unofficial]
                lightDir = normalize(-light.direction) [S1, unofficial]
                lambert = max(dot(normal, lightDir), 0.0) [S1, unofficial]
                src.rgb = light.diffuse * lambert * src.rgb + light.ambient * src.rgb [S1, unofficial]
            src.rgb *= src.a [S1, unofficial]
            dst = (1.0 - dst.a) * src + dst [S1, unofficial]
            if dst.a >= 0.95:
                break [S1, unofficial]
        pos.xyz += step [S1, unofficial]
        if pos.x > 1.0 or pos.y > 1.0 or pos.z > 1.0:
            break [S1, unofficial]

    # Output [S1, unofficial]
    oColor = vec4(dst.rgb, 1.0) [S1, unofficial]
    oNormal = value.xyz [S1, unofficial]
    gl_FragDepth = pos.z [S1, unofficial]
    return oColor, oNormal
```

**Formulas**
*   **Normal Decoding (Spheremap)**:
    $$n_z = \mathbf{e} \cdot \mathbf{e} \times 2.0 - 1.0$$
    $$\mathbf{n}_{xy} = \frac{\mathbf{e}_{xy}}{\|\mathbf{e}_{xy}\|} \sqrt{1.0 - n_z^2}$$
    Where $\mathbf{e}$ is the encoded 2D vector from the gradient texture [S1, unofficial].
*   **Opacity Correction**:
    $$src.a = 1 - (1 - src.a)^{\frac{stepScale}{0.5}}$$
    This corrects the sampled opacity to approximate continuous integration over the step size [S1, unofficial].
*   **Front-to-Back Blending**:
    $$dst = (1 - dst.a) \times src + dst$$
    Standard alpha compositing equation [S1, unofficial].

**Parameters**
*   `stepScale`: Float parameter used in opacity correction [S1, unofficial].
*   `threshold`: `ivec2` defining the range of iso values (0-255) to render. Default from TransferFunction is (0, 255) [S1, unofficial].
*   `stepSize`: `vec3` defining the step size in each dimension [S1, unofficial].
*   `iterations`: `int` defining the maximum number of ray marching steps [S1, unofficial].

**Edge Cases and Pitfalls**
*   **Out of Bounds**: The ray position is checked against 1.0 in x, y, z. If any exceed 1.0, the loop breaks [S1, unofficial].
*   **Early Termination**: Ray marching breaks if accumulated alpha `dst.a >= 0.95` [S1, unofficial].
*   **Normal Decoding**: The spheremap transform is attributed to Cry Engine 3 and Martin Mittring [S1, unofficial].

## Subtopics

### [Gradient-Based Volume Rendering with Isovalue Lookup](10998-gradient-based-volume-rendering-with-isovalue-lookup.md)
This method performs direct volume ray casting by sampling a 3D texture storing pre-computed integer isovalue and gradient magnitude data, allowing the fragment shader to sample surface properties directly without numerical differentiation. It distinguishes itself from standard raycasting by weighting the transfer function opacity with the gradient magnitude to enhance edges and surfaces, and by using a lookup-based approach for lighting and visibility selection. It builds on [Raycasting with Transfer Function and Shading](3773-raycasting-with-transfer-function-and-shading.md) by replacing on-the-fly gradient computation with pre-sampled gradient magnitudes and adding isovalue-based selection logic.

### [Gradient-Density Raycasting with Transfer Function Blending](13551-gradient-density-raycasting-with-transfer-function-blending.md)
A fragment-based volume rendering technique that performs raycasting in the fragment shader, sampling density and gradient simultaneously, blending between two transfer functions based on an index, and applying silhouette and gradient magnitude modulation for shading. It differs from standard raycasting by explicitly computing the gradient vector per sample to drive both shading and opacity modulation, while using a fixed step count derived from ray length rather than adaptive traversal.

### [Front-to-Back Ray Casting](22171-front-to-back-ray-casting.md)
Front-to-Back Ray Casting is a direct volume rendering technique that computes the final pixel color by integrating emitted and attenuated light along a ray traversing the volume. It solves the problem of visualizing 3D scalar fields by discretizing the volume rendering integral and compositing samples from front to back, allowing for early termination when accumulated opacity is sufficient. It is distinguished from back-to-front or splatting methods by its explicit ray traversal and the ability to terminate the integration loop early, though it suffers from non-uniform sampling density in perspective views.

## Operating characteristics
*   **Time Complexity**: $O(N)$ where $N$ is the number of iterations (ray steps) per pixel [S1, unofficial].
*   **Memory Complexity**: Depends on the size of the 3D volume texture and gradient texture [S1, unofficial]. The method requires additional 2D textures for front/back face lookup and baked noise [S1, unofficial].
*   **Measured Performance**: Not given in the sources.
*   **Scaling**: Performance scales linearly with the number of iterations and the resolution of the output image [S1, unofficial].
*   **Strengths**:
    *   Samples gradients from a 3D texture during ray marching for lighting calculations [S1, unofficial].
    *   Isovalue thresholding allows for selective rendering of specific density ranges [S1, unofficial].
    *   Jittered stepping reduces banding artifacts [S1, unofficial].
*   **Limitations**:
    *   Early termination threshold (0.95) may cause transparency artifacts in thin regions [S1, unofficial].
*   **When to use**: Suitable for real-time rendering of volumetric data where gradient-based shading is desired and pre-sampled gradients are available [S1, unofficial].
*   **When not**: Not suitable for adaptive step sizes or when high-quality anti-aliasing is required without additional techniques [S1, unofficial].

## Background
The method is implemented in the `VolumeRendering` project by Jose Villegas [S1, unofficial]. The normal decoding technique uses a spheremap transform, attributed to Cry Engine 3 and Martin Mittring [S1, unofficial]. The implementation includes a UI for editing transfer functions, allowing users to add alpha and color control points based on iso values [S1, unofficial].

## Sources
[S1] jose-villegas/VolumeRendering, https://github.com/jose-villegas/VolumeRendering, fetched 2026-10-27 (unofficial)
