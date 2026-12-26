# Cool to Warm Shading

Also called: Tone-based shading, Warm-to-Cool Shading

## Overview
Cool to warm shading is a tone-based illumination model that enhances 3D shape perception by mapping surface orientation to a color gradient, assigning warmer colors to regions facing the light source and cooler colors to receding regions [S1, unofficial][S2]. Unlike physically based models like Phong, which may lose shape information in regions facing away from the light, this method preserves orientation cues across the visible surface [S1, unofficial]. It is a standard technique in technical illustration and volume rendered illustrations [S2].

## How it works
**Inputs:**
- Cool color $k_{cool}$ and warm color $k_{warm}$, typically RGB triplets [S2].
- Surface normal vector $\mathbf{n}$ at the sample point [S2].
- Direction vector $\mathbf{l}$ (light source vector) [S2] or view direction $\mathbf{v}$ [S3, unofficial].
- Object color $C_{obj}$ [S4, unofficial].

**Outputs:**
- Shaded color $C$ [S2].

**Data Structures:**
- Two color endpoints $k_{cool}$ and $k_{warm}$ [S2].
- Normal vector $\mathbf{n}$ and direction vector $\mathbf{d} \in \{\mathbf{l}, \mathbf{v}\}$ as 3D vectors [S2][S3, unofficial].
- Shading scale vector of $n$ color entries [S4, unofficial].

**Steps:**
1. Normalize $\mathbf{n}$ and $\mathbf{d}$ to unit length [G].
2. Compute the dot product $k = \mathbf{n} \cdot \mathbf{d}$ [S2].
3. Map $k \in [-1, 1]$ to a blending factor $\alpha \in [0, 1]$ using linear interpolation: $\alpha = \frac{k + 1}{2}$ [G].
4. Construct the cool-to-warm scale by interpolating between $k_{cool}$ and $k_{warm}$ using $\alpha$: $C_{cw} = (1 - \alpha) k_{cool} + \alpha k_{warm}$ [S2].
5. Construct the toned-color component by interpolating between the object color $C_{obj}$ and black (or white) [S4, unofficial].
6. Linearly combine the cool-to-warm scale and the toned-color component into a single shading scale to avoid two-pass shading [S4, unofficial].

**Formulas:**
- Dot product: $k = \mathbf{n} \cdot \mathbf{d}$ [S2].
- Blending factor: $\alpha = \frac{k + 1}{2}$ [G].
- Cool-to-warm color: $C_{cw} = (1 - \alpha) k_{cool} + \alpha k_{warm}$ [S2].
- Final color: $C = (1 - \beta) C_{cw} + \beta C_{toned}$, where $\beta$ is a user-defined blend weight [S4, unofficial].

**Parameters:**
- $k_{cool}$ and $k_{warm}$ define the color temperature range (e.g., blue to red) [S2][S4, unofficial].
- Direction $\mathbf{d}$ determines whether shading is light-relative or view-relative [S2][S3, unofficial].
- $\beta$ controls the influence of the toned-color component [S4, unofficial].

**Edge Cases and Pitfalls:**
- **Degenerate Normals:** If the gradient is zero (flat region), $\mathbf{n}$ is undefined [G]. Default to a neutral color or skip shading for that sample.
- **Precision:** Dot product precision may cause banding in smooth volumes [G]. Clamp $\alpha$ to $[0, 1]$ if numerical errors occur [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def cool_to_warm_shading(normal, direction, color_cool, color_warm, color_obj, weight_toned):
    # Normalize inputs
    n_len = (normal[0]**2 + normal[1]**2 + normal[2]**2)**0.5
    n = (normal[0]/n_len, normal[1]/n_len, normal[2]/n_len) if n_len > 0 else (0, 0, 1)
    d_len = (direction[0]**2 + direction[1]**2 + direction[2]**2)**0.5
    d = (direction[0]/d_len, direction[1]/d_len, direction[2]/d_len) if d_len > 0 else (0, 0, 1)
    
    # Dot product
    k = n[0]*d[0] + n[1]*d[1] + n[2]*d[2]
    
    # Map to [0, 1]
    alpha = (k + 1.0) / 2.0
    
    # Cool-to-warm scale
    cw = (
        (1.0 - alpha) * color_cool[0] + alpha * color_warm[0],
        (1.0 - alpha) * color_cool[1] + alpha * color_warm[1],
        (1.0 - alpha) * color_cool[2] + alpha * color_warm[2]
    )
    
    # Toned-color component (object color to black)
    toned = (
        (1.0 - alpha) * color_obj[0],
        (1.0 - alpha) * color_obj[1],
        (1.0 - alpha) * color_obj[2]
    )
    
    # Linear combination to avoid two-pass shading
    final = (
        (1.0 - weight_toned) * cw[0] + weight_toned * toned[0],
        (1.0 - weight_toned) * cw[1] + weight_toned * toned[1],
        (1.0 - weight_toned) * cw[2] + weight_toned * toned[2]
    )
    return final
```

## Subtopics

### View-Relative Cool to Warm
Uses the view direction as the reference vector [S3, unofficial]. Surfaces facing the observer are assigned warmer colors, and those oriented away are assigned cooler colors, assisting in shape perception of 3-D features projected into the view plane [S3, unofficial]. Choose when depth and silhouette cues are prioritized over lighting consistency.

### Light-Relative Cool to Warm
Uses the light direction as the reference vector [S2]. Regions facing the light source are colored warmer, and regions facing away are colored cooler, preserving shape information that physically based models may lose in shadowed areas [S1, unofficial]. Choose when lighting consistency is required and silhouette edges are used to emphasize boundaries.

## Operating characteristics
- **Time Complexity:** $O(1)$ per sample, requiring only a dot product and linear interpolation [G].
- **Memory Complexity:** $O(1)$ additional memory for color parameters and direction vectors [G].
- **Strengths:** Enhances shape perception in regions that would otherwise be dark or featureless in physically based shading [S1, unofficial]. Simple to implement and tune [G].
- **Limitations:** Does not simulate physical light interaction [G]. Color choice is subjective and may not suit all data types [G].
- **When to use:** When shape perception is critical and physical accuracy is not required, often combined with silhouette edges [S1, unofficial].

## Background
The cool to warm shading model was proposed by Gooch et al. in 1998 [S1, unofficial][S2]. It is a tone-based shading model used in technical illustration and volume rendered illustrations to enhance visual communication rather than photorealism [S2]. It is closely related to Gooch shading [1670-gooch-shading.md], sharing the goal of using color temperature to convey orientation [S1, unofficial].

## Sources
[S1] Illustrative Rendering of Particle Systems, https://doi.org/10.2312/pe.vmv.vmv13.177-185, fetched 2026-10-26 (unofficial)
[S2] State of the Art Non-Photorealistic Rendering (NPR) Techniques, https://doi.org/10.2312/localchapterevents/tpcg/tpcg06/089-098, fetched 2026-10-26
[S3] Generalized Framework and Algorithms for Illustrative Visualization of Time-Varying Data on Unstructured Meshes, https://digital.library.unt.edu/ark:/67531/metadc838861/?q=illustrative volume rendering, fetched 2026-10-28 (unofficial)
[S4] GMS | GMS Current Topics in Computer and Robot Assisted Surgery | Expressive anatomical illustrations based on scanned patien..., https://www.egms.de/static/de/journals/curac/2006-1/curac000009.shtml, fetched 2026-10-30 (unofficial)
