# Spherical Gaussian Light-Field and Visibility Representation

Also called: SG-based light-field, illumination-weighted environment visibility approximation

## Overview
A rendering technique that represents light fields and illumination-weighted environment visibility as sets of Spherical Gaussians (SGs), optimized via neural network backpropagation and stored in 2D textures for hardware-accelerated lookups [S1, unofficial]. It treats SG axis and sharpness parameters as learnable degrees of freedom to predict the light-field image, enabling high-quality real-time estimation of reflected light for static scenes [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A pre-convolved environment map without visibility and a pre-convolved environment map with visibility [S1, unofficial].
*   **Output:** A set of SG parameters (axis $\xi$ and sharpness $\lambda$) for each texel in a 2D texture, representing the light field and visibility approximation [S1, unofficial]. The parameters are optimized as extra degrees of freedom via backpropagation [S1, unofficial].

**Data Structures:**
*   **SG Parameters:** Stored in 2D textures [S1, unofficial].
*   **Layout:** Half-float RGB images [S1, unofficial].
*   **Resolution:** 128x128 per direction [S1, unofficial].
*   **Fields:** The texture stores the axis and sharpness parameters required to evaluate the SGs [S1, unofficial].

**Steps:**
1.  **Compute Illumination-Weighted Environment Visibility:** For each texel, compute the visibility field by taking the ratio of the pre-convolved environment map with visibility to the pre-convolved environment map without visibility [S1, unofficial].
    $$ V_{\text{weighted}} = \frac{E_{\text{with\_vis}}}{E_{\text{without\_vis}}} $$
    Where $E$ represents the pre-convolved environment map [S1, unofficial].
2.  **Optimize SG Parameters:** Treat the SG parameters (axis $\xi$ and sharpness $\lambda$) as extra degrees of freedom [S1, unofficial]. Use a convolutional neural network (CNN) to estimate these parameters [S1, unofficial]. The network is trained by backpropagating the error between the predicted light-field image (evaluated from the SGs) and the target light-field image [S1, unofficial]. This implicit ordering ensures adjacent light-fields are similar [S1, unofficial].
3.  **Store Parameters:** Store the optimized SG parameters in 2D textures (typically 128x128 half-float RGB images) to allow for hardware texture lookups and filtering [S1, unofficial].
4.  **Estimate Reflected Light:** To estimate reflected light for a given direction:
    a. Evaluate the stored SGs in the direction of interest [S1, unofficial].
    b. Multiply the result by the pre-convolved environment map [S1, unofficial].
    $$ L_{\text{reflected}} \approx \left( \sum_{k} G(\omega; \xi_k, \lambda_k) \right) \times E_{\text{without\_vis}} $$

**Parameters:**
*   **Texture Resolution:** 128x128 half-float RGB images per direction [S1, unofficial].
*   **SG Lobes:** Fewer lobes are used compared to previous methods [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Static Scenes:** The method is optimized for static scenes [S1, unofficial]. Dynamic scene handling is not given in the sources.
*   **Precision:** Uses half-float precision [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def dot(v1, v2):
    return v1[0]*v2[0] + v1[1]*v2[1] + v1[2]*v2[2]

def normalize(v):
    mag = math.sqrt(v[0]**2 + v[1]**2 + v[2]**2)
    return (v[0]/mag, v[1]/mag, v[2]/mag)

def sg_eval(direction, axis, sharpness):
    """Evaluates a single Spherical Gaussian lobe [G]."""
    return math.exp(sharpness * (dot(direction, axis) - 1.0))

def estimate_reflected_light(direction, sg_texture, env_map):
    """
    Estimates reflected light using stored SG parameters and environment map.
    
    Args:
        direction (tuple): 3D view direction.
        sg_texture (list): 128x128 half-float RGB texture storing SG parameters.
        env_map (list): Pre-convolved environment map without visibility.
        
    Returns:
        float: Estimated reflected light intensity.
    """
    direction = normalize(direction)
    u = (math.atan2(direction[2], direction[0]) / (2 * math.pi)) + 0.5
    v = math.acos(direction[1]) / math.pi
    u = max(0.0, min(1.0, u))
    v = max(0.0, min(1.0, v))
    
    # Sample SG parameters from texture
    # Note: The exact channel mapping to axis and sharpness is not given in the sources.
    params = sg_texture[int(v * 127)][int(u * 127)]
    
    # The number of lobes per texel is not given in the sources.
    # Assuming a single lobe per texel for this implementation:
    axis = (1.0, 0.0, 0.0) # Actual axis values must be unpacked from texture channels
    sharpness = 10.0 # Actual sharpness value must be unpacked from texture channels
    sg_value = sg_eval(direction, axis, sharpness)
    
    env_color = env_map[int(v * 127)][int(u * 127)]
    return sg_value * env_color
```

## Subtopics

### [Spherical Gaussian Environment Map Representation](18723-spherical-gaussian-environment-map-representation.md)
Represents distant environment illumination as a mixture of SG directional lobes, replacing traditional HDR environment maps or cubemaps. It enables efficient, authorable, and analytically differentiable image-based lighting by allowing diffuse irradiance and specular prefiltered radiance to be computed in closed form. Choose it when live derivation of lighting parameters without cubemap re-convolution is required.

## Operating characteristics
*   **Time Complexity:** Real-time performance, achieving full HD global-illumination rendering in 1-2ms [S1, unofficial].
*   **Hardware:** Tested on an RTX 2080 graphics card [S1, unofficial].
*   **Memory:** Uses 2D textures (128x128 half-float RGB images) for storage [S1, unofficial].
*   **Strengths:** Uses fewer SG lobes than previous methods while significantly improving rendering quality and performance for static scenes [S1, unofficial].
*   **Limitations:** Optimized for static scenes [S1, unofficial].
*   **When to use:** Static scene rendering requiring real-time global illumination with hardware-accelerated lookups [S1, unofficial].
*   **When not to use:** Dynamic scenes or pipelines requiring explicit analytical visibility projections without neural optimization [S1, unofficial].

## Background
The method builds on the concept of using Spherical Gaussians for efficient approximation of the rendering equation [G]. It leverages neural networks to optimize SG parameters, allowing for hardware-accelerated lookups [S1, unofficial].

## Sources
[S1] PDF On sparse voxel DAGs and memory efficient compression of surface ..., https://research.chalmers.se/publication/528795/file/528795_Fulltext.pdf, fetched 2026-10-27 (unofficial)
