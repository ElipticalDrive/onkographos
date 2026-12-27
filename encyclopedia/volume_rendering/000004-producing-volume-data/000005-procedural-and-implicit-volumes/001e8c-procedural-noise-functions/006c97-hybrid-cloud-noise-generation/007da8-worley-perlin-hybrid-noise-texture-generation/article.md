# Worley-Perlin Hybrid Noise Texture Generation
Also called: MediumBox::BuildNoiseTexture
## Overview
Generates a 3D noise texture for volumetric media by combining Worley (cellular) noise and Perlin noise, followed by contrast adjustment and thresholding to create sharp edges [S1, unofficial]. It differs from pure cellular or pure fractal noise methods by introducing a blending parameter to control the contribution of the Perlin component, allowing for tunable cloud-like structures with distinct boundaries [S1, unofficial].
## How it works
**Inputs:**
- `textureSize`: Integer dimension of the cubic volume.
- `blendFactor`: Float, typically 0.5, controlling the weight of the Perlin noise contribution [S1, unofficial].
- `zf`: Zoom factor for noise sampling, typically 1 [S1, unofficial].
- Perlin noise parameters: frequency 0.01, fractal type FBm, fractal gain 0.7, fractal octaves 10 [S1, unofficial].
- Threshold value: 0.50 [S1, unofficial].

**Outputs:**
- `noiseTexture`: A 1D float array of size $textureSize^3$, indexed linearly as `noiseTexture[x + textureSize * (y + textureSize * z)]` [S1, unofficial].

**Data Structures:**
- `noiseTexture`: `float` array, length $N = textureSize^3$ [S1, unofficial].
- Noise generators: Two instances of a noise function (Worley/Cellular and Perlin/FBm) [S1, unofficial].

**Steps:**
1. **Initialize Worley Noise:**
   - Create a noise generator instance configured for Cellular (Worley) noise [S1, unofficial].
   - Set the zoom factor to `zf` [S1, unofficial].
   - Iterate over all coordinates $(x, y, z)$ where $0 \le x, y, z < textureSize$ [S1, unofficial].
   - Compute the Worley noise value:
     $$ n_W = \frac{-\text{Worley}(x \cdot zf, y \cdot zf, z \cdot zf) + 1}{2} $$
   - Store $n_W$ in `noiseTexture` at index $idx = x + textureSize \cdot (y + textureSize \cdot z)$ [S1, unofficial].

2. **Initialize and Blend Perlin Noise:**
   - Create a noise generator instance configured for Perlin noise with FBm fractal summation [S1, unofficial].
   - Set parameters: frequency $= 0.01$, gain $= 0.7$, octaves $= 10$ [S1, unofficial].
   - Set `blendFactor` $= 0.5$ [S1, unofficial].
   - Iterate over all coordinates $(x, y, z)$ where $0 \le x, y, z < textureSize$ [S1, unofficial].
   - Compute the Perlin noise value:
     $$ n_P = \frac{-\text{Perlin}(x \cdot zf, y \cdot zf, z \cdot zf) + 1}{2} $$
   - Update the existing value in `noiseTexture` at index $idx$:
     $$ \text{noiseTexture}[idx] = \text{noiseTexture}[idx] \cdot (1 - \text{blendFactor}) \cdot \text{blendFactor} \cdot n_P $$
     The source applies this multiplicative update to the previously stored Worley value [S1, unofficial].

3. **Contrast Adjustment:**
   - Initialize `maxVal` = 0 [S1, unofficial].
   - Iterate over all indices $idx$ in `noiseTexture` [S1, unofficial].
   - Compute the squared value:
     $$ n_{new} = (\text{noiseTexture}[idx])^2 $$
   - Update `maxVal`:
     $$ \text{maxVal} = \max(\text{maxVal}, n_{new}) $$
   - Store $n_{new}$ back into `noiseTexture[idx]` [S1, unofficial].

4. **Thresholding:**
   - Iterate over all indices $idx$ in `noiseTexture` [S1, unofficial].
   - If `noiseTexture[idx]` < 0.50, set `noiseTexture[idx]` = 0 [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def build_noise_texture(texture_size, blend_factor=0.5, zf=1.0, threshold=0.5):
    size = texture_size
    total_voxels = size * size * size
    noise_texture = [0.0] * total_voxels
    
    def get_index(x, y, z):
        return x + size * (y + size * z)

    # Step 1: Initialize Worley Noise
    for x in range(size):
        for y in range(size):
            for z in range(size):
                # Call standard Worley noise function [G]
                w_val = 0.0 
                n_w = (-w_val + 1) / 2.0
                idx = get_index(x, y, z)
                noise_texture[idx] = n_w

    # Step 2: Blend Perlin Noise
    for x in range(size):
        for y in range(size):
            for z in range(size):
                # Call standard Perlin noise function with FBm [G]
                p_val = 0.0
                n_p = (-p_val + 1) / 2.0
                
                idx = get_index(x, y, z)
                noise_texture[idx] = noise_texture[idx] * (1 - blend_factor) * blend_factor * n_p

    # Step 3: Contrast Adjustment (Squaring)
    max_val = 0.0
    for idx in range(total_voxels):
        val = noise_texture[idx]
        new_val = val * val
        if new_val > max_val:
            max_val = new_val
        noise_texture[idx] = new_val

    # Step 4: Thresholding
    for idx in range(total_voxels):
        if noise_texture[idx] < threshold:
            noise_texture[idx] = 0.0
            
    return noise_texture
```

**Parameters:**
- `blendFactor`: 0.5 [S1, unofficial].
- `zf`: 1 [S1, unofficial].
- Perlin frequency: 0.01 [S1, unofficial].
- Perlin fractal gain: 0.7 [S1, unofficial].
- Perlin fractal octaves: 10 [S1, unofficial].
- Threshold: 0.50 [S1, unofficial].

**Edge Cases:**
- The normalization formula $(-n + 1) / 2$ assumes the underlying noise functions return values in the range $[-1, 1]$ [G]. If the noise generator returns $[0, 1]$, this formula will invert and scale incorrectly [G].
- The blending step multiplies the existing Worley value by a factor involving `blendFactor`. If `blendFactor` is 0, the result is 0; if 1, the result is 0 (due to the $(1-b)$ term). The maximum contribution occurs at $b=0.5$, yielding a factor of $0.25 \cdot n_P$ [G].
- Squaring values in $[0, 1]$ reduces them, increasing contrast between high and low values but potentially losing detail in mid-tones [G].

## Operating characteristics
- **Time Complexity:** $O(N)$ where $N = textureSize^3$, as each voxel is visited a constant number of times (Worley eval, Perlin eval, square, threshold) [G].
- **Memory Complexity:** $O(N)$ for the `noiseTexture` array [G].
- **Strengths:** Produces sharp-edged cloud-like structures suitable for volumetric media. The hybrid approach allows tuning between cellular (Worley) and smooth (Perlin) characteristics [G].
- **Limitations:** The specific blending formula used in the source is non-standard and may not represent a typical linear or alpha blend, potentially leading to unexpected intensity distributions [G]. The thresholding creates binary-like edges which may require further smoothing for realistic volume rendering [G].
- **When to use:** When generating procedural volume textures for ray-traced volumetric media where sharp boundaries are desired [G].
- **When not to use:** When smooth, continuous density gradients are required without hard cutoffs [G].

## Background
Not given in the sources.

## Sources
[S1] wvds98/VolumetricRaytracer, https://github.com/wvds98/VolumetricRaytracer, fetched 2026-10-31 (unofficial)
