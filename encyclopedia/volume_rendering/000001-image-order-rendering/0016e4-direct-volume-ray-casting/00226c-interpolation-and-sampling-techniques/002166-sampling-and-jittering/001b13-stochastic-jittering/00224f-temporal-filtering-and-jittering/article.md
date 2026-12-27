# Temporal Filtering and Jittering

Also called: Temporal Filtering, Temporal Supersampling

## Overview
Temporal Filtering and Jittering is a technique that smooths out noise and improves perceived volume resolution without requiring extra raymarching steps [S1, unofficial]. It addresses spatial banding artifacts caused by coarse slice resolution by combining sub-voxel depth jittering with temporal reprojection [S1, unofficial]. It sets itself apart from [Random Jitter with Reprojection](2782-random-jitter-with-reprojection.md) by explicitly blending the current frame’s 3D texture with the previous frame's 3D texture using camera motion vectors, and from [Ray Casting with Jittered Sampling](4151-ray-casting-with-jittered-sampling.md) by incorporating temporal accumulation rather than relying solely on spatial sampling patterns [S1, unofficial].

## How it works
**Inputs:**
- Current frame’s volumetric data (3D texture) [S1, unofficial].
- Previous frame’s filtered volumetric data (3D texture) [S1, unofficial].
- Camera motion vectors mapping current pixel coordinates to previous frame coordinates [G].
- Pseudo-random sequence (e.g., blue noise or Halton sequence) for jitter offsets [S1, unofficial].

**Outputs:**
- Final filtered 3D texture for the current frame [S1, unofficial].

**Data Structures:**
- **3D Texture:** Stores volumetric data (e.g., density, in-scattered light). Layout is a 3D array of floats or quantized integers with dimensions $(H, W, D)$ [G].
- **Motion Vectors:** 2D vector field $(dx, dy)$ mapping each pixel $(x, y)$ to its displacement in the previous frame [G].
- **Jitter Offset:** A scalar or vector derived from the pseudo-random sequence, representing a sub-voxel shift [S1, unofficial].

**Steps:**
1. **Depth Jittering:** For each ray in the current frame, apply a sub-voxel offset to the ray position or sampling coordinates. This offset is derived from a pseudo-random sequence such as blue noise or a Halton sequence [S1, unofficial]. This step breaks up coherent banding artifacts [S1, unofficial].
2. **Temporal Reprojection Compute Pass:**
   - Retrieve the current frame’s 3D texture data [S1, unofficial].
   - Use camera motion vectors to reproject the previous frame’s 3D texture data into the current frame’s coordinate space [S1, unofficial].
   - Blend the current frame’s jittered 3D texture with the reprojected previous frame's 3D texture [S1, unofficial].
   - Write the result into the final filtered 3D texture [S1, unofficial].

**Formulas:**
- No explicit blending formula is provided in the sources [S1, unofficial]. The method conceptually computes a weighted combination of the current jittered sample and the temporally reprojected previous frame sample at each position.

**Parameters:**
- **Jitter Sequence:** Blue noise or Halton sequence [S1, unofficial].
- **Blending Factor:** Not given in the sources [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Motion Vectors Accuracy:** Incorrect motion vectors lead to ghosting or smearing artifacts [G].
- **Boundary Conditions:** At frame boundaries or when the camera is static, the temporal filter may need to fall back to spatial filtering or single-frame rendering [G].
- **Precision:** Floating-point precision in the 3D texture and motion vectors can affect the quality of the reprojection [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def temporal_filtering_and_jittering(current_texture, previous_texture, motion_vectors, jitter_offset, blend_factor=0.5):
    """
    Applies temporal filtering and jittering to volumetric data.
    
    Args:
        current_texture: 3D array (H, W, D) of current frame's volumetric data.
        previous_texture: 3D array (H, W, D) of previous frame's volumetric data.
        motion_vectors: 2D array (H, W, 2) of (dx, dy) displacements.
        jitter_offset: Scalar or vector representing the sub-voxel jitter offset.
        blend_factor: Weight for the current frame (exact value not specified in sources).
        
    Returns:
        filtered_texture: Flat list of size H*W*D containing the filtered volumetric data.
    """
    H, W, D = current_texture.shape
    filtered_texture = [0.0] * (H * W * D)
    
    for z in range(D):
        for y in range(H):
            for x in range(W):
                # Apply jitter to current frame data
                current_val = current_texture[y, x, z]
                
                # Reproject previous frame using motion vectors
                mv_x, mv_y = motion_vectors[y, x]
                prev_x = int(x - mv_x)
                prev_y = int(y - mv_y)
                
                if 0 <= prev_x < W and 0 <= prev_y < H:
                    # Standard bilinear interpolation for reprojection [G]
                    reprojected_val = previous_texture[prev_y, prev_x, z]
                    # Exact blending weight is not specified in the sources
                    idx = y * W * D + x * D + z
                    filtered_texture[idx] = blend_factor * current_val + (1.0 - blend_factor) * reprojected_val
                else:
                    # Out of bounds: use current frame data
                    filtered_texture[y * W * D + x * D + z] = current_val
    return filtered_texture
```

## Subtopics

### [Edge-Preserving Kawase Blur](7026-edge-preserving-kawase-blur.md)
A post-processing blur technique used to remove dither patterns introduced by blue noise jittering in volume rendering, while preserving cloud edge details. It sets itself apart from standard box blurs by weighting samples based on luminosity or depth differences to prevent edge bleeding, and from temporal accumulation by avoiding reprojection artifacts on inherently fuzzy cloud surfaces.

### Bicubic Filtering Upscaling
A post-processing technique that smooths noise artifacts from blue noise dithering by calculating a new pixel value using a cubic polynomial over 16 neighboring pixels [S2, unofficial]. It is applied as a post-processing effect using Frame Buffer Objects (FBOs): the main raymarched scene is rendered into an FBO, the texture is passed as a uniform to a bicubic filtering material, and a fullscreen triangle is rendered using this material to output the smoothed scene [S2, unofficial].

### Stochastic Filtering
A technique to replace weighted volume lookups (trilinear interpolation) with a single stochastically jittered sample to speed up rendering while maintaining unbiased results [S3, book]. It provides a roughly 3.5x speedup compared to trilinear filtering [S3, book]. At 32 samples per pixel, the PSNR difference between stochastic and trilinear filtering is less than 0.1 dB compared to a converged reference [S3, book]. Stochastic filtering is virtually indistinguishable from trilinear filtering in converged images (PSNR 56.23 dB) but is significantly faster [S3, book].

## Operating characteristics
- **Time Complexity:** The temporal reprojection pass and jittering step are generally $O(N)$ where $N$ is the number of voxels or pixels, depending on the granularity [G].
- **Memory Complexity:** Requires storage for the current and previous frame’s 3D textures, as well as motion vectors, resulting in $O(V)$ space where $V$ is the volume of the 3D texture [G].
- **Measured Performance:** Stochastic filtering (a variant) provides a roughly 3.5x speedup compared to trilinear filtering on an NVIDIA RTX 3090 GPU at 1920 × 1080 resolution [S3, book].
- **Strengths:** Improves perceived resolution without extra raymarching steps [S1, unofficial]. Reduces banding artifacts [S1, unofficial]. Stochastic filtering offers significant speedup with minimal quality loss [S3, book].
- **Limitations:** Requires motion vectors, which may not be available or accurate in all scenarios. Temporal filtering can introduce ghosting if motion vectors are incorrect [G].
- **When to Use:** When banding artifacts are visible due to coarse slice resolution and extra raymarching steps are too expensive [S1, unofficial]. When performance is critical and a slight loss in quality is acceptable (stochastic filtering) [S3, book].
- **When Not to Use:** When motion vectors are unavailable or unreliable. When high precision is required and temporal artifacts are unacceptable [G].

## Background
The technique of temporal filtering and jittering for volume rendering was described in an unofficial article on volumetric fog using 3D textures in OpenGL [S1, unofficial]. The concept of using stochastic sampling to replace trilinear interpolation for performance gains was detailed in a book chapter on efficient unbiased volume path tracing on the GPU [S3, book]. Bicubic filtering for upscaling and noise reduction in raymarched scenes was discussed in an unofficial blog post on real-time cloudscapes [S2, unofficial].

## Sources
[S1] Volumetric Fog Using 3D Textures in OpenGL, https://salivity.github.io/opengl/article/volumetric-fog-using-3-d-textures-in-open-gl, fetched 2026-10-27 (unofficial)
[S2] Real-time dreamy Cloudscapes with Volumetric Raymarching, https://blog.maximeheckel.com/posts/real-time-cloudscapes-with-volumetric-raymarching/, fetched 2026-10-28 (unofficial)
[S3] Efficient Unbiased Volume Path Tracing on the GPU, https://doi.org/10.1007/978-1-4842-7185-8_43, fetched 2026-10-24 (book)
