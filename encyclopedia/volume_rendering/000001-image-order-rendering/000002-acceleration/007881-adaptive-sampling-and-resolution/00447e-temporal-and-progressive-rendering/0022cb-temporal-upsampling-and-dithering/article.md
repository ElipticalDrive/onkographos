# Temporal Upsampling and Dithering

Also called: Temporal Upsampling

## Overview
Temporal Upsampling and Dithering combines spatial blue noise dithering with temporal accumulation to mitigate sampling artifacts in volume rendering [S1, unofficial]. It solves visible slicing artifacts caused by insufficient sampling steps by applying blue noise dithering, and reduces the resulting noise through temporal upsampling [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Input:** Current frame's volumetric color buffer (often at reduced resolution, e.g., 1/2×1/2), previous frame's accumulated color buffer, depth buffer, and frame index/time [S1, unofficial][G].
- **Output:** Final composited color buffer at full resolution [G].

**Data Structures:**
- **History Buffer:** A texture storing the accumulated color from previous frames [G].
- **Velocity Buffer:** A texture storing screen-space pixel velocity for reprojection [G].
- **Dither Pattern:** A blue noise texture or procedural blue noise function used to perturb sample positions [G].

**Steps:**
1. **Volumetric Integration with Dithering:** For each ray cast through the volume, perform standard ray-marching integration [S1, unofficial]. Perturb the sample positions along the ray using a blue noise dither pattern to break up the regular grid of samples, converting structured slicing artifacts into high-frequency noise [S1, unofficial].
2. **Temporal Accumulation (Upsampling):** After computing the current frame's color $C_{curr}$, reproject the previous frame's accumulated color $C_{prev}$ into the current frame's screen space using the depth buffer and camera motion [G]. Blend the reprojected previous frame with the current frame using an adaptive blend factor $\alpha_{blend}$ based on motion magnitude or depth discontinuity to prevent ghosting [G].
3. **Resolution Upsampling:** If the volumetric rendering was performed at a lower resolution, upsample the accumulated buffer to the full resolution, often combined with the temporal blend [S1, unofficial].

**Formulas:**
- Let $s_i$ be the $i$-th sample position along the ray.
- Let $d$ be the dither offset derived from a blue noise texture sampled at screen coordinates $(u, v)$ and the frame index [G].
- The perturbed sample position is $s'_i = s_i + d$ [G].
- The accumulated color $C$ is computed as:
  $$ C = \sum_{i=0}^{N-1} T_i \cdot \alpha_i \cdot c_i $$
  where $T_i$ is the transmittance up to sample $i$, $\alpha_i$ is the opacity, and $c_i$ is the color at the perturbed position $s'_i$ [G].
- The temporal blend is:
  $$ C_{accum} = \alpha_{blend} \cdot C_{curr} + (1 - \alpha_{blend}) \cdot C_{reprojected} $$
  where $\alpha_{blend}$ is the adaptive blend factor [G].

**Parameters:**
- **Dither Strength:** Controls the magnitude of the blue noise perturbation [G]. Too low results in visible slicing; too high increases noise [G].
- **Blend Factor:** Controls the weight of the current frame vs. the previous frame [G].
- **Resolution Scale:** The factor by which the rendering resolution is reduced (e.g., 0.5) [G].

**Edge Cases and Pitfalls:**
- **Ghosting:** Occurs if velocity estimation is incorrect or if there are large depth changes; anti-smear techniques can help [G].
- **Noise Amplification:** High dithering strength may prevent temporal accumulation from converging quickly enough [G].
- **Boundary Artifacts:** Reprojection may fail at screen or volume edges, requiring proper clamping or edge handling [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def temporal_upsample_and_dither(current_color, prev_accumulated, depth_buffer, velocity_buffer, dither_pattern, frame_idx, alpha_blend):
    # 1. Dithered volumetric integration
    # Perturb sample positions along rays using blue noise dither pattern
    # to convert slicing artifacts to high-frequency noise [S1, unofficial]
    C_curr = current_color

    # 2. Temporal accumulation
    # Reproject previous frame using velocity and depth [G]
    C_reprojected = [[None for _ in range(w)] for _ in range(h)]
    for y in range(h):
        for x in range(w):
            vx, vy = velocity_buffer[y][x]
            px, py = x - vx, y - vy
            if 0 <= px < w and 0 <= py < h:
                C_reprojected[y][x] = prev_accumulated[int(py)][int(px)]
            else:
                C_reprojected[y][x] = C_curr[y][x]

    # 3. Blend
    # Adaptive blend factor alpha_blend based on motion/depth [G]
    C_accum = [[alpha_blend * C_curr[y][x][c] + (1 - alpha_blend) * C_reprojected[y][x][c] for c in range(3)] for y in range(h) for x in range(w)]

    # 4. Upsample to full resolution if needed [S1, unofficial]
    # Standard bilinear upsampling to full resolution [G]
    C_final = upscale_bilinear(C_accum, w * 2, h * 2)
    return C_final

def upscale_bilinear(src, target_w, target_h):
    dst = [[None for _ in range(target_w)] for _ in range(target_h)]
    scale_x = len(src[0]) / target_w
    scale_y = len(src) / target_h
    for y in range(target_h):
        for x in range(target_w):
            src_y = (y + 0.5) * scale_y - 0.5
            src_x = (x + 0.5) * scale_x - 0.5
            y0, x0 = int(src_y), int(src_x)
            y1, x1 = min(y0 + 1, len(src) - 1), min(x0 + 1, len(src[0]) - 1)
            fy, fx = src_y - y0, src_x - x0
            for c in range(3):
                dst[y][x][c] = ((1-fy)*(1-fx)*src[y0][x0][c] + fy*(1-fx)*src[y1][x0][c] + (1-fy)*fx*src[y0][x1][c] + fy*fx*src[y1][x1][c])
    return dst
```

## Subtopics

### Jittered Dithering Distributions
Jittered Dithering Distributions is an algorithm for quickly generating a pseudo-uniform distribution of points based on a regular 2D grid, originally proposed by Mitchell [S2, unofficial]. It distinguishes itself from other dithering methods by its speed and simplicity, using a Floyd-Steinberg-like error diffusion approach [S2, unofficial]. It is chosen when a uniform distribution of sample points is needed without the overhead of more complex sampling strategies [S2, unofficial].
- **Definition:** An algorithm for quickly generating a pseudo-uniform distribution of points based on a regular 2D grid [S2, unofficial].
- **Steps:** Create a regular 2D grid with sixteen times as many grid cells as the desired number of points [S2, unofficial]. Visit each cell in turn in a left-to-right and top-to-bottom fashion [S2, unofficial]. Calculate the potential $D_{i,j}$ for each cell [S2, unofficial]. If $D_{i,j}$ is greater than the threshold of one-half, select a jittered point at cell $(i,j)$ and reduce the $D_{i,j}$ potential by one [S2, unofficial].
- **Formula:** Calculate potential $D_{i,j}$ using the function:
  $$ D_{i,j} = \frac{4D_{i-1,j} + D_{i-1,j-1} + 2D_{i,j-1} + D_{i+1,j-1}}{8} + R $$
  where $R = \text{random}()$ [S2, unofficial].
- **Pitfalls:** Modifying the threshold or random increment to generate weighted point densities produces regular patterns in the splats and causes the number of dots deposited to vary widely from the expected number [S2, unofficial].
- **Number:** Approximately 1/16th of the data points are selected [S2, unofficial].

### [Temporal Anti-Aliasing with Anti-Smear](3614-temporal-anti-aliasing-with-anti-smear.md)
Temporal Anti-Aliasing with Anti-Smear is a post-processing technique that blends the current frame's color with an accumulated history buffer using pixel velocity for reprojection to remove dither patterns and temporal aliasing. It distinguishes itself from standard TAA by including an anti-smear feature that discards accumulated pixels when large depth differences are detected, preventing ghosting artifacts. Choose it when ghosting must be strictly avoided during rapid camera or object motion.

### [Spatial Dithering for Color Perception](9884-spatial-dithering-for-color-perception.md)
Spatial dithering for color perception is a technique used in volumetric displays with single-bit-depth spatial light modulators (SLMs) to create the illusion of multi-bit color depth. It solves the problem of limited hardware color resolution by distributing quantization error spatially across the projection screen, allowing the human eye to perceive a wider color gamut than the physical device can natively produce. Unlike temporal methods that rely on frame sequencing, this approach operates within the spatial domain of a single frame or slice, often in conjunction with hardware-specific constraints like 1-bit MEMS mirrors. Choose it when rendering on hardware with strict per-pixel bit-depth limitations.

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Measured Performance:** Not given in the sources.
- **Scaling:** Not given in the sources.
- **Strengths and Limitations:** Not given in the sources.
- **When to use it and when not:** Not given in the sources.

## Background
Temporal Upsampling and Dithering is a technique used in real-time volume rendering, particularly in game engines and interactive applications [S1, unofficial]. It builds on the principles of adaptive sampling and resolution, and temporal progressive rendering [G]. The use of blue noise dithering to mitigate slicing artifacts is a common practice in volumetric rendering [S1, unofficial]. The combination with temporal upsampling helps to reduce the noise introduced by the dithering process, providing a smoother visual experience [S1, unofficial]. The technique has been discussed in the context of volume cloud rendering in games [S1, unofficial].

## Sources
[S1] 体积云效果的实现，游戏世界的云合雾集, https://leihuo.163.com/institution/news/20230719/38423_1099592.html, fetched 2026-10-30 (unofficial)
[S2] Multivariate volume rendering, https://www.osti.gov/biblio/495676, fetched 2026-10-26 (unofficial)
