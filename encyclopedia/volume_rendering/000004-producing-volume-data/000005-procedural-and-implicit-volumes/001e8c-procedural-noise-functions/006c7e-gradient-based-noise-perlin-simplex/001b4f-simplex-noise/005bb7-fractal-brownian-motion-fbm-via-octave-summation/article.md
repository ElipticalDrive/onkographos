# Fractal Brownian Motion (fBm) via Octave Summation

Also called: Fractal Noise, Fractal Sum, Fractional Brownian Motion, Multi-octave Noise, Octave Noise, Octave Summation

## Overview
Fractal Brownian Motion (fBm) via Octave Summation generates multi-scale procedural volume data by summing multiple octaves of a base noise function with increasing frequency and decreasing amplitude [S1, S2, S4, unofficial]. It solves the problem of creating self-similar, complex natural patterns (like terrain or clouds) from a simple base function [S1, S4, unofficial]. Unlike its siblings, which generate single-scale fields, fBm combines them into a hierarchical structure where higher frequencies add fine detail and lower frequencies define large-scale structure [S3, S4, unofficial]. It is often described as a "poor man's Fourier series" because it approximates spectral synthesis using discrete noise bands rather than continuous sine waves [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A point $P$ (dimension matches the base noise), an integer `octaves` ($N$), a `lacunarity` ($L$), and a `gain` ($G$) [S1, S3, S4, unofficial].
*   **Output:** A scalar value representing the fractal noise at $P$ [S1, S4, unofficial].

**Data Structures:**
No complex data structures are required. The method is stateless and computes the value on-the-fly [G].

**Numbered Steps:**
1.  Initialize accumulator `value` to 0.0 [S1, S2, S4, unofficial].
2.  Initialize current frequency multiplier `freq` to 1.0 (or `MINFREQ` if using frequency bounds) [S1, S4, unofficial].
3.  Initialize current amplitude `amp` to 1.0 (or `gain` if using gain-based initialization) [S2, S4, unofficial].
4.  Loop `i` from 0 to `octaves - 1`:
    a.  Scale the input point $P$ by the current frequency: $P' = P \cdot \text{freq}$ [S1, S4, unofficial].
    b.  Evaluate the base noise function at $P'$: $n = \text{base\_noise}(P')$ [S1, S4, unofficial].
    c.  Add the weighted noise to the accumulator: `value` += $n \cdot \text{amp}$ [S1, S4, unofficial].
    d.  Update frequency: `freq` *= `lacunarity` [S4, unofficial].
    e.  Update amplitude: `amp` *= `gain` [S4, unofficial].
5.  Return `value` [S1, S4, unofficial].

**Formulas:**
The discrete summation for octave $i$ is:
$$ V(P) = \sum_{i=0}^{N-1} G^i \cdot \text{base\_noise}(P \cdot L^i) $$
where $V(P)$ is the output value, $N$ is the number of octaves, $G$ is the gain (amplitude multiplier), $L$ is the lacunarity (frequency multiplier), and $\text{base\_noise}$ is the underlying noise function [S1, S4, S5, unofficial]. In the standard Musgrave configuration, $L=2$ and $G=0.5$, causing amplitude to scale as $1/2^i$ and frequency as $2^i$ [S1, S5, unofficial].

**Parameters:**
*   `octaves` ($N$): Integer count of noise layers to sum. Higher values increase detail at smaller scales [S3, S4, unofficial].
*   `lacunarity` ($L$): Frequency multiplier per octave. Typically $L=2$ [S2, S4, S5, unofficial].
*   `gain` ($G$): Amplitude multiplier per octave. Typically $G=0.5$ or $1/L$ [S4, S5, unofficial].
*   `base_noise`: The underlying noise function (e.g., Simplex Noise) [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Precision:** Summing many octaves can lead to floating-point precision issues if the amplitude becomes extremely small or the frequency extremely large [G]. Clamp the number of octaves to a reasonable maximum (e.g., 10-12) to avoid NaNs or infinities [G].
*   **Termination:** The process is finite, unlike the theoretical infinite sum of the Weierstrass-Mandelbrot function [S1, unofficial].

## Subtopics

### [Fractal Simplex Noise](18144-fractal-simplex-noise.md)
Generates multi-scale procedural volume data by summing multiple octaves of Simplex Noise, building on [Fractal Brownian Motion (fBm) via Octave Summation](16998-fractal-brownian-motion-fbm-via-octave-summation.md). It sets itself apart by terminating early when the feature size becomes smaller than one pixel, determined by the inverse of the derivative `du`. Choose it when rendering regular grids where high-frequency noise contributes negligibly to the final color.

### [Fractal Noise Sum Optimization](24286-fractal-noise-sum-optimization.md)
Optimizes fBm by dynamically stopping the sum when the theoretical bound of the remaining error cannot alter the final rendered color within a specified tolerance. It sets itself apart from standard summation by avoiding unnecessary computation of all $N$ octaves regardless of local noise magnitude. Choose it when significant speedups on regular grids are needed without sacrificing visual fidelity within a tolerance.

## Operating characteristics
*   **Time Complexity:** $O(N \cdot C)$, where $N$ is the number of octaves and $C$ is the cost of the base noise function [G]. For Simplex Noise, $C$ is typically $O(1)$ per sample [G].
*   **Memory Complexity:** $O(1)$ auxiliary space, excluding the base noise's internal state/cache [G].
*   **Performance:** Very fast compared to spectral synthesis methods, as it avoids explicit trigonometric calculations [S1, unofficial].
*   **Strengths:** Generates natural-looking, self-similar patterns with minimal computational overhead. Easy to implement. [G]
*   **Limitations:** Lacks the mathematical precision of true Fourier synthesis [S1, unofficial]. The visual result depends heavily on the choice of `lacunarity` and `gain` [S4, S5, unofficial].
*   **When to use:** Ideal for procedural terrain, cloud textures, and volumetric density fields where natural variation is desired [S1, S3, unofficial].
*   **When not to use:** When strict spectral control is required or when the base noise function is extremely expensive [S1, unofficial].

## Background
Fractal Brownian Motion (fBm) is a stochastic fractal function characterized by its statistical behavior, described as an infinite sum of sine waves with varying frequency and random phase shifts [S1, unofficial]. The Weierstrass-Mandelbrot function defines this theoretically [S1, unofficial]. In computer graphics, Musgrave [1993] popularized the approximation using discrete noise octaves, noting that the term "octave" implies frequency doubling [S1, unofficial]. This method is often viewed as a "poor man's Fourier series" because it lacks precision but is very fast [S1, unofficial]. It is widely used in terrain synthesis and volumetric rendering to create realistic natural features [S1, S3, unofficial].

## Sources
[S1] Terrain synthesis using noise, https://trepo.tuni.fi/handle/10024/101043, fetched 2026-10-26 (unofficial)
[S2] Russoul/voxelized3d, https://github.com/Russoul/voxelized3d, fetched 2026-10-26 (unofficial)
[S3] jshrake/lexov, https://github.com/jshrake/lexov, fetched 2026-10-27 (unofficial)
[S4] vittoboa/procedural-terrain-generation, https://github.com/vittoboa/procedural-terrain-generation, fetched 2026-10-27 (unofficial)
[S5] PDF Noise and Procedural Techniques - NVIDIA, https://www.nvidia.com/docs/IO/8228/GDC2003_OGL_ProceduralNoise.pdf, fetched 2026-10-27 (unofficial)
