# Hemisphere Illumination

Also called: Cloudy Day Shading, Directional Shading, Directional Shading via Hemispherical Illumination, Frequency Domain Directional Shading (Hemisphere Illumination), Hemispherical Directional Shading via Fourier Projection-Slice Theorem

## Overview
Hemisphere Illumination is a shading model that simulates diffuse reflection from a hemisphere light source to provide directional illumination cues in volume projections [S1, unofficial][S2, unofficial]. It replaces parallel light source illumination with illumination from an emissive hemisphere to avoid nonlinear absolute value operators, allowing the lighting direction to be factored out of the integral for Fourier-based rendering [S2, unofficial]. Unlike standard directional shading which requires per-voxel evaluation of $\max(\mathbf{N} \cdot \mathbf{L}, 0)$, this method enables efficient frequency-domain computation by precomputing spectral components independent of the lighting direction [S2, unofficial].

## How it works
**Inputs:**
- Volume data $I_s \Omega(x,y,z)$, where $I_s$ is source intensity and $\Omega$ is albedo [S2, unofficial].
- Orientation field $\mathbf{N}(x,y,z) = (N_x, N_y, N_z)$, typically estimated from the scalar input data using gradients [S2, unofficial].
- Lighting direction $\mathbf{L} = (L_x, L_y, L_z)$, representing the pole of the hemisphere [S2, unofficial].

**Outputs:**
- Directionally shaded image $I$ [S2, unofficial].

**Data Structures:**
- Four 3D spectra (frequency domain representations) precomputed from the volume:
  1. $S_x$: Fourier transform of $(\pi/2 + \pi/2 N_x) I_s \Omega$
  2. $S_y$: Fourier transform of $(\pi/2 + \pi/2 N_y) I_s \Omega$
  3. $S_z$: Fourier transform of $(\pi/2 + \pi/2 N_z) I_s \Omega$
  4. $S_c$: Fourier transform of $I_s \Omega$ [S2, unofficial]

**Steps:**
1. **Precomputation:**
   - Create four copies of the weighted volume term $I_s \Omega(x,y,z)$ [S2, unofficial].
   - Multiply the first copy by $(\pi/2 + \pi/2 N_x(x,y,z))$ [S2, unofficial].
   - Multiply the second copy by $(\pi/2 + \pi/2 N_y(x,y,z))$ [S2, unofficial].
   - Multiply the third copy by $(\pi/2 + \pi/2 N_z(x,y,z))$ [S2, unofficial].
   - Leave the fourth copy as $I_s \Omega(x,y,z)$ [S2, unofficial].
   - Compute the 3D Fourier Transform of each of the four resulting volumes to yield the four 3D spectra $S_x, S_y, S_z, S_c$ [S2, unofficial][S3, unofficial].

2. **Rendering (for each view and lighting direction):**
   - Define the lighting direction $\mathbf{L} = (L_x, L_y, L_z)$ [S2, unofficial].
   - Compute the constant term $c_2 = \pi/2 - \pi/2 (L_x + L_y + L_z)$ [S2, unofficial][S3, unofficial].
   - For each spectrum $S_k$ (where $k \in \{x, y, z, c\}$):
     - Extract the 2D slice corresponding to the current viewing direction from the 3D spectrum [S2, unofficial].
     - Compute the Inverse Fourier Transform of the extracted slice to obtain the spatial domain projection [S2, unofficial].
   - Weight the inverse-transformed slices by the corresponding components of $\mathbf{L}$ or $c_2$:
     - Multiply the result from $S_x$ by $L_x$ [S2, unofficial].
     - Multiply the result from $S_y$ by $L_y$ [S2, unofficial].
     - Multiply the result from $S_z$ by $L_z$ [S2, unofficial].
     - Multiply the result from $S_c$ by $c_2$ [S2, unofficial].
   - Sum the four weighted results to produce the final image $I$ [S2, unofficial][S3, unofficial].

**Formulas:**
The irradiance $E_i$ on a surface with normal $\mathbf{N}$ illuminated by a hemisphere with pole $\mathbf{L}$ is given by [S2, unofficial]:
$$ E_i = \frac{\pi}{2} + \frac{\pi}{2} (\mathbf{N} \cdot \mathbf{L}) $$

The energy $I_P$ arriving at point $P(b)$ along a ray $\mathbf{P}(t)$ from $a$ to $b$ is [S2, unofficial][S3, unofficial]:
$$ I_P = \int_a^b I_s \Omega(\mathbf{P}(t)) \left[ \frac{\pi}{2} + \frac{\pi}{2} (\mathbf{N}(\mathbf{P}(t)) \cdot \mathbf{L}) \right] dt $$

The output image $I$ is computed as [S2, unofficial][S3, unofficial]:
$$ I = L_x \Pi_V\left[\left(\frac{\pi}{2} + \frac{\pi}{2} N_x\right) I_s \Omega\right] + L_y \Pi_V\left[\left(\frac{\pi}{2} + \frac{\pi}{2} N_y\right) I_s \Omega\right] + L_z \Pi_V\left[\left(\frac{\pi}{2} + \frac{\pi}{2} N_z\right) I_s \Omega\right] + c_2 \Pi_V[I_s \Omega] $$
where $\Pi_V$ denotes the projection operation via the Fourier projection-slice theorem, and $c_2 = \frac{\pi}{2} - \frac{\pi}{2} (L_x + L_y + L_z)$ [S2, unofficial][S3, unofficial].

**Parameters:**
- Light hemisphere direction: Typically placed on the right side of the picture, shining leftwards [S1, unofficial].
- $\mathbf{L}$: The direction of the hemisphere pole (lighting direction) [S2, unofficial].

**Edge Cases and Pitfalls:**
- Using parallel illumination with the absolute value operator $|\mathbf{N} \cdot \mathbf{L}|$ prevents factoring $\mathbf{L}$ out of the integral [S2, unofficial].
- Ignoring the absolute value operator (or using the hemisphere model incorrectly) causes voxels containing backward-facing normals (relative to the light source) to produce negative light. This negative light combines with positive light from forward-facing normals under integration, yielding incorrect images [S2, unofficial].
- The model assumes Lambertian reflection [S2, unofficial].

## Subtopics

### [Global Illumination via Hemisphere Sampling](1982-global-illumination-via-hemisphere-sampling.md)
A global illumination solution that models single-bounce light contribution from the sky by creating a virtual skybox of infinite directional lights and sampling it over the hemisphere directed away from the surface normal. Unlike typical raster renderers that model the sky as one or more directional lights (causing inaccurate shadowing and dark scenes), this method provides accurate shadowing and illumination by integrating radiance over the hemisphere.

## Operating characteristics
- **Time Complexity:** Precomputation requires four 3D Fourier transforms [S2, unofficial]. Rendering requires extracting 2D slices from the spectra, computing inverse Fourier transforms, and performing linear weighting and summation per frame [S2, unofficial]. This is significantly faster than per-voxel shading for dynamic lighting or viewing directions [S2, unofficial].
- **Memory Complexity:** Requires storing four 3D spectra of the same size as the input volume [S2, unofficial].
- **Strengths:** Enables efficient frequency-domain rendering of directional shading; avoids nonlinear operators; models plausible outdoor lighting (cloudy day) [S2, unofficial].
- **Limitations:** Less sensitive to surface orientation than parallel illumination (similar to perception on a cloudy day); does not model interreflections among objects on the ground [S2, unofficial].
- **When to use:** When directional shading cues are needed for volume data and performance is critical, or when the lighting direction changes frequently [S2, unofficial].
- **When not to use:** When sharp shadows or high-contrast directional lighting (sunny day) are required, as the hemisphere model smooths these effects [S2, unofficial].

## Background
The method was introduced in the work of Marc Levoy and colleagues in the paper "Volume Rendering using the Fourier Projection-Slice Theorem" [S2, unofficial]. It was developed to address the limitation of parallel illumination in Fourier-based volume rendering, where the nonlinear absolute value operator in the dot product prevented the lighting direction from being factored out of the integral [S2, unofficial]. The model is physically valid and resembles the appearance of diffuse objects outdoors on a cloudy day [S2, unofficial].

## Sources
[S1] Volume Rendering using the Fourier Projection-Slice Theorem, https://graphics.stanford.edu/papers/fourier/fourier.pdf, fetched 2026-10-27 (unofficial)
[S2] Volume Rendering using the Fourier Projection-Slice Theorem, https://www.graphicsinterface.org/wp-content/uploads/gi1992-8.pdf, fetched 2026-10-27 (unofficial)
[S3] Fourier Projection-Slice Theorem in Volume Rendering, https://www.scribd.com/document/796298963/Marc-Levoy-Volume-rendering-using-the-Fourier-projection-slice-theorem, fetched 2026-10-27 (unofficial)
