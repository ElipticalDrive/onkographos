# Extended Phase Range SLM Modulation

Also called: Depth Replica Removal via Extended Phase Range, Extended Phase Range, Extended Phase Range SLM for Depth Replica Reduction, Replica reduction, Wavelength-Dependent Phase SLM

## Overview
Extended Phase Range SLM Modulation is a technique to reduce depth replicas (ghost images) in holograms by utilizing Liquid Crystal Spatial Light Modulators (LCSLMs) with phase ranges exceeding $2\pi$, which vary with wavelength [S1]. It solves the problem of simultaneous color holography where standard $0-2\pi$ SLMs produce perfect copies of the target image at unintended replica planes, degrading image quality and disrupting accommodation cues [S1]. It sets itself apart from standard phase-only encoding by exploiting the wavelength dependence of the liquid crystal refractive index to break the wavelength-depth ambiguity, thereby diminishing replica intensity compared to siblings like [CGH-based parallel focal point generation](8277-cgh-based-parallel-focal-point-generation.md) which do not inherently address this specific replica artifact [S1].

## How it works
**Inputs and Outputs:**
- Inputs: Target complex optical field (or intensity/phase distribution) for RGB channels, SLM physical parameters (LC layer thickness $d$, maximum refractive index $n_{max}$, minimum refractive index $n_{min}$, and dispersion $-dn/d\lambda$), and illumination wavelengths for Red ($\lambda_R$), Green ($\lambda_G$), and Blue ($\lambda_B$) [S1].
- Output: Phase modulation pattern $\phi(s, \lambda)$ to be uploaded to the SLM pixels, where $s$ is the digital input value [S1].

**Data Structures:**
- SLM Pixel Grid: 2D array of digital input values $s \in [0, 2^b-1]$, where $b$ is the bit depth (typically $\ge 6$ bits to maintain PSNR and SSIM) [S1].
- Refractive Index Map: $n(s, \lambda)$, a lookup or function dependent on input $s$ and wavelength $\lambda$ [S1].

**Numbered Steps:**
1. Characterize SLM Dispersion: Determine the refractive index $n(s, \lambda)$ for the specific SLM model across the RGB spectrum, accounting for wavelength dependence [S1].
2. Calculate Phase Ranges: Compute the total phase range for each color channel using the maximum and minimum refractive indices [S1].
3. Generate Hologram: Calculate the hologram pattern using the wavelength-dependent phase function $\phi(s, \lambda)$, ensuring each color channel's phase modulation differs in magnitude relative to $2\pi$ [S1].
4. Upload Pattern: Map the calculated digital inputs $s$ to the SLM pixels [G].

**Formulas:**
The phase shift $\phi_\lambda$ introduced by the SLM at wavelength $\lambda$ for a given digital input $s$ is defined as [S1]:
$$
\phi_\lambda = \frac{2\pi d n(s, \lambda)}{\lambda}
$$
where:
- $d$ is the thickness of the LC layer.
- $n(s, \lambda)$ is the refractive index controlled by $s$ and dependent on $\lambda$ due to dispersion [S1].
The degree of wavelength dependence is governed by the derivative $d\phi/d\lambda$ [S1]. To minimize depth replicas, the system requires a large difference between maximum and minimum refractive indices $\Delta n = n_{max} - n_{min}$ and high dispersion $-dn/d\lambda$ [S1].

**Parameters:**
- Extended Phase Range: The Holoeye Pluto-2.1-Vis-016 SLM provides phase ranges of $2.4\pi$ for red, $5.9\pi$ for green, and $7.4\pi$ for blue [S1].
- Bit Depth: $b \ge 6$ bits is sufficient to keep quantization errors negligible [S1].
- Dispersion: Higher $-dn/d\lambda$ values improve replica reduction [S1].

**Pitfalls:**
- Quantization Errors: As the phase range increases, the limitations of the SLM's bit depth become more noticeable, though PSNR and SSIM remain stable for 6 bits and above [S1].
- Standard SLM Assumption: Using standard $0-2\pi$ phase range assumptions for extended phase SLMs results in perfect copies at replica planes, negating the benefit [S1].
- Absolute vs. Relative Phase: Image intensity depends on relative phase; therefore, simply increasing absolute phase without sufficient $\Delta n$ or dispersion is ineffective [S1].

## Subtopics

### [Double Phase Coding](19088-double-phase-coding.md)
Double phase coding is a technique to encode a complex optical field with arbitrary amplitude and phase onto a phase-only Spatial Light Modulator (SLM) by decomposing it into the sum of two phase-only fields. It sets itself apart from standard phase-only encoding (which discards amplitude information) and off-axis holography (which requires spatial filtering of diffraction orders) by utilizing the interference of two interleaved phase patterns to reconstruct the target complex field. Choose it when simultaneous color holography requires full complex field reconstruction without spatial filtering.

## Operating characteristics
- **Time Complexity:** Not given in the sources [S1].
- **Memory Complexity:** Not given in the sources [S1].
- **Measured Performance:** Simulation using an SLM with extended phase ranges ($2.4\pi$ Red, $5.9\pi$ Green, $7.4\pi$ Blue) substantially diminishes depth replicas compared to a uniform $2\pi$ range SLM [S1]. This reduces high-frequency out-of-focus light at the sensor plane, improving hologram quality at the target plane and creating defocused content at other depths [S1].
- **Scaling:** The technique scales with the SLM's bit depth; PSNR and SSIM remain almost constant for 6 bits and above, suggesting that higher bit depths are required to maintain quality as phase range increases [S1].
- **Strengths:** Effectively mitigates depth replicas in simultaneous color holography; improves target plane image quality; breaks wavelength-depth ambiguity [S1].
- **Limitations:** Requires SLMs with specific wavelength-dependent phase characteristics; increased phase range exacerbates quantization errors if bit depth is insufficient; limited control over absolute wavelength values for RGB [S1].
- **When to use:** Simultaneous color holographic displays where depth replicas degrade image quality or accommodation cues [S1].
- **When not to use:** Not given in the sources [S1].

## Background
Proposed in the context of simultaneous color computer-generated holography, this technique addresses the limitations of standard LCSLMs which typically offer a $0-2\pi$ phase range [S1]. The method leverages the inherent dispersion of liquid crystals, where the refractive index $n$ depends on wavelength $\lambda$, to create wavelength-dependent phase ranges [S1]. It was proposed to solve the problem of in-focus images appearing at unintended depths, which prevents successful accommodation driving in 3D displays [S1]. The approach was demonstrated using the Holoeye Pluto-2.1-Vis-016 SLM, showing that larger $\Delta n$ and higher dispersion help reduce depth replicas [S1].

## Sources
[S1] Simultaneous Color Computer Generated Holography, https://doi.org/10.48550/arxiv.2303.11287, fetched 2026-10-30
