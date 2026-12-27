# Non-uniform Quantization

Also called: Logarithmic Quantization

## Overview
Non-uniform quantization is a lossy compression strategy that allocates quantization levels non-uniformly across the source data domain to enhance specific features and minimize distortion error in regions of interest, rather than using uniform spacing [S1, unofficial][S2, unofficial]. It sets itself apart from [Uniform Quantization](5855-uniform-quantization.md) by prioritizing perceptual or functional importance over uniform error distribution, allowing data values outside the range of interest to be ignored or coarsely represented [S1, unofficial][S2, unofficial].

## How it works
**Inputs and Outputs:**
- **Input:** Source data values $x$ (typically with a wide dynamic range), a target number of quantization levels $L$, and optionally a probability density function (PDF) or importance function $a(x)$ [S1, unofficial][S2, unofficial].
- **Output:** Quantized data organized for subsequent encoding (e.g., octree encoding) [S1, unofficial][S2, unofficial].

**Data Structures:**
- The method relies on a non-uniform mapping function or a set of adaptive breakpoints derived from source statistics to define the quantization levels [S1, unofficial][S2, unofficial].

**Steps:**
1. **Analyze Data Distribution:** Determine the range of source data values and their statistical distribution (e.g., PDF) [S1, unofficial][S2, unofficial]. If an importance function $a(x)$ is available (such as an opacity transfer function in volume rendering), incorporate it into the error metric [S1, unofficial][S2, unofficial].
2. **Select Quantization Function:** Choose a non-uniform mapping function, such as applying a logarithmic function for data with a wide dynamic range, or adapting levels based on the source data statistics (PDF) to allocate more levels to regions with higher probability density or importance [S1, unofficial][S2, unofficial].
3. **Quantize Values:** Map each source value $x$ to the nearest quantization level using the selected function [S1, unofficial][S2, unofficial].

**Formulas:**
- **Distortion Error with Importance:**
  $$ E = \int (x - \hat{x})^2 a(x) f(x) dx $$
  where $f(x)$ is the source data distribution and $a(x)$ is the importance function (e.g., opacity transfer function) [S1, unofficial][S2, unofficial].

**Parameters:**
- **Number of Levels ($L$):** Given as a constraint for allocating levels [S1, unofficial][S2, unofficial].

**Edge Cases and Pitfalls:**
- **Wide Dynamic Range:** Data sets with extremely wide dynamic ranges (e.g., turbulence flow data) require careful quantization to prevent important features from becoming invisible [S1, unofficial][S2, unofficial].
- **Boundary Values:** Data values outside the range of interest and their corresponding distortion error can be ignored [S1, unofficial][S2, unofficial].

## Subtopics

### Adaptive Quantization Module (AQM)
A quantization method that adaptively determines quantization steps for anchor components (features $f^a$, scaling $l$, offsets $o$) to handle decimal values better than conventional rounding with step size 1 [S3]. It uses a predefined quantization step size $Q_0$ and a refinement value $\mathbf{r}_i$ predicted by an MLP-based context model $\text{MLP}_{\mathbf{q}}$ from hash features $\mathbf{f}_i^h$ [S3]. The quantization step is $\mathbf{q}_i = Q_0 \times (1 + \text{Tanh}(\mathbf{r}_i))$, restricting $\mathbf{q}_i$ to $(0, 2Q_0)$ [S3]. During training, uniform noise $\mathcal{U}(-1/2, 1/2) \times \mathbf{q}_i$ is added; during testing, $\text{Round}(\mathbf{f}_i/\mathbf{q}_i) \times \mathbf{q}_i$ is applied [S3]. $Q_0$ varies for different attribute types ($f^a$, $l$, $o$) [S3].

### Adaptive Quantization
A training strategy that assigns different, trainable quantization step parameters $q_t$ to grids of different scales to preserve high-frequency information and improve reconstruction quality at similar bitrates compared to uniform quantization [S4]. The quantization is defined as $\hat{G}_t = \left| \frac{G_t}{q_t} \right|$ [S4]. Adaptive quantization produces representations with a wider distribution range $[-150, 150]$ and larger variance, preserving useful high-frequency information, whereas fixed quantization concentrates values in $[-20, 20]$ with smaller variance [S4].

## Operating characteristics
- **Strengths:** Minimizes distortion error in regions of interest; enhances specific features; handles wide dynamic ranges effectively [S1, unofficial][S2, unofficial]. Adaptive variants preserve high-frequency information at similar bitrates compared to uniform quantization [S4].
- **Limitations:** Data values outside the range of interest and their corresponding distortion error are ignored [S1, unofficial][S2, unofficial].
- **When to Use:** When data has a wide dynamic range (e.g., turbulence flow) or when certain features are more important than others [S1, unofficial][S2, unofficial].
- **Time and Memory Complexity:** Not given in the sources.
- **Measured Performance:** The sources focus on minimizing distortion error and enhancing features rather than providing benchmark metrics [S1, unofficial][S2, unofficial].
- **Scaling:** The method handles scaling by applying logarithmic functions for wide dynamic ranges or adapting levels based on source statistics [S1, unofficial][S2, unofficial].
- **When Not to Use:** Not given in the sources.

## Background
Non-uniform quantization was introduced for efficient encoding and rendering of time-varying volume data, where preserving and enhancing particular features is crucial [S1, unofficial][S2, unofficial]. It addresses time-varying data with wide dynamic ranges by allocating more levels to regions of interest and ignoring data values outside that range [S1, unofficial][S2, unofficial]. The approach has been extended to 3D Gaussian Splatting (HAC++) and NeRF-based volumetric video compression, where adaptive quantization strategies optimize bitrates and reconstruction quality [S3][S4].

## Sources
[S1] NASA Technical Reports Server (NTRS) 19980217078: Efficient Encoding and Rendering of Time-Varying Volume Data, https://archive.org/details/NASA_NTRS_Archive_19980217078, fetched 2026-10-26 (unofficial)
[S2] DTIC ADA349761: Efficient Encoding and Rendering of Time-Varying Volume Data, https://archive.org/details/DTIC_ADA349761, fetched 2026-10-26 (unofficial)
[S3] HAC++: Towards 100X Compression of 3D Gaussian Splatting, https://doi.org/10.1109/tpami.2025.3594066, fetched 2026-10-28
[S4] Rate-aware Compression for NeRF-based Volumetric Video, https://doi.org/10.1145/3664647.3680970, fetched 2026-10-27
