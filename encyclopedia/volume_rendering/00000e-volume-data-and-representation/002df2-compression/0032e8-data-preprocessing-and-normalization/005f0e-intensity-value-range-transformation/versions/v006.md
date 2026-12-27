# Intensity/Value Range Transformation
## Overview
Intensity/Value Range Transformation is a family of preprocessing techniques that map the scalar intensity values of a volume tensor from an arbitrary input domain to a standardized or restricted output domain [S1, S5, unofficial]. It solves the problem of excessive dynamic ranges, compression inefficiencies, and inconsistent intensity distributions across visualization instances or processing pipelines [S1, S2, S5, unofficial]. Unlike [DICOM Rescale](18529-dicom-rescale-hu-conversion.md) which maps to physical units (HU), or [Dynamic Range Synchronization](22222-dynamic-range-synchronization.md) which aligns multiple volumes, this family performs global affine, piecewise, or non-linear transformations on a single volume's intensity distribution to optimize compression, registration, or rendering [G].

## Shared principles
The family operates on a volume tensor $V$ where each voxel $v$ has an intensity value [G]. The core mechanism involves applying a transformation function $T(v)$ to map input values to output values $v'$ [G]. Common principles include:
1. **Global Statistics:** Many methods require computing global extrema ($v_{min}, v_{max}$) or statistical moments (mean, standard deviation) of the entire volume to determine transformation parameters [S1, unofficial][S3].
2. **Domain Mapping:** The transformation maps the input intensity domain to a target domain, typically $[0, 1]$, $[-1, 1]$, or $[0, 255]$ for 8-bit representation, or a specific physical range like Hounsfield Units [S1, unofficial][S3][S5, unofficial].
3. **Numerical Stability:** Methods must handle degenerate cases, such as constant volumes (zero range) or negative values in logarithmic transforms, using thresholds or clamping [S1, S2, unofficial].
4. **Preservation of Structure:** While compressing range, the transformation aims to preserve the relative ordering or structural information of the data, often using linear or monotonic functions [S1, S5, unofficial].

## Subtopics

### [Volume Normalization](1823-volume-normalization.md)
Maps scalar values from $[V_{min}, V_{max}]$ to $[0, 1]$ using min-max scaling. It sets itself apart by performing a global affine transformation on a single volume's intensity distribution, unlike DICOM Rescale which targets physical units or Dynamic Range Synchronization which coordinates multiple peers [G]. Choose it when a standardized range is required for downstream processing like display or MIP calculations [G].

### [DICOM Rescale (HU Conversion)](18529-dicom-rescale-hu-conversion.md)
Converts raw pixel values to Hounsfield Units using slope and intercept parameters from the DICOM header. It sets itself apart by mapping to standardized physical units rather than arbitrary normalized ranges [G]. Choose it for medical imaging to ensure physical unit consistency across datasets [G].

### [Dynamic Range Synchronization](22222-dynamic-range-synchronization.md)
Coordinates min/max thresholds across multiple visualization peers by querying bounds and broadcasting a unified global range. It sets itself apart by operating across distributed instances rather than a single volume [G]. Choose it when consistent visual appearance is required across distributed or multi-window interfaces [G].

### Density Range Restriction and Ramp Function
- **Definition:** A preprocessing function applied to volume data to restrict the range of density values, improving compression ratio by removing irrelevant data and avoiding discontinuities that generate high frequencies [S1, unofficial].
- **Step:** Apply function $T$ to each density value:
  - If density $\leq d_1$, set density $= 0$ [S1, unofficial].
  - If density $\geq d_3$, set density $= 0$ [S1, unofficial].
  - If $d_1 \leq \text{density} \leq d_2$, set density $= (\text{density} - d_1) \times \frac{d_2}{d_2 - d_1}$ [S1, unofficial].
  - If $d_3 \leq \text{density} \leq d_4$, set density $= (d_3 - \text{density}) \times \frac{d_4}{d_4 - d_3}$ [S1, unofficial].
  - Normalize models with histograms outside the $[0, 255]$ range to achieve the same output value range after applying $T$ [S1, unofficial].
- **Parameter:** $d_1, d_2, d_3, d_4$: Threshold parameters defining the density range $[d_2, d_3]$ to keep intact and the ramps $[d_1, d_2]$ and $[d_3, d_4]$ to avoid discontinuities [S1, unofficial].

### Logarithmic Intensity Compression
- **Definition:** Compresses volume intensity data logarithmically to handle wide dynamic ranges typical in diffraction data [S2, unofficial].
- **Step:** Cast input to float32. Apply $\max(x, 0.0)$ to clamp negatives. Apply $\log(1 + x)$ to compute the compressed value [S2, unofficial].
- **Formula:** $y = \log(1 + \max(x, 0))$, where $x$ is the input intensity array and $y$ is the compressed output [S2, unofficial].
- **Pitfall:** Raw linear mapping leaves everything but the brightest Bragg peak fully transparent due to orders-of-magnitude intensity span [S2, unofficial].

### Triplane Feature Normalization
- **Step:** Normalize feature channels to zero-mean. Clip each channel to be within $S = 16$ standard deviations of the mean [S3]. Scale each channel to be within the range $[-1, 1]$ [S3].

### Grayscale Transform
- **Definition:** Command to apply grey scale transforms to the voxel data set by replacing values with entries from a lookup table [S4, unofficial]. A global intensity remapping operation that replaces original voxel values with new values using a conversion table, enabling filtering of specific grey values or gamma correction [S4, unofficial].
- **Step:** All voxel data values within the volume-of-interest are exchanged against the value found in the corresponding entry of `grey.table` [S4, unofficial]. Generate or manually edit a conversion table (lookup table) [S4, unofficial]. Distribute the table to all processors. Each processor applies the table to map original voxel values to new values [S4, unofficial]. The table can be automatically generated from the merged histogram to perform histogram equalization [S4, unofficial].
- **Parameter:** `transform.sizes`: `[3][2]INT` array defining the volume-of-interest for the transform. `grey.table`: `[256]INT` array containing the lookup table values for intensity mapping [S4, unofficial].
- **Layout:** Request message layout: `to.net ! command; pe.grey.transform; [3][2]INT transform.sizes; [256]INT grey.table` [S4, unofficial].

### Linear Intensity Rescaling for Histogram Binning
- **Definition:** A technique to reduce the size of the joint histogram and speed up Mutual Information (MI) computation by rescaling image intensity values into a smaller range before registration [S5, unofficial].
- **Formula:** $s = \frac{s_2 - s_1}{r_2 - r_1} (r - r_1) + s_1$, for $r_1 \leq r \leq r_2$, where $r$ is the original intensity value in range $[r_1, r_2]$, and $s$ is the rescaled intensity value in range $[s_1, s_2]$ [S5, unofficial].
- **Parameter:** The recommended target intensity range for rescaling is $[0, 63]$, which provides an excellent tradeoff between accuracy and computation time cost [S5, unofficial].
- **Number:** Original medical images have intensity values with a range up to 4096, inducing a very large joint histogram [S5, unofficial].
- **Comparison:** Using a higher number of levels (e.g., 256) results in higher MI values and a sharper MI surface, but causes a great calculation burden because the joint histogram is recalculated on each iteration [S5, unofficial]. Using fewer levels (e.g., 16) reduces computation time but lowers MI values and sharpness [S5, unofficial]. The range $[0, 63]$ (64 levels) is chosen as a tradeoff [S5, unofficial].

## Background
Early work in the 1990s applied hardware-accelerated lookup tables for grayscale rendering on parallel architectures like Transputers [S4, unofficial]. In the context of mobile and networked visualization, range restriction functions were introduced to improve compression ratios by filtering irrelevant density values and avoiding high-frequency artifacts [S1, unofficial]. For medical image registration, linear rescaling was adopted to manage the computational cost of Mutual Information calculations by reducing histogram resolution [S5, unofficial]. More recently, logarithmic compression has been applied to scientific data like diffraction patterns to handle extreme dynamic ranges [S2, unofficial], and zero-mean normalization with clipping is used in generative 3D models like triplane diffusion [S3].

## Sources
[S1] Volumetric Medical Images Visualization on Mobile Devices, http://hdl.handle.net/2099.1/11308, fetched 2026-10-26 (unofficial)
[S2] stacy-zhang/voxel, https://github.com/stacy-zhang/voxel, fetched 2026-10-28 (unofficial)
[S3] 3D Neural Field Generation Using Triplane Diffusion, https://doi.org/10.1109/cvpr52729.2023.02000, fetched 2026-10-26
[S4] DTIC ADA245410: Voxel Data Processing on a Transputer Network, https://archive.org/details/DTIC_ADA245410, fetched 2026-10-26 (unofficial)
[S5] Research of New Medical Volume Visualization Methods: Application in the Kidney Preoperative Planning System, https://theses.hal.science/tel-00355629v1, fetched 2026-10-26 (unofficial)
