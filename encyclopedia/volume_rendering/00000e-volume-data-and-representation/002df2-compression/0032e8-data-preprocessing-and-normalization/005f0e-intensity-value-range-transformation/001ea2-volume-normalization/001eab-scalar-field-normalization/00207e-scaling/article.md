# Scaling

Also called: Scalar Field Scaling, Shift and Scale, volume scale

## Overview
Scaling transforms scalar field data by applying an additive shift followed by a multiplicative scale factor, optionally casting the result to a different data type [S2]. It solves the problem of mapping raw intensity or coordinate values into a specific range or distribution required for downstream processing, such as normalization, optimization stability, or precision preservation in single-precision rendering [S2, S4, S7]. Unlike [Percentile-based Normalization](5158-percentile-based-normalization.md), which uses robust statistical bounds to handle outliers, Scaling relies on global constants or simple statistical moments (mean, RMS) [S2]. It differs from [Power Transformation](2346-power-transformation.md) by applying a linear transformation rather than a non-linear curve [G].

## How it works
**Inputs:**
- Input scalar field $V$ (volume or point cloud) [S2].
- Shift constant $c$ (default 0.0) [S2].
- Scale factor $f$ (default 1.0) [S2].
- Target normalization mode: `rms` or `sd` (optional) [S2].
- Target value for normalization (`new-rms` or `new-std-dev`) [S2].
- Output data type `valueType` (default: current type) [S2].

**Data Structures:**
- Input: Array of values $x_i$ for $i=1 \dots N$, where $N$ is the total number of values [S2].
- Output: Array of values $y_i$ of type `valueType` [S2].

**Steps:**
1. **Shift:** Add the constant $c$ to each value $x_i$: $x'_i = x_i + c$ [S2]. If `sd` mode is selected, $c = -\bar{x}$ where $\bar{x} = \frac{1}{N}\sum_{i=1}^N x_i$ [S2]. If `rms` mode is selected, $c = 0$ [S2].
2. **Scale:** Multiply by the factor $f$ [S2]. If `rms` mode is active, calculate the root-mean-square of the shifted values: $\text{rms} = \sqrt{\frac{\sum_{i=1}^N (x'_i)^2}{N}}$ and set $f = \frac{\text{new-rms}}{\text{rms}}$ [S2]. If `sd` mode is active, calculate the standard deviation of the shifted values (which equals the RMS since the mean is 0): $\text{std} = \sqrt{\frac{\sum_{i=1}^N (x'_i)^2}{N}}$ and set $f = \frac{\text{new-std-dev}}{\text{std}}$ [S2]. If `factor f` is explicitly provided alongside `rms` or `sd`, the explicit $f$ is applied last [S2].
3. **Cast:** Convert the resulting values to `valueType` [S2].

**Parameters:**
- `shift constant`: Additive offset. Default 0.0 [S2].
- `factor f`: Multiplicative scale. Default 1.0 [S2].
- `new-rms`: Target RMS value for normalization [S2].
- `new-std-dev`: Target standard deviation for normalization [S2].
- `valueType`: Output data type. Supports int8/16/32, uint8/16/32, float32/64. Defaults to current type [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def scale_volume(values, shift=0.0, factor=1.0, norm_mode=None, new_rms=None, new_std_dev=None):
    n = len(values)
    x = list(values)

    # Step 1: Shift
    if norm_mode == 'sd':
        mean = sum(x) / n
        x = [v - mean for v in x]
        shift = 0.0

    x_shifted = [v + shift for v in x]

    # Step 2: Scale
    if norm_mode == 'rms':
        rms = math.sqrt(sum(v**2 for v in x_shifted) / n)
        scale = new_rms / rms if rms != 0.0 else 1.0
        x_scaled = [v * scale for v in x_shifted]
    elif norm_mode == 'sd':
        std = math.sqrt(sum(v**2 for v in x_shifted) / n)
        scale = new_std_dev / std if std != 0.0 else 1.0
        x_scaled = [v * scale for v in x_shifted]
    else:
        x_scaled = [v * factor for v in x_shifted]

    # If explicit factor was provided with norm_mode, apply it last (per [S2])
    if norm_mode is not None and factor != 1.0:
        x_scaled = [v * factor for v in x_scaled]

    return x_scaled
```

## Subtopics

### [Power Transformation](2346-power-transformation.md)
The Power Transformation maps metric distance $t$ to a normalized distance $s$ using a shape parameter $\lambda$, enabling smooth interpolation between linear, logarithmic, and inverse behaviors. It sets itself apart from discrete normalization choices by maintaining a linear-like shape near the origin to avoid singularities at the ray start. Choose this when non-linear depth mapping is required for neural radiance fields or SDF rendering. Link: [Power Transformation](2346-power-transformation.md).

### [Scaling and Biasing](2888-scaling-and-biasing.md)
Scaling and Biasing applies a linear transformation to a user-defined intensity range to adjust contrast and brightness for specific tissues or structures [G]. Unlike [Power Transformation](2346-power-transformation.md), which applies non-linear curves, this method generates a fragment shader program for window/level adjustment. Choose this for medical volume visualization where linear contrast enhancement is needed [G]. Link: [Scaling and Biasing](2888-scaling-and-biasing.md).

### Linear HU to Attenuation Map
A simple linear mapping from Hounsfield Units (HU) to attenuation coefficients ($\mu$) with clamping [S3, unofficial].
**Steps:**
1. Calculate intermediate HU value: $hu = vol \times (3024 - (-3524)) + (-3524)$ [S3, unofficial].
2. Calculate $\mu$: $\mu = 0.05 \times (1.0 + hu / 800.0)$ [S3, unofficial].
Choose this when converting DICOM HU values to physical attenuation coefficients for ray marching [S3, unofficial].

### Parameter Magnitude Scaling
A preprocessing step scaling the scene coordinate system so that Voronoi sites $\phi \in [-1, 1]^{N \times 3}$ [S4]. This is necessary when using optimizers like ADAM to prevent training oscillation or slow progress due to variable magnitude invariance issues [S4]. Without scaling, common optimizers may fail to converge properly [S4]. Choose this for decomposed radiance field training [S4].

### Scene Extent Normalization
A correction mechanism for the scene extent $e'_{scene}$ used in the densification splitting condition of 3D Gaussian Splatting to improve precision [S5].
**Steps:**
1. Use the corrected scene extent $e'_{scene}$ in the condition $\max(s_k) > P_{dense} \cdot e'_{scene}$ to determine if a Gaussian should be split [S5].
Deactivating this component causes the highest decrease in PSNR among proposed methods, indicating its critical role in reconstruction quality [S5]. Choose this for high-precision 3D Gaussian Splatting training [S5].

### Scale for Target Coverage
Scales a field to match a target coverage fraction based on a quantile of the field values within a target mask [S6, unofficial].
**Steps:**
1. Compute reference value as the quantile of field values within the target mask at $1.0 - \text{coverage}$ [S6, unofficial].
2. Return the field divided by the reference value and the reference value itself [S6, unofficial].
3. Alternatively, compute reference value as the quantile of field values within the target mask at $1.0 - \text{coverage}$ [S6, unofficial].
4. Return the field multiplied by the ratio of $\text{required\_value}$ to reference [S6, unofficial].
**Parameters:**
- `coverage`: float, target coverage fraction [S6, unofficial].
- `target`: bool array, mask for target region [S6, unofficial].
- `field`: array, input field [S6, unofficial].
- `required_value`: float, required value for scaling [S6, unofficial].
Choose this when normalizing fields to ensure a specific percentage of values meet a threshold within a region [S6, unofficial].

### Volume Flatten
Scales data values by a factor $(a \cdot i + b \cdot j + c \cdot k + d)$ where $i,j,k$ are grid indices [S2].
**Steps:**
1. If method is `multiply` (default): Calculate $a,b,c,d$ to zero out the first moments of the resulting map (mass balance at center) [S2].
2. If method is `divide`: Calculate $a,b,c,d$ via least-squares fit to map data values [S2].
3. Scale coefficients $a,b,c,d$ to make $(a \cdot i + b \cdot j + c \cdot k + d)$ equal to 1 at the center of the map [S2].
**Parameters:**
- `fitregion`: Region for calculating coefficients. 'all' (default) or subregion $i1-i2, j1-j2, k1-k2$. Scaling applies to entire map or subregion [S2].
Choose this for correcting mass balance or fitting linear gradients in volumetric maps [S2].

### RMS Normalization
Normalizes data so the new RMS equals a target value [S2].
**Steps:**
1. Calculate the root-mean-square (RMS) of all values: $\text{rms} = \sqrt{\frac{\sum x^2}{N}}$ [S2].
2. Scale all volume values by a multiplicative factor such that the new RMS equals the specified `new-rms` target value [S2].
Choose this when preserving the energy of the signal relative to a target magnitude is required [S2].

### Coordinate Shift Scale Method
A technique to normalize point coordinates to a better range for single-precision floats to improve rendering quality and avoid resolution issues [S7].
**Variants:**
- **Auto Shift Scale:** Recomputes shift and scale based on a heuristic involving dataset size and position relative to the origin [S7].
- **Always Auto Shift Scale:** Recomputes the shift and scale every time [S7].
- **Auto Shift Only:** Only shifts the data. Useful when data is far from the origin [S7].
- **Near Focal Plane Shift Scale:** Works based on the current camera near clipping point [S7].
- **Focal Point Shift Scale:** Works based on the current camera viewpoint [S7].
Renormalizes points occasionally as camera settings change, requiring reuploading data to the GPU [S7].
Choose this when rendering large meshes or point clouds on GPUs with limited single-precision precision [S7].

## Operating characteristics
- **Time Complexity:** $O(N)$ for global scaling, where $N$ is the number of voxels or points, as it requires a single pass to compute statistics (mean, RMS) and a second pass to apply the transformation [S2].
- **Memory Complexity:** $O(N)$ to store the input and output arrays.
- **Performance:** Linear scaling is extremely fast and hardware-friendly. Coordinate shift/scale methods may incur GPU upload costs if renormalization is triggered frequently (e.g., Near Focal Plane) [S7].
- **Strengths:** Simple, deterministic, and preserves linear relationships. Effective for standard normalization and precision correction [S2, S7].
- **Limitations:** Sensitive to outliers in global min/max scaling (though this method uses explicit constants or RMS, not min/max). RMS/SD normalization assumes a meaningful distribution center [S2].
- **When to use:** When a linear transformation is sufficient, or when preparing data for optimizers sensitive to magnitude [S4].

## Background
The `volume scale` command originates from UCSF ChimeraX, providing a standard interface for shifting, scaling, and normalizing volumetric data [S2]. The concept of scaling scene coordinates for optimizer stability is prominent in Decomposed Radiance Fields (DeRF) [S4]. Coordinate shift/scale methods are documented in ParaView for handling single-precision rendering artifacts [S7]. Linear HU to attenuation mapping is used in flash DRR generation [S3, unofficial]. Scene extent normalization is a recent addition to 3D Gaussian Splatting variants to improve densification precision [S5].

## Sources
[S1] skmhrk1209/Torch-Sphere-Tracer, https://github.com/skmhrk1209/Torch-Sphere-Tracer, fetched 2026-10-26 (unofficial)
[S2] Command: volume, https://www.rbvi.ucsf.edu/chimerax/docs/user/commands/volume.html, fetched 2026-10-27
[S3] pcarnah/flashdrr, https://github.com/pcarnah/flashdrr, fetched 2026-10-26 (unofficial)
[S4] DeRF: Decomposed Radiance Fields, https://doi.org/10.1109/cvpr46437.2021.01393, fetched 2026-10-26
[S5] Improving Adaptive Density Control for 3D Gaussian Splatting, https://doi.org/10.5220/0013308500003912, fetched 2026-10-30
[S6] EPFL-LAPD/Antagonistic-Dual-Wavelength-Tomographic-Volumetric-Additive-Manufacturing, https://github.com/EPFL-LAPD/Antagonistic-Dual-Wavelength-Tomographic-Volumetric-Additive-Manufacturing, fetched 2026-10-26 (unofficial)
[S7] 5. Displaying data — ParaView Documentation 6.2.0 documentation, https://docs.paraview.org/en/latest/UsersGuide/displayingData.html, fetched 2026-10-29
