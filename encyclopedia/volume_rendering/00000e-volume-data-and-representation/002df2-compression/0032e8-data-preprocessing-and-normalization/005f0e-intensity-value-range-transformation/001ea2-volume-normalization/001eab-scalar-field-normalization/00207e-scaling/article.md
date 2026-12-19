# Scaling

Also called: Scalar Field Scaling, Shift and Scale, volume scale

## Overview
Scaling applies a linear transformation to scalar field data, shifting values by an additive constant and scaling them by a multiplicative factor, optionally casting the result to a different data type [S2]. Unlike [Percentile-based Normalization](5158-percentile-based-normalization.md), which uses robust statistical bounds to handle outliers, Scaling relies on global constants or simple moment-based statistics, making it computationally cheaper but sensitive to extreme values [S2].

## How it works
### Inputs and Outputs
The input is a scalar field containing $N$ values $x_i$ [S2]. The output is a transformed field containing $N$ values $x'_i$ of the specified `valueType` [S2].
Parameters include `shift` ($c$, additive offset, default $0.0$), `factor` ($f$, multiplicative scale, default $1.0$), `new-rms` ($R_{target}$), `new-std-dev` ($\sigma_{target}$), and `valueType` (output data type, default: current type) [S2].

### Steps
1. **Calculate Scaling Factor (if not provided)**:
   - If `new-rms` is specified: compute $R_{current} = \sqrt{\frac{1}{N}\sum_{i=1}^{N} x_i^2}$ and set $f = R_{target} / R_{current}$ [S2].
   - If `new-std-dev` is specified: compute mean $\mu = \frac{1}{N}\sum_{i=1}^{N} x_i$, set shift $c = -\mu$, compute $\sigma_{current} = \sqrt{\frac{1}{N}\sum_{i=1}^{N} (x_i - \mu)^2}$, and set $f = \sigma_{target} / \sigma_{current}$ [S2].
   - If neither is specified, $f$ remains the user-provided `factor` (default $1.0$) [S2].
2. **Apply Shift**: Compute $x_{shifted} = x + c$ [S2]. The shift is applied before scaling [S2].
3. **Apply Scale**: Compute $x_{scaled} = x_{shifted} \times f$ [S2].
4. **Apply User Factor**: If a user-provided `factor` was specified alongside `new-rms` or `new-std-dev`, apply it last as a final multiplier [S2].
5. **Cast Type**: Convert $x_{scaled}$ to `valueType`, applying rounding or truncation as required by the target integer or floating-point format [S2].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def scale_volume(values, shift=0.0, factor=1.0, new_rms=None, new_std_dev=None, value_type=None):
    n = len(values)
    current_shift = shift
    current_factor = factor

    if new_rms is not None:
        sum_sq = sum(x * x for x in values)
        current_rms = (sum_sq / n) ** 0.5
        if current_rms == 0.0:
            current_factor = 0.0
        else:
            current_factor = new_rms / current_rms
    elif new_std_dev is not None:
        mean_val = sum(values) / n
        current_shift = shift - mean_val
        sum_sq_diff = sum((x - mean_val) ** 2 for x in values)
        current_std = (sum_sq_diff / n) ** 0.5
        if current_std == 0.0:
            current_factor = 0.0
        else:
            current_factor = new_std_dev / current_std

    result = [x + current_shift for x in values]
    result = [x * current_factor for x in result]
    if factor != 1.0:
        result = [x * factor for x in result]

    if value_type is not None:
        if value_type in ('int8', 'int16', 'int32', 'uint8', 'uint16', 'uint32'):
            result = [int(round(x)) for x in result]
        elif value_type in ('float32', 'float64'):
            result = [float(x) for x in result]

    return result
```

### Edge Cases and Pitfalls
- **Zero Denominator**: If `new-rms` or `new-std-dev` is used and the input data has zero variance or zero RMS, the scaling factor becomes undefined; implementations should handle division by zero (e.g., set factor to $0.0$) [S2].
- **Order of Operations**: Shift is strictly applied before scaling [S2].
- **Precision Loss**: Casting to lower-precision integer types causes significant quantization error and clipping [S2].
- **Coordinate Scaling**: When applied to mesh coordinates, large coordinate values can exceed the precision limits of single-precision floats on the GPU, causing rendering artifacts; scaling coordinates to a smaller range is required in such cases [S7].

## Subtopics

### [Power Transformation](2346-power-transformation.md)
The Power Transformation maps metric distance $t$ to normalized distance $s$ using a shape parameter $\lambda$, enabling smooth interpolation between linear, logarithmic, and inverse behaviors. It is chosen when non-linear intensity mapping is needed to preserve detail near the origin while compressing large values, avoiding the singularities of pure inverse distance functions.

### [Scaling and Biasing](2888-scaling-and-biasing.md)
Scaling and Biasing applies a single linear transformation to adjust contrast (scale) and brightness (bias) for window/level display [G]. It is chosen for interactive visualization where user-defined intensity ranges need to be mapped to the display range, as opposed to the non-linear curves of Power Transformation [G].

### Linear HU to Attenuation Map
A specific linear mapping from Hounsfield Units (HU) to attenuation coefficients ($\mu$) with clamping [S3, unofficial].
**Steps**:
1. Calculate intermediate HU: $hu = vol \times (3024 - (-3524)) + (-3524)$ [S3, unofficial].
2. Calculate $\mu$: $\mu = 0.05 \times (1.0 + hu / 800.0)$ [S3, unofficial].

### Parameter Magnitude Scaling
Scales the scene coordinate system so that Voronoi sites $\phi \in [-1, 1]^{N \times 3}$ [S4].
**Purpose**: Prevents training oscillation or slow progress in optimizers like ADAM caused by variable magnitude invariance issues [S4].
**Pitfall**: Without scaling, common optimizers may fail to converge properly [S4].

### Scene Extent Normalization
Corrects the scene extent $e'_{scene}$ used in the densification splitting condition for 3D Gaussian Splatting [S5].
**Step**: Use $e'_{scene}$ in the condition $max(s_k) > P_{dense} \cdot e'_{scene}$ to determine if a Gaussian should be split [S5].
**Impact**: Deactivating this causes the highest decrease in PSNR among proposed methods, indicating its critical role in reconstruction quality [S5].

### Scale for Target Coverage
Scales a field to match a target coverage fraction based on a quantile of field values within a target mask [S6, unofficial].
**Steps**:
1. Compute reference value as the quantile of field values within the target mask at $1.0 - coverage$ [S6, unofficial].
2. Return the field divided by the reference value (for coverage matching) or multiplied by the ratio of `required_value` to reference (for value matching) [S6, unofficial].
**Parameters**: `coverage` (float), `target` (bool array mask), `field` (array), `required_value` (float) [S6, unofficial].

### Volume Flatten
Scales data values by a linear factor $(a \cdot i + b \cdot j + c \cdot k + d)$ where $i,j,k$ are grid indices [S2].
**Methods**:
- **Multiply (default)**: Factors $a,b,c,d$ are calculated to zero out the first moments of the resulting map (mass balance at center) [S2].
- **Divide**: Factors are a least-squares fit to the map data values [S2].
**Scaling**: Coefficients are scaled so that $(a \cdot i + b \cdot j + c \cdot k + d) = 1$ at the center of the map [S2].
**Fit Region**: Can be restricted to a subregion `i1–i2, j1–j2, k1–k2` for coefficient calculation, but scaling applies to the entire map or specified subregion [S2].

### RMS Normalization
A specific case of Scaling where the scaling factor is derived from the Root-Mean-Square [S2].
**Step**: Calculate RMS as $\sqrt{(\sum x^2)/N}$ and scale all values so the new RMS equals `new-rms` [S2].

### Coordinate Shift Scale Method
A technique to normalize point coordinates to improve rendering quality for single-precision floats on the GPU [S7].
**Methods**:
- **Auto Shift Scale**: Recomputes shift/scale based on dataset size and position relative to origin [S7].
- **Always Auto Shift Scale**: Recomputes every time [S7].
- **Auto Shift Only**: Only shifts data; useful for data far from origin [S7].
- **Near Focal Plane Shift Scale**: Based on camera near clipping point; renormalizes as camera changes, requiring GPU re-upload [S7].
- **Focal Point Shift Scale**: Based on camera viewpoint; most robust for large datasets but has performance cost due to re-uploading [S7].

## Operating characteristics
- **Time Complexity**: $O(N)$ where $N$ is the number of voxels or points, as it requires a single pass to compute statistics (if needed) and a second pass for transformation [S2].
- **Memory Complexity**: $O(N)$ for the output array; temporary storage for mean/RMS calculation may be needed if in-place modification is not supported [S2].
- **Strengths**: Computationally efficient; simple to implement; effective for global intensity adjustments and coordinate normalization [S2, S7].
- **Limitations**: Sensitive to outliers (unlike percentile methods); precision loss when casting to lower-bit integers; requires careful handling of zero-variance data [S2].
- **When to Use**: Preprocessing for rendering (coordinate scaling), basic intensity adjustment, or as a step in more complex normalization pipelines [S2, S7].
- **When Not to Use**: When data contains significant outliers that would skew the global min/max or RMS, or when preserving relative contrast in specific intensity ranges is critical (use Percentile-based Normalization instead) [S2].

## Background
The `volume scale` command originates from UCSF ChimeraX, providing a standard interface for shifting, scaling, and type-casting volume data [S2]. The concept of scaling coordinates to mitigate single-precision float precision issues in GPU rendering is widely used in VTK/ParaView pipelines [S7]. Parameter magnitude scaling for radiance fields was introduced in DeRF to stabilize ADAM optimization [S4]. Scene extent normalization for 3D Gaussian Splatting was proposed to improve adaptive density control [S5].

## Sources
[S1] skmhrk1209/Torch-Sphere-Tracer, https://github.com/skmhrk1209/Torch-Sphere-Tracer, fetched 2026-10-26 (unofficial)
[S2] Command: volume, https://www.rbvi.ucsf.edu/chimerax/docs/user/commands/volume.html, fetched 2026-10-27
[S3] pcarnah/flashdrr, https://github.com/pcarnah/flashdrr, fetched 2026-10-26 (unofficial)
[S4] DeRF: Decomposed Radiance Fields, https://doi.org/10.1109/cvpr46437.2021.01393, fetched 2026-10-26
[S5] Improving Adaptive Density Control for 3D Gaussian Splatting, https://doi.org/10.5220/0013308500003912, fetched 2026-10-30
[S6] EPFL-LAPD/Antagonistic-Dual-Wavelength-Tomographic-Volumetric-Additive-Manufacturing, https://github.com/EPFL-LAPD/Antagonistic-Dual-Wavelength-Tomographic-Volumetric-Additive-Manufacturing, fetched 2026-10-26 (unofficial)
[S7] 5. Displaying data — ParaView Documentation 6.2.0 documentation, https://docs.paraview.org/en/latest/UsersGuide/displayingData.html, fetched 2026-10-29
