# Piecewise Function Scalar Opacity Transfer

Also called: Piecewise Opacity Mapping, Scalar Opacity Transfer Function

## Overview
Piecewise Function Scalar Opacity Transfer maps scalar volume data values directly to opacity ($\alpha$) using a piecewise linear function defined by control points, allowing specific intensity ranges to be rendered transparent or opaque [S1, S4, unofficial]. It differs from its parent, [Linear Opacity Interpolation](7016-linear-opacity-interpolation.md), by supporting arbitrary numbers of control points to create complex, non-monotonic opacity profiles [S1, S4, unofficial]. It is distinct from [Bézier Curve Opacity Mapping](8485-b-zier-curve-opacity-mapping.md), which uses smooth parametric curves instead of linear segments [Siblings].

## How it works
### Inputs and Outputs
- **Input**: Scalar volume data $V$, a set of control points $P = \{(s_i, \alpha_i)\}$, and optionally a stretch factor $k$ for raw data scaling [S1, S2, unofficial].
- **Output**: A scalar opacity transfer function (OTF) returning $\alpha \in [0, 1]$ for any input scalar $s$ [S1, S2, unofficial].

### Data Structures
The core data structure is a piecewise function object storing control points [S2, unofficial].
- **Control Points**: An array of objects/tuples [S2, unofficial].
  - `scalar` (float): The input data value, which can be kept in raw units (e.g., Hounsfield units) or normalized depending on implementation [S2, S4, unofficial].
  - `opacityValue` (float): The output opacity, range $[0, 1]$ [S2, unofficial].
  - `left` (float, optional): Slope to the left of the point. Default 0.5 [S2, unofficial].
  - `right` (float, optional): Slope to the right of the point. Default 1.0 [S2, unofficial].
- **Internal Layout**: Points must be sorted by `scalar` value [S2, unofficial].

### Steps
1. **Scale Data (Optional)**: If the source data has a wide dynamic range, apply a stretch factor $k$ to scale values before mapping [S1, unofficial].
   $$ s' = k \cdot s_{raw} $$
   Typical $k = 0.05$ [S1, unofficial].
2. **Define Control Points**: Create a list of $\{scalar, opacity\}$ pairs [S2, unofficial]. Ensure scalars are sorted in ascending order [S2, unofficial].
   - Example for Head CT (raw units): $\{(700, 0.0), (800, 0.1), (1050, 0.2), (1150, 0.5), (1300, 1.0)\}$ [S4, unofficial].
3. **Instantiate Function**: Create a piecewise function object [S2, unofficial].
4. **Add Points**: For each control point $(s_i, \alpha_i)$, add it to the function [S2, unofficial]. In VTK-style APIs, this involves calling `addPointLong(s_i, \alpha_i, 0.5, 1.0)` [S2, unofficial].
5. **Apply Function**: Assign the OTF to the volume rendering actor's property [S2, unofficial].
   ```python
   property.setScalarOpacity(0, otf)
   property.modified()
   ```

### Formulas
The opacity $\alpha$ for a scalar $s$ is determined by linear interpolation between adjacent control points $(s_i, \alpha_i)$ and $(s_{i+1}, \alpha_{i+1})$ such that $s_i \le s < s_{i+1}$:

$$ \alpha(s) = \alpha_i + \frac{\alpha_{i+1} - \alpha_i}{s_{i+1} - s_i} (s - s_i) $$

If $s$ is outside the range of defined control points, $\alpha$ is clamped to the nearest endpoint's opacity [S1, S2, unofficial].

### Parameters
- **Stretch Factor ($k$)**: Scales raw input values. Default $0.05$ [S1, unofficial].
- **Control Points**: Array of $\{value, opacityValue\}$ [S2, unofficial].
- **Slope Parameters**: `left` and `right` slopes for each point, defaulting to $0.5$ and $1.0$ respectively [S2, unofficial].

### Edge Cases and Pitfalls
- **Tissue Dominance**: Scalar-based opacity often fails to capture internal structures because flat surfaces (like tissue) have uniform scalar values that dominate the feature space, making it difficult to see internal features [S4, unofficial].
- **Oscillation**: Tissue scalar values may oscillate, causing artifacts if the transfer function is not carefully designed to make tissues transparent [S4, unofficial].
- **Unsorted Points**: Control points must be sorted by scalar value; unsorted points lead to undefined behavior [S2, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class PiecewiseFunctionScalarOpacityTransfer:
    def __init__(self):
        self.control_points = []  # List of (scalar, opacity) tuples
        self.stretch_factor = 0.05

    def add_control_point(self, scalar: float, opacity: float):
        """Add a control point. Caller must ensure scalars are sorted."""
        self.control_points.append((scalar, opacity))

    def evaluate(self, scalar_value: float) -> float:
        """
        Evaluate opacity for a given scalar value using linear interpolation.
        Returns opacity in [0, 1].
        """
        if not self.control_points:
            return 0.0

        # Ensure points are sorted
        points = sorted(self.control_points, key=lambda p: p[0])

        # Handle out-of-bounds (clamping)
        if scalar_value <= points[0][0]:
            return points[0][1]
        if scalar_value >= points[-1][0]:
            return points[-1][1]

        # Linear interpolation between adjacent points
        for i in range(len(points) - 1):
            s1, a1 = points[i]
            s2, a2 = points[i+1]
            if s1 <= scalar_value <= s2:
                if s2 == s1:
                    return a1
                t = (scalar_value - s1) / (s2 - s1)
                return a1 + t * (a2 - a1)

        return points[-1][1]

    def apply_to_volume(self, volume_data, actor_property):
        """
        Apply the transfer function to a volume rendering actor.
        Demonstrates the conceptual application steps.
        """
        # 1. Create OTF object
        otf = PiecewiseFunctionScalarOpacityTransfer()

        # 2. Add points
        for scalar, opacity in sorted(self.control_points, key=lambda p: p[0]):
            otf.add_control_point(scalar, opacity)

        # 3. Assign to property (conceptual API)
        actor_property.set_scalar_opacity(0, otf)
        actor_property.modified()
```

## Operating characteristics
- **Strengths**: Simple to implement, intuitive control via visual points, supports non-monotonic opacity (e.g., transparent tissue, opaque bone) [S1, S4, unofficial].
- **Limitations**: Fails to capture internal structures when scalar values are uniform (e.g., tissue) because it cannot distinguish boundaries based on scalar alone [S4, unofficial]. Requires careful tuning of control points [S4, unofficial].
- **When to Use**: When scalar values clearly distinguish materials (e.g., bone vs. air) and internal structure visibility is not critical or can be enhanced by other means [S4, unofficial].
- **When Not to Use**: When tissue boundaries are important but scalar values are similar, as scalar-based methods fail when tissue dominates the rendering [S4, unofficial].

## Background
Not given in the sources.

## Sources
[S1] DannyRuijters/vtkSimpleVolumeRendering, https://github.com/DannyRuijters/vtkSimpleVolumeRendering, fetched 2026-10-27 (unofficial)
[S2] yuxi-ovo/dicom-viewer, https://github.com/yuxi-ovo/dicom-viewer, fetched 2026-10-27 (unofficial)
[S3] Enhanced volume rendering techniques for high-resolution color cryo-imaging data, https://doi.org/10.1117/12.813756, fetched 2026-11-08
[S4] Volume Rendering, Maximum Intensity Projection and ..., https://ryanrossi.com/sv3.php, fetched 2026-10-28 (unofficial)
