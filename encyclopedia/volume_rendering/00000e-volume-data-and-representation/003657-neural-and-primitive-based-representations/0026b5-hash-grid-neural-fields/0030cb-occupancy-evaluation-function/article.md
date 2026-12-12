# Occupancy Evaluation Function

Also called: Occupancy Evaluation, Occupancy Query

## Overview
The Occupancy Evaluation Function computes the importance weight (occupancy) at a given position in an occupancy grid, serving as a sampling estimator for volume rendering [S1, unofficial]. It outputs a scalar occupancy probability derived from a learned field, typically used to guide sparse sampling or surface extraction [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A 3D coordinate vector $\mathbf{x}_{AABB}$ in axis-aligned bounding box space [S1, unofficial].
- Output: A scalar occupancy value $occ \in [0, 1]$ [S1, unofficial].

**Data Structures:**
- `self.ne_field`: A neural network or lookup structure mapping physical coordinates to a log-occupancy value [S1, unofficial].
- `self.aabb_scale`: A scaling factor mapping AABB coordinates to physical space [S1, unofficial].
- `self.occ_eval_fn_ne_mid`: Midpoint parameter for the sigmoid function [S1, unofficial].
- `self.occ_eval_fn_ne_width`: Width parameter for the sigmoid function [S1, unofficial].
- `self.clamp`: Boolean flag enabling clamping of intermediate log values [S1, unofficial].
- `log_ne_min`, `log_ne_max`: Bounds for clamping log-occupancy values [S1, unofficial].
- `self.use_gt_ne`: Boolean flag selecting between ground truth/external field and learned field paths [S1, unofficial].

**Steps:**
1. Check `self.use_gt_ne` and `self.ne_field` [S1, unofficial].
2. If `self.use_gt_ne` is true and `self.ne_field` is not None:
   a. Map $\mathbf{x}_{AABB}$ to physical coordinates: $\mathbf{x}_{xyz} = \mathbf{x}_{AABB} \times \text{aabb\_scale}$ [S1, unofficial].
   b. Query the field: $log10\_ne = \text{ne\_field}(\mathbf{x}_{xyz})$ [S1, unofficial].
   c. Clamp if enabled: If `self.clamp` is true, clamp $log10\_ne$ to $[\text{log\_ne\_min}, \text{log\_ne\_max}]$ [S1, unofficial].
   d. Compute linear scale: $ne = 10.0^{log10\_ne}$ [S1, unofficial].
3. Else (for training):
   a. Call `self._predict_learned_fields(x_AABB)` to obtain `_, log10_ne, _` [S1, unofficial].
   b. The output $log10\_ne$ is already clamped if `self.clamp` is true [S1, unofficial].
4. Compute occupancy using the sigmoid function: $occ = \sigma\left(\frac{log10\_ne - \text{occ\_eval\_fn\_ne\_mid}}{\text{occ\_eval\_fn\_ne\_width}}\right)$ [S1, unofficial].

**Formulas:**
- Coordinate transformation: $\mathbf{x}_{xyz} = \mathbf{x}_{AABB} \times \text{aabb\_scale}$ [S1, unofficial].
- Log-occupancy query: $log10\_ne = \text{ne\_field}(\mathbf{x}_{xyz})$ [S1, unofficial].
- Clamping: $log10\_ne \leftarrow \max(\text{log\_ne\_min}, \min(\text{log\_ne\_max}, log10\_ne))$ [S1, unofficial].
- Linear conversion: $ne = 10.0^{log10\_ne}$ [S1, unofficial].
- Occupancy probability: $occ = \frac{1}{1 + e^{-\frac{log10\_ne - \text{occ\_eval\_fn\_ne\_mid}}{\text{occ\_eval\_fn\_ne\_width}}}}$ [S1, unofficial].

**Parameters:**
- `occ_eval_fn_ne_mid`: Midpoint of the sigmoid. Typical value: Not given in the sources [S1, unofficial].
- `occ_eval_fn_ne_width`: Width of the sigmoid. Typical value: Not given in the sources [S1, unofficial].
- `clamp`: Boolean. Typical value: Not given in the sources [S1, unofficial].
- `log_ne_min`, `log_ne_max`: Clamping bounds. Typical value: Not given in the sources [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Precision:** The conversion $10.0^{log10\_ne}$ can overflow or underflow if $log10\_ne$ is extreme; clamping mitigates this [S1, unofficial].
- **Boundaries:** Coordinates outside the AABB should be handled by the caller or by clamping $\mathbf{x}_{AABB}$ to $[0, 1]$ before evaluation [G].
- **Degenerate Input:** If `self.ne_field` is None but `self.use_gt_ne` is true, the behavior is undefined [G]. Assume this case is prevented by configuration [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def evaluate_occupancy(x_AABB, self):
    """
    Evaluate occupancy at a given AABB coordinate.
    Args:
        x_AABB: array-like of shape (3,), coordinates in AABB space.
        self: Object containing model parameters and fields.
    Returns:
        occ: float, occupancy value in [0, 1].
    """
    if self.use_gt_ne and self.ne_field is not None:
        x_xyz = x_AABB * self.aabb_scale
        log10_ne = self.ne_field(x_xyz)
        if self.clamp:
            log10_ne = max(self.log_ne_min, min(self.log_ne_max, log10_ne))
        ne = 10.0 ** log10_ne  # Computed per source, though log10_ne is used for sigmoid
    else:
        # _predict_learned_fields performs hash grid lookup and MLP decoding as defined in [Hash Grid Neural Fields](3855-hash-grid-neural-fields.md) [G]
        _, log10_ne, _, _ = self._predict_learned_fields(x_AABB)
        # log10_ne is already clamped if self.clamp is true

    z = (log10_ne - self.occ_eval_fn_ne_mid) / self.occ_eval_fn_ne_width
    occ = 1.0 / (1.0 + math.exp(-z))
    return occ
```

## Subtopics

### [Dichotomy-based Triggering for Occupancy Field](10014-dichotomy-based-triggering-for-occupancy-field.md)
A root-finding strategy for locating zero-crossings in relaxed binary Occupancy Fields. It sets itself apart by using Bolzano's theorem to guarantee convergence within a bounded interval, unlike SGD which relies on local gradients. Choose it when gradient-based optimization fails to converge to the surface due to vanishing gradients.

### [Occupancy Prediction Task](23428-occupancy-prediction-task.md)
A supervised learning objective predicting binary occupancy status to represent a shape's occupancy field. It sets itself apart by explicitly modeling the indicator function of the shape's volume, unlike methods predicting SDFs or continuous density. Choose it when explicitly modeling the shape's volume indicator is required.

## Operating characteristics
- **Time Complexity:** Not given in the sources [S1, unofficial].
- **Memory Complexity:** Not given in the sources [S1, unofficial].
- **Performance:** Not given in the sources [S1, unofficial].
- **Strengths:** Provides a smooth, differentiable occupancy estimate suitable for gradient-based optimization [S1, unofficial].
- **Limitations:** Accuracy depends on the resolution of the underlying hash grid and the capacity of the neural field [G].

## Background
Originates from the CoroNeRF project implementation [S1, unofficial]. It builds on the principles of Hash Grid Neural Fields by evaluating a learned occupancy field to guide sampling [S1, unofficial].

## Sources
[S1] AlanHsu314/CoroNeRF_public, https://github.com/AlanHsu314/CoroNeRF_public, fetched 2026-10-27 (unofficial)
