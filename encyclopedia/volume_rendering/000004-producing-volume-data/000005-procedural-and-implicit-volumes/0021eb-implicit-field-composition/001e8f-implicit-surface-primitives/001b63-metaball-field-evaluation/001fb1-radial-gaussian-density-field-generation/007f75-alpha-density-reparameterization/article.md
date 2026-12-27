# Alpha-Density Reparameterization

Also called: alpha2density, density2alpha

## Overview
Alpha-Density Reparameterization converts between alpha values (opacity in $[0,1]$) and density values (extinction coefficient in $[0,\infty)$) for 3D Gaussians using per-primitive scaling factors to normalize the conversion [S1, unofficial]. It builds on [Radial Gaussian Density Field Generation](2081-radial-gaussian-density-field-generation.md) and supports three modes: 'None' (identity), 'ever' (based on maximum scaling), and 'ours' (based on mean inverse scaling with a constant factor) [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: Alpha value $\alpha \in [0, 1]$, scaling factors $s_x, s_y, s_z > 0$, and reparameterization mode `reparam_type` ('ever', 'ours', or 'None') [S1, unofficial].
- Output: Corresponding density value $\sigma \ge 0$ (or alpha if converting backwards) [S1, unofficial].

**Data Structures:**
- Scaling factors: Three positive floats $s_x, s_y, s_z$ representing the Gaussian's anisotropic scale [S1, unofficial].
- Mode: String identifier 'ever', 'ours', or 'None' [S1, unofficial].

**Formulas:**
The conversion relies on the relationship $\alpha = 1 - e^{-\sigma \cdot S}$, where $S$ is an effective scale factor derived from $s_x, s_y, s_z$ [S1, unofficial]. To prevent numerical instability when $\alpha \to 1$, a target opacity factor of $0.99$ is applied inside the logarithm [S1, unofficial].

For `reparam_type='ever'`:
$$ \sigma = \frac{-\log(1.0 - 0.99 \cdot \alpha)}{\min(s_x, s_y, s_z)} $$
$$ \alpha = \text{clamp}(0.0, 0.9999, 1 - \exp(-\sigma \cdot \max(s_x, s_y, s_z))) $$

For `reparam_type='ours'`:
$$ \sigma = -\log(1.0 - 0.99 \cdot \alpha) \cdot \frac{1}{2.506} \cdot \text{mean}\left(\frac{1}{s_x}, \frac{1}{s_y}, \frac{1}{s_z}\right) $$
$$ \alpha = \text{clamp}(0.0, 0.99999, (1 - \exp(-\sigma \cdot 2.506 \cdot \frac{1}{\text{mean}(\frac{1}{s_x}, \frac{1}{s_y}, \frac{1}{s_z})})) / 0.99) $$

For `reparam_type='None'`: $\sigma = \alpha$ [S1, unofficial].

**Parameters:**
- Constant $0.99$: Target opacity multiplier to avoid $\log(0)$ when $\alpha$ approaches $1.0$ [S1, unofficial].
- Constant $2.506$: Scaling factor used in the 'ours' mode [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def clamp(value: float, min_val: float, max_val: float) -> float:
    return max(min_val, min(max_val, value))

def alpha_to_density(alpha: float, sx: float, sy: float, sz: float, reparam_type: str) -> float:
    if reparam_type == 'None':
        return alpha
    if alpha < 0.0 or alpha > 1.0:
        raise ValueError(f"Alpha {alpha} out of range [0, 1]")
    log_term = -math.log(1.0 - 0.99 * alpha)
    if reparam_type == 'ever':
        min_scale = min(sx, sy, sz)
        if min_scale <= 0:
            return float('inf')
        return log_term / min_scale
    elif reparam_type == 'ours':
        inv_sx = 1.0 / sx
        inv_sy = 1.0 / sy
        inv_sz = 1.0 / sz
        mean_inv_scale = (inv_sx + inv_sy + inv_sz) / 3.0
        if mean_inv_scale <= 0:
            return float('inf')
        return log_term * (1.0 / 2.506) * mean_inv_scale
    else:
        raise ValueError(f"Unknown reparam_type: {reparam_type}")

def density_to_alpha(density: float, sx: float, sy: float, sz: float, reparam_type: str) -> float:
    if reparam_type == 'None':
        return density
    if density < 0:
        return 0.0
    if reparam_type == 'ever':
        max_scale = max(sx, sy, sz)
        alpha = 1.0 - math.exp(-density * max_scale)
        return clamp(alpha, 0.0, 0.9999)
    elif reparam_type == 'ours':
        inv_sx = 1.0 / sx
        inv_sy = 1.0 / sy
        inv_sz = 1.0 / sz
        mean_inv_scale = (inv_sx + inv_sy + inv_sz) / 3.0
        if mean_inv_scale <= 0:
            return 0.0
        scale_factor = 2.506 / mean_inv_scale
        alpha = (1.0 - math.exp(-density * scale_factor)) / 0.99
        return clamp(alpha, 0.0, 0.99999)
    else:
        raise ValueError(f"Unknown reparam_type: {reparam_type}")
```

**Edge Cases and Pitfalls:**
- **NaN Detection:** If $\alpha$ is exactly $1.0$ and the $0.99$ factor is omitted, $\log(0)$ produces $-\infty$ or NaN [S1, unofficial]. The implementation must guard against this [G].
- **Range Validation:** Inputs outside $[0, 1]$ trigger warnings or errors to ensure data integrity [S1, unofficial].
- **Zero Scales:** Division by zero occurs if any scale factor is $0$; the pseudocode returns infinity or zero as appropriate [G].

## Operating characteristics
- **Time Complexity:** Not given in the sources [S1, unofficial].
- **Memory Complexity:** Not given in the sources [S1, unofficial].
- **Strengths:** The 'ours' mode uses mean inverse scaling with a constant factor of $2.506$, which may improve numerical stability for anisotropic Gaussians compared to the min/max scaling in 'ever' [S1, unofficial].
- **Limitations:** Requires careful handling of zero scale factors to avoid division by zero [G]. The exact impact of choosing 'ever' versus 'ours' on optimization convergence is not quantified in the sources [S1, unofficial].
- **When to use:** Not given in the sources [S1, unofficial].

## Background
Not given in the sources [S1, unofficial].

## Sources
[S1] huynguyenbao/splat-the-net, https://github.com/huynguyenbao/splat-the-net, fetched 2026-11-05 (unofficial)
