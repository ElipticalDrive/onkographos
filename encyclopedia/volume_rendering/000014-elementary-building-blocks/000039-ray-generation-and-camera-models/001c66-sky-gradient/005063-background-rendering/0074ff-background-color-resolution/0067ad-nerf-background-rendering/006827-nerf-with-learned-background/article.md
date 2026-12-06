# NeRF with Learned Background

Also called: Learned Background NeRF

## Overview
A NeRF variant that combines primary scene rendering with a separate learned background rendering pass, blending the results based on the primary scene's opacity [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Inputs:** Ray origins and directions (`rays`), primary scene model parameters, background model parameters, and a boolean configuration flag `learned_background` [S1, unofficial].
- **Outputs:** A dictionary containing the final composited RGB color (`comp_rgb`), accumulated opacity (`opacity`), sample counts (`num_samples`), and valid ray flags (`rays_valid`) [S1, unofficial].

**Data Structures:**
- `out`: Dictionary from the primary scene forward pass containing `comp_rgb`, `opacity`, `num_samples`, `rays_valid` [S1, unofficial].
- `out_bg`: Dictionary from the background forward pass containing `comp_rgb`, `opacity`, `num_samples` [S1, unofficial].
- `self.background_color`: A constant RGB vector used as a fallback [S1, unofficial].

**Steps:**
1. **Primary Rendering:** Execute the primary scene forward pass (`forward_`) to obtain `out` [S1, unofficial].
2. **Background Selection:** Check the configuration flag `self.config.learned_background` [S1, unofficial].
   - If `true`: Execute the background forward pass `self.forward_bg_(rays)` to obtain `out_bg` [S1, unofficial].
   - If `false`: Construct a dummy `out_bg` where `comp_rgb` is set to `self.background_color`, and `opacity` and `num_samples` are zero [S1, unofficial].
3. **Compositing:** Combine the primary and background results. The final `comp_rgb` is calculated as:
   $$ \text{comp\_rgb} = \text{out}['\text{comp\_rgb}'] + \text{out\_bg}['\text{comp\_rgb}'] \times (1.0 - \text{out}['\text{opacity}]) $$
   This weights the background contribution by the transparency of the primary scene [S1, unofficial].
4. **Aggregation:** Sum `num_samples` and `rays_valid` from both `out` and `out_bg` to reflect the total computational cost and valid ray count [S1, unofficial].

**Parameters:**
- `self.background_color`: A constant color vector. Used when `learned_background` is false or for rays that fail to intersect the background geometry [S1, unofficial].

**Pitfalls:**
- The blending formula assumes the primary scene's opacity correctly represents the transmittance of the foreground [G]. If the primary scene's opacity is inaccurate, the background bleed will be incorrect [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_with_learned_background(rays, primary_model, config):
    # Step 1: Primary scene rendering
    out = primary_model.forward_(rays)
    comp_rgb_primary = out['comp_rgb']
    opacity_primary = out['opacity']

    # Step 2: Background selection
    if config.learned_background:
        out_bg = primary_model.forward_bg_(rays)
    else:
        out_bg = {
            'comp_rgb': config.background_color,
            'opacity': 0.0,
            'num_samples': 0
        }

    # Step 3: Compositing
    comp_rgb = comp_rgb_primary + out_bg['comp_rgb'] * (1.0 - opacity_primary)
    num_samples = out['num_samples'] + out_bg['num_samples']
    rays_valid = out['rays_valid'] + out_bg['rays_valid']

    return {
        'comp_rgb': comp_rgb,
        'opacity': opacity_primary,
        'num_samples': num_samples,
        'rays_valid': rays_valid
    }
```

## Subtopics

### Sky and Background Supervision
A supervision strategy for textureless sky and background rays using semantic masks and a free-space penalty loss to prevent spherical shell reconstructions [S2]. It uses an L1 loss for rendered color ($L_{COLOR}$) and an eikonal term for SDF regularization ($L_{REG}$) [S2]. A free-space penalty loss ($L_{MASK}$) is applied with a small weight to remove sky while keeping foreground structures intact, as semantic masks for the background are imperfect and may contain foreground structures [S2]. Directly using a background NeRF for foreground-background separation on textureless sky (which lacks motion parallax) leads to reconstructions contained in spherical shells [S2].

## Operating characteristics
**Time and Memory Complexity:**
- Adds the computational cost of a secondary rendering pass or a constant color lookup [S1, unofficial].
- Memory usage depends on whether a separate background model is instantiated [S1, unofficial].

**Measured Performance:**
- Not given in the sources.

**Scaling:**
- Not given in the sources.

**Strengths and Limitations:**
- **Strengths:** Supports a learned background pass while retaining a constant color fallback [S1, unofficial].
- **Limitations:** Requires additional training data or supervision for the background pass [S1, unofficial].

**When to use it and when not:**
- Use when the background requires learned volumetric representation [S1, unofficial].
- Do not use when the background is uniform or when computational resources are extremely limited, as a constant color fallback is available [S1, unofficial].

## Background
Builds on [NeRF Background Rendering](19907-nerf-background-rendering.md) by replacing the constant background color fallback with a learned rendering pass [S1, unofficial].

## Sources
[S1] city-super/GSDF, https://github.com/city-super/GSDF, fetched 2026-10-27 (unofficial)
[S2] Neural 3D Reconstruction in the Wild, https://doi.org/10.1145/3528233.3530718, fetched 2026-10-29
