# LOS-integration for visualization

Also called: LUT-based Line-of-Sight Integration, column_ne integration, emission integration, ewt_temp integration

## Overview
Line-of-Sight (LOS) integration for visualization computes scalar physical quantities (electron column density, integrated emissivity, or emission-weighted temperature) by integrating sampled fields along camera rays [S1, unofficial]. It differs from standard volume ray casting by decoupling the integration of specific scalar artifacts from the final color compositing, often reusing the sampling path and lookup tables (LUT) of a primary neural rendering pass [S1, unofficial]. It is specifically designed to handle the physical unit conversions and radial masking required for solar corona visualization, avoiding artifacts from chromospheric base padding [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   `rays_o`: Ray origins, shape `(N, 3)` [S1, unofficial].
*   `rays_d`: Ray directions, shape `(N, 3)` [S1, unofficial].
*   `t_s`, `t_e`: Start and end times for samples, shape `(M,)` [S1, unofficial].
*   `ray_idx`: Indices mapping samples to rays, shape `(M,)` [S1, unofficial].
*   `valid`: Boolean mask for valid rays, shape `(N,)` [S1, unofficial].
*   **Output:** `full`: Tensor of shape `(N, C)` where $C$ is the number of intensity channels (or 1 for scalar quantities), containing NaN for invalid rays [S1, unofficial].

**Data Structures:**
*   The method relies on a neural network or ground truth field to provide $\log_{10} n_e$ (electron density) and $\log_{10} T$ (temperature) at 3D coordinates [S1, unofficial].
*   An emissivity coefficient field (LUT) maps $(\log_{10} n_e, \log_{10} T, \log_{10} r)$ to spectral emissivity values [S1, unofficial].

**Parameters:**
*   `uniform_samples`: Integer, number of uniform samples if requested. Default 0 [S1, unofficial].
*   `r_min_rsun`: Float or None, minimum radius in solar radii to keep samples. Default None [S1, unofficial].
*   `r_max_rsun`: Float or None, maximum radius in solar radii to keep samples. Default None [S1, unofficial].
*   `channels`: List, tuple, int, or None, spectral line indices to select. Default None (all channels) [S1, unofficial].
*   `quantity`: String, one of `'column_ne'`, `'emission'`, `'ewt_temp'` [S1, unofficial].
*   `rsun_to_cm`: Constant from config, default $6.957 \times 10^{10}$ cm [S1, unofficial].
*   `wavelengths`: List of wavelengths in Angstroms, used for photon-to-ergs conversion [S1, unofficial].
*   `aabb_scale`: Scaling factor to convert from AABB space to physical units (solar radii) [S1, unofficial].

**Steps:**

1.  **Ray Preparation:** Convert `rays_o` and `rays_d` to the renderer's dtype and device [S1, unofficial].
2.  **Sampling:**
    *   If `uniform_samples > 0`, call `_sample_uniform_shell` to obtain `t_s`, `t_e`, `ray_idx`, and `valid` [S1, unofficial].
    *   Otherwise, call `_sample_points_along_rays` [S1, unofficial].
3.  **Coordinate Conversion:**
    *   Compute midpoints: $t_{\text{mid}} = 0.5 \times (t_s + t_e)$ [S1, unofficial].
    *   Compute Cartesian coordinates in AABB space: $x_{\text{AABB}} = \text{rays\_o}[\text{valid}][\text{ray\_idx}] + t_{\text{mid}}[\dots, \text{None}] \times \text{rays\_d}[\text{valid}][\text{ray\_idx}]$ [S1, unofficial].
    *   Scale to physical units: $x_{\text{xyz}} = x_{\text{AABB}} \times \text{aabb\_scale}$ [S1, unofficial].
4.  **Radial Masking:**
    *   Compute sample radius: $r_{\text{samp}} = \|x_{\text{xyz}}\|_2$ [S1, unofficial].
    *   Initialize mask: $keep\_w = \mathbf{1}$ [S1, unofficial].
    *   Apply bounds: If `r_min_rsun` is not None, $keep\_w \leftarrow keep\_w \times (r_{\text{samp}} \ge r_{\text{min\_rsun}})$ [S1, unofficial]. If `r_max_rsun` is not None, $keep\_w \leftarrow keep\_w \times (r_{\text{samp}} \le r_{\text{max\_rsun}})$ [S1, unofficial]. This prevents saturated disk artifacts from chromospheric padding [S1, unofficial].
5.  **Field Retrieval:**
    *   If `use_gt` and `self.ne_field` is not None, query $\log n_e = \text{self.ne\_field}(x_{\text{xyz}})$ and optionally $\log T = \text{self.temp\_field}(x_{\text{xyz}})$ [S1, unofficial].
    *   Else, call `self._predict_learned_fields(x_AABB)` to get $\log n_e$ and $\log T$ [S1, unofficial].
    *   If $\log T$ is None but `self.temp_field` exists, query it directly [S1, unofficial].
    *   Clamp $\log n_e$ and $\log T$ if `self.clamp` is True [S1, unofficial].
6.  **Segment Length:**
    *   Compute physical segment length: $\text{seg\_len} = (t_e - t_s) \times \text{aabb\_scale} \times \text{rsun\_to\_cm}$ [S1, unofficial].
    *   Define helper `integ(vals)`: Initialize output tensor of size $N_{\text{valid}} = \text{valid.sum()}$. Perform `out.index_add_(0, ray_idx, vals * seg_len * keep_w)` to accumulate weighted values per ray [S1, unofficial].
7.  **Integration based on Quantity:**
    *   **If `quantity == 'column_ne'`:**
        *   Compute per-ray column density: $\text{per\_ray} = \text{integ}(10^{\log n_e})$ [S1, unofficial].
    *   **If `quantity == 'emission'` or `quantity == 'ewt_temp'`:**
        *   Compute radius $r = \|x_{\text{xyz}}\|$ and $\log r = \log_{10}(r)$ [S1, unofficial]. Clamp $\log r$ if `self.clamp` [S1, unofficial].
        *   Stack inputs: $n_{\text{tr}} = \text{stack}(\log n_e, \log T, \log r)$ [S1, unofficial]. Transpose to shape $(M, 3)$ [S1, unofficial].
        *   Query emissivity coefficients: $c_{\text{coef\_all}} = \text{self.ccoef\_field}(n_{\text{tr}})$ [S1, unofficial].
        *   Select channels if specified [S1, unofficial].
        *   Sum over channels to get emissivity $\epsilon$ [S1, unofficial].
        *   **For 'emission':** $\text{per\_ray} = \text{integ}(\epsilon)$ [S1, unofficial].
        *   **For 'ewt_temp':**
            *   Numerator: $N = \text{integ}(10^{\log T} \times \epsilon)$ [S1, unofficial].
            *   Denominator: $D = \text{integ}(\epsilon)$ [S1, unofficial].
            *   Result: $\text{per\_ray} = N / \max(D, 10^{-30})$ [S1, unofficial].
8.  **Finalization:**
    *   Initialize `full` tensor of shape `(rays_o.shape[0], C)` with NaN [S1, unofficial].
    *   Set `full[valid] = per_ray` [S1, unofficial].
    *   Return `full` [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import numpy as np

def los_integration(rays_o, rays_d, t_s, t_e, ray_idx, valid, 
                    quantity, uniform_samples, r_min_rsun, r_max_rsun, 
                    channels, aabb_scale, rsun_to_cm, wavelengths,
                    ne_field=None, temp_field=None, ccoef_field=None,
                    use_gt=False, clamp=False, clamp_min_ne=None, clamp_max_ne=None,
                    clamp_min_temp=None, clamp_max_temp=None):
    """
    Performs Line-of-Sight integration for visualization quantities.
    """
    # 1. Ray Preparation
    device = rays_o.device
    dtype = rays_o.dtype
    
    # 2. Sampling (Simplified assumption: t_s, t_e, ray_idx, valid are provided)
    # In practice, _sample_uniform_shell or _sample_points_along_rays is called here.
    # For this implementation, we assume inputs are ready.
    
    # 3. Coordinate Conversion
    t_mid = 0.5 * (t_s + t_e)
    
    # Gather valid rays
    valid_rays_o = rays_o[valid]
    valid_rays_d = rays_d[valid]
    
    # Compute AABB coordinates
    # t_mid is (M,), valid_rays_o is (N_valid, 3), ray_idx maps M to N_valid
    # We need to scatter gather. 
    # x_AABB shape: (M, 3)
    x_AABB = valid_rays_o[ray_idx] + t_mid[:, None] * valid_rays_d[ray_idx]
    
    # Scale to physical units (solar radii)
    x_xyz = x_AABB * aabb_scale
    
    # 4. Radial Masking
    r_samp = torch.linalg.vector_norm(x_xyz, dim=-1)
    keep_w = torch.ones_like(r_samp)
    
    if r_min_rsun is not None:
        keep_w = keep_w * (r_samp >= r_min_rsun)
    if r_max_rsun is not None:
        keep_w = keep_w * (r_samp <= r_max_rsun)
        
    # 5. Field Retrieval
    if use_gt and ne_field is not None:
        log_ne = ne_field(x_xyz)
        if temp_field is not None:
            log_temp = temp_field(x_xyz)
        else:
            log_temp = None
    else:
        # Placeholder for neural network prediction
        # In CoroNeRF, this calls self._predict_learned_fields
        # Assuming a dummy function for completeness
        log_ne, log_temp = _predict_learned_fields(x_AABB, ccoef_field) # Simplified
        
    # Handle missing temp
    if log_temp is None and temp_field is not None:
        log_temp = temp_field(x_xyz)
        
    # Clamping
    if clamp:
        if clamp_min_ne is not None: log_ne = torch.clamp(log_ne, min=clamp_min_ne)
        if clamp_max_ne is not None: log_ne = torch.clamp(log_ne, max=clamp_max_ne)
        if log_temp is not None:
            if clamp_min_temp is not None: log_temp = torch.clamp(log_temp, min=clamp_min_temp)
            if clamp_max_temp is not None: log_temp = torch.clamp(log_temp, max=clamp_max_temp)
            
    # 6. Segment Length
    seg_len = (t_e - t_s) * aabb_scale * rsun_to_cm
    
    # 7. Integration Helper
    N_valid = valid.sum()
    
    def integ(vals):
        # vals shape: (M, C) or (M,)
        # Weights: seg_len (M, 1) * keep_w (M, 1)
        weighted_vals = vals * seg_len[:, None] * keep_w[:, None]
        
        # Initialize output
        out = torch.zeros((N_valid, weighted_vals.shape[1]), device=device, dtype=dtype)
        
        # Accumulate
        # ray_idx maps sample index to valid ray index
        out.index_add_(0, ray_idx, weighted_vals)
        return out

    # 8. Quantity-specific Integration
    if quantity == 'column_ne':
        # Integrate electron density
        ne_lin = torch.pow(10.0, log_ne)
        per_ray = integ(ne_lin)
        
    elif quantity in ['emission', 'ewt_temp']:
        # Compute radius and log_r
        r = torch.linalg.vector_norm(x_xyz, dim=-1)
        log_r = torch.log10(r)
        if clamp:
            # Assuming generic clamp for log_r, bounds not specified in notes
            pass 
            
        # Stack inputs for CCOEF field: (log_ne, log_temp, log_r)
        # Note: log_temp might be None, but ccoef_field usually requires it.
        # Assuming log_temp is available or filled with zeros/defaults if not strictly needed for ne-only fields.
        # Based on notes: "Stack (log_ne, log_temp, log_r) into ntr"
        if log_temp is None:
            log_temp = torch.zeros_like(log_ne) # Fallback for implementation completeness
            
        ntr = torch.stack([log_ne, log_temp, log_r], dim=-1) # (M, 3)
        
        # Query CCOEF field
        # ccoef_field returns (M, C_channels)
        ccoef_all = ccoef_field(ntr)
        
        # Select channels
        if channels is not None:
            if isinstance(channels, int):
                channels = [channels]
            ccoef = ccoef_all[:, channels]
        else:
            ccoef = ccoef_all
            
        # Sum over channels to get emissivity epsilon
        eps = torch.sum(ccof, dim=-1, keepdim=True) # (M, 1)
        
        if quantity == 'emission':
            per_ray = integ(eps)
        elif quantity == 'ewt_temp':
            # Numerator: integrate T * eps
            # T is 10^log_temp
            temp_lin = torch.pow(10.0, log_temp)
            num = integ(temp_lin * eps)
            den = integ(eps)
            # Clamp denominator to avoid division by zero
            per_ray = num / torch.clamp_min(den, 1e-30)
            
    else:
        raise ValueError(f"Unknown quantity: {quantity}")
        
    # 9. Finalization
    # Initialize full tensor with NaN
    # Determine output channels. If column_ne, C=1. If emission/ewt_temp, C=len(channels) or all.
    if quantity == 'column_ne':
        C_out = 1
    else:
        if channels is not None:
            C_out = len(channels) if isinstance(channels, (list, tuple)) else 1
        else:
            # Default to all channels from ccoef_field
            # This requires knowing C from ccoef_field output, assumed 1 for scalar summary or multiple for spectral
            C_out = ccoef_all.shape[1]
            
    full = torch.full((rays_o.shape[0], C_out), float('nan'), device=device, dtype=dtype)
    full[valid] = per_ray
    
    return full

def _predict_learned_fields(x_AABB, ccoef_field):
    """
    Placeholder for neural network prediction of log_ne and log_temp.
    In CoroNeRF, this involves querying the MLP.
    """
    # Dummy implementation for structural completeness
    # Real implementation would call self.mlp(x_AABB)
    return torch.zeros_like(x_AABB[:, 0]), torch.zeros_like(x_AABB[:, 0])
```

## Subtopics

### Direction-averaged Extinction Calculation
Calculates effective visual extinction $A_{V,\text{eff}}$ as the local visual extinction averaged over all ray directions, representing average FUV shielding [S2, unofficial]. It uses the formula $A_{V,\text{eff}} = -\frac{1}{\gamma} \ln \left( \frac{1}{\mathcal{N}_{\text{rays}}} \sum_{q=0}^{\mathcal{N}_{\text{rays}}} e^{-\gamma A_{V_0} N_{H,q}} \right)$, where $\mathcal{N}_{\text{rays}}$ is the total number of rays, $N_{H,q}$ is the hydrogen column density along ray $q$, $\gamma = 3.02$ is the dust attenuation factor, and $A_{V_0} = 6.29 \times 10^{-22} \text{ mag cm}^2$ is the dust attenuation coefficient [S2, unofficial]. This method is used in astronomical simulations (e.g., RAYTHEIA) to account for the full 3D distribution of surrounding material [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of samples $M$ and rays $N$, dominated by field queries and the `index_add` accumulation [S1, unofficial].
*   **Memory Complexity:** Linear with respect to $M$ for intermediate tensors and $N$ for the output buffer [S1, unofficial].
*   **Strengths:** Efficiently computes scalar physical quantities (density, temperature, emissivity) by reusing sampling paths from neural rendering passes; handles physical unit conversions automatically; avoids chromospheric artifacts via radial masking [S1, unofficial].
*   **Limitations:** Requires pre-computed or queried scalar fields (ne, temp); dependent on the accuracy of the underlying neural network or ground truth data; division by zero in `ewt_temp` requires clamping [S1, unofficial].
*   **When to use:** When visualizing specific physical scalar fields (column density, emission-weighted temperature) rather than just RGB color; when working with solar corona data where radial boundaries are critical [S1, unofficial].
*   **When not to use:** When full spectral rendering with complex scattering is required (use Monte Carlo Path Tracing); when simple density visualization without physical unit conversion is needed [S1, unofficial].

## Background
LOS-integration for visualization is implemented in the CoroNeRF framework for solar corona neural rendering [S1, unofficial]. It addresses the need to extract physical quantities (electron density, temperature, emissivity) from neural radiance fields for scientific analysis and visualization [S1, unofficial]. The method handles the specific challenges of solar data, such as the need to integrate along rays in physical units (cm) and mask out the solar disk to avoid saturation from chromospheric padding [S1, unofficial].

## Sources
[S1] AlanHsu314/CoroNeRF_public, https://github.com/AlanHsu314/CoroNeRF_public, fetched 2026-10-27 (unofficial)
[S2] RAYTHEIA: A high-performance ray-tracing algorithm for three-dimensional direction-dependent equations in astronomical simulations, https://arxiv.org/pdf/2605.09882, fetched 2026-10-24 (unofficial)
