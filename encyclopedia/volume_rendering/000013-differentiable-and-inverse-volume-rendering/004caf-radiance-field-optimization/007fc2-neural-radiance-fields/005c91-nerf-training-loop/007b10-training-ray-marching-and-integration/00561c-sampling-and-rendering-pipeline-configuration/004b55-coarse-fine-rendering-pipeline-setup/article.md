# Coarse/Fine Rendering Pipeline Setup

Also called: Importance Sampling Setup, Multi-resolution Sampling Configuration

## Overview
This method configures the rendering parameters for a multi-resolution sampling pipeline that uses a coarse network for initial sampling and a fine network for additional sampling [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Dataset type (`llff` or others), NDC flag, linear depth flag, perturbation factor, raw noise standard deviation, number of coarse samples ($N_{samples}$), and number of additional fine samples ($N_{importance}$) [S1, unofficial].
*   **Outputs:** Two dictionaries, `render_kwargs_train` and `render_kwargs_test`, containing configuration parameters passed to the volumetric rendering function [S1, unofficial].

**Data Structures:**
The configuration is stored in a dictionary with the following fields: `network_query_fn` (function to query the network), `perturb` (float, jitter factor for sampling), `N_importance` (int, number of additional fine samples), `network_fine` (optional fine network model), `N_samples` (int, number of coarse samples per ray), `network_fn` (coarse network model), `use_viewdirs` (bool, whether to use view directions), `white_bkgd` (bool, background color assumption), `raw_noise_std` (float, standard deviation of noise added to raw density output $\sigma$), `ndc` (bool, whether to use Normalized Device Coordinates), and `lindisp` (bool, whether to sample linearly in inverse depth) [S1, unofficial].

**Steps:**
1. Initialize `render_kwargs_train` with the specified parameters: `network_query_fn`, `perturb`, `N_importance`, `network_fine`, `N_samples`, `network_fn`, `use_viewdirs`, `white_bkgd`, and `raw_noise_std` [S1, unofficial].
2. Determine the `ndc` and `lindisp` flags. If the dataset type is not `llff` or the `no_ndc` flag is true, set `ndc=False` and `lindisp` to the input argument value [S1, unofficial].
3. Create `render_kwargs_test` by copying `render_kwargs_train` [S1, unofficial].
4. Override `render_kwargs_test['perturb']` to `False` and `render_kwargs_test['raw_noise_std']` to `0.0` to ensure deterministic output during testing [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def configure_render_kwargs(dataset_type='llff', no_ndc=False, lindisp=True, perturb=1.0, raw_noise_std=0.0, N_samples=64, N_importance=0):
    render_kwargs_train = {
        'perturb': perturb,
        'raw_noise_std': raw_noise_std,
        'N_samples': N_samples,
        'N_importance': N_importance,
        'ndc': not (dataset_type != 'llff' or no_ndc),
        'lindisp': lindisp
    }
    render_kwargs_test = render_kwargs_train.copy()
    render_kwargs_test['perturb'] = False
    render_kwargs_test['raw_noise_std'] = 0.0
    return render_kwargs_train, render_kwargs_test
```

**Parameters:**
*   `N_samples`: Number of coarse samples per ray. Default: 64 [S1, unofficial].
*   `N_importance`: Number of additional fine samples per ray. Default: 0 [S1, unofficial].
*   `perturb`: Jitter factor for sampling. Default: 1.0 [S1, unofficial].
*   `raw_noise_std`: Standard deviation of noise added to the raw density output ($\sigma$). Default: 0.0 [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Determinism:** Test rendering must disable perturbation and raw noise to ensure consistent evaluation metrics [S1, unofficial].
*   **Zero Importance:** If `N_importance` is 0, the fine sampling stage is skipped, and only the coarse network is used [S1, unofficial].

## Subtopics

### [NeRFAll](25244-nerfall.md)
Supports both standard NeRF and 'c2f' (coarse-to-fine) modes with optional kernel-based rendering. It integrates a kernel network to modify ray sampling and weight aggregation.

## Operating characteristics
*   **Complexity:** Not given in the sources.
*   **Performance:** Not given in the sources.
*   **Strengths:** Not given in the sources.
*   **Limitations:** Not given in the sources.
*   **When to use:** Not given in the sources.
*   **When not to use:** Not given in the sources.

## Background
Configured as part of the NeRF training loop to manage ray sampling parameters for coarse and fine networks [S1, unofficial].

## Sources
[S1] YoujiaZhang/NeMF, https://github.com/YoujiaZhang/NeMF, fetched 2026-10-27 (unofficial)
