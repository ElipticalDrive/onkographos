# Direction-Dependent Representations

Also called: Direction-dependent coverage, Direction-dependent error

## Overview
Direction-Dependent Representations extend scalar coverage and error metrics for Gaussian primitives by encoding how these values vary with the viewing direction [S1, unofficial]. This method solves the limitation of direction-independent aggregations, which treat all viewing angles equally, by weighting contributions based on the angular proximity to training views [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** A set of $K$ Gaussian primitives. For each primitive $k$, the method requires its opacity $\alpha_k(\bar{x})$, transmittance $T_k(\bar{x})$, and the per-pixel reconstruction error $e_{\bar{x}}$ (typically $\ell_1$) for all pixels $\bar{x}$ in the training set $\Omega$ [S1, unofficial]. It also requires the viewing direction $\vec{\nu}_v$ for each training view $v \in \Omega$ [S1, unofficial].
*   **Output:** Two direction-dependent feature maps per primitive: the direction-dependent coverage $V^*(k, \vec{d})$ and the direction-dependent error $E^*(k, \vec{d})$, evaluated at a target direction $\vec{d}$ [S1, unofficial]. These are encoded as spherical harmonics coefficients for efficient rendering [S1, unofficial].

**Data Structures**
*   **Spherical Harmonics (SH):** Coefficients for degree 4 (16 coefficients per channel) are used to encode the directional variation, consistent with standard Gaussian Splatting color encoding [S1, unofficial].
*   **Aggregation:** The aggregation function $\text{agg}$ is selected from $\{\text{max}, \text{sum}, \text{mean}\}$ [S1, unofficial].

**Formulas**
The core weighting mechanism uses the von Mises-Fisher distribution [S1, unofficial]:
$$ f(\vec{x}; \vec{\nu}, \kappa) = \frac{\kappa e^{\kappa \vec{\nu}^\top \vec{x}}}{2\pi \sinh(\kappa)} $$
where $\vec{\nu}$ is the mean direction and $\kappa$ is the concentration parameter [S1, unofficial]. The density is rescaled so its maximum equals one [S1, unofficial].

The direction-dependent coverage representation is:
$$ V^*(k, \vec{d}) = \max_{v \in \Omega} \text{agg}_{\bar{x} \in v^{(k)}} \left( \alpha_k(\bar{x}) T_k(\bar{x}) e^{\kappa \vec{\nu}_v^\top \vec{d} - \kappa} \right) $$

The direction-dependent error representation is:
$$ E^*(k, \vec{d}) = \text{mean}_{v \in \Omega} \text{agg}_{\bar{x} \in v^{(k)}} \left( e_{\bar{x}} \alpha_k(\bar{x}) T_k(\bar{x}) e^{\kappa \vec{\nu}_v^\top \vec{d} - \kappa} \right) $$

Here, $v^{(k)}$ denotes the pixels in view $v$ where the $k$-th Gaussian is visible (typically $\alpha_k(\bar{x}) \ge 1/255$ and $T_k(\bar{x}) \ge 10^{-3}$) [S1, unofficial]. $\vec{\nu}_v$ is the direction of training view $v$, and $\vec{d}$ is the evaluation direction [S1, unofficial].

**Parameters**
*   **Concentration $\kappa$:** Set to 8 in experiments [S1, unofficial].
*   **SH Degree:** 4 [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def von_mises_fisher_weight(nu, d, kappa):
    """Rescaled von Mises-Fisher weight: max equals 1 when nu == d."""
    return np.exp(kappa * np.dot(nu, d) - kappa)

def get_visible_pixels(primitive, view, alpha_thresh=1/255, t_thresh=1e-3):
    """Returns indices of pixels where primitive is visible."""
    return np.where((primitive.alpha >= alpha_thresh) & (primitive.T >= t_thresh))[0]

def compute_direction_dependent_representatives(primitives, training_views, kappa=8, agg_func='max'):
    """
    Computes direction-dependent coverage and error feature maps.
    primitives: list of objects with .alpha, .T arrays per view.
    training_views: list of objects with .nu (direction), .pixel_error arrays.
    agg_func: inner aggregation over pixels ('max', 'sum', 'mean').
    """
    # Generate evaluation directions on the unit sphere using a Fibonacci lattice [G]
    n_samples = 100
    golden_angle = np.pi * (3 - np.sqrt(5))
    eval_directions = np.array([
        [np.cos(theta) * np.sqrt(1 - y**2), np.sin(theta) * np.sqrt(1 - y**2), y]
        for i in range(n_samples)
        for theta, y in [(2 * np.pi * i * golden_angle, 1 - 2 * (i + 0.5) / n_samples)]
    ])

    for k, prim in enumerate(primitives):
        v_vals = []
        e_vals = []

        for d in eval_directions:
            v_view_vals = []
            e_view_vals = []

            for v in training_views:
                vis_idx = get_visible_pixels(prim, v)
                if len(vis_idx) == 0:
                    continue

                weights = np.array([von_mises_fisher_weight(v.nu, d, kappa) for _ in vis_idx])
                cov_terms = prim.alpha[vis_idx] * prim.T[vis_idx] * weights
                err_terms = v.pixel_error[vis_idx] * prim.alpha[vis_idx] * prim.T[vis_idx] * weights

                if agg_func == 'max':
                    v_view_vals.append(np.max(cov_terms))
                    e_view_vals.append(np.max(err_terms))
                elif agg_func == 'sum':
                    v_view_vals.append(np.sum(cov_terms))
                    e_view_vals.append(np.sum(err_terms))
                else: # mean
                    v_view_vals.append(np.mean(cov_terms))
                    e_view_vals.append(np.mean(err_terms))

            if v_view_vals:
                # Outer aggregation: V* uses max, E* uses mean over views
                v_vals.append(np.max(v_view_vals))
                e_vals.append(np.mean(e_view_vals))
            else:
                v_vals.append(0.0)
                e_vals.append(0.0)

        # Encode directional variation as SH coefficients via standard least-squares fit [G]
        # Construct SH basis matrix Y for eval_directions and degree 4
        # Solve min ||Y @ coeffs - values||^2 using np.linalg.lstsq
        prim.v_sh = np.linalg.lstsq(Y, v_vals, rcond=None)[0]
        prim.e_sh = np.linalg.lstsq(Y, e_vals, rcond=None)[0]
```

**Edge Cases and Pitfalls**
*   **Visibility Thresholds:** Primitives are considered visible only when $\alpha_k(\bar{x}) \ge 1/255$ and $T_k(\bar{x}) \ge 10^{-3}$ [S1, unofficial]. Failing to apply these thresholds may include negligible contributions [S1, unofficial].
*   **Opacity Term:** The opacity term $\alpha_k(\bar{x})$ can be omitted from the aggregation to highlight low-opacity Gaussians that still influence reconstruction quality [S1, unofficial].
*   **Regression Model Capacity:** Linear regression models produce less nuanced uncertainty maps than gradient boosting models due to limited capacity [S1, unofficial].

## Subtopics

### Direction-Dependent PRIMU
A variant of PRIMU that uses direction-dependent coverage and error maps to improve uncertainty estimation accuracy [S1, unofficial]. It augments direction-dependent uncertainty feature maps with a Field of View (FoV) counter to compute predicted uncertainty [S1, unofficial]. Using direction-dependent uncertainty feature maps makes the predicted uncertainty maps more visually similar to the actual error maps compared to direction-independent maps [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** The computation involves iterating over all primitives, training views, and visible pixels, then fitting spherical harmonics [S1, unofficial]. The fitting step adds overhead but is done offline or during training [G]. Rendering requires evaluating SH coefficients, which is standard [G].
*   **Memory Complexity:** Requires storing SH coefficients (degree 4, 16 floats) for coverage and error per primitive, in addition to standard Gaussian parameters [S1, unofficial].
*   **Performance:** In uncertainty estimation tasks, direction-dependent representations outperform direction-independent ones [S1, unofficial]. UE performance is evaluated using the Area Under the Sparsification Error (AUSE) and Pearson correlation [S1, unofficial].
*   **Strengths:** Captures anisotropic reliability; improves visual similarity of predicted error maps to ground truth [S1, unofficial].
*   **Limitations:** Requires training views with known directions; performance may drop in scene separation studies if depth scales are inconsistent across datasets (e.g., LF vs TUM) [S1, unofficial].

## Background
Direction-Dependent Representations were introduced in the context of Gaussian Splatting uncertainty estimation [S1, unofficial]. The method builds on the observation that scalar coverage and error metrics do not account for the directional nature of Gaussian splats [S1, unofficial]. It utilizes the von Mises-Fisher distribution, a spherical analogue of the normal distribution, to model directional variation [S1, unofficial]. The approach was proposed in PRIMU: Uncertainty Estimation for Novel Views in Gaussian Splatting from Primitive-Based Representations of Error and Coverage [S1, unofficial].

## Sources
[S1] PRIMU: Uncertainty Estimation for Novel Views in Gaussian Splatting from Primitive-Based Representations of Error and Coverage, https://arxiv.org/abs/2508.02443v2, fetched 2026-10-26 (unofficial)
