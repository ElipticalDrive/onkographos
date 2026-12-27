# EntropyGS

Also called: EntropyGS-L, EntropyGS-M, EntropyGS-S

## Overview
EntropyGS is a learning-free, factorized entropy coding method for compressing pre-generated 3D Gaussian Splatting (3DGS) models [S1]. It achieves approximately 30× rate reduction while maintaining rendering quality comparable to the original uncompressed model, with encoding and decoding times under 5 seconds for standard scenes [S1]. Unlike joint optimization methods that require offline updating of Gaussian primitives, EntropyGS operates as an independent plug-in module on static Gaussian sets, exploiting specific statistical distributions (Laplace for SHAC, Gaussian Mixtures for rotation/scaling/opacity) to enable adaptive quantization and efficient arithmetic coding [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A pre-generated 3DGS model consisting of $N_o$ Gaussian primitives [S1]. Each primitive contains geometry (position), rotation (quaternion), scaling (vector), opacity (scalar), and spherical harmonic coefficients (SHDC for first-order, SHAC for higher-order) [S1].
*   **Output:** A compressed bitstream [S1].

**Data Structures:**
The Gaussian attributes are partitioned into six distinct groups for independent processing [S1]:
1.  Geometry (Position: $x, y, z$)
2.  Rotation (Quaternion: $w, x, y, z$)
3.  Scaling (Vector: $x, y, z$)
4.  Opacity (Scalar)
5.  SHDC (First-order SH coefficients)
6.  SHAC (Higher-order SH coefficients)

**Numbered Steps:**
1.  **Preparation (Optional):** Prune Gaussians based on importance threshold $\theta_1$ and geometry threshold $\theta_2$ [S1]. The remaining count is $N_p = N_o \times (1 - \theta_1\%) \times (1 - \theta_2\%)^3$ [S1]. Rectify SHAC values using Laplace distribution characteristics to scale down their range, then optimize to restore rendering quality [S1].
2.  **Distribution Estimation:** Estimate statistical parameters for each attribute group [S1]. Model SHAC using a Laplace distribution with parameters $\mu = \text{median}(x)$ and $b = \frac{1}{N} \sum_{i=1}^{N} |x_i - \mu|$ estimated via MLE [S1]. Model rotation, scaling, and opacity using Gaussian Mixture Models (GMM) with up to 4 components, estimated via the EM algorithm [S1]. Geometry and SHDC skip distribution fitting [S1].
3.  **Adaptive Quantization:** Quantize each channel within each attribute group independently based on sensitivity and assigned quantization depth $Q$ ($L=2^Q$ levels) [S1]. Apply simple min-max uniform quantization: $q(x) = \text{round}\left( \frac{(x - v_{\min}) \cdot (L - 1)}{v_{\max} - v_{\min}} \right)$ for all attributes except SHAC [S1]. For SHAC, apply min-max uniform quantization using the specific SHAC quantization depth, leveraging prior Laplace rectification to minimize error [S1].
4.  **PMF Calculation:** Calculate the probability for each quantization interval to form the PMF [S1]. For GMM-modeled attributes, derive PMF from mixture model probabilities evaluated at quantization intervals [S1]. For SHAC, derive PMF from Laplace distribution parameters [S1]. Geometry and SHDC bypass PMF calculation [S1].
5.  **Entropy Coding:** Encode geometry and SHDC as a color point cloud using the G-PCC codec from the MPEG PCC standard in lossless mode [S1]. Use an Arithmetic Coding algorithm on the calculated PMFs to achieve lossless compression of the remaining quantized indices [S1].

**Parameters:**
*   $\theta_1$: Importance pruning threshold (percentage) [S1].
*   $\theta_2$: Geometry pruning threshold (percentage) [S1].
*   $Q$: Quantization depth, determining the number of levels $L = 2^Q$ [S1].
    *   Geometry: $Q \in [15, 17]$ [S1].
    *   Rotation/Scaling/Opacity/SHDC: $Q \in [7, 8]$ [S1].
    *   SHAC: $Q \in [2, 5]$ [S1].
*   Three coding configurations are defined by their quantization depths [S1]:
    *   **EntropyGS-L (Large):** Geometry 17, Others 8, SHAC 4–5 [S1].
    *   **EntropyGS-M (Medium):** Geometry 16, Others 8, SHAC 3–4 [S1].
    *   **EntropyGS-S (Small):** Geometry 15–16, Others 7–8, SHAC 2–4 [S1].
*   Scenes are categorized into "indoor" and "outdoor" groups for hyperparameter consistency [S1].

**Edge Cases and Pitfalls:**
*   Minor correlations may be introduced during Gaussian creation, but are assumed negligible and ignored in the factorized design [S1].
*   Correlation from color space is carried over between corresponding spherical harmonic coefficients, but is not utilized in the current method [S1].
*   Correlation between Gaussian attributes is stronger for close primitives, but incorporating it requires KNN and breaks the factorized design, so it is excluded [S1].
*   Precision boundaries are handled by clamping quantization values to $[0, L-1]$ and handling $v_{\max} = v_{\min}$ cases to avoid division by zero [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def entropygs_encode(gaussians, config='M'):
    # 1. Preparation (Optional)
    # gaussians = importance_pruning(gaussians, theta1) [S1]
    # gaussians = geometry_pruning(gaussians, theta2) [S1]
    # gaussians = post_pruning_optimization(gaussians) [S1]
    
    # 2. Distribution Estimation
    sh_ac_params = estimate_laplace_params(gaussians['sh_ac'])
    rot_params = estimate_gmm_params(gaussians['rotation'])
    scale_params = estimate_gmm_params(gaussians['scaling'])
    opac_params = estimate_gmm_params(gaussians['opacity'])
    
    # 3. Adaptive Quantization
    q_depths = get_quantization_depths(config)
    q_rotation = min_max_quantize(gaussians['rotation'], q_depths['rotation'])
    q_scaling = min_max_quantize(gaussians['scaling'], q_depths['scaling'])
    q_opacity = min_max_quantize(gaussians['opacity'], q_depths['opacity'])
    q_sh_dc = min_max_quantize(gaussians['sh_dc'], q_depths['sh_dc'])
    q_sh_ac = min_max_quantize(gaussians['sh_ac'], q_depths['sh_ac'])
    
    # 4. PMF Calculation and Entropy Coding
    # Geometry and SHDC use G-PCC
    bitstream_gpc = encode_gpc(gaussians['position'], q_sh_dc)
    
    # Others use Arithmetic Coding on PMF
    bitstream_rot = arithmetic_encode(q_rotation, rot_params, q_depths['rotation'])
    bitstream_scale = arithmetic_encode(q_scaling, scale_params, q_depths['scaling'])
    bitstream_opac = arithmetic_encode(q_opacity, opac_params, q_depths['opacity'])
    bitstream_shac = arithmetic_encode(q_sh_ac, sh_ac_params, q_depths['sh_ac'])
    
    return bitstream_gpc + bitstream_rot + bitstream_scale + bitstream_opac + bitstream_shac

def get_quantization_depths(config):
    depths = {
        'L': {'geometry': 17, 'others': 8, 'shac': 4},
        'M': {'geometry': 16, 'others': 8, 'shac': 3},
        'S': {'geometry': 15, 'others': 7, 'shac': 2}
    }
    return {
        'rotation': depths[config]['others'],
        'scaling': depths[config]['others'],
        'opacity': depths[config]['others'],
        'sh_dc': depths[config]['others'],
        'sh_ac': depths[config]['shac']
    }

def estimate_laplace_params(data):
    mu = np.median(data)
    b = np.mean(np.abs(data - mu))
    return {'type': 'laplace', 'mu': mu, 'b': b}

def estimate_gmm_params(data):
    # EM algorithm to estimate GMM parameters with up to 4 components [G]
    return {'type': 'gmm', 'weights': np.ones(4)/4, 'means': np.zeros(4), 'vars': np.ones(4)}

def min_max_quantize(data, q_depth):
    L = 2 ** q_depth
    v_min, v_max = np.min(data), np.max(data)
    if v_max == v_min:
        return np.zeros_like(data, dtype=int)
    return np.round((data - v_min) * (L - 1) / (v_max - v_min)).astype(int)

def calculate_pmf(quantized_data, dist_params, q_depth):
    L = 2 ** q_depth
    pmf = np.zeros(L)
    if dist_params['type'] == 'laplace':
        mu, b = dist_params['mu'], dist_params['b']
        for i in range(L):
            center = (i + 0.5) / (L - 1)
            pmf[i] = np.exp(-np.abs(center - mu) / b)
    elif dist_params['type'] == 'gmm':
        for i in range(L):
            center = (i + 0.5) / (L - 1)
            pmf[i] = sum(w * np.exp(-0.5 * ((center - m)**2) / v) 
                         for w, m, v in zip(dist_params['weights'], dist_params['means'], dist_params['vars']))
    pmf /= pmf.sum()
    return pmf

def arithmetic_encode(quantized_data, dist_params, q_depth):
    # Calculate PMF for each quantization interval based on distribution params [G]
    # Use arithmetic coder to compress indices [G]
    return b''

def encode_gpc(position, sh_dc):
    # Encode as color point cloud using G-PCC standard [G]
    return b''
```

**Subtopics:**
*   **EntropyGS-L:** Large bitstream configuration [S1]. Sets itself apart by using the highest quantization depths across all attributes [S1]. Choose when maximum quality retention is required and storage bandwidth is not constrained [S1]. See [EntropyGS-L](entropygs-l.md).
*   **EntropyGS-M:** Medium bitstream configuration [S1]. Sets itself apart by balancing compression ratio and rendering fidelity [S1]. Choose for general-purpose deployment where a 30× reduction is acceptable [S1]. See [EntropyGS-M](entropygs-m.md).
*   **EntropyGS-S:** Small bitstream configuration [S1]. Sets itself apart by applying the coarsest quantization depths to minimize file size [S1]. Choose when strict storage limits override minor quality degradation [S1]. See [EntropyGS-S](entropygs-s.md).

## Operating characteristics
*   **Time and Memory Complexity:** Low-complexity, learning-free design with minimal computational overhead compared to trainable baselines [S1]. Encoding and decoding times are under 5 seconds for scenes like 'Room' from Mip-NeRF 360 [S1].
*   **Measured Performance:** CPU encoding averages 16.4s, CPU decoding 13.8s, GPU encoding 3.6s, GPU decoding 0.2s on Mip-NeRF 360 [S1]. Ablation on Mip-NeRF 360 shows size reduction from 760.1 MB to 26.9 MB (approx. 28×) with negligible PSNR loss (27.28 to 27.24) [S1].
*   **Scaling:** Rate control is achieved by adjusting quantization depths per attribute group without retraining [S1]. Scenes are processed uniformly within indoor/outdoor categories [S1].
*   **Strengths:** Fast encoding/decoding; independent plug-in module; no offline updating of Gaussians required; flexible rate control via quantization depth adjustment; no neural networks or codebooks are trained [S1].
*   **Limitations:** Assumes weak correlation between attributes (factorized design); does not utilize inter-correlation between close primitives (would require KNN); minor correlation from color space in SH coefficients is ignored [S1].
*   **When to use:** When fast, offline compression of static 3DGS models is needed without retraining or complex neural network inference [S1].
*   **When not to use:** When offline updating of Gaussians is feasible and maximum compression is prioritized over speed/simplicity (e.g., HAC) [S1].

## Background
EntropyGS is described in [S1]. It addresses the high memory footprint of 3D Gaussian Splatting, where SHAC attributes alone consume 76.3% of the memory [S1]. The method is distinct from joint optimization approaches (like HAC) that update Gaussians during compression; instead, it focuses on efficient coding of pre-generated primitives [S1]. It leverages the finding that SHAC coefficients follow a Laplace distribution and other attributes follow Gaussian Mixtures [S1]. It is applied to pre-generated 3DGS models from the official 3DGS repository and evaluated on Mip-NeRF 360 and Tank & Temples datasets [S1].

## Sources
[S1] EntropyGS: An Efficient Entropy Coding on 3D Gaussian Splatting, https://doi.org/10.1109/icassp55912.2026.11462744, fetched 2026-10-30
