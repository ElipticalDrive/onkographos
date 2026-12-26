# Reduced-MS / RDO-Gaussian

Also called: RDO-Gaussian, Reduced-MS

## Overview
Reduced-MS / RDO-Gaussian is a compression method that applies rate–distortion optimization at compression time to select optimal quantization configurations for 3D Gaussian parameters [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** 3D Gaussian parameters (position, scale/rotation, spherical harmonic coefficients, opacity) [G].
*   **Output:** Compressed bitstream containing quantized parameters and entropy-coded indices [S1, unofficial].

**Data Structures:**
The method operates on the standard 3DGS parameter set [G]:
1.  **Position:** 3D vector [G].
2.  **Scale/Rotation:** 3D scale vector, 4D quaternion [G].
3.  **SH Coefficients:** $K$ bands of coefficients per color channel [G].
4.  **Opacity:** Scalar [G].

**Steps:**
1.  Quantize parameters using candidate bit-depths: positions to 16-bit half or per-block 12-bit residuals; SH DC to FP16, higher bands to INT8 with per-channel scale; scale/rotation to 8–16 bits; opacity to 8-bit raw logit [S1, unofficial].
2.  Evaluate the rate–distortion trade-off for each candidate configuration at compression time [S1, unofficial].
3.  Select the configuration that best balances bitrate and reconstruction quality [S1, unofficial].
4.  Entropy code the selected quantized parameters and configuration indices using Huffman, range coding, or zstd [S1, unofficial].

**Formulas:**
Not given in the sources.

**Parameters:**
*   Candidate bit-depths: 16-bit half or 12-bit residuals for position; FP16 for SH DC; INT8 for SH higher bands; 8–16 bits for scale/rotation; 8-bit raw logit for opacity [S1, unofficial].
*   Lagrange multiplier: Not given in the sources.

**Edge Cases:**
*   Precision loss from aggressive quantization is mitigated by adapting bit-depths per Gaussian [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def rdo_gaussian_compress(gaussians):
    """Compress 3D Gaussians using rate-distortion optimization at compression time [S1, unofficial]."""
    compressed_data = []
    # Candidate quantization configurations from evidence [S1, unofficial]
    configs = [
        {'pos': 'fp16', 'sh_dc': 'fp16', 'sh_high': 'int8', 'scale_rot': '8-16bit', 'opacity': '8bit_logit'},
        {'pos': '12bit_residual', 'sh_dc': 'fp16', 'sh_high': 'int8', 'scale_rot': '8-16bit', 'opacity': '8bit_logit'},
    ]
    for g in gaussians:
        best_config = None
        best_cost = float('inf')
        best_quantized = None
        for config in configs:
            # 1. Quantize parameters according to config [S1, unofficial]
            q_pos = quantize(g.pos, config['pos'])
            q_sh_dc = quantize(g.sh_dc, config['sh_dc'])
            q_sh_high = quantize(g.sh_high, config['sh_high'])
            q_sr = quantize(g.scale_rot, config['scale_rot'])
            q_op = quantize(g.opacity, config['opacity'])
            # 2. Estimate rate and distortion (specific metric not given in sources) [G]
            rate = sum(bit_depth(v) for v in [q_pos, q_sh_dc, q_sh_high, q_sr, q_op])
            distortion = (g.pos - q_pos)**2 + (g.sh_dc - q_sh_dc)**2 + (g.sh_high - q_sh_high)**2 + (g.scale_rot - q_sr)**2 + (g.opacity - q_op)**2
            cost = distortion + rate # Lagrangian form not specified in sources [G]
            # 3. Select configuration that best balances bitrate and quality [S1, unofficial]
            if cost < best_cost:
                best_cost = cost
                best_config = config
                best_quantized = (q_pos, q_sh_dc, q_sh_high, q_sr, q_op)
            # 4. Entropy code selected parameters and config index [S1, unofficial]
            compressed_data.append(best_quantized)
    return compressed_data

def quantize(value, fmt):
    # Standard quantization logic [G]
    if fmt == 'fp16': return float(value)
    if fmt == 'int8': return int(round(value * 127 / max(abs(value))))
    if fmt == '8bit_logit': return int(round(value * 255 / max(abs(value))))
    return value

def bit_depth(val):
    # Returns approximate bit count [G]
    return 8
```

## Subtopics

### [Optimal Layer-wise QP Offset Derivation](21038-optimal-layer-wise-qp-offset-derivation.md)
A method for optimizing bit allocation across RAHT layers in point cloud attribute compression by minimizing a Lagrangian cost function. It differs from Reduced-MS by focusing on hierarchical layer offsets rather than per-Gaussian quantization search.

## Operating characteristics
*   **Compression ratio:** 15x size reduction at <0.5 dB drop [S1, unofficial].
*   **Time complexity:** Not given in the sources.
*   **Memory complexity:** Not given in the sources.
*   **Strengths:** Not given in the sources.
*   **Limitations:** Not given in the sources.
*   **When to use:** Not given in the sources.

## Background
Part of the 3D Gaussian Splatting compression family, applying rate–distortion optimization at compression time [S1, unofficial].

## Sources
[S1] Gaussian Splatting — All Variants Cheat Sheet, https://www.chengjianglong.com/ml/3D-Gaussian_Splatting_SOTA_Updated.html, fetched 2026-10-27 (unofficial)
