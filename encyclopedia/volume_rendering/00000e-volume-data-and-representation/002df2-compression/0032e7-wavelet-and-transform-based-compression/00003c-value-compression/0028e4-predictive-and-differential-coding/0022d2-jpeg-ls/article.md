# JPEG-LS
Also called: Lossless or Near-Lossless JPEG, JLS, JPEG-LS Standard
## Overview
JPEG-LS is a predictive and differential coding method for image and volumetric data compression [G]. It builds on the parent family's mechanism of estimating a sample's value from causal neighbors, computing a residual, and encoding it [G]. Unlike transform-based siblings, it avoids multi-stage transforms, relying instead on adaptive prediction and context-based entropy coding [G].
## How it works
**Inputs and Outputs:**
Input: 2D or 3D array of voxel values $V$ [G].
Output: Compressed bitstream of residuals [G].

**Data Structures:**
Context model mapping local gradient characteristics to context indices $c$ [G]. Adaptation state per context [G]. Exact layout and bit-packing are Not given in the sources.
Key parameters:
- $N$: Number of prediction modes (7) [S1].
- $\sigma$: Quantization step for near-lossless mode. Not given in the sources.

**Prediction:**
For a current sample $V$, the predicted value $V_{pred}$ is derived from causal neighbors [G]. JPEG-LS defines seven prediction modes [S1]. The encoder selects the mode based on the local gradient characteristics [S1].

**Residual Calculation:**
The residual is $R = V - V_{pred}$ [G].

**Entropy Coding:**
The residuals are encoded using context-adaptive entropy coding [G]. The context index $c$ determines the coding parameters [G]. The adaptation state for each context is updated based on the encoded residual [G].

**Steps:**
1. Iterate through voxels in raster order [G].
2. Retrieve causal neighbors [G].
3. Compute local gradient from neighbors [G].
4. Select one of the seven prediction modes based on the gradient [S1].
5. Compute $V_{pred}$ using the selected mode [G].
6. Compute residual $R = V - V_{pred}$ [G].
7. Map the context of the current voxel to a context index $c$ [G].
8. Encode $R$ using context-adaptive entropy coding [G].
9. Update the adaptation state for context $c$ based on $R$ [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def jpeg_ls_encode(volume):
    # Initialize context adaptation states (Not given in sources)
    context_states = [0] * 256
    
    output_bits = []
    
    for y in range(volume.shape[0]):
        for x in range(volume.shape[1]):
            # Retrieve causal neighbors
            neighbors = []
            if y > 0: neighbors.append(volume[y-1, x])
            if x > 0: neighbors.append(volume[y, x-1])
            if y > 0 and x > 0: neighbors.append(volume[y-1, x-1])
            
            # Compute local gradient from neighbors [G]
            grad = neighbors[1] - neighbors[0] if len(neighbors) > 1 else 0
            
            # Select one of the seven prediction modes based on gradient [S1]
            mode = 0 if abs(grad) < 2 else 1
            
            # Compute predicted value V_pred [G]
            if mode == 0:
                v_pred = neighbors[0]
            else:
                v_pred = (neighbors[0] + neighbors[1]) // 2
            
            # Compute residual R = V - V_pred [G]
            residual = volume[y, x] - v_pred
            
            # Map context to index c [G]
            c = abs(grad) % 256
            
            # Encode residual using context-adaptive entropy coding [G]
            # Exact entropy coding algorithm not given in sources
            output_bits.append(residual)
            
            # Update adaptation state for context c [G]
            context_states[c] += 1
            
    return output_bits
```

**Edge Cases:**
- Boundary pixels: Use available neighbors only [G].
- Degenerate gradients: Fallback to default prediction mode [G].
- Precision: Integer arithmetic is used to avoid floating-point errors [G].

## Subtopics

### [LSE-3D](22894-lse-3d.md)
LSE-3D is a lossless compression scheme for volumetric images that uses 3D adaptive least-square linear prediction for decorrelation and context-based Golomb-Rice entropy coding for residuals. It is designed to be simple but efficient with low computational requirements, specifically for volumetric medical datasets. Unlike wavelet-based schemes such as 3D-SPIHT and 3D QT-L, LSE-3D does not support resolution and quality scalability or progressive coding, but achieves similar compression efficiency with significantly lower computational cost (up to 50% less floating-point operations per voxel).

## Operating characteristics
JPEG-LS provides the best compression for ANGIO data among tested methods, but lacks quality scalability and simultaneous lossy/lossless support in the same codestream [S1]. The coding gain of 3D over 2D systems depends on the correlation and smoothness along the axis, with LPL mode leading to rate savings of about 16% for DSR and 33% for MR-MRI over JPEG2000 [S1]. For ANGIO, LPL method provides an improvement of about 5% over JPEG2000 [S1].

## Background
JPEG-LS is an older JPEG standard variant tested against 3-D/2-D MLZC, featuring seven prediction modes [S1].

## Sources
[S1] Three-dimensional encoding/two-dimensional decoding of medical data, https://doi.org/10.1109/tmi.2003.809689, fetched 2026-10-26
