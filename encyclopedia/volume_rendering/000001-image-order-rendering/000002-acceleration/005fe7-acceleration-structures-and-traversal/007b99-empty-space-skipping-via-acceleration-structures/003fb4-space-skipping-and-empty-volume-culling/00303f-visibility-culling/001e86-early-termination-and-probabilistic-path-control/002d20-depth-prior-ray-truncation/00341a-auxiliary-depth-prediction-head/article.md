# Auxiliary Depth Prediction Head

Also called: Depth-guided point sampling, Pseudo-depth Guided Sampling

## Overview
The Auxiliary Depth Prediction Head trains a convolutional network to predict depth maps and confidence scores jointly with radiance field reconstruction, using these predictions to supervise rendered depth, narrow sampling ranges, and guide point sampling [S1, unofficial]. It differs from methods relying on third-party depth sources (e.g., COLMAP) by learning compact geometry end-to-end without external priors [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Encoding volume $V^l$ at scale level $l$ [S1, unofficial].
*   **Output:** Predicted depth map $D^l$ and confidence map $U^l$ [S1, unofficial].

**Data Structures:**
*   $V^l$: Encoding volume tensor [S1, unofficial].
*   $D^l$: Depth map tensor [S1, unofficial].
*   $U^l$: Confidence map tensor [S1, unofficial].
*   $F_{depth}$: Convolutional layer acting as the depth prediction head [S1, unofficial].

**Parameters:**
*   Number of levels: 3 [S1, unofficial].
*   Number of encoding points $N^A_l$: $[48, 32, 8]$ for levels $l=1, 2, 3$ respectively [S1, unofficial].
*   Reduction factor $\alpha_l$: $[1/6, 1/4, 1/2]$ for levels $l=1, 2, 3$ respectively [S1, unofficial].
*   Depth range reduction factor $\beta_l$: $[1/6, 1/16]$; the source provides two values for three levels [S1, unofficial].

**Steps:**
1.  **Depth Prediction:** Append $F_{depth}$ after each scale encoding volume $V^l$ to predict $D^l$ and $U^l$:
    $$D^l, U^l = F_{depth}(V^l) \quad (10)$$
    The head compresses source feature similarity, yielding higher accuracy than regression approaches in textured regions [S1, unofficial].
2.  **Supervision:** Use $D^l$ to supervise the pixel depth calculated by volume rendering [S1, unofficial].
3.  **Narrowing Depth Range:** Reduce the sampling depth range for level $l+1$ to $R_l \times \beta_l$, centered on the predicted depth value $D^l$, where $\beta_l < 1$ [S1, unofficial].
4.  **Guiding Point Sampling:** Use $D^l$ to guide point sampling for radiance field reconstruction [S1, unofficial].
5.  **Training:** Train the auxiliary depth prediction head in an unsupervised manner using the standard loss function for unsupervised Multi-View Stereo (MVS) tasks [S1, unofficial]. This improves predicted depth accuracy, which better supervises rendered depth and guides sampling [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def conv2d(x, w, b=None):
    # Standard 2D convolution operation
    # x: (B, C_in, H, W), w: (C_out, C_in, kH, kW)
    # Returns y: (B, C_out, H_out, W_out)
    # (Follows standard convolution rules with padding and stride)
    pass

def depth_prediction_head(encoding_volume, conv_weights, conv_bias):
    # Step 1: Predict depth map D and confidence U from encoding volume V
    out = conv2d(encoding_volume, conv_weights, conv_bias)
    depth_map = out[:, 0:1, :, :]
    confidence = out[:, 1:2, :, :]
    return depth_map, confidence

def narrow_depth_range(current_range, beta_factor, predicted_depth):
    # Step 3: Narrow depth range for next level: R_{l+1} = R_l * beta_l centered on D^l
    new_width = current_range * beta_factor
    new_near = predicted_depth - new_width / 2.0
    new_far = predicted_depth + new_width / 2.0
    return new_near, new_far
```

**Edge Cases and Pitfalls:**
*   **Unspecified Parameter:** The source provides two values for $\beta_l$ ($[1/6, 1/16]$) for three levels, leaving the third value unspecified [S1, unofficial].
*   **Occlusion/Lighting:** Geometric information in point volume features may be inaccurate due to occlusion or lighting, necessitating depth-guided neighbor feature fusion (not detailed in this article) [S1, unofficial].

## Subtopics

### [Depth Prediction for Early Stopping (DPES)](15069-depth-prediction-for-early-stopping-dpes.md)
Predicts early stopping positions for tiles in streaming 3D Gaussian Splatting using truncated depth from reference frames, pruning Gaussian sorting.

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, unofficial].
*   **Performance:** Experiments demonstrate superior performance in novel view synthesis and dense geometry modeling without per-scene optimization [S1, unofficial].
*   **Strengths:** Learns more compact geometry compared to counterparts using third-party depth [S1, unofficial].
*   **Limitations:** Geometric accuracy may suffer in regions with occlusion or poor lighting without additional feature fusion [S1, unofficial].

## Background
The method was proposed by Jingliang Li, Qiang Zhou, Chaohui Yu, Zhengda Lu, Jun Xiao, Zhibin Wang, and Fan Wang in 2023 in the paper "Improved Neural Radiance Fields Using Pseudo-depth and Fusion" [S1, unofficial]. It is inspired by CasMVSNet [S1, unofficial] and aims to address the lack of depth guidance in methods like MVSNeRF, which sample points uniformly across the entire depth range [S1, unofficial].

## Sources
[S1] Improved Neural Radiance Fields Using Pseudo-depth and Fusion, https://core.ac.uk/download/577699041.pdf, fetched 2026-10-30 (unofficial)
