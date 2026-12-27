# Multiscale and Progressive Feature Decoding

Also called: Multiscale UNet-like Decoder, Progressive Feature Refinement Decoder

## Overview
Multiscale and Progressive Feature Decoding is a multi-input, multi-output UNet-like decoder architecture that gradually refines input features and transforms them into target view images at multiple scales [S1]. It sets itself apart from its sibling [Convolutional Decoder with Ray-Patch Querying](20029-convolutional-decoder-with-ray-patch-querying.md) by explicitly employing a recurrent two-loop refinement strategy and fusing downsampled input variants with low-resolution UNet layers to restore missing details caused by sparse point distribution [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** The concatenated feature volume $F_{gs}$ and intensity volume $I_{gs}$ associated with a provided camera viewpoint [S1].
*   **Outputs:** Final full-resolution image prediction $I^{l=2}$, along with intermediate multiscale predictions $I^l, I_a^l, I_b^l$ used for optimization [S1].

**Data Structures:**
*   **Feature Maps:** $\mathcal{F}$ (full resolution), $\mathcal{F}_a$ (downsampled by $r_a$), $\mathcal{F}_b$ (downsampled by $r_b$) [S1].
*   **Predictions:** $I^l, I_a^l, I_b^l$ corresponding to the feature maps at loop $l$ [S1].

**Parameters:**
*   $r_a, r_b$: Downsampling rates for the two auxiliary input branches (not given in the sources) [S1].
*   $\theta$: Parameters of the multiscale decoder $\mathcal{D}_\theta$ [S1].
*   $\eta$: Parameters of the prediction head $\mathcal{H}_\eta$ [S1].
*   $l$: Loop index, taking values 1 and 2 [S1].

**Algorithm Steps:**
1.  **Input Preparation:** Concatenate the feature volume $F_{gs}$ and intensity volume $I_{gs}$ to form the primary input $(F_{gs} \oplus I_{gs})$ [S1].
2.  **Multiscale Downsampling:** Downsample the concatenated input twice using rates $r_a$ and $r_b$ to produce $(F_{gs} \oplus I_{gs})_{\downarrow r_a}$ and $(F_{gs} \oplus I_{gs})_{\downarrow r_b}$ [S1].
3.  **Feature Extraction:** Pass the three input variants (full, $r_a$-downsampled, $r_b$-downsampled) into the multiscale decoder $\mathcal{D}_\theta$, which fuses them with the next two low-resolution layers of the UNet via interlaced connections [S1]. This produces feature outputs $\mathcal{F}, \mathcal{F}_a, \mathcal{F}_b$ according to:
    $$ \mathcal{F}, \mathcal{F}_a, \mathcal{F}_b = \mathcal{D}_\theta((F_{gs} \oplus I_{gs}), (F_{gs} \oplus I_{gs})_{\downarrow r_a}, (F_{gs} \oplus I_{gs})_{\downarrow r_b}) \quad (8) $$
    where $\oplus$ denotes concatenation and $\downarrow r$ denotes downsampling [S1].
4.  **First Loop Prediction:** Apply the prediction head $\mathcal{H}_\eta$ to each feature map to generate initial multiscale predictions for loop $l=1$:
    $$ I^1, I_a^1, I_b^1 = \mathcal{H}_\eta(\mathcal{F}), \mathcal{H}_\eta(\mathcal{F}_a), \mathcal{H}_\eta(\mathcal{F}_b) $$
    The prediction head $\mathcal{H}_\eta$ consists of two convolutional layers followed by a ReLU activation [S1].
5.  **Second Loop Refinement:** Recurrently run the decoder and head to refine features and images [S1]. Concatenate the features from the first loop with their corresponding predictions from the first loop, then pass them through the decoder and head sequentially ($\mathcal{H}_\eta \star \mathcal{D}_\theta$):
    $$ I^{2}, I_a^{2}, I_b^{2} = \mathcal{H}_\eta \star \mathcal{D}_\theta((\mathcal{F} \oplus I^{1}), (\mathcal{F}_a \oplus I_a^{1}), (\mathcal{F}_b \oplus I_b^{1})) \quad (9) $$
    where $\star$ denotes sequential execution [S1].
6.  **Final Output:** The full resolution result of the second loop, $I^{l=2}$, is regarded as the final prediction [S1].
7.  **Optimization:** All predictions ($I^1, I_a^1, I_b^1$ and $I^2, I_a^2, I_b^2$) are leveraged to optimize the full models during training [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def concatenate_channels(*tensors):
    """Concatenates tensors along the channel dimension."""
    # Standard operation: stacks tensors along the last dimension
    return sum(tensors)  # Conceptual representation of channel-wise concatenation

def downsample_grid(tensor, rate):
    """Spatially downsamples a 2D grid by an integer factor."""
    # Conceptual representation: reduces spatial dimensions by taking every `rate`-th element
    return tensor[::rate, ::rate]

def multiscale_progressive_decode(F_gs, I_gs, D_theta, H_eta, r_a, r_b):
    """
    Multiscale and Progressive Feature Decoding.
    
    Args:
        F_gs: Feature volume tensor.
        I_gs: Intensity volume tensor.
        D_theta: Multiscale decoder network.
        H_eta: Prediction head (2 conv layers + ReLU).
        r_a: First downsampling rate.
        r_b: Second downsampling rate.
        
    Returns:
        final_prediction: Full resolution image from second loop.
        all_predictions: List of all scale predictions for loss computation.
    """
    # Step 1: Concatenate inputs
    input_full = concatenate_channels(F_gs, I_gs)
    
    # Step 2: Downsample inputs
    input_a = downsample_grid(input_full, rate=r_a)
    input_b = downsample_grid(input_full, rate=r_b)
    
    # Step 3: Extract multiscale features
    F, F_a, F_b = D_theta(input_full, input_a, input_b)
    
    # Step 4: First loop prediction
    I_1, I_a_1, I_b_1 = H_eta(F), H_eta(F_a), H_eta(F_b)
    
    # Step 5: Second loop refinement
    input_refined_full = concatenate_channels(F, I_1)
    input_refined_a = concatenate_channels(F_a, I_a_1)
    input_refined_b = concatenate_channels(F_b, I_b_1)
    
    # Sequentially apply decoder then head
    F_refined, F_a_refined, F_b_refined = D_theta(input_refined_full, input_refined_a, input_refined_b)
    I_2, I_a_2, I_b_2 = H_eta(F_refined), H_eta(F_a_refined), H_eta(F_b_refined)
    
    # Step 6: Final prediction
    final_prediction = I_2
    
    # Step 7: Collect all predictions for optimization
    all_predictions = [I_1, I_a_1, I_b_1, I_2, I_a_2, I_b_2]
    
    return final_prediction, all_predictions
```

**Edge Cases and Pitfalls:**
*   **Sparse Point Distribution:** The method is specifically designed to handle missing details due to sparse point distribution [S1].
*   **Downsampling Rates:** The specific values for $r_a$ and $r_b$ are not given in the sources [S1].
*   **Precision and Boundaries:** Standard UNet boundary handling and floating-point precision considerations apply [G].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. [S1]
*   **Memory Complexity:** Not given in the sources. [S1]
*   **Strengths:** Restores missing details due to sparse point distribution through recurrent refinement [S1].
*   **Limitations:** Not given in the sources. [S1]
*   **When to use:** Not given in the sources. [S1]
*   **When not to use:** Not given in the sources. [S1]

## Background
The method originates from the PFGS (High Fidelity Point Cloud Rendering via Feature Splatting) paper [S1]. It was developed to integrate 3D-aware features into multiscale and progressive decoding using 3D Gaussian Splatting [S1]. The authors observed that recurrent refinement positively influences the restoration of missing details [S1].

## Sources
[S1] PFGS: High Fidelity Point Cloud Rendering via Feature Splatting, https://doi.org/10.1007/978-3-031-73010-8_12, fetched 2026-10-26
