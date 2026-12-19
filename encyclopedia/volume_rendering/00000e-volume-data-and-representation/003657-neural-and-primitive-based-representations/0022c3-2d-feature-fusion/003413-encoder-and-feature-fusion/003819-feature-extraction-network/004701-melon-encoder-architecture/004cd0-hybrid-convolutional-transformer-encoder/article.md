# Hybrid Convolutional-Transformer Encoder

Also called: Encoder for F, F encoder

## Overview
The Hybrid Convolutional-Transformer Encoder processes low-resolution features $F_{low}$ derived from a DeepLabV3 decoder to produce low-resolution canonical features $F$ [S1]. It distinguishes itself from sibling encoders by integrating SegFormer’s patch embedding and self-attention mechanisms with DeepLabV3’s multi-scale feature extraction, specifically designed to feed the Final Triplane Encoder [S1].

## How it works
**Inputs and Outputs:**
- Input: $F_{low}$, the feature map output from the DeepLabV3 decoder (specifically the layer preceding bilinear upsampling and the segmentation head) [S1].
- Output: $F$, the low-resolution canonical features [S1].

**Data Structures:**
- $F_{low}$: Feature map from DeepLabV3.
- $F$: Output canonical feature map.

**Steps:**
1. **Patch Embedding:** Apply `OverLapPatchEmbed` to $F_{low}$ using a patch size of 3 [S1]. This performs patchwise embedding as defined in SegFormer [S1].
2. **Transformer Processing:** Process the embedded features through a `TransformerBlock` [S1]. The block is configured without dropout, includes key-query-value bias (`kqv_bias`), and applies layer normalization [S1].
3. **Feature Module:** Feed the processed features into the module described in Fig. A10 of the source [S1]. The sources do not provide the internal architecture of this module [G].
4. **Final Convolution:** Pass the output of the module through additional convolutional layers to produce the final canonical features $F$ [S1]. Note that the output of the module in Step 3 is not technically $F$, but $F$ after further processing [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def hybrid_convolutional_transformer_encoder(F_low):
    # Step 1: Patch Embedding with patch_size=3
    # OverLapPatchEmbed from SegFormer: standard patch embedding with stride=3, kernel=3
    x = F_low.unfold(2, 3, 3).unfold(3, 3, 3).flatten(-2, -1).transpose(-2, -1) # Standard patch embedding [G]
    
    # Step 2: Transformer Block
    # TransformerBlock from SegFormer: no dropout, kqv_bias=True, with LayerNorm
    x = layer_norm(x) + self_attention(x, kqv_bias=True) + mlp(x) # Standard transformer block [G]
    
    # Step 3: Feature Module (Fig. A10)
    # The sources do not provide the internal architecture of Fig. A10 [G]
    intermediate_F = x  # Architecture not specified in sources [G]
    
    # Step 4: Additional Convolutional Layers
    # The output of the module is not technically F, but F after additional convs [S1]
    F = conv2d(intermediate_F) # Standard convolutional layers [G]
    
    return F
```

**Edge Cases and Pitfalls:**
- The input $F_{low}$ must be the specific layer from DeepLabV3 before upsampling [S1].
- The `TransformerBlock` must strictly omit dropout and include `kqv_bias` as specified [S1].

## Subtopics

### [Final Triplane Encoder](13328-final-triplane-encoder.md)
The Final Triplane Encoder completes the encoding stage by fusing low-resolution canonical features with high-resolution features to produce a 3D triplane representation. It builds on [Hybrid Convolutional-Transformer Encoder](13320-hybrid-convolutional-transformer-encoder.md) by taking its output $F$ and combining it with high-resolution features $F_{high}$ before decoding into the final triplane $T$. Unlike the X-triplane Decoder which explicitly lifts 2D features to 3D tokens via cross-attention, this method uses a hybrid convolutional-transformer architecture to decode the concatenated 2D feature maps directly into the triplane structure.

## Operating characteristics
Not given in the sources.

## Background
The encoder is part of the MELON architecture for single-image portrait view synthesis [S1]. It utilizes components from SegFormer [S1] and DeepLabV3 [S1].

## Sources
[S1] Real-Time Radiance Fields for Single-Image Portrait View Synthesis, https://doi.org/10.1145/3592460, fetched 2026-10-27
