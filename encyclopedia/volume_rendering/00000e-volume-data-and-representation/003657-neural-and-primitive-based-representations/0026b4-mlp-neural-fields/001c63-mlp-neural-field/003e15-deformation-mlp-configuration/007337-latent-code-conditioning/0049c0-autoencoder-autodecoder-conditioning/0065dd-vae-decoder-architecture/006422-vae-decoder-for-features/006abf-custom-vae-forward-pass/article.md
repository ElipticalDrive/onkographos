# Custom VAE Forward Pass

Also called: Modified VAE encoder and decoder with skip connections

## Overview
This method defines a modified forward pass for a Variational Autoencoder (VAE) encoder and decoder that stores intermediate down-block outputs and applies skip connections with learnable gamma scaling in the decoder [S1, unofficial]. It distinguishes itself from standard VAE implementations by explicitly managing intermediate encoder features and conditionally injecting latent embeddings only at specific decoder stages [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Encoder Input: A latent sample tensor [S1, unofficial].
- Encoder Output: The processed latent tensor and a list of intermediate feature maps stored in `self.current_down_blocks` [S1, unofficial].
- Decoder Input: The latent tensor, a list of incoming skip activations `self.incoming_skip_acts` matching encoder down-block outputs, and optional latent embeddings `latent_embeds` [S1, unofficial].
- Decoder Output: The reconstructed feature tensor [S1, unofficial].

**Data Structures:**
- `self.current_down_blocks`: List of tensors containing the output of each down-block in the encoder [S1, unofficial].
- `self.incoming_skip_acts`: List of tensors provided to the decoder, matching the encoder's down-block outputs [S1, unofficial].
- `self.skip_convs`: List of convolution layers, one for each up-block, used to process skip connections [S1, unofficial].
- `gamma`: Learnable scalar parameter (float) applied to scale skip connection features [S1, unofficial].
- `ignore_skip`: Boolean flag to disable skip connections in the decoder [S1, unofficial].

**Numbered Steps:**
1. **Encoder Forward Pass:**
   1. Pass the input sample through `conv_in` [S1, unofficial].
   2. Iterate through `down_blocks`. For each block, pass the feature map through the block and append the output to a temporary list `l_blocks` [S1, unofficial].
   3. Pass the final down-block output through `mid_block` [S1, unofficial].
   4. Apply `conv_norm_out`, `conv_act`, and `conv_out` [S1, unofficial].
   5. Store `l_blocks` into `self.current_down_blocks` for later retrieval by the decoder [S1, unofficial].
   6. Return the processed sample [S1, unofficial].
2. **Decoder Forward Pass:**
   1. Pass the input latent sample through `conv_in` [S1, unofficial].
   2. Pass the result through `mid_block`, injecting `latent_embeds` if provided [S1, unofficial].
   3. Cast the tensor to `upscale_dtype` [S1, unofficial].
   4. If `not self.ignore_skip`, iterate through `up_blocks`. For each index `idx`, apply skip connections via `skip_convs[idx](self.incoming_skip_acts[::-1][idx] * self.gamma)`, add the result to the sample, then pass through `up_block[idx]` [S1, unofficial].
   5. If `ignore_skip` is true, pass the feature map through each `up_block` sequentially without adding skip connections [S1, unofficial].
3. **Decoder Post-Processing:**
   1. If `latent_embeds is None`, apply `conv_norm_out(sample)`, else apply `conv_norm_out(sample, latent_embeds)` [S1, unofficial].
   2. Apply `conv_act` and `conv_out` [S1, unofficial].
   3. Return the sample [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn

class CustomVAEForwardPass:
    def __init__(self, gamma_init: float = 1.0, ignore_skip: bool = False):
        self.gamma = nn.Parameter(torch.tensor(gamma_init))
        self.ignore_skip = ignore_skip
        # Architecture attributes (conv_in, down_blocks, mid_block, conv_norm_out, 
        # conv_act, conv_out, upscale_dtype, skip_convs, up_blocks) are assumed 
        # to be provided by the parent model definition.

    def encoder_forward(self, sample: torch.Tensor) -> torch.Tensor:
        x = self.conv_in(sample)
        l_blocks = []
        for down_block in self.down_blocks:
            x = down_block(x)
            l_blocks.append(x)
        x = self.mid_block(x)
        x = self.conv_norm_out(x)
        x = self.conv_act(x)
        x = self.conv_out(x)
        self.current_down_blocks = l_blocks
        return x

    def decoder_forward(self, sample: torch.Tensor, incoming_skip_acts: list, latent_embeds: torch.Tensor = None) -> torch.Tensor:
        x = self.conv_in(sample)
        x = self.mid_block(x, latent_embeds)
        x = x.to(self.upscale_dtype)
        if not self.ignore_skip:
            reversed_skips = incoming_skip_acts[::-1]
            for idx, up_block in enumerate(self.up_blocks):
                skip_aligned = self.skip_convs[idx](reversed_skips[idx] * self.gamma)
                x = x + skip_aligned
                x = up_block(x)
        else:
            for up_block in self.up_blocks:
                x = up_block(x)
        if latent_embeds is not None:
            x = self.conv_norm_out(x, latent_embeds)
        else:
            x = self.conv_norm_out(x)
        x = self.conv_act(x)
        x = self.conv_out(x)
        return x
```

**Parameters:**
- `gamma`: Float, initialized to 1.0. It scales the magnitude of skip connection features [S1, unofficial].
- `ignore_skip`: Boolean. If True, skip connections are bypassed [S1, unofficial].
- `upscale_dtype`: Data type used for intermediate computations in the decoder [S1, unofficial].

**Edge Cases and Pitfalls:**
- Skip connections reverse the order of stored features using `[::-1]` to match decoder upsampling order [S1, unofficial].
- Latent embeddings are only passed to `mid_block` and `conv_norm_out` in the decoder, not to `up_blocks` [S1, unofficial].

## Operating characteristics
Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] nv-tlabs/Difix3D, https://github.com/nv-tlabs/Difix3D, fetched 2026-10-26 (unofficial)
