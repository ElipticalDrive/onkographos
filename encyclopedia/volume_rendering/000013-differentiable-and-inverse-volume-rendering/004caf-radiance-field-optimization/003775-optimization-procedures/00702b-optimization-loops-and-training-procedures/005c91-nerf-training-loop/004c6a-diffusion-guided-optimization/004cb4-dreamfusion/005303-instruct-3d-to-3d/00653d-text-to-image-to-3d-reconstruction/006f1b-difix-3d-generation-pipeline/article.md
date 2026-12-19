# Difix 3D Generation Pipeline

Also called: Difix

## Overview
The Difix 3D Generation Pipeline is a 3D-aware image generation and editing method that processes multi-view or single-view inputs using a modified Variational Autoencoder (VAE) with skip connections and Low-Rank Adaptation (LoRA), combined with a 1-step UNet denoiser [S1, unofficial]. It differs from standard iterative diffusion pipelines by operating at a fixed diffusion timestep to enable single-step generation, and by explicitly rearranging multi-view tensors to maintain cross-view consistency [S1, unofficial]. It builds on [Text-to-Image-to-3D Reconstruction](19327-text-to-image-to-3d-reconstruction.md) by replacing the iterative reconstruction step with a direct diffusion-guided generation pass [S1, unofficial].

## How it works
**Inputs and Outputs**
- **Inputs**: A text prompt (string), an input tensor $x$ of shape $(b, v, c, h, w)$ where $b$ is batch size, $v$ is number of views, $c$ is channels, $h$ is height, and $w$ is width [S1, unofficial]. Optional `prompt_tokens` can be provided directly instead of a text prompt [S1, unofficial].
- **Outputs**: A denoised output tensor of shape $(b, v, c, h, w)$ with values clamped to $[-1, 1]$ [S1, unofficial].

**Data Structures**
- **VAE**: A modified VAE with LoRA adapters [S1, unofficial]. The decoder includes specific skip connections: `skip_conv_1` (512→512), `skip_conv_2` (256→512), `skip_conv_3` (128→512), and `skip_conv_4` (128→256) [S1, unofficial]. These are 1×1 convolutions with `bias=False`, initialized to $10^{-5}$ [S1, unofficial].
- **UNet**: A 1-step denoiser [S1, unofficial]. If `mv_unet` is True, a multi-view variant is used [S1, unofficial].
- **Scheduler**: A diffusion scheduler configured for single-step sampling [S1, unofficial].

**Parameters**
- `lora_rank_vae`: Rank for VAE LoRA adapter. Default: 4 [S1, unofficial].
- `mv_unet`: Boolean flag to use multi-view UNet variant. Default: False [S1, unofficial].
- `timestep`: Fixed diffusion timestep for 1-step generation. Default: 999 [S1, unofficial].
- `scaling_factor`: Scaling factor for VAE latent space. Not given in the sources [S1, unofficial].

**Steps**
1. **Text Encoding**: Encode the text prompt using a tokenizer and `CLIPTextModel` to obtain `caption_enc` [S1, unofficial]. If `prompt_tokens` are provided, use them directly instead [S1, unofficial].
2. **Input Rearrangement**: Rearrange the input tensor $x$ from shape $(b, v, c, h, w)$ to $(b \cdot v, c, h, w)$ [S1, unofficial].
3. **VAE Encoding**: Encode the rearranged input through the VAE encoder: $z = \text{vae.encode}(x_{\text{flat}}).\text{latent\_dist}.\text{sample}() \times \text{scaling\_factor}$ [S1, unofficial].
4. **Caption Repetition**: Repeat `caption_enc` across the view dimension to match the batch size of the latents: $\text{caption\_enc}_{\text{repeated}} = \text{repeat}(\text{caption\_enc}, 'b \ n \ c \rightarrow (b \ v) \ n \ c', v=\text{num\_views})$ [S1, unofficial].
5. **UNet Denoising**: Pass the latent $z$ and repeated caption to the UNet at the fixed timestep: $\text{model\_pred} = \text{unet}(z, \text{timesteps}, \text{encoder\_hidden\_states}=\text{caption\_enc}_{\text{repeated}}).\text{sample}$ [S1, unofficial].
6. **Scheduler Step**: Step the scheduler to obtain the denoised latent: $z_{\text{denoised}} = \text{sched.step}(\text{model\_pred}, \text{timesteps}, z, \text{return\_dict}=\text{True}).\text{prev\_sample}$ [S1, unofficial].
7. **Skip Connection Handling**: Pass the encoder's `current_down_blocks` to the decoder's `incoming_skip_acts` to enable skip connections [S1, unofficial].
8. **VAE Decoding**: Decode the denoised latent: $\text{output\_image}_{\text{flat}} = (\text{vae.decode}(z_{\text{denoised}} / \text{scaling\_factor}).\text{sample}).\text{clamp}(-1, 1)$ [S1, unofficial].
9. **Output Rearrangement**: Rearrange the output back to shape $(b, v, c, h, w)$ and return [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def difix_forward(x, text_prompt, prompt_tokens=None, scaling_factor=None, timestep=999):
    b, v, c, h, w = x.shape
    
    # 1. Text Encoding
    if prompt_tokens is not None:
        caption_enc = prompt_tokens
    else:
        caption_enc = encode_text_with_clip(text_prompt)  # [G]
        
    # 2. Rearrange input: (b, v, c, h, w) -> (b*v, c, h, w)
    x_flat = x.reshape(b * v, c, h, w)
    
    # 3. VAE Encoding
    z = vae.encode(x_flat).latent_dist.sample() * scaling_factor
    
    # 4. Repeat caption across views
    # [G] Repeat tensor along batch dimension: (b, n, c) -> (b*v, n, c)
    caption_enc_repeated = caption_enc.repeat(v, 1, 1)
    
    # 5. UNet Denoising at fixed timestep
    timesteps = [timestep]
    model_pred = unet(z, timesteps, encoder_hidden_states=caption_enc_repeated).sample
    
    # 6. Scheduler Step
    scheduler_output = sched.step(model_pred, timesteps, z, return_dict=True)
    z_denoised = scheduler_output.prev_sample
    
    # 7. Prepare Skip Connections
    decoder_skip_acts = vae.encoder.current_down_blocks
    
    # 8. VAE Decode
    output_flat = vae.decode(z_denoised / scaling_factor, skip_acts=decoder_skip_acts).sample
    output_flat = torch.clamp(output_flat, -1, 1)
    
    # 9. Rearrange output: (b*v, c, h, w) -> (b, v, c, h, w)
    output = output_flat.reshape(b, v, c, h, w)
    return output

def encode_text_with_clip(text):
    # [G] Standard tokenizer and CLIPTextModel forward pass
    pass
```

**Edge Cases and Pitfalls**
- Input image dimensions ($h, w$) must be divisible by 8 [S1, unofficial]. The VAE sample method automatically rounds down width and height to the nearest multiple of 8 before processing [S1, unofficial].

## Operating characteristics
- **Time Complexity**: Not given in the sources [S1, unofficial].
- **Memory Complexity**: Not given in the sources [S1, unofficial].
- **Strengths**: Enables single-step generation and editing with multi-view consistency [S1, unofficial].
- **Limitations**: Requires input dimensions to be multiples of 8 [S1, unofficial].

## Background
- **Origin**: Not given in the sources [S1, unofficial].
- **History and Development**: Not given in the sources [S1, unofficial].
- **Usage**: Not given in the sources [S1, unofficial].

## Sources
[S1] nv-tlabs/Difix3D, https://github.com/nv-tlabs/Difix3D, fetched 2026-10-26 (unofficial)
