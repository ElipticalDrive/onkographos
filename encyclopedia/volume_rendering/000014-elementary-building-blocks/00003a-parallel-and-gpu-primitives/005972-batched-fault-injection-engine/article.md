# Batched Fault Injection Engine

Also called: throughput-bound parallel workload

## Overview
The Batched Fault Injection Engine is a parallel workload that batches multiple corrupted variants of a scene into a single rasterizer call to saturate device throughput, removing latency bounds associated with host control between renders [S1, unofficial]. It differs from standard fault injection by treating the injection campaign itself as a data-parallel rendering task rather than a sequence of latency-bound host-driven calls, allowing it to sustain near-maximum hardware utilization [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Input:** A scene representation (primitive instances), a set of bit-flip patterns, and a batch size $K$ [S1, unofficial].
- **Output:** A batch of rendered images, each corresponding to a specific corrupted variant of the scene [S1, unofficial].

**Data Structures:**
- **Batched Scene Data:** The scene primitives are duplicated $K$ times to hold independent corruption states [S1, unofficial]. Exact memory layout and packing are Not given in the sources [S1, unofficial].
- **Bit-Flip Patterns:** A vectorized structure defining which bits to flip in each variant [S1, unofficial].

**Steps:**
1. **Prepare Batch:** Duplicate the scene data $K$ times to create $K$ independent variants [S1, unofficial].
2. **Apply Corruption:** Apply bit flips to the batch using a vectorized scatter operation [S1, unofficial].
3. **Rasterize:** Issue a single rasterizer call processing all $K$ variants simultaneously [S1, unofficial].
4. **Collect Results:** Read back the rendered outputs for each variant [S1, unofficial].

**Formulas:**
Not given in the sources.

**Parameters:**
- **Batch Size ($K$):** The number of corrupted variants processed per call [S1, unofficial]. Typical values saturate the device (e.g., 32 variants per launch [S1, unofficial]).
- **Bit-Flip Patterns:** Defined by the fault injection campaign (e.g., single-bit upsets [S1, unofficial]).

**Edge Cases and Pitfalls:**
- **Throughput Saturation:** The method is designed to saturate device throughput; if the batch size is too small, the device remains underutilized due to host control latency [S1, unofficial].
- **Hardware Specificity:** Throughput varies by hardware (e.g., 2,515 injections per second on Blackwell hardware vs 1,522 on L40S), but bit-level criticality remains consistent across architectures with identical floating-point layouts [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def batched_fault_injection(scene_primitives, bit_flip_patterns, batch_size):
    # 1. Prepare Batch: Duplicate scene primitives K times
    batched_primitives = [scene_primitives[:] for _ in range(batch_size)]
    
    # 2. Apply Corruption: Vectorized scatter operation applies bit flips
    for variant_idx in range(batch_size):
        for prim_idx in range(len(scene_primitives)):
            # Scatter updates attributes in-place for this variant
            batched_primitives[variant_idx][prim_idx].attributes ^= bit_flip_patterns[variant_idx][prim_idx]
            
    # 3. Rasterize: Single call processing all K variants
    rendered_images = []
    for variant_idx in range(batch_size):
        rendered_images.append(rasterize_variant(batched_primitives[variant_idx]))
        
    return rendered_images

def rasterize_variant(primitives):
    # Initialize output buffer
    framebuffer = create_empty_framebuffer()
    # Project primitives and write to framebuffer
    for prim in primitives:
        framebuffer.write(prim.project())
    return framebuffer

def create_empty_framebuffer():
    # Standard graphics operation: allocates a buffer of zeros for the target resolution
    return {"pixels": [0.0] * WIDTH * HEIGHT}
```

## Subtopics

### [Single-Event Upset (SEU) Fault Injection in 3DGS](17923-single-event-upset-seu-fault-injection-in-3dgs.md)
Simulates transient bit flips in GPU memory to measure rendering corruption in 3D Gaussian Splatting. It differs from neural network weight perturbation because 3DGS primitives are spatially localized and redundant, whereas network weights are shared globally; this method quantifies whether such redundancy provides robustness or concentrates risk into rare catastrophic failures.

## Operating characteristics
- **Time Complexity:** The method is throughput-bound, not latency-bound [S1, unofficial]. It processes $K$ variants in a single call, reducing overhead per variant to near zero [S1, unofficial].
- **Memory Complexity:** Not given in the sources [S1, unofficial].
- **Performance:**
    - Sustains 2,515 single-bit injections per second on Blackwell hardware [S1, unofficial].
    - Processes 4.3 million primitive instances per launch [S1, unofficial].
    - Reaches 6,081 single-bit injections per second on 4 L40S accelerators (4.00x speedup) with 100% parallel efficiency [S1, unofficial].
    - Saturates device at 99% utilization and 386 W [S1, unofficial].
    - Achieves 1,522 single-bit injections per second on a single L40S accelerator [S1, unofficial].
    - Reaches 837 megapixels per second before saturating the device [S1, unofficial].
- **Strengths:**
    - Eliminates host control latency between renders [S1, unofficial].
    - Embarrassingly parallel across devices (no communication needed) [S1, unofficial].
    - Achieves near-maximum hardware utilization [S1, unofficial].
- **Limitations:**
    - Throughput is hardware-dependent [S1, unofficial].
    - Single-injection campaigns are latency-bound without batching [S1, unofficial].
- **When to Use:** When measuring bit-level criticality or fault tolerance at scale, and hardware throughput is the bottleneck rather than host control latency [S1, unofficial].

## Background
The Batched Fault Injection Engine was introduced to analyze Single-Event Upsets (SEUs) in rendering workloads [S1, unofficial]. It addresses the latency-bound nature of traditional fault injection campaigns, where each corrupted render is small relative to the host control between renders [S1, unofficial]. The method was validated on Blackwell and Ada-generation (L40S) hardware, demonstrating that bit-level criticality is a property of the representation and floating-point layout rather than specific architecture [S1, unofficial]. Reproducing the campaign on a single-threaded CPU rasterizer would require an estimated 178 CPU-days, compared to 5.3 GPU-hours on the parallel engine [S1, unofficial].

## Sources
[S1] Single-Event Upsets in 3D Gaussian Splatting Rendering: Bit-Level Criticality, Spatial Extent, and a Parallel Support Guard, https://doi.org/10.48550/arxiv.2606.21791, fetched 2026-10-26 (unofficial)
