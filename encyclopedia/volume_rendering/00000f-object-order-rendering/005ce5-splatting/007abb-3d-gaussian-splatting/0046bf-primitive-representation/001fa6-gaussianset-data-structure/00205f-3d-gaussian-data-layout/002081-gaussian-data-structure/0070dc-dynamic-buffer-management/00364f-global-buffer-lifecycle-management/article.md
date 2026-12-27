# Global Buffer Lifecycle Management
Also called: Global Buffer Disposal and Nullification
## Overview
Global Buffer Lifecycle Management handles the teardown and cleanup of GPU memory buffers associated with 3D Gaussian splatting renderers [S1, unofficial]. It prevents resource leaks and stale state when the number of active renderers decreases [S1, unofficial].
## How it works
### Inputs and Outputs
- **Input**: Active global buffers (packed data, SH bands 1–4, order, renderer offsets, renderer transforms, renderer parameters) and scratch buffers used for packing and merging orders/depths [S1, unofficial].
- **Output**: Disposed GPU resources, nullified object references, and a reset state for `m_builtSplatCounts` [S1, unofficial].

### Data Structures
The method operates on the following buffer types and state variables [S1, unofficial]:
- `m_builtSplatCounts`: Internal state variable tracking captured splat counts.
- Global buffers: Packed data, SH bands 1–4, order, renderer offsets, renderer transforms, and renderer parameters.
- Scratch buffers: Temporary buffers used for packing and merging orders/depths.

### Steps
1. **Dispose Global Buffers**: Release all global buffers holding primitive data, including packed data, SH bands 1 through 4, order buffers, renderer offsets, renderer transforms, and renderer parameters. Set all object references to these buffers to `null` to prevent accidental access [S1, unofficial].
2. **Dispose Scratch Buffers**: Release scratch buffers used for packing and merging orders/depths. This step is critical when the number of active renderers decreases to prevent memory leaks [S1, unofficial].
3. **Nullify Splat Counts**: Set `m_builtSplatCounts` to `null`. This forces the next call to `EnsureGlobalBuffers` to recapture splat counts from scratch, ensuring consistency with the new buffer state [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def dispose_global_buffers(renderer):
    # Step 1: Dispose all global buffers and set references to null
    global_buffers = [
        renderer.packed_data,
        renderer.sh_bands_1, renderer.sh_bands_2,
        renderer.sh_bands_3, renderer.sh_bands_4,
        renderer.order_buffer,
        renderer.offset_buffer,
        renderer.transform_buffer,
        renderer.param_buffer
    ]
    for buf in global_buffers:
        if buf is not None:
            buf.release()  # Platform-specific GPU buffer deallocation
    renderer.packed_data = None
    renderer.sh_bands_1 = None
    renderer.sh_bands_2 = None
    renderer.sh_bands_3 = None
    renderer.sh_bands_4 = None
    renderer.order_buffer = None
    renderer.offset_buffer = None
    renderer.transform_buffer = None
    renderer.param_buffer = None

    # Step 2: Dispose scratch buffers for packing and merging orders/depths
    if renderer.scratch_buffer is not None:
        renderer.scratch_buffer.release()  # Platform-specific GPU buffer deallocation
        renderer.scratch_buffer = None

    # Step 3: Nullify m_builtSplatCounts to force the next EnsureGlobalBuffers call to recapture splat counts from scratch
    renderer.m_builtSplatCounts = None
```

### Pitfalls
- **Memory Leaks**: Failing to dispose scratch buffers during renderer count reduction causes memory leaks, as these buffers are rebuilt whenever global buffers are rebuilt [S1, unofficial].
- **Stale State**: Not nullifying `m_builtSplatCounts` may lead to incorrect splat counts being used in subsequent frames if the buffer layout has changed [S1, unofficial].

## Subtopics

### [Persistent Ring Buffer Memory Management](25227-persistent-ring-buffer-memory-management.md)
A memory management technique using pre-allocated unmanaged memory blocks arranged in a ring buffer to eliminate garbage collection (GC) overhead in real-time rendering, preventing frame spikes caused by GC sweeps. It sets itself apart from standard dynamic allocation by guaranteeing zero managed heap allocations per frame through static, pre-reserved memory slots.

## Operating characteristics
- **Time Complexity**: Not given in the sources [S1, unofficial].
- **Memory Complexity**: Not given in the sources [S1, unofficial].
- **Strengths**: Prevents memory leaks when the number of active renderers decreases and avoids stale state by forcing splat count recapture [S1, unofficial].
- **Limitations**: Requires explicit disposal of scratch buffers during renderer count reduction [S1, unofficial].
- **When to use**: Not given in the sources [S1, unofficial].
- **When not to use**: Not given in the sources [S1, unofficial].

## Background
Originated in the `gsplat-unity` repository for Unity-based 3D Gaussian Splatting implementations [S1, unofficial].

## Sources
[S1] wuyize25/gsplat-unity, https://github.com/wuyize25/gsplat-unity, fetched 2026-10-27 (unofficial)
