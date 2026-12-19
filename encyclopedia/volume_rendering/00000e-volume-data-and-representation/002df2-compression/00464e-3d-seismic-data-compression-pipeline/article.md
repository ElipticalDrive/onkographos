# 3D Seismic Data Compression Pipeline

Also called: .sdc v3 3D Volume Compression Pipeline, SDC3D, SeismicDataCompressor pipeline, compressSegyToSdc3D

## Overview
The 3D Seismic Data Compression Pipeline is a lossy compression method for 3D seismic volumes that processes data in 3D blocks (cubes), applying normalization, delta encoding (DPCM), quantization, and Deflate compression to reduce file size while preserving trace integrity [S1, unofficial]. It operates on volumetric chunks across inline, crossline, and time dimensions [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A SEG-Y dataset containing seismic traces, specified by `traceCount` and `samplesPerTrace` [S1, unofficial].
*   **Output:** A compressed `.sdc` file (version 3) and a `CompressionResult` object containing metrics (PSNR, compression ratio) [S1, unofficial].

**Data Structures:**
*   **CompressionProfile:** Controls bit depth and compression level [S1, unofficial].
*   **CompressedVolumeBlock3D:**
    *   `blockMeta`: `VolumeBlock3D` object (positions, dimensions) [S1, unofficial].
    *   `min`: `float` (global minimum of the block) [S1, unofficial].
    *   `max`: `float` (global maximum of the block) [S1, unofficial].
    *   `payload`: `byte[]` (compressed quantized data) [S1, unofficial].
*   **Sdc3D File Layout:**
    1.  `SdcHeader`: version=3, `traceCount`, `samplesPerTrace` [S1, unofficial].
    2.  Volume dimensions: `inlineCount`, `xlineCount`, `timeCount` [S1, unofficial].
    3.  Block dimensions: `blockInline`, `blockXline`, `blockTime` [S1, unofficial].
    4.  `blockCount` [S1, unofficial].
    5.  **Index Table:** `blockCount` entries, each containing:
        *   `inlineStartIndex`, `xlineStartIndex`, `timeStartIndex` [S1, unofficial].
        *   `inlineCount`, `xlineCount`, `timeCount` [S1, unofficial].
        *   `min`, `max` [S1, unofficial].
        *   `payloadSize` [S1, unofficial].
    6.  **Compressed Payloads:** `blockCount` entries of `payloadBytes` [S1, unofficial].

**Parameters:**
*   `blockInline`: Default 8 if <= 0 [S1, unofficial].
*   `blockXline`: Default 8 if <= 0 [S1, unofficial].
*   `blockTime`: Default `timeCount` if <= 0 or > `timeCount` [S1, unofficial].
*   `profile`: CompressionProfile controlling bit depth and Deflate level [S1, unofficial].

**Steps:**
1.  **Read Input:** Load SEG-Y dataset. Get `traceCount` and `samplesPerTrace`. Calculate `segyBytes` and `rawDataBytes` (`traceCount * samplesPerTrace * 4`) [S1, unofficial].
2.  **Block Processing:** For each 3D block defined by `blockInline`, `blockXline`, `blockTime`:
    a.  **Normalization:**
        i.  Calculate global `min` and `max` for the block by iterating all samples $v_{i,j,k}$:
            $$ min = \min(v_{i,j,k}), \quad max = \max(v_{i,j,k}) $$ [S1, unofficial].
        ii. If $max == min$ (degenerate case), fill normalized output with 0.0f to avoid division by zero [S1, unofficial].
        iii. Normalize samples to $[-1, 1]$:
            $$ norm = \left( \frac{v - min}{max - min} \right) \times 2 - 1 $$ [S1, unofficial].
    b.  **Closed-Loop DPCM with Quantization:**
        i.  Apply 3D Differential Pulse Code Modulation (DPCM) with quantization based on the `CompressionProfile`'s bit depth [S1, unofficial].
        ii. In closed-loop DPCM, the predictor uses the *reconstructed quantized* value of the previous sample, not the original float value, ensuring the decoder reproduces the exact quantization steps [S1, unofficial].
    c.  **Payload Creation:**
        i.  Store bit depth information.
        ii. Compress the quantized data using Java's Deflate algorithm with the profile's compression level [S1, unofficial].
        iii. Store `min`, `max`, and `payload` in `CompressedVolumeBlock3D` [S1, unofficial].
3.  **File Writing:** Write `SdcHeader`, dimensions, block dimensions, `blockCount`, Index Table, and Compressed Payloads to the `.sdc` file [S1, unofficial].
4.  **Decompression & Verification (Optional/Post-Processing):**
    a.  Read 3D volume via `Sdc3DFileReader.read3D` [S1, unofficial].
    b.  Reconstruct traces using `reconstructTracesFromVolume` [S1, unofficial].
    c.  Iterate traces, compute PSNR per trace.
    d.  Track min, max, mean PSNR.
    e.  Return `CompressionResult` [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import struct
import zlib

def compress_seismic_3d(data, trace_count, samples_per_trace, profile, 
                        block_inline=8, block_xline=8, block_time=None):
    """
    Compress a 3D seismic volume into SDC3D format.
    
    Args:
        data: 3D array of shape (inline_count, xline_count, time_count) of float samples.
        trace_count: Number of traces.
        samples_per_trace: Samples per trace (time_count).
        profile: Object with .bit_depth (int) and .compression_level (int).
        block_inline: Inline block size.
        block_xline: Xline block size.
        block_time: Time block size.
        
    Returns:
        bytes: The compressed SDC3D file content.
    """
    time_count = samples_per_trace
    inline_count = data.shape[0]
    xline_count = data.shape[1]
    
    # Determine block time
    if block_time is None or block_time <= 0 or block_time > time_count:
        block_time = time_count
        
    # Calculate block counts
    block_inline_count = math.ceil(inline_count / block_inline)
    block_xline_count = math.ceil(xline_count / block_xline)
    block_time_count = math.ceil(time_count / block_time)
    total_blocks = block_inline_count * block_xline_count * block_time_count
    
    index_table = []
    payloads = []
    
    for bi in range(block_inline_count):
        for bx in range(block_xline_count):
            for bt in range(block_time_count):
                i_start = bi * block_inline
                x_start = bx * block_xline
                t_start = bt * block_time
                
                i_end = min(i_start + block_inline, inline_count)
                x_end = min(x_start + block_xline, xline_count)
                t_end = min(t_start + block_time, time_count)
                
                # Extract block data; missing traces (idx < 0) are handled by filling with 0.0f [S1, unofficial]
                raw_data = []
                for i in range(i_start, i_end):
                    for x in range(x_start, x_end):
                        for t in range(t_start, t_end):
                            raw_data.append(data[i, x, t])
                
                # Step 1: Normalization
                if not raw_data:
                    min_val = 0.0
                    max_val = 0.0
                else:
                    min_val = min(raw_data)
                    max_val = max(raw_data)
                
                if max_val == min_val:
                    norm_data = [0.0] * len(raw_data)
                else:
                    range_val = max_val - min_val
                    norm_data = [((v - min_val) / range_val) * 2.0 - 1.0 for v in raw_data]
                
                # Step 2: Closed-Loop DPCM with Quantization
                # [G] Standard closed-loop DPCM implementation. 
                # The exact 3D neighbor selection logic is not specified in the sources [S1, unofficial].
                quantized_data = []
                prev_reconstructed = 0.0
                bits = profile.bit_depth
                levels = 2 ** bits
                half_levels = levels / 2.0
                
                for norm_val in norm_data:
                    pred = prev_reconstructed
                    error = norm_val - pred
                    q = int(round(error * half_levels))
                    q = max(-levels // 2, min(levels // 2 - 1, q))
                    reconstructed = pred + (q / half_levels)
                    prev_reconstructed = reconstructed
                    quantized_data.append(q)
                
                # Step 3: Payload Creation
                # Pack quantized data as signed bytes (simplified for example)
                payload_bytes = bytes(quantized_data)
                compressed_payload = zlib.compress(payload_bytes, profile.compression_level)
                
                index_table.append({
                    'inlineStartIndex': i_start,
                    'xlineStartIndex': x_start,
                    'timeStartIndex': t_start,
                    'inlineCount': i_end - i_start,
                    'xlineCount': x_end - x_start,
                    'timeCount': t_end - t_start,
                    'min': min_val,
                    'max': max_val,
                    'payloadSize': len(compressed_payload)
                })
                payloads.append(compressed_payload)
    
    # Build SDC3D File
    output = bytearray()
    
    # Header
    output.extend(struct.pack('<i', 3)) # version
    output.extend(struct.pack('<i', trace_count))
    output.extend(struct.pack('<i', samples_per_trace))
    
    # Dimensions
    output.extend(struct.pack('<i', inline_count))
    output.extend(struct.pack('<i', xline_count))
    output.extend(struct.pack('<i', time_count))
    
    # Block Dimensions
    output.extend(struct.pack('<i', block_inline))
    output.extend(struct.pack('<i', block_xline))
    output.extend(struct.pack('<i', block_time))
    
    # Block Count
    output.extend(struct.pack('<i', total_blocks))
    
    # Index Table
    for entry in index_table:
        output.extend(struct.pack('<iiiiii', entry['inlineStartIndex'], entry['xlineStartIndex'], entry['timeStartIndex'],
                                 entry['inlineCount'], entry['xlineCount'], entry['timeCount']))
        output.extend(struct.pack('<ff', entry['min'], entry['max']))
        output.extend(struct.pack('<i', entry['payloadSize']))
    
    # Payloads
    for payload in payloads:
        output.extend(payload)
    
    return bytes(output)
```

## Subtopics

### [3D Volume Block Compression (Closed-Loop)](11729-3d-volume-block-compression-closed-loop.md)
This method compresses 3D seismic data blocks by normalizing samples to a fixed range, applying closed-loop differential pulse-code modulation (DPCM) with quantization, and packing the result with Deflate compression. It differs from open-loop DPCM by feeding the reconstructed quantized value back into the predictor, ensuring the decoder reproduces the exact quantization steps without requiring the original float values during decoding. It builds on the 3D Seismic Data Compression Pipeline [11727-3d-seismic-data-compression-pipeline.md].

### .sdc v2 Trace Compression Pipeline
This variant processes data at the trace level rather than the 3D block level [S1, unofficial]. It reads a SEG-Y dataset, compresses trace blocks using a `CompressionProfile`, and writes an `.sdc` file [S1, unofficial]. It computes compression ratios and PSNR metrics [S1, unofficial].

### SEG-Y File Writing
This component writes a SEG-Y file from a template dataset and a list of trace blocks [S1, unofficial]. It preserves headers exactly and re-encodes samples according to the format code (e.g., IBM float or IEEE float) [S1, unofficial]. It validates trace counts and sample lengths [S1, unofficial]. Unsupported sample format codes throw an `IOException` [S1, unofficial].

### Chunk-based Seismic Data Compression
This variant uses a quantization factor $r \in \{0.031, 0.062, 0.093, 0.124\}$ to control the quantization factor, thus affecting the quality and performance of the overall compression [S2, unofficial]. It processes data in cubic chunks, filling rest with zeros if necessary [S2, unofficial]. Metrics include compressed size, compression factor, compression/decompression times, RMSE, and PSNR [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. [S1, unofficial]
*   **Memory Complexity:** Not given in the sources. [S1, unofficial]
*   **Measured Performance:** For a 1 GB chunk, compressed size is 70.3263 MB, CF=27.3013, Comp Time=7.902s, Decomp Time=7.023s, RMSE=0.256337, PSNR=66.1965 dB. For a 4 GB chunk, compressed size is 339.727 MB, CF=15.0709, Comp Time=21.808s, Decomp Time=18.988s, RMSE=0.0059839, PSNR=64.5506 dB. For a 7 GB chunk, compressed size is 985.425 MB, CF=7.79359, Comp Time=37.689s, Decomp Time=33.736s, RMSE=0.224589, PSNR=64.5506 dB [S2, unofficial].
*   **Strengths:** Preserves trace integrity, handles missing traces by filling with 0, handles degenerate normalization cases [S1, unofficial].
*   **Limitations:** Specific DPCM neighbor selection logic is not fully detailed [S1, unofficial]. Performance metrics vary significantly with chunk size and quantization factor [S2, unofficial].
*   **When to use:** When 3D spatial redundancy is significant and trace integrity is required [S1, unofficial].
*   **When not to use:** When trace-level processing is sufficient or when specific DPCM neighbor logic is critical and not supported by the implementation [S1, unofficial].

## Background
The 3D Seismic Data Compression Pipeline originates from the SeismicDataCompressor project, which implements compression of seismic data in the SEG-Y format to the SDC3D format [S1, unofficial].

## Sources
[S1] https://github.com/rubensrudio/SeismicDataCompressor, fetched 2026-10-28 (unofficial)
[S2] Data compression and redndering applied to the oil and gas industry, https://doi.org/10.70675/90ad1f5ez7aaaz4cf2zb392zb5e4634a3b8f, fetched 2026-10-26 (unofficial)
