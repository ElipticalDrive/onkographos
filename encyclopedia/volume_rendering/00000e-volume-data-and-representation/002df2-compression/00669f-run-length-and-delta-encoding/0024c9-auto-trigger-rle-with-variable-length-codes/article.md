# Auto-trigger RLE with Variable Length Codes

Also called: RLE with auto-trigger, auto-trigger(2) RLE

## Overview
Auto-trigger RLE with Variable Length Codes (VLC) is a lossless compression method for voxel data that exploits the skewed distribution of voxel types and run lengths by treating a world block as a linear series of voxels [S1, unofficial]. It differs from standard "all counts" RLE by using an auto-trigger mechanism that only initiates run encoding after observing a fixed number of consecutive identical voxels, thereby avoiding the overhead of encoding short, non-repeating sequences [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A compressed bitstream buffer representing a single world block [S1, unofficial].
*   **Output:** A 3D array `out_voxels[128]` (representing 16×16×128 voxels), accessed linearly as `linear_voxels` [S1, unofficial].
*   **Block Size:** 16 × 16 × 128 = 32,768 voxels [S1, unofficial].

**Data Structures and Bit Packing:**
The decoder maintains the following internal state [S1, unofficial]:
*   `bit_offset`: Current read position in the input bitstream.
*   `byte_offset`: Current write position in the output linear buffer.
*   `auto_run`: Counter tracking consecutive identical voxels.
*   `last`: The voxel type of the previously processed voxel.

**Voxel Type VLC:**
A prefix code for 16 distinct stuff types, dominated by 'Air' and 'Dirt' [S1, unofficial]:
*   `00`: Air
*   `01`: Dirt
*   `1` + 4 bits: One of 16 other stuff types (total 5 bits) [S1, unofficial].

**Run Length VLC:**
A prefix code for run lengths, exploiting the skewed distribution where most runs are short [S1, unofficial]:
*   `0` + 4 bits: Run length 0–15
*   `10` + 6 bits: Run length 16–79
*   `11` + 15 bits: Run length 80–32,847 [S1, unofficial].
*   Note: The maximum value 32,847 exceeds the block size (32,768), ensuring any valid run length can be encoded [S1, unofficial].

**Algorithm Steps:**
1.  Initialize `bit_offset = 0`, `byte_offset = 0`, `auto_run = 0`, and `last = -1` (invalid type) [S1, unofficial].
2.  Decode the current voxel type `this_tile` from the bitstream using the Voxel Type VLC [S1, unofficial].
3.  Write `this_tile` to `linear_voxels[byte_offset]` [S1, unofficial].
4.  Increment `byte_offset` by 1 [S1, unofficial].
5.  Compare `this_tile` with `last`:
    *   If `this_tile == last`:
        *   Increment `auto_run` [S1, unofficial].
        *   If `auto_run == 2` (the trigger value):
            *   Decode the run length `run_length` from the bitstream using the Run Length VLC [S1, unofficial].
            *   Fill `linear_voxels` starting at `byte_offset` with `this_tile` for `run_length` positions (using `memset` or equivalent) [S1, unofficial].
            *   Increment `byte_offset` by `run_length` [S1, unofficial].
            *   Reset `auto_run` to 0 [S1, unofficial].
        *   Else (`auto_run < 2`):
            *   Continue to next step (no run encoding yet) [S1, unofficial].
    *   If `this_tile != last`:
        *   Reset `auto_run` to 0 [S1, unofficial].
6.  Update `last = this_tile` [S1, unofficial].
7.  Repeat steps 2–6 until `byte_offset` equals the total block size (32,768) [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def decode_auto_trigger_rle(buffer: bytes, out_voxels: list) -> None:
    """
    Decodes a voxel world block using auto-trigger RLE with VLCs.
    
    Args:
        buffer: The compressed bitstream.
        out_voxels: A flat list/array of size 32768 to store decoded voxels.
    """
    # Constants
    BLOCK_SIZE = 16 * 16 * 128  # 32768
    TRIGGER_VALUE = 2
    
    # State
    bit_offset = 0
    byte_offset = 0
    auto_run = 0
    last = -1  # Represents an invalid/uninitialized voxel type
    
    while byte_offset < BLOCK_SIZE:
        # 1. Decode voxel type
        this_tile = decode_tile_vlc(buffer, bit_offset)
        
        # 2. Write single voxel
        out_voxels[byte_offset] = this_tile
        byte_offset += 1
        
        # 3. Auto-trigger logic
        if this_tile == last:
            auto_run += 1
            if auto_run == TRIGGER_VALUE:
                # 4. Decode run length and fill buffer
                run_length = decode_run_vlc(buffer, bit_offset)
                
                # Fill the run in the output buffer
                for i in range(run_length):
                    out_voxels[byte_offset + i] = this_tile
                
                byte_offset += run_length
                auto_run = 0
            # Else: auto_run < 2, continue without resetting auto_run
        else:
            auto_run = 0
            
        # 5. Update last
        last = this_tile

def decode_tile_vlc(buffer: bytes, bit_offset: int) -> int:
    """
    Decodes a voxel type using the prefix code:
    00 -> Air (0)
    01 -> Dirt (1)
    1xxxx -> Other types (2-17)
    """
    b1 = get_bit(buffer, bit_offset)
    bit_offset += 1
    
    if b1 == 0:
        b2 = get_bit(buffer, bit_offset)
        bit_offset += 1
        if b2 == 0:
            return 0  # Air
        else:
            return 1  # Dirt
    else:
        val = 0
        for i in range(4):
            b = get_bit(buffer, bit_offset)
            bit_offset += 1
            val = (val << 1) | b
        return val + 2  # Types 2-17

def decode_run_vlc(buffer: bytes, bit_offset: int) -> int:
    """
    Decodes a run length using the prefix code:
    0xxxx -> 0-15
    10xxxxxx -> 16-79
    11xxxxxxxxxxxxxxx -> 80-32847
    """
    b1 = get_bit(buffer, bit_offset)
    bit_offset += 1
    
    if b1 == 0:
        val = 0
        for i in range(4):
            b = get_bit(buffer, bit_offset)
            bit_offset += 1
            val = (val << 1) | b
        return val
    else:
        b2 = get_bit(buffer, bit_offset)
        bit_offset += 1
        if b2 == 0:
            val = 0
            for i in range(6):
                b = get_bit(buffer, bit_offset)
                bit_offset += 1
                val = (val << 1) | b
            return 16 + val
        else:
            val = 0
            for i in range(15):
                b = get_bit(buffer, bit_offset)
                bit_offset += 1
                val = (val << 1) | b
            return 80 + val

def get_bit(buffer: bytes, bit_offset: int) -> int:
    """Helper to extract a single bit from a byte buffer."""
    byte_index = bit_offset // 8
    bit_index = bit_offset % 8
    return (buffer[byte_index] >> (7 - bit_index)) & 1
```

**Parameters:**
*   **Trigger Value:** 2. The decoder enters run mode only after observing 2 consecutive identical voxels [S1, unofficial].
*   **Voxel Types:** 16 defined types (Air, Dirt, and 14 others) [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Misfiring on Short Alternating Sequences:** If the trigger value is too low, sequences like `aabbcc` may be encoded as `aa(0)bb(0)cc(0)`, which is wasteful because it encodes runs of length 0 [S1, unofficial]. If this occurs frequently, the trigger value should be increased (e.g., to 3) [S1, unofficial].
*   **Precision:** The run length VLC supports up to 32,847, which exceeds the maximum block size of 32,768, preventing overflow issues within a single block [S1, unofficial].

## Subtopics

### Run-Length Encoding for Voxel Data
A sibling method that uses fixed-length codes and operates on 16×16 tiles rather than a linear series [S1, unofficial]. It is simpler but less efficient for skewed distributions [S1, unofficial]. [Link](5051-run-length-encoding-for-voxel-data.md)

### Run-Length and Delta Encoding
The parent category covering basic RLE techniques [S1, unofficial]. Auto-trigger RLE is a variant that avoids guard bits by using a counter-based trigger [S1, unofficial]. [Link](19664-run-length-and-delta-encoding.md)

## Operating characteristics
*   **Time Complexity:** Decoding is linear with respect to the number of voxels, $O(N)$, where $N$ is the block size (32,768) [S1, unofficial]. The decoder is simple and asymmetric, optimized for fast decompression [S1, unofficial].
*   **Memory Complexity:** Requires storage for the input bitstream and the output voxel array [S1, unofficial]. No additional complex data structures are needed during decoding [S1, unofficial].
*   **Measured Performance:** On a sample of 250 world blocks (32KB uncompressed each), the method achieved an average compression ratio of 123:1, with individual ratios ranging from 48:1 to 964:1 [S1, unofficial].
*   **Comparison:** It is approximately 30% less efficient than bzip2 (which achieved 157:1 on the same data) but offers significantly simpler decoding, making it suitable for game engines where decompression speed is critical [S1, unofficial].
*   **Strengths:** High compression ratios for data with skewed distributions (e.g., large areas of air/dirt); simple, fast decoder; asymmetric compression (harder to compress, easier to decompress) [S1, unofficial].
*   **Limitations:** Less efficient than general-purpose compressors like bzip2; potential waste on short alternating sequences if the trigger value is not tuned correctly [S1, unofficial].

## Background
The method was developed by Arthur Ouellet and described in an article regarding the compression of voxel worlds [S1, unofficial]. It was designed to exploit the specific structure of voxel data, which typically consists of large blobs of stuff, transition tiles, and air-filled space [S1, unofficial]. The approach builds on earlier ideas of using RLE on 16×16 tiles but improves efficiency by treating the block as a linear series and using variable-length codes tailored to the observed distributions of voxel types and run lengths [S1, unofficial].

## Sources
[S1] Compressing Voxel Worlds, https://hbfs.wordpress.com/2011/03/22/compressing-voxel-worlds/, fetched 2026-10-27 (unofficial)
