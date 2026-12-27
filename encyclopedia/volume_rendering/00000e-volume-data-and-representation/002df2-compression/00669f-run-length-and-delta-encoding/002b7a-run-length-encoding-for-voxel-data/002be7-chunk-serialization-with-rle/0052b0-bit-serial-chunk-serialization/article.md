# Bit-serial Chunk Serialization

Also called: Bit-serial chunk transfer, VTC Format, Voxel Chunk Serialization

## Overview
Bit-serial Chunk Serialization serializes voxel chunk data to byte arrays for network transmission or storage using bit-level serialization [S2, unofficial]. It includes a magic number, 3D position, and encoded root ID for each chunk [S1, unofficial].

## How it works
**Inputs and Outputs:**
The method processes a 3D chunk array and outputs a 4D byte array `bytes[x][y][z][bit_data]` [S2, unofficial].

**Data Structures:**
The output layout is a 4D byte array where the first three dimensions correspond to chunk coordinates and the fourth holds the serialized bit data for that specific chunk [S2, unofficial]. Each chunk entry contains a 3D position as BigEndian $i32$ values, a mapped root ID encoded as a variable-length integer, and the voxel data serialized bit-by-bit [S1, unofficial][S2, unofficial].

**Parameters:**
*   `VTC_MAGIC`: A constant byte array identifying the file format [S1, unofficial].
*   `id_map`: A hash map mapping old root IDs to new IDs [S1, unofficial].

**Steps:**
1.  Write the `VTC_MAGIC` bytes [S1, unofficial].
2.  Retrieve the 3D chunk array and allocate a 4D byte array `bytes[chunks.length][chunks[0].length][chunks[0][0].length][]` [S2, unofficial].
3.  Iterate through chunk coordinates $x, y, z$ [S2, unofficial].
4.  For each chunk, write its 3D position $(x, y, z)$ as BigEndian $i32$ values [S1, unofficial].
5.  Get the chunk's root ID and map it to a new ID using `id_map` [S1, unofficial].
6.  Encode the new ID as a variable-length integer and write it [S1, unofficial].
7.  Serialize the chunk's voxel data using bit-level serialization via a `BitOutputStream` [S2, unofficial].
8.  Close the stream and return the resulting byte array for the chunk [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class BitOutputStream:
    def __init__(self):
        self.buffer = bytearray()
        self.bits_in_buffer = 0
    def write_bit(self, bit):
        current = self.buffer[-1] if self.buffer else 0
        current |= (bit << self.bits_in_buffer)
        self.buffer.append(current)
        self.bits_in_buffer += 1
        if self.bits_in_buffer == 8:
            self.bits_in_buffer = 0
    def to_bytes(self):
        return bytes(self.buffer)

def serialize_chunks(chunks, id_map, vtc_magic):
    bytes_4d = [[[] for _ in range(len(chunks[0][0]))] for _ in range(len(chunks[0]))]
    output = bytearray(vtc_magic)
    for x in range(len(chunks)):
        for y in range(len(chunks[0])):
            for z in range(len(chunks[0][0])):
                chunk = chunks[x][y][z]
                output.extend(chunk.pos.x.to_bytes(4, byteorder='big', signed=True))
                output.extend(chunk.pos.y.to_bytes(4, byteorder='big', signed=True))
                output.extend(chunk.pos.z.to_bytes(4, byteorder='big', signed=True))
                new_id = id_map[chunk.root_id]
                output.extend(varint_encode(new_id))
                bit_stream = BitOutputStream()
                for voxel in chunk.voxels:
                    bit_stream.write_bit(1 if voxel else 0)
                chunk_bits = bit_stream.to_bytes()
                bytes_4d[x][y][z] = chunk_bits
                output.extend(chunk_bits)
    return bytes(output)

def varint_encode(value):
    result = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value != 0:
            byte |= 0x80
        result.append(byte)
        if value == 0:
            break
    return bytes(result)
```

**Edge Cases and Pitfalls:**
Not given in the sources.

## Operating characteristics

## Background

## Sources
[S1] WildPixelGames/voxelis, https://github.com/WildPixelGames/voxelis, fetched 2026-10-26 (unofficial)
[S2] destroflyer/cubes, https://github.com/destroflyer/cubes, fetched 2026-10-26 (unofficial)
