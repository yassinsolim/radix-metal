# Radix Metal

Parallel primitives for Apple GPUs in Swift and Metal Shading Language 3.0: prefix scan, reduction, stream compaction, stable radix sort and a spatial hash grid. No dependencies. The package has a library, a command-line tool and a SwiftUI app for macOS 14 and iOS 17.

[![CI](https://github.com/yassinsolim/radix-metal/actions/workflows/ci.yml/badge.svg)](https://github.com/yassinsolim/radix-metal/actions/workflows/ci.yml)

<p>
<img src="docs/sort.png" alt="Radix sort after four of eight passes" width="250">
<img src="docs/grid.png" alt="Hash grid search around a dragged point" width="250">
<img src="docs/parity.png" alt="All nine primitives match the CPU reference" width="250">
</p>

## Primitives

| Function | Result |
|---|---|
| `exclusiveScan`, `inclusiveScan` | Running sums of `UInt32` values, modulo 2^32 |
| `reduceSum`, `reduceMinMax` | One sum, or the smallest and largest value |
| `streamCompact` | The values that match a predicate, in their original order |
| `radixSortUInt32` | Ascending keys |
| `radixSortKeyValue` | `UInt32` pairs by key; equal keys keep their order |
| `radixSortFloat` | `Float` values in IEEE 754 total order: -NaN, negative values, -0.0, +0.0, positive values, +NaN |
| `spatialHashNeighbors` | For each 2D point, the number of other points within a radius |

## Library

Add the package `https://github.com/yassinsolim/radix-metal.git` (branch `main`).

```swift
import RadixMetalCore

let gpu = try RadixMetalContext()

try gpu.exclusiveScan([3, 1, 4, 1])                                  // [0, 3, 4, 8]
try gpu.streamCompact([9, 2, 7, 4], keeping: .inside(2...4))         // [2, 4]
try gpu.radixSortFloat([1, -2, 0.0, -0.0])                           // [-2, -0.0, 0.0, 1]
try gpu.radixSortKeyValue(keys: [2, 1, 2], values: [10, 11, 12])     // keys [1, 2, 2], values [11, 10, 12]

// A grid can answer many searches.
let grid = try SpatialHashGrid(context: gpu, positions: points, cellSize: 0.1)
let counts = try grid.neighborCounts(radius: 0.1)
let nearby = try grid.neighbors(of: [0.5, 0.5], radius: 0.1)
```

These functions copy arrays in and out and wait for the GPU. To keep data on the GPU, use your own buffers and encoder:

```swift
try gpu.encodeSort(keys: keys, values: indices, count: count, in: encoder)
try gpu.encodeScan(input, to: output, count: count, in: encoder)
```

Calls in one encoder run in order and see each other's results, so the encoder must use the default serial dispatch type. Scratch buffers are allocated on each call.

Kernels compile from source when the context is created. To skip that, run `bash Scripts/build-metallib.sh` and pass `library: .metallib(url)`. The script builds one library for macOS and one for iOS, and CI attaches both to each run.

## How it works

- **Blocks:** a threadgroup of 256 threads handles 1024 elements. SIMD-group operations combine values within a SIMD-group, and threadgroup memory combines the SIMD-groups.
- **Scan:** each block is scanned on its own. The block sums are scanned the same way, recursively, and added back. Ten million elements need three levels.
- **Radix sort:** eight passes of 4 bits. Each pass counts digits per block, scans the counts, and moves every key to its block's offset plus its rank among equal digits in the block. There are no atomics, so the result does not depend on thread timing.
- **Spatial hash grid:** particles are sorted by the hash of their cell, and one pass finds the range of each bucket. Cells that share a bucket are told apart during the search, so counts are exact.

## Verification

Every primitive has a plain CPU reference, and GPU output must equal it bit for bit.

```sh
swift run -c release radix-metal-cli verify --require-gpu
```

```
GPU: Apple Paravirtual device (Apple5), virtual
PASS  Exclusive scan           153 inputs, 12538343 elements
PASS  Inclusive scan           153 inputs, 12538343 elements
PASS  Reduce sum               153 inputs, 12538343 elements
PASS  Reduce min/max           153 inputs, 12538343 elements
PASS  Stream compaction        153 inputs, 12538343 elements
PASS  Radix sort UInt32        153 inputs, 3586901 elements
PASS  Radix sort key-value     153 inputs, 3586901 elements
PASS  Radix sort Float         153 inputs, 3586901 elements
PASS  Spatial hash neighbors   110 inputs, 138010 elements
9 of 9 primitives are bit-identical to the CPU reference (seed 1).
```

Inputs include random, constant, sorted, reversed and duplicate-heavy data, at lengths around every internal boundary: 0, 1, 2, 7, 31–33, 255–257, 1023–1025, 4096, 65536, 65537 and 262144, plus random lengths and one large input. Key-value checks use the original position as the value, which exposes any change of order among equal keys. Float checks include NaNs, infinities, subnormals and signed zeros. Neighbor counts are compared with a search over all pairs.

The test suite also breaks the kernels on purpose in ten ways and confirms that each fault is reported.

The output above is from a GitHub `macos-15` runner, whose virtual GPU reports the Apple5 family. CI also runs the app in the iOS simulator. The project has not been run on a physical iPhone or iPad, or on a Mac outside CI.

## Speed

There are no published figures, because a virtual GPU's speed says nothing about real hardware. Measure your own Mac:

```sh
swift run -c release radix-metal-cli bench --count 1048576
```

## App

```sh
brew install xcodegen
xcodegen generate
open RadixMetal.xcodeproj
```

- **Radix Sort** steps through the eight passes.
- **Hash Grid** highlights the neighbors of a point that you drag.
- **Parity** runs the verification on your device.

To run on a device, set your development team in Xcode.

## Limits

- The GPU needs SIMD-group reductions. Apple lists them for family Apple7 (A14 and M1) and later. Creating the context throws an error if a kernel cannot be built.
- At most 2,147,483,647 elements per call, and less where memory runs out first.
- A grid search radius can be up to four cells. Points must be finite and within 2^30 cells of the origin.

## License

[MIT](LICENSE)
