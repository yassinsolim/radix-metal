import Metal

// These match the structures in Primitives.metal.
private struct ScanParams {
    var count: UInt32
    var inclusive: UInt32
}

private struct CompactParams {
    var count: UInt32
    var operation: UInt32
    var a: UInt32
    var b: UInt32

    init(count: Int, predicate: CompactionPredicate) {
        self.count = UInt32(count)
        switch predicate {
        case .inside(let range): (operation, a, b) = (0, range.lowerBound, range.upperBound)
        case .outside(let range): (operation, a, b) = (1, range.lowerBound, range.upperBound)
        case .masked(let mask, let equals): (operation, a, b) = (2, mask, equals)
        }
    }
}

private struct RadixParams {
    var count: UInt32
    var blocks: UInt32
    var shift: UInt32
}

/// GPU-side versions of the primitives. Each adds its work to your encoder and returns at once.
///
/// Buffers hold 32-bit values from offset 0. The encoder must use the serial dispatch type, which is
/// the default, and the command buffer must retain its resources, also the default: scratch memory
/// is allocated for each call and released when the command buffer completes.
extension RadixMetalContext {
    /// Writes the running sums of `input` to `output`, which may be the same buffer.
    public func encodeScan(_ input: MTLBuffer, to output: MTLBuffer, count: Int, inclusive: Bool = false,
                           in encoder: MTLComputeCommandEncoder) throws {
        try Self.validate(count: count, buffers: input, output)
        guard count > 0 else { return }
        let blocks = Self.blocks(count)
        let blockSums = try makeBuffer(count: blocks)
        encoder.setBuffers(input, output, blockSums)
        encoder.setParameters(ScanParams(count: UInt32(count), inclusive: inclusive ? 1 : 0), index: 3)
        dispatchBlocks(.scanBlock, count: count, in: encoder)

        if blocks > 1 {
            try encodeScan(blockSums, to: blockSums, count: blocks, in: encoder)
            encoder.setBuffers(output, blockSums)
            dispatchThreads(.scanAddOffsets, count: count, in: encoder)
        }
    }

    /// Writes the sum of `input`, modulo 2^32, to the first element of `output`.
    public func encodeReduceSum(_ input: MTLBuffer, to output: MTLBuffer, count: Int,
                                in encoder: MTLComputeCommandEncoder) throws {
        try Self.validate(count: count, buffers: input)
        try Self.validateReduction(count: count, outputs: output)
        var source = input
        var remaining = count
        repeat {
            let blocks = Self.blocks(remaining)
            let target = blocks == 1 ? output : try makeBuffer(count: blocks)
            encoder.setBuffers(source, target)
            encoder.setParameters(UInt32(remaining), index: 2)
            dispatchBlocks(.reduceSum, count: remaining, in: encoder)
            source = target
            remaining = blocks
        } while remaining > 1
    }

    /// Writes the smallest and largest value of `input` to the first elements of two buffers.
    public func encodeReduceMinMax(_ input: MTLBuffer, minimum: MTLBuffer, maximum: MTLBuffer, count: Int,
                                   in encoder: MTLComputeCommandEncoder) throws {
        try Self.validate(count: count, buffers: input)
        try Self.validateReduction(count: count, outputs: minimum, maximum)
        var minima = input
        var maxima = input
        var remaining = count
        repeat {
            let blocks = Self.blocks(remaining)
            let outMinima = blocks == 1 ? minimum : try makeBuffer(count: blocks)
            let outMaxima = blocks == 1 ? maximum : try makeBuffer(count: blocks)
            encoder.setBuffers(minima, maxima, outMinima, outMaxima)
            encoder.setParameters(UInt32(remaining), index: 4)
            dispatchBlocks(.reduceMinMax, count: remaining, in: encoder)
            (minima, maxima) = (outMinima, outMaxima)
            remaining = blocks
        } while remaining > 1
    }

    private static func validateReduction(count: Int, outputs: MTLBuffer...) throws {
        guard count > 0 else { throw RadixMetalError.invalidInput("cannot reduce an empty buffer") }
        for output in outputs {
            try validate(count: 1, buffers: output)
        }
    }

    /// Copies the elements that match the predicate to the front of `output`, in their original
    /// order. The first element of `keptCount` receives their number.
    public func encodeCompact(_ input: MTLBuffer, to output: MTLBuffer, keptCount: MTLBuffer, count: Int,
                              keeping predicate: CompactionPredicate, in encoder: MTLComputeCommandEncoder) throws {
        try Self.validate(count: count, buffers: input, output)
        try Self.validate(count: 1, buffers: keptCount)
        guard count < Self.maximumCount else {
            throw RadixMetalError.invalidInput("compaction handles fewer than \(Self.maximumCount) elements")
        }
        // One flag more than there are elements; its scanned value is the number of kept elements.
        let flags = try makeBuffer(count: count + 1)
        let offsets = try makeBuffer(count: count + 1)
        encoder.setBuffers(input, flags)
        encoder.setParameters(CompactParams(count: count, predicate: predicate), index: 2)
        dispatchThreads(.compactFlag, count: count + 1, in: encoder)
        try encodeScan(flags, to: offsets, count: count + 1, in: encoder)
        if count > 0 {
            encoder.setBuffers(input, flags, offsets, output)
            dispatchThreads(.compactScatter, count: count, in: encoder)
        }
        // A one-element sum copies the total out without ending the compute encoder.
        encoder.setBuffer(offsets, offset: count * MemoryLayout<UInt32>.stride, index: 0)
        encoder.setBuffer(keptCount, offset: 0, index: 1)
        encoder.setParameters(UInt32(1), index: 2)
        dispatchBlocks(.reduceSum, count: 1, in: encoder)
    }

    /// Sorts `keys` in place in ascending order and moves `values` along. The sort is stable.
    ///
    /// `keyBits` is the number of low key bits that can be set. A smaller value takes fewer passes.
    public func encodeSort(keys: MTLBuffer, values: MTLBuffer? = nil, count: Int, keyBits: Int = 32,
                           in encoder: MTLComputeCommandEncoder) throws {
        try Self.validate(count: count, buffers: keys, values)
        guard (0...32).contains(keyBits) else {
            throw RadixMetalError.invalidInput("keyBits must be between 0 and 32, got \(keyBits)")
        }
        guard count > 1, keyBits > 0 else { return }
        var source = (keys: keys, values: values)
        var target = (keys: try makeBuffer(count: count), values: try values.map { _ in try makeBuffer(count: count) })
        let counts = try makeBuffer(count: 16 * Self.blocks(count))
        // Steps of two passes leave the result in the caller's buffers.
        for byteShift in stride(from: 0, to: keyBits, by: 8) {
            for shift in [byteShift, byteShift + 4] {
                try encodePass(shift: shift, from: source, to: target, counts: counts, count: count, in: encoder)
                swap(&source, &target)
            }
        }
    }

    /// One stable pass over four key bits.
    func encodePass(shift: Int, from source: (keys: MTLBuffer, values: MTLBuffer?),
                    to target: (keys: MTLBuffer, values: MTLBuffer?), counts: MTLBuffer, count: Int,
                    in encoder: MTLComputeCommandEncoder) throws {
        let blocks = Self.blocks(count)
        let params = RadixParams(count: UInt32(count), blocks: UInt32(blocks), shift: UInt32(shift))
        encoder.setBuffers(source.keys, counts)
        encoder.setParameters(params, index: 2)
        dispatchBlocks(.radixHistogram, count: count, in: encoder)

        try encodeScan(counts, to: counts, count: 16 * blocks, in: encoder)

        encoder.setBuffers(source.keys, target.keys, counts)
        encoder.setParameters(params, index: 3)
        if let values = source.values, let outValues = target.values {
            encoder.setBuffer(values, offset: 0, index: 4)
            encoder.setBuffer(outValues, offset: 0, index: 5)
            dispatchBlocks(.radixScatterKeyValue, count: count, in: encoder)
        } else {
            dispatchBlocks(.radixScatterKeys, count: count, in: encoder)
        }
    }

    /// Sorts 32-bit floats in place in IEEE 754 total order, so -0.0 comes before +0.0.
    public func encodeSortFloats(_ values: MTLBuffer, count: Int, in encoder: MTLComputeCommandEncoder) throws {
        try Self.validate(count: count, buffers: values)
        guard count > 1 else { return }
        encoder.setBuffers(values)
        dispatchThreads(.flipFloat, count: count, in: encoder)
        try encodeSort(keys: values, count: count, in: encoder)
        encoder.setBuffers(values)
        dispatchThreads(.unflipFloat, count: count, in: encoder)
    }
}
