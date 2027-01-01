import Metal

/// Array versions of the primitives. Each waits for the GPU.
extension RadixMetalContext {
    /// Element `i` of the result is the sum of the elements before `i`. Sums wrap modulo 2^32.
    public func exclusiveScan(_ values: [UInt32]) throws -> [UInt32] {
        try scan(values, inclusive: false)
    }

    /// Element `i` of the result is the sum of the elements up to and including `i`, modulo 2^32.
    public func inclusiveScan(_ values: [UInt32]) throws -> [UInt32] {
        try scan(values, inclusive: true)
    }

    private func scan(_ values: [UInt32], inclusive: Bool) throws -> [UInt32] {
        guard !values.isEmpty else { return [] }
        let buffer = try makeBuffer(values)
        try run { try encodeScan(buffer, to: buffer, count: values.count, inclusive: inclusive, in: $0) }
        return read(buffer, count: values.count)
    }

    /// The sum of all values, modulo 2^32.
    public func reduceSum(_ values: [UInt32]) throws -> UInt32 {
        guard !values.isEmpty else { return 0 }
        let input = try makeBuffer(values)
        let output = try makeBuffer(count: 1, options: .storageModeShared)
        try run { try encodeReduceSum(input, to: output, count: values.count, in: $0) }
        return read(output, count: 1)[0]
    }

    /// The smallest and largest value, or nil for an empty array.
    public func reduceMinMax(_ values: [UInt32]) throws -> MinMax? {
        guard !values.isEmpty else { return nil }
        let input = try makeBuffer(values)
        let minimum = try makeBuffer(count: 1, options: .storageModeShared)
        let maximum = try makeBuffer(count: 1, options: .storageModeShared)
        try run { try encodeReduceMinMax(input, minimum: minimum, maximum: maximum, count: values.count, in: $0) }
        return MinMax(min: read(minimum, count: 1)[0], max: read(maximum, count: 1)[0])
    }

    /// The values that match the predicate, in their original order.
    public func streamCompact(_ values: [UInt32], keeping predicate: CompactionPredicate) throws -> [UInt32] {
        guard !values.isEmpty else { return [] }
        let input = try makeBuffer(values)
        let output = try makeBuffer(count: values.count, options: .storageModeShared)
        let kept = try makeBuffer(count: 1, options: .storageModeShared)
        try run {
            try encodeCompact(input, to: output, keptCount: kept, count: values.count, keeping: predicate, in: $0)
        }
        return read(output, count: Int(read(kept, count: 1, as: UInt32.self)[0]))
    }

    public func radixSortUInt32(_ keys: [UInt32]) throws -> [UInt32] {
        guard !keys.isEmpty else { return [] }
        let buffer = try makeBuffer(keys)
        try run { try encodeSort(keys: buffer, count: keys.count, in: $0) }
        return read(buffer, count: keys.count)
    }

    /// Sorts pairs by key. Pairs with equal keys keep their order.
    public func radixSortKeyValue(keys: [UInt32], values: [UInt32]) throws -> (keys: [UInt32], values: [UInt32]) {
        try Self.validatePairs(keys, values)
        guard !keys.isEmpty else { return ([], []) }
        let keyBuffer = try makeBuffer(keys)
        let valueBuffer = try makeBuffer(values)
        try run { try encodeSort(keys: keyBuffer, values: valueBuffer, count: keys.count, in: $0) }
        return (read(keyBuffer, count: keys.count), read(valueBuffer, count: keys.count))
    }

    /// Sorts in IEEE 754 total order: negative NaNs first, -0.0 before +0.0, positive NaNs last.
    public func radixSortFloat(_ values: [Float]) throws -> [Float] {
        guard !values.isEmpty else { return [] }
        let buffer = try makeBuffer(values)
        try run { try encodeSortFloats(buffer, count: values.count, in: $0) }
        return read(buffer, count: values.count)
    }

    /// Sorts pairs and returns their order after each of the eight 4-bit passes.
    public func radixSortPasses(keys: [UInt32], values: [UInt32]) throws -> [RadixPass] {
        try Self.validatePairs(keys, values)
        let shifts = stride(from: 0, to: 32, by: 4)
        guard !keys.isEmpty else { return shifts.map { RadixPass(shift: $0, keys: [], values: []) } }
        let count = keys.count
        let counts = try makeBuffer(count: 16 * Self.blocks(count))
        var source = (keys: try makeBuffer(keys), values: try makeBuffer(values))
        return try shifts.map { shift in
            let target = (keys: try makeBuffer(count: count, options: .storageModeShared),
                          values: try makeBuffer(count: count, options: .storageModeShared))
            try run {
                try encodePass(shift: shift, from: (source.keys, source.values), to: (target.keys, target.values),
                               counts: counts, count: count, in: $0)
            }
            source = target
            return RadixPass(shift: shift, keys: read(target.keys, count: count), values: read(target.values, count: count))
        }
    }

    private static func validatePairs(_ keys: [UInt32], _ values: [UInt32]) throws {
        guard keys.count == values.count else {
            throw RadixMetalError.invalidInput("\(keys.count) keys but \(values.count) values")
        }
    }

    /// The number of other positions within `radius` of each position, found with a hash grid whose
    /// cells are as wide as the radius.
    public func spatialHashNeighbors(_ positions: [SIMD2<Float>], radius: Float) throws -> [UInt32] {
        try SpatialHashGrid(context: self, positions: positions, cellSize: radius).neighborCounts(radius: radius)
    }
}
