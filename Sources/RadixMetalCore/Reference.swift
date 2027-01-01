/// Plain CPU versions of every primitive. They define the correct result, so they share no method
/// with the GPU kernels where a simpler one exists.
public enum Reference {
    public static func exclusiveScan(_ values: [UInt32]) -> [UInt32] {
        var running: UInt32 = 0
        return values.map { value in
            defer { running &+= value }
            return running
        }
    }

    public static func inclusiveScan(_ values: [UInt32]) -> [UInt32] {
        var running: UInt32 = 0
        return values.map { value in
            running &+= value
            return running
        }
    }

    public static func reduceSum(_ values: [UInt32]) -> UInt32 {
        values.reduce(0, &+)
    }

    public static func reduceMinMax(_ values: [UInt32]) -> MinMax? {
        guard let low = values.min(), let high = values.max() else { return nil }
        return MinMax(min: low, max: high)
    }

    public static func streamCompact(_ values: [UInt32], keeping predicate: CompactionPredicate) -> [UInt32] {
        values.filter(predicate.keeps)
    }

    public static func sort(_ keys: [UInt32]) -> [UInt32] {
        keys.sorted()
    }

    /// Stable: pairs with equal keys keep their order.
    public static func sort(keys: [UInt32], values: [UInt32]) -> (keys: [UInt32], values: [UInt32]) {
        // Swift does not promise that sort is stable, so the position breaks ties.
        let order = keys.indices.sorted { (keys[$0], $0) < (keys[$1], $1) }
        return (order.map { keys[$0] }, order.map { values[$0] })
    }

    /// IEEE 754 total order: -NaN, -infinity, ..., -0.0, +0.0, ..., +infinity, +NaN.
    public static func sort(_ values: [Float]) -> [Float] {
        values.sorted { !$1.isTotallyOrdered(belowOrEqualTo: $0) }
    }

    /// Every intermediate state of a least-significant-digit radix sort with 4-bit digits.
    public static func radixPasses(keys: [UInt32], values: [UInt32]) -> [RadixPass] {
        var pass = RadixPass(shift: 0, keys: keys, values: values)
        return stride(from: 0, to: 32, by: 4).map { shift in
            var buckets = [[Int]](repeating: [], count: 16)
            for (index, key) in pass.keys.enumerated() {
                buckets[Int(key >> UInt32(shift)) & 15].append(index)
            }
            let order = buckets.joined()
            pass = RadixPass(shift: shift, keys: order.map { pass.keys[$0] }, values: order.map { pass.values[$0] })
            return pass
        }
    }

    /// Compares every pair.
    public static func neighborCounts(_ positions: [SIMD2<Float>], radius: Float) -> [UInt32] {
        let radiusSquared = radius * radius
        return positions.withUnsafeBufferPointer { points in
            var counts = [UInt32](repeating: 0, count: points.count)
            for i in points.indices {
                var count: UInt32 = 0
                for j in points.indices where j != i && isWithin(points[j], points[i], radiusSquared) {
                    count += 1
                }
                counts[i] = count
            }
            return counts
        }
    }

    /// The indices of the positions within `radius` of `point`, in ascending order.
    public static func neighbors(of point: SIMD2<Float>, in positions: [SIMD2<Float>], radius: Float) -> [UInt32] {
        positions.indices.filter { isWithin(positions[$0], point, radius * radius) }.map(UInt32.init)
    }

    /// Rounds in the same places as the GPU kernel.
    @inline(__always)
    private static func isWithin(_ a: SIMD2<Float>, _ b: SIMD2<Float>, _ radiusSquared: Float) -> Bool {
        let dx = a.x - b.x
        let dy = a.y - b.y
        return (dy * dy).addingProduct(dx, dx) <= radiusSquared
    }
}
