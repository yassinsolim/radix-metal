/// Compares every primitive on the GPU with the CPU reference, bit for bit.
public struct VerificationSuite: Sendable {
    public enum Check: String, CaseIterable, Sendable {
        case exclusiveScan = "Exclusive scan"
        case inclusiveScan = "Inclusive scan"
        case reduceSum = "Reduce sum"
        case reduceMinMax = "Reduce min/max"
        case streamCompact = "Stream compaction"
        case sortUInt32 = "Radix sort UInt32"
        case sortKeyValue = "Radix sort key-value"
        case sortFloat = "Radix sort Float"
        case spatialHash = "Spatial hash neighbors"
    }

    public struct Result: Sendable {
        public let check: Check
        /// Inputs compared.
        public internal(set) var cases = 0
        /// Input elements over all cases.
        public internal(set) var elements = 0
        /// One line per input whose result differed.
        public internal(set) var failures: [String] = []

        public var passed: Bool { cases > 0 && failures.isEmpty }
    }

    /// Around the SIMD-group width, the digit count, the block size and powers of the block size.
    public static let edgeSizes = [
        0, 1, 2, 7, 31, 32, 33, 255, 256, 257, 1023, 1024, 1025, 4096, 65536, 65537, 262_144,
    ]

    public var sizes: [Int]
    /// The reference compares all pairs, so these must stay smaller.
    public var spatialSizes: [Int]
    /// Extra inputs of random length up to 5000.
    public var fuzzCases: Int
    /// Adds one random input of 10,000,019 elements, which needs three scan levels, or of 1,048,577
    /// elements for the sorts.
    public var includesLargeInputs: Bool
    public var seed: UInt64

    public init(sizes: [Int] = edgeSizes, spatialSizes: [Int] = [0, 1, 2, 31, 32, 33, 257, 1024, 4096],
                fuzzCases: Int = 20, includesLargeInputs: Bool = false, seed: UInt64 = 1) {
        self.sizes = sizes
        self.spatialSizes = spatialSizes
        self.fuzzCases = fuzzCases
        self.includesLargeInputs = includesLargeInputs
        self.seed = seed
    }

    /// A GPU error counts as a failure of the case.
    public func run(_ check: Check, on context: RadixMetalContext) -> Result {
        switch check {
        case .exclusiveScan:
            return runKeys(check, large: 10_000_019) { keys, _ in
                mismatch(try context.exclusiveScan(keys), Reference.exclusiveScan(keys))
            }
        case .inclusiveScan:
            return runKeys(check, large: 10_000_019) { keys, _ in
                mismatch(try context.inclusiveScan(keys), Reference.inclusiveScan(keys))
            }
        case .reduceSum:
            return runKeys(check, large: 10_000_019) { keys, _ in
                mismatch([try context.reduceSum(keys)], [Reference.reduceSum(keys)])
            }
        case .reduceMinMax:
            return runKeys(check, large: 10_000_019) { keys, _ in
                let gpu = try context.reduceMinMax(keys)
                let expected = Reference.reduceMinMax(keys)
                return gpu == expected ? nil : "got \(String(describing: gpu)), expected \(String(describing: expected))"
            }
        case .streamCompact:
            return runKeys(check, large: 10_000_019) { keys, generator in
                let bounds = [generator.next(), generator.next()].map { UInt32(truncatingIfNeeded: $0) }.sorted()
                let predicates: [CompactionPredicate] = [
                    .inside(bounds[0]...bounds[1]), .outside(bounds[0]...bounds[1]), .masked(mask: 1, equals: 1),
                    .inside(0...UInt32.max), .outside(0...UInt32.max),
                ]
                for predicate in predicates {
                    let gpu = try context.streamCompact(keys, keeping: predicate)
                    if let difference = mismatch(gpu, Reference.streamCompact(keys, keeping: predicate)) {
                        return "\(predicate): \(difference)"
                    }
                }
                return nil
            }
        case .sortUInt32:
            return runKeys(check, large: 1_048_577) { keys, _ in
                mismatch(try context.radixSortUInt32(keys), Reference.sort(keys))
            }
        case .sortKeyValue:
            return runKeys(check, large: 1_048_577) { keys, _ in
                // Each value is its original position, so any change of order among equal keys shows.
                let values = keys.indices.map { UInt32($0) }
                let gpu = try context.radixSortKeyValue(keys: keys, values: values)
                let expected = Reference.sort(keys: keys, values: values)
                return mismatch(gpu.keys, expected.keys).map { "keys: \($0)" }
                    ?? mismatch(gpu.values, expected.values).map { "values: \($0)" }
            }
        case .sortFloat:
            return runCases(check, patterns: FloatPattern.allCases, sizes: sizes, large: 1_048_577) {
                pattern, count, generator in
                let values = pattern.values(count: count, using: &generator)
                return mismatch(try context.radixSortFloat(values).map(\.bitPattern),
                                Reference.sort(values).map(\.bitPattern))
            }
        case .spatialHash:
            return runCases(check, patterns: PointPattern.allCases, sizes: spatialSizes, large: nil) {
                pattern, count, generator in
                let points = pattern.points(count: count, using: &generator)
                // One cell per radius, then cells smaller and larger than the radius.
                for (cellSize, radius) in [(1, 1), (0.3, 1), (2.5, 1)] as [(Float, Float)] {
                    let grid = try SpatialHashGrid(context: context, positions: points, cellSize: cellSize)
                    let expected = Reference.neighborCounts(points, radius: radius)
                    if let difference = mismatch(try grid.neighborCounts(radius: radius), expected) {
                        return "cell size \(cellSize): \(difference)"
                    }
                    let query = (points.first ?? .zero) + SIMD2(0.4, -0.3)
                    if let difference = mismatch(try grid.neighbors(of: query, radius: radius),
                                                 Reference.neighbors(of: query, in: points, radius: radius)) {
                        return "point query with cell size \(cellSize): \(difference)"
                    }
                }
                return nil
            }
        }
    }

    private func runKeys(_ check: Check, large: Int,
                         _ body: ([UInt32], inout SeededGenerator) throws -> String?) -> Result {
        runCases(check, patterns: KeyPattern.allCases, sizes: sizes, large: large) { pattern, count, generator in
            try body(pattern.keys(count: count, using: &generator), &generator)
        }
    }

    private func runCases<Pattern: RawRepresentable<String>>(
        _ check: Check, patterns: [Pattern], sizes: [Int], large: Int?,
        _ body: (Pattern, Int, inout SeededGenerator) throws -> String?
    ) -> Result {
        var generator = SeededGenerator(seed: seed)
        var inputs = sizes.flatMap { size in patterns.map { (pattern: $0, count: size) } }
        for _ in 0..<fuzzCases {
            let largest = check == .spatialHash ? 1000 : 5000
            inputs.append((patterns.randomElement(using: &generator)!, Int.random(in: 0...largest, using: &generator)))
        }
        if includesLargeInputs, let large {
            inputs.append((patterns[0], large))
        }

        var result = Result(check: check)
        for (pattern, count) in inputs {
            result.cases += 1
            result.elements += count
            do {
                if let difference = try body(pattern, count, &generator) {
                    result.failures.append("\(count) elements, \(pattern.rawValue): \(difference)")
                }
            } catch {
                result.failures.append("\(count) elements, \(pattern.rawValue): \(error)")
            }
        }
        return result
    }
}

/// Describes the first difference, or returns nil for equal arrays.
private func mismatch(_ gpu: [UInt32], _ expected: [UInt32]) -> String? {
    if gpu == expected { return nil }
    guard gpu.count == expected.count else { return "got \(gpu.count) values, expected \(expected.count)" }
    let index = gpu.indices.first { gpu[$0] != expected[$0] }!
    return "got \(gpu[index]) at \(index), expected \(expected[index])"
}
