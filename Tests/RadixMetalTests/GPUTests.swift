import Metal
import RadixMetalCore
import RadixMetalShaders
import XCTest

/// Set RADIX_REQUIRE_GPU to fail rather than skip on a machine without a Metal GPU. Set
/// RADIX_METALLIB to test a precompiled library.
final class GPUTests: XCTestCase {
    private func makeContext(_ library: RadixMetalContext.Library = .bundledSource) throws -> RadixMetalContext {
        if MTLCreateSystemDefaultDevice() == nil, ProcessInfo.processInfo.environment["RADIX_REQUIRE_GPU"] == nil {
            throw XCTSkip("no Metal GPU")
        }
        return try RadixMetalContext(library: library)
    }

    private func assertBitExact(_ check: VerificationSuite.Check, file: StaticString = #filePath,
                                line: UInt = #line) throws {
        let result = VerificationSuite().run(check, on: try makeContext())
        XCTAssertTrue(result.passed, result.failures.prefix(5).joined(separator: "\n"), file: file, line: line)
    }

    // MARK: Parity over all edge sizes, input patterns and random lengths

    func testExclusiveScan() throws { try assertBitExact(.exclusiveScan) }
    func testInclusiveScan() throws { try assertBitExact(.inclusiveScan) }
    func testReduceSum() throws { try assertBitExact(.reduceSum) }
    func testReduceMinMax() throws { try assertBitExact(.reduceMinMax) }
    func testStreamCompaction() throws { try assertBitExact(.streamCompact) }
    func testSortUInt32() throws { try assertBitExact(.sortUInt32) }
    func testSortKeyValue() throws { try assertBitExact(.sortKeyValue) }
    func testSortFloat() throws { try assertBitExact(.sortFloat) }
    func testSpatialHashNeighbors() throws { try assertBitExact(.spatialHash) }

    func testPrecompiledLibrary() throws {
        guard let path = ProcessInfo.processInfo.environment["RADIX_METALLIB"] else {
            throw XCTSkip("RADIX_METALLIB is not set")
        }
        let context = try makeContext(.metallib(URL(fileURLWithPath: path)))
        let suite = VerificationSuite(sizes: [0, 1, 33, 1025, 65537], spatialSizes: [257])
        for check in VerificationSuite.Check.allCases {
            let result = suite.run(check, on: context)
            XCTAssertTrue(result.passed, "\(check.rawValue): \(result.failures.first ?? "")")
        }
    }

    /// The checks above are worth something only if they notice broken kernels.
    func testSuiteDetectsBrokenKernels() throws {
        let mutations: [(check: VerificationSuite.Check, original: String, broken: String)] = [
            (.exclusiveScan, "data[index] += blockOffsets[index / BLOCK_SIZE]", "data[index] += 0"),
            (.inclusiveScan, "p.inclusive != 0 ? next : running", "running"),
            (.reduceSum, "total += partials[s]", "total = partials[s]"),
            (.reduceMinMax, "high = simd_max(high)", "high = simd_min(high)"),
            (.streamCompact, "value <= p.b", "value < p.b"),
            (.sortUInt32, "min(count - first, ELEMENTS_PER_THREAD)", "min(count - first, 3u)"),
            // Keys stay sorted; only equal keys change places.
            (.sortKeyValue, "rank[j] = digit_count(own, digits[j]);",
             "{ rank[j] = 0; for (uint k = j + 1; k < valid; ++k) { rank[j] += digits[k] == digits[j] ? 1 : 0; } }"),
            (.sortFloat, "0xFFFFFFFFu : 0x80000000u);\n}\n\nkernel void unflip", "0x80000000u : 0x80000000u);\n}\n\nkernel void unflip"),
            (.spatialHash, "any(cell_of(position, p.inverseCellSize) != cell)", "false"),
            (.spatialHash, "<= p.radiusSquared", "< p.radiusSquared"),
        ]
        let source = try ShaderSource.primitives()
        let suite = VerificationSuite(sizes: [1025, 5000], spatialSizes: [1024], fuzzCases: 0)
        for (check, original, broken) in mutations {
            XCTAssertTrue(source.contains(original), "not in the source: \(original)")
            let context = try makeContext(.source(source.replacingOccurrences(of: original, with: broken)))
            XCTAssertFalse(suite.run(check, on: context).passed, "\(check.rawValue) missed: \(broken)")
        }
    }

    // MARK: Behavior outside the suite

    func testScanWithThreeLevels() throws {
        let count = 10_000_019
        let scanned = try makeContext().inclusiveScan([UInt32](repeating: 1, count: count))
        XCTAssertEqual(scanned.count, count)
        let firstWrong = scanned.withUnsafeBufferPointer { values in
            values.indices.first { values[$0] != UInt32($0 + 1) }
        }
        XCTAssertNil(firstWrong)
    }

    func testEveryRadixPassMatchesTheReference() throws {
        var generator = SeededGenerator(seed: 9)
        let keys = KeyPattern.random.keys(count: 3000, using: &generator)
        let values = keys.indices.map { UInt32($0) }
        XCTAssertEqual(try makeContext().radixSortPasses(keys: keys, values: values),
                       Reference.radixPasses(keys: keys, values: values))
    }

    /// Several primitives in one encoder must see each other's results.
    func testPrimitivesChainInOneEncoder() throws {
        let context = try makeContext()
        var generator = SeededGenerator(seed: 4)
        let input = KeyPattern.random.keys(count: 70_000, using: &generator)
        let keys = try XCTUnwrap(context.device.makeBuffer(bytes: input, length: input.count * 4))
        let scanned = try XCTUnwrap(context.device.makeBuffer(length: input.count * 4))
        let commands = try XCTUnwrap(context.commandQueue.makeCommandBuffer())
        let encoder = try XCTUnwrap(commands.makeComputeCommandEncoder())
        try context.encodeSort(keys: keys, count: input.count, in: encoder)
        try context.encodeScan(keys, to: scanned, count: input.count, in: encoder)
        encoder.endEncoding()
        commands.commit()
        commands.waitUntilCompleted()
        XCTAssertNil(commands.error)
        let result = UnsafeBufferPointer(
            start: scanned.contents().bindMemory(to: UInt32.self, capacity: input.count), count: input.count)
        XCTAssertEqual(Array(result), Reference.exclusiveScan(input.sorted()))
    }

    func testReducedKeyBits() throws {
        let context = try makeContext()
        for keyBits in [1, 4, 9, 13, 24] {
            var generator = SeededGenerator(seed: UInt64(keyBits))
            let input = KeyPattern.random.keys(count: 2000, using: &generator).map { $0 >> UInt32(32 - keyBits) }
            let keys = try XCTUnwrap(context.device.makeBuffer(bytes: input, length: input.count * 4))
            let commands = try XCTUnwrap(context.commandQueue.makeCommandBuffer())
            let encoder = try XCTUnwrap(commands.makeComputeCommandEncoder())
            try context.encodeSort(keys: keys, count: input.count, keyBits: keyBits, in: encoder)
            encoder.endEncoding()
            commands.commit()
            commands.waitUntilCompleted()
            let result = UnsafeBufferPointer(
                start: keys.contents().bindMemory(to: UInt32.self, capacity: input.count), count: input.count)
            XCTAssertEqual(Array(result), input.sorted(), "\(keyBits) bits")
        }
    }

    func testInvalidInputIsRejected() throws {
        let context = try makeContext()
        XCTAssertThrowsError(try context.radixSortKeyValue(keys: [1, 2], values: [1]))
        for radius: Float in [0, -1, .nan, .infinity, 1e-30] {
            XCTAssertThrowsError(try context.spatialHashNeighbors([[0, 0]], radius: radius), "radius \(radius)")
        }
        for point: SIMD2<Float> in [[.nan, 0], [0, .infinity], [0, 1e10]] {
            XCTAssertThrowsError(try context.spatialHashNeighbors([point], radius: 1), "point \(point)")
        }
        let grid = try SpatialHashGrid(context: context, positions: [[0, 0]], cellSize: 1)
        XCTAssertThrowsError(try grid.neighborCounts(radius: 4.5))
        XCTAssertThrowsError(try grid.neighbors(of: [.nan, 0], radius: 1))

        let buffer = try XCTUnwrap(context.device.makeBuffer(length: 16))
        let commands = try XCTUnwrap(context.commandQueue.makeCommandBuffer())
        let encoder = try XCTUnwrap(commands.makeComputeCommandEncoder())
        defer { encoder.endEncoding() }
        XCTAssertThrowsError(try context.encodeSort(keys: buffer, count: 5, in: encoder))
    }
}
