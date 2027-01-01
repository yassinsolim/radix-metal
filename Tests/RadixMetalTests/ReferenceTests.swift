import RadixMetalCore
import XCTest

/// Hand-written expectations for the CPU reference, which defines the correct GPU result.
final class ReferenceTests: XCTestCase {
    func testScans() {
        XCTAssertEqual(Reference.exclusiveScan([3, 1, 4, 1]), [0, 3, 4, 8])
        XCTAssertEqual(Reference.inclusiveScan([3, 1, 4, 1]), [3, 4, 8, 9])
        XCTAssertEqual(Reference.inclusiveScan([.max, 2]), [.max, 1], "sums wrap")
    }

    func testReductions() {
        XCTAssertEqual(Reference.reduceSum([.max, 3]), 2)
        XCTAssertEqual(Reference.reduceMinMax([5, 2, 9]), MinMax(min: 2, max: 9))
        XCTAssertNil(Reference.reduceMinMax([]))
    }

    func testCompactionPredicates() {
        let values: [UInt32] = [9, 2, 7, 4, 2]
        XCTAssertEqual(Reference.streamCompact(values, keeping: .inside(2...4)), [2, 4, 2])
        XCTAssertEqual(Reference.streamCompact(values, keeping: .outside(2...4)), [9, 7])
        XCTAssertEqual(Reference.streamCompact(values, keeping: .masked(mask: 3, equals: 1)), [9])
    }

    func testKeyValueSortIsStable() {
        let sorted = Reference.sort(keys: [2, 1, 2, 1], values: [10, 11, 12, 13])
        XCTAssertEqual(sorted.keys, [1, 1, 2, 2])
        XCTAssertEqual(sorted.values, [11, 13, 10, 12])
    }

    func testFloatOrder() {
        let expected = FloatPattern.specials.map(\.bitPattern)
        XCTAssertEqual(Reference.sort(FloatPattern.specials.reversed()).map(\.bitPattern), expected)
    }

    func testRadixPassesEndSorted() {
        var generator = SeededGenerator(seed: 3)
        let keys = KeyPattern.random.keys(count: 300, using: &generator)
        let values = keys.indices.map { UInt32($0) }
        let passes = Reference.radixPasses(keys: keys, values: values)
        XCTAssertEqual(passes.map(\.shift), [0, 4, 8, 12, 16, 20, 24, 28])
        XCTAssertEqual(passes.last?.keys, Reference.sort(keys))
        XCTAssertEqual(passes.last?.values, Reference.sort(keys: keys, values: values).values)
    }

    func testNeighborsIncludeTheExactRadiusAndExcludeSelf() {
        let points: [SIMD2<Float>] = [[0, 0], [3, 4], [0, 5.001], [0, 0]]
        XCTAssertEqual(Reference.neighborCounts(points, radius: 5), [2, 3, 1, 2])
        XCTAssertEqual(Reference.neighbors(of: [0, 0], in: points, radius: 5), [0, 1, 3])
    }
}
