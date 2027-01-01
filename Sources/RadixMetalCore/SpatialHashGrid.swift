import Metal

private struct GridParams {
    var count: UInt32
    var bucketMask: UInt32
    var inverseCellSize: Float
    var reach: Float = 0
    var radiusSquared: Float = 0
}

/// A hash grid over fixed 2D positions, built and searched on the GPU.
///
/// Particles are sorted by the hash of their cell. Each bucket then is a range of the sorted
/// order. Distinct cells can share a bucket, which the search accounts for, so results are exact.
public final class SpatialHashGrid: @unchecked Sendable {
    /// The largest supported radius, in cells.
    public static let maximumRadiusInCells: Float = 4

    public let count: Int
    public let cellSize: Float
    public let bucketCount: Int

    private struct Buffers {
        var positions: MTLBuffer
        var sortedIndices: MTLBuffer
        var ranges: MTLBuffer
    }

    private let context: RadixMetalContext
    private let inverseCellSize: Float
    /// nil when there are no positions.
    private let buffers: Buffers?

    /// Choose a cell size close to the radius you will search with.
    public init(context: RadixMetalContext, positions: [SIMD2<Float>], cellSize: Float) throws {
        let inverse = 1 / cellSize
        guard cellSize > 0, cellSize.isNormal, inverse.isNormal else {
            throw RadixMetalError.invalidInput("unusable cell size \(cellSize)")
        }
        guard positions.allSatisfy({ Self.isInside($0, inverse) }) else {
            throw RadixMetalError.invalidInput("positions must be finite and within 2^30 cells of the origin")
        }
        self.context = context
        self.cellSize = cellSize
        inverseCellSize = inverse
        count = positions.count
        let bucketBits = positions.count > 1 ? Int.bitWidth - (positions.count - 1).leadingZeroBitCount : 0
        bucketCount = 1 << bucketBits
        guard !positions.isEmpty else {
            buffers = nil
            return
        }

        let positionBuffer = try context.makeBuffer(positions)
        let hashes = try context.makeBuffer(count: positions.count)
        let indices = try context.makeBuffer(count: positions.count)
        let ranges = try context.makeBuffer(count: 2 * bucketCount)
        let params = GridParams(
            count: UInt32(positions.count), bucketMask: UInt32(bucketCount - 1), inverseCellSize: inverse)
        try context.runCommands { commands in
            guard let blit = commands.makeBlitCommandEncoder() else {
                throw RadixMetalError.commandFailed("no blit encoder")
            }
            blit.fill(buffer: ranges, range: 0..<ranges.length, value: 0)
            blit.endEncoding()

            guard let encoder = commands.makeComputeCommandEncoder() else {
                throw RadixMetalError.commandFailed("no compute encoder")
            }
            defer { encoder.endEncoding() }
            encoder.setBuffers(positionBuffer, hashes, indices)
            encoder.setParameters(params, index: 3)
            context.dispatchThreads(.spatialHash, count: positions.count, in: encoder)
            try context.encodeSort(
                keys: hashes, values: indices, count: positions.count, keyBits: bucketBits, in: encoder)
            encoder.setBuffers(hashes, ranges)
            encoder.setParameters(params, index: 2)
            context.dispatchThreads(.spatialRanges, count: positions.count, in: encoder)
        }
        buffers = Buffers(positions: positionBuffer, sortedIndices: indices, ranges: ranges)
    }

    /// The number of other positions within `radius` of each position, in the original order.
    public func neighborCounts(radius: Float) throws -> [UInt32] {
        let params = try parameters(radius: radius)
        guard let buffers else { return [] }
        let output = try context.makeBuffer(count: count, options: .storageModeShared)
        try context.run { encoder in
            encoder.setBuffers(buffers.positions, buffers.sortedIndices, buffers.ranges, output)
            encoder.setParameters(params, index: 4)
            context.dispatchThreads(.spatialCount, count: count, in: encoder)
        }
        return context.read(output, count: count)
    }

    /// The indices of the positions within `radius` of any point, in ascending order.
    public func neighbors(of point: SIMD2<Float>, radius: Float) throws -> [UInt32] {
        let params = try parameters(radius: radius)
        guard Self.isInside(point, inverseCellSize) else {
            throw RadixMetalError.invalidInput("the point must be finite and within 2^30 cells of the origin")
        }
        guard let buffers else { return [] }
        let output = try context.makeBuffer(count: count + 1, options: .storageModeShared)
        try context.run { encoder in
            encoder.setBuffers(buffers.positions, buffers.sortedIndices, buffers.ranges, output)
            encoder.setParameters(params, index: 4)
            encoder.setParameters(point, index: 5)
            context.dispatchThreads(.spatialList, count: 1, in: encoder)
        }
        let found = Int(context.read(output, count: 1, as: UInt32.self)[0])
        return context.read(output, count: found + 1, as: UInt32.self).dropFirst().sorted()
    }

    private func parameters(radius: Float) throws -> GridParams {
        guard radius > 0, (radius * radius).isNormal, radius <= Self.maximumRadiusInCells * cellSize else {
            throw RadixMetalError.invalidInput("""
                the radius must be positive and at most \(Self.maximumRadiusInCells) cells \
                of \(cellSize), got \(radius)
                """)
        }
        // A computed distance can round down to the radius. The margin covers that error, and
        // because rounding, scaling and floor all preserve order, every particle that passes the
        // distance test lies in a visited cell.
        return GridParams(
            count: UInt32(count), bucketMask: UInt32(bucketCount - 1), inverseCellSize: inverseCellSize,
            reach: radius * (1 + 8 * Float.ulpOfOne), radiusSquared: radius * radius)
    }

    private static func isInside(_ point: SIMD2<Float>, _ inverseCellSize: Float) -> Bool {
        // False for NaN as well.
        abs(point.x) * inverseCellSize < 0x1p30 && abs(point.y) * inverseCellSize < 0x1p30
    }
}
