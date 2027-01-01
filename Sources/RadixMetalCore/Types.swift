public struct MinMax: Equatable, Sendable {
    public var min: UInt32
    public var max: UInt32

    public init(min: UInt32, max: UInt32) {
        self.min = min
        self.max = max
    }
}

/// Chooses the elements that stream compaction keeps.
public enum CompactionPredicate: Equatable, Sendable {
    case inside(ClosedRange<UInt32>)
    case outside(ClosedRange<UInt32>)
    /// Keeps values for which `value & mask == equals`.
    case masked(mask: UInt32, equals: UInt32)

    public func keeps(_ value: UInt32) -> Bool {
        switch self {
        case .inside(let range): return range.contains(value)
        case .outside(let range): return !range.contains(value)
        case .masked(let mask, let equals): return value & mask == equals
        }
    }
}

/// The keys and values after one 4-bit pass of the radix sort.
public struct RadixPass: Equatable, Sendable {
    /// The lowest of the four key bits that this pass sorted by.
    public var shift: Int
    public var keys: [UInt32]
    public var values: [UInt32]

    public init(shift: Int, keys: [UInt32], values: [UInt32]) {
        self.shift = shift
        self.keys = keys
        self.values = values
    }
}
