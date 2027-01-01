/// SplitMix64. The same seed always gives the same inputs, so a failure can be repeated.
public struct SeededGenerator: RandomNumberGenerator, Sendable {
    private var state: UInt64

    public init(seed: UInt64) {
        state = seed
    }

    public mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }
}

public enum KeyPattern: String, CaseIterable, Sendable {
    case random
    case zero = "all zero"
    case equal = "all equal"
    case sorted
    case reversed
    case duplicates = "many duplicates"

    public func keys(count: Int, using generator: inout SeededGenerator) -> [UInt32] {
        switch self {
        case .random: return Self.random(count, &generator)
        case .zero: return [UInt32](repeating: 0, count: count)
        case .equal: return [UInt32](repeating: .max, count: count)
        case .sorted: return Self.random(count, &generator).sorted()
        case .reversed: return Self.random(count, &generator).sorted(by: >)
        // Five distinct keys that differ in every digit.
        case .duplicates: return Self.random(count, &generator).map { ($0 % 5) &* 0x3333_3333 }
        }
    }

    private static func random(_ count: Int, _ generator: inout SeededGenerator) -> [UInt32] {
        (0..<count).map { _ in UInt32(truncatingIfNeeded: generator.next()) }
    }
}

public enum FloatPattern: String, CaseIterable, Sendable {
    /// Any bit pattern, which includes NaNs, infinities and subnormals.
    case bits = "random bits"
    case finite = "random finite"
    case special = "special values"
    case zeros = "signed zeros"
    case sorted
    case reversed

    public static let specials: [Float] = [
        Float(bitPattern: 0xFFC0_0000), // NaN with the sign bit set; -Float.nan does not guarantee it
        -.infinity, -.greatestFiniteMagnitude, -1, -.leastNormalMagnitude, -.leastNonzeroMagnitude, -0.0,
        0.0, .leastNonzeroMagnitude, .leastNormalMagnitude, 1, .greatestFiniteMagnitude, .infinity,
        Float(bitPattern: 0x7FC0_0000),
    ]

    public func values(count: Int, using generator: inout SeededGenerator) -> [Float] {
        switch self {
        case .bits:
            return (0..<count).map { _ in Float(bitPattern: UInt32(truncatingIfNeeded: generator.next())) }
        case .finite: return Self.finite(count, &generator)
        case .special: return (0..<count).map { _ in Self.specials.randomElement(using: &generator)! }
        case .zeros: return (0..<count).map { _ in Bool.random(using: &generator) ? 0.0 : -0.0 }
        case .sorted: return Self.finite(count, &generator).sorted()
        case .reversed: return Self.finite(count, &generator).sorted(by: >)
        }
    }

    private static func finite(_ count: Int, _ generator: inout SeededGenerator) -> [Float] {
        (0..<count).map { _ in Float.random(in: -1000...1000, using: &generator) }
    }
}

public enum PointPattern: String, CaseIterable, Sendable {
    case uniform
    case clustered
    /// Neighbours lie at exactly the radius.
    case lattice
    case coincident
    /// Far from the origin, where positions are coarse.
    case distant

    /// Points for a search with radius 1, with about ten neighbours each where density is even.
    public func points(count: Int, using generator: inout SeededGenerator) -> [SIMD2<Float>] {
        let halfSide: Float = (Float(count) * 0.3).squareRoot() / 2
        func square(_ half: Float) -> SIMD2<Float> {
            let x = Float.random(in: -half...half, using: &generator)
            let y = Float.random(in: -half...half, using: &generator)
            return SIMD2<Float>(x, y)
        }
        switch self {
        case .uniform: return (0..<count).map { _ in square(halfSide) }
        case .clustered:
            let centres = (0..<max(1, count / 64)).map { _ in square(4 * halfSide) }
            return (0..<count).map { _ in
                let offset = square(1)
                return centres.randomElement(using: &generator)! + offset
            }
        case .lattice:
            let columns = max(1, Int(Float(count).squareRoot()))
            return (0..<count).map { index in
                let x = Float(index % columns - columns / 2)
                let y = Float(index / columns - columns / 2)
                return SIMD2<Float>(x, y)
            }
        case .coincident: return [SIMD2<Float>](repeating: SIMD2(-0.25, 3), count: count)
        case .distant: return (0..<count).map { _ in square(halfSide) + SIMD2<Float>(100_000, -250_000) }
        }
    }
}
