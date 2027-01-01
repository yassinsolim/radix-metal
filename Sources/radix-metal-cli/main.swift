import Foundation
import Metal
import RadixMetalCore

let usage = """
    Usage:
      radix-metal-cli verify [--require-gpu] [--seed N] [--metallib FILE]
          Compares every primitive with the CPU reference, bit for bit.
      radix-metal-cli bench [--count N] [--trials N] [--metallib FILE]
          Measures GPU time. Use a release build on a real Mac.
    """

struct UsageError: Error, CustomStringConvertible {
    let description: String
}

struct Arguments {
    var command = ""
    var requiresGPU = false
    var seed: UInt64 = 1
    var count = 1 << 20
    var trials = 10
    var library = RadixMetalContext.Library.bundledSource

    init(_ arguments: [String]) throws {
        var rest = arguments[...]
        func value<Value>(_ option: String, _ parse: (String) -> Value?) throws -> Value {
            guard let text = rest.popFirst(), let value = parse(text) else {
                throw UsageError(description: "\(option) needs a valid value")
            }
            return value
        }
        command = rest.popFirst() ?? "help"
        while let option = rest.popFirst() {
            switch (command, option) {
            case ("verify", "--require-gpu"): requiresGPU = true
            case ("verify", "--seed"): seed = try value(option) { UInt64($0) }
            case ("bench", "--count"):
                count = try value(option) { Int($0).flatMap { (1..<RadixMetalContext.maximumCount).contains($0) ? $0 : nil } }
            case ("bench", "--trials"): trials = try value(option) { Int($0).flatMap { $0 > 0 ? $0 : nil } }
            case ("verify", "--metallib"), ("bench", "--metallib"):
                library = .metallib(URL(fileURLWithPath: try value(option) { $0 }))
            default: throw UsageError(description: "unknown option \(option) for \(command)")
            }
        }
    }
}

func pad(_ text: String, _ width: Int) -> String {
    text.padding(toLength: max(width, text.count), withPad: " ", startingAt: 0)
}

/// Returns whether everything matched.
func verify(_ arguments: Arguments) throws -> Bool {
    let context: RadixMetalContext
    do {
        context = try RadixMetalContext(library: arguments.library)
    } catch RadixMetalError.noDevice where !arguments.requiresGPU {
        print("SKIPPED: no Metal GPU is available, so nothing was verified.")
        return true
    }
    print("GPU: \(context.deviceSummary)\(context.isVirtualGPU ? ", virtual" : "")")
    let suite = VerificationSuite(
        spatialSizes: [0, 1, 2, 31, 32, 33, 255, 256, 257, 1024, 4096, 16384], fuzzCases: 50,
        includesLargeInputs: true, seed: arguments.seed)
    var results: [VerificationSuite.Result] = []
    for check in VerificationSuite.Check.allCases {
        let result = suite.run(check, on: context)
        print("\(result.passed ? "PASS" : "FAIL")  \(pad(check.rawValue, 24)) \(result.cases) inputs, \(result.elements) elements")
        result.failures.prefix(5).forEach { print("      \($0)") }
        results.append(result)
    }
    let passed = results.filter(\.passed).count
    print("\(passed) of \(results.count) primitives are bit-identical to the CPU reference (seed \(arguments.seed)).")
    return passed == results.count
}

func bench(_ arguments: Arguments) throws {
    let context = try RadixMetalContext(library: arguments.library)
    let count = arguments.count
    print("GPU: \(context.deviceSummary), \(count) elements, median of \(arguments.trials) runs")
    if context.isVirtualGPU {
        print("This is a virtual GPU. Its speed says nothing about a real device, so rates are not shown.")
    }
    #if DEBUG
    print("This is a debug build, which makes the CPU times too long.")
    #endif

    func buffer(_ count: Int) throws -> MTLBuffer {
        let bytes = count * MemoryLayout<UInt32>.stride
        guard let buffer = context.device.makeBuffer(length: bytes, options: .storageModeShared) else {
            throw RadixMetalError.allocationFailed(bytes: bytes)
        }
        return buffer
    }
    var generator = SeededGenerator(seed: 1)
    let input = KeyPattern.random.keys(count: count, using: &generator)
    let keys = try buffer(count)
    let other = try buffer(count)
    let small = try buffer(1)
    let small2 = try buffer(1)

    func median(_ samples: [Double]) -> Double {
        samples.sorted()[samples.count / 2]
    }
    func report(_ name: String, _ seconds: Double) {
        let time = String(format: "%9.3f ms", seconds * 1000)
        let rate = context.isVirtualGPU ? "" : String(format: "%10.1f M/s", Double(count) / seconds / 1e6)
        print("\(pad(name, 24))\(time)\(rate)")
    }
    func measure(_ name: String, _ encode: (MTLComputeCommandEncoder) throws -> Void) throws {
        let samples = try (0..<arguments.trials).map { _ in
            input.withUnsafeBytes { keys.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
            guard let commands = context.commandQueue.makeCommandBuffer(),
                  let encoder = commands.makeComputeCommandEncoder() else {
                throw RadixMetalError.commandFailed("no command encoder")
            }
            do {
                defer { encoder.endEncoding() }
                try encode(encoder)
            }
            commands.commit()
            commands.waitUntilCompleted()
            if let error = commands.error {
                throw RadixMetalError.commandFailed(error.localizedDescription)
            }
            return commands.gpuEndTime - commands.gpuStartTime
        }
        report(name, median(samples))
    }

    try measure("Exclusive scan") { try context.encodeScan(keys, to: other, count: count, in: $0) }
    try measure("Reduce sum") { try context.encodeReduceSum(keys, to: small, count: count, in: $0) }
    try measure("Reduce min/max") {
        try context.encodeReduceMinMax(keys, minimum: small, maximum: small2, count: count, in: $0)
    }
    try measure("Stream compaction") {
        try context.encodeCompact(
            keys, to: other, keptCount: small, count: count, keeping: .masked(mask: 1, equals: 0), in: $0)
    }
    try measure("Radix sort UInt32") { try context.encodeSort(keys: keys, count: count, in: $0) }
    try measure("Radix sort key-value") { try context.encodeSort(keys: keys, values: other, count: count, in: $0) }
    try measure("Radix sort Float") { try context.encodeSortFloats(keys, count: count, in: $0) }

    let clock = ContinuousClock()
    report("CPU Array.sorted()", median((0..<arguments.trials).map { _ in
        let elapsed = clock.measure { _ = input.sorted() }
        return Double(elapsed.components.seconds) + Double(elapsed.components.attoseconds) * 1e-18
    }))
}

do {
    let arguments = try Arguments(Array(CommandLine.arguments.dropFirst()))
    switch arguments.command {
    case "verify": exit(try verify(arguments) ? 0 : 1)
    case "bench": try bench(arguments)
    case "help", "--help", "-h": print(usage)
    default: throw UsageError(description: "unknown command \(arguments.command)")
    }
} catch let error as UsageError {
    FileHandle.standardError.write(Data("error: \(error)\n\(usage)\n".utf8))
    exit(2)
} catch {
    FileHandle.standardError.write(Data("error: \(error)\n".utf8))
    exit(1)
}
