import Foundation
import Metal
import RadixMetalShaders

/// Owns the compiled kernels and a command queue. Create one per device and reuse it; it is safe
/// to use from several threads.
///
/// The array functions copy data in, wait for the GPU and copy the result out. To keep data on the
/// GPU, use the `encode` functions with your own buffers and command encoder.
public final class RadixMetalContext: @unchecked Sendable {
    public enum Library {
        /// Compiles the bundled source when the context is created.
        case bundledSource
        case source(String)
        /// A library built by `Scripts/build-metallib.sh`.
        case metallib(URL)
        /// The `default.metallib` that Xcode builds into an app.
        case appDefault
    }

    enum Kernel: String, CaseIterable {
        case scanBlock = "scan_block_exclusive_u32"
        case scanAddOffsets = "scan_add_block_offsets_u32"
        case reduceSum = "reduce_sum_u32"
        case reduceMinMax = "reduce_min_max_u32"
        case compactFlag = "compact_flag_predicate"
        case compactScatter = "compact_scatter_u32"
        case radixHistogram = "radix_histogram_4bit"
        case radixScatterKeys = "radix_scatter_keys_u32"
        case radixScatterKeyValue = "radix_scatter_kv_u32"
        case flipFloat = "flip_float_to_sortable_u32"
        case unflipFloat = "unflip_sortable_u32_to_float"
        case spatialHash = "spatial_hash_particles"
        case spatialRanges = "spatial_cell_ranges"
        case spatialCount = "spatial_count_neighbors"
        case spatialList = "spatial_list_neighbors"

        /// Whether the kernel handles whole blocks, and so needs a full threadgroup.
        var isBlockKernel: Bool {
            switch self {
            case .scanBlock, .reduceSum, .reduceMinMax, .radixHistogram, .radixScatterKeys, .radixScatterKeyValue:
                return true
            default:
                return false
            }
        }
    }

    /// Elements per threadgroup of the block kernels, and threads to process them.
    static let blockSize = 1024
    static let blockThreads = 256
    /// The longest supported input. Kernels use 32-bit positions.
    public static let maximumCount = Int(Int32.max)

    public let device: MTLDevice
    public let commandQueue: MTLCommandQueue
    private let pipelines: [Kernel: MTLComputePipelineState]

    public init(device: MTLDevice? = MTLCreateSystemDefaultDevice(), library: Library = .bundledSource) throws {
        guard let device, let queue = device.makeCommandQueue() else { throw RadixMetalError.noDevice }
        self.device = device
        commandQueue = queue

        let compiled: MTLLibrary
        do {
            compiled = try Self.makeLibrary(library, device: device)
        } catch {
            throw RadixMetalError.library(String(describing: error))
        }
        var pipelines: [Kernel: MTLComputePipelineState] = [:]
        for kernel in Kernel.allCases {
            guard let function = compiled.makeFunction(name: kernel.rawValue) else {
                throw RadixMetalError.library("\(kernel.rawValue) is missing")
            }
            let pipeline: MTLComputePipelineState
            do {
                pipeline = try device.makeComputePipelineState(function: function)
            } catch {
                throw RadixMetalError.unsupportedDevice("\(kernel.rawValue): \(error.localizedDescription)")
            }
            if kernel.isBlockKernel {
                // 8-bit digit counters limit a SIMD-group to 63 lanes, and threadgroup arrays hold
                // 64 SIMD-groups.
                let width = pipeline.threadExecutionWidth
                guard (4...63).contains(width), Self.blockThreads % width == 0,
                      pipeline.maxTotalThreadsPerThreadgroup >= Self.blockThreads else {
                    throw RadixMetalError.unsupportedDevice("""
                        \(kernel.rawValue) runs \(width) threads per SIMD-group and at most \
                        \(pipeline.maxTotalThreadsPerThreadgroup) per threadgroup
                        """)
                }
            }
            pipelines[kernel] = pipeline
        }
        self.pipelines = pipelines
    }

    private static func makeLibrary(_ library: Library, device: MTLDevice) throws -> MTLLibrary {
        let source: String
        switch library {
        case .metallib(let url): return try device.makeLibrary(URL: url)
        case .appDefault: return try device.makeDefaultLibrary(bundle: .main)
        case .bundledSource: source = try ShaderSource.primitives()
        case .source(let text): source = text
        }
        let options = MTLCompileOptions()
        options.languageVersion = .version3_0
        options.fastMathEnabled = false
        return try device.makeLibrary(source: source, options: options)
    }

    // MARK: - Dispatch

    /// Runs a block kernel over `count` elements.
    func dispatchBlocks(_ kernel: Kernel, count: Int, in encoder: MTLComputeCommandEncoder) {
        encoder.setComputePipelineState(pipelines[kernel]!)
        encoder.dispatchThreadgroups(
            MTLSize(width: Self.blocks(count), height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: Self.blockThreads, height: 1, depth: 1))
    }

    /// Runs one thread per element.
    func dispatchThreads(_ kernel: Kernel, count: Int, in encoder: MTLComputeCommandEncoder) {
        let pipeline = pipelines[kernel]!
        encoder.setComputePipelineState(pipeline)
        encoder.dispatchThreads(
            MTLSize(width: count, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(
                width: min(pipeline.maxTotalThreadsPerThreadgroup, Self.blockThreads), height: 1, depth: 1))
    }

    static func blocks(_ count: Int) -> Int {
        (count + blockSize - 1) / blockSize
    }

    /// Encodes work, runs it and waits for it to finish.
    func run<Result>(_ encode: (MTLComputeCommandEncoder) throws -> Result) throws -> Result {
        try runCommands { commands in
            guard let encoder = commands.makeComputeCommandEncoder() else {
                throw RadixMetalError.commandFailed("no compute encoder")
            }
            defer { encoder.endEncoding() }
            return try encode(encoder)
        }
    }

    func runCommands<Result>(_ encode: (MTLCommandBuffer) throws -> Result) throws -> Result {
        guard let commands = commandQueue.makeCommandBuffer() else {
            throw RadixMetalError.commandFailed("no command buffer")
        }
        let result = try encode(commands)
        commands.commit()
        commands.waitUntilCompleted()
        if let error = commands.error {
            throw RadixMetalError.commandFailed(error.localizedDescription)
        }
        return result
    }

    // MARK: - Buffers

    func makeBuffer<Element>(_ values: [Element]) throws -> MTLBuffer {
        try Self.validate(count: values.count)
        let bytes = values.count * MemoryLayout<Element>.stride
        let copied = values.withUnsafeBytes { source in
            source.baseAddress.flatMap { device.makeBuffer(bytes: $0, length: bytes, options: .storageModeShared) }
        }
        guard let buffer = copied else {
            throw RadixMetalError.allocationFailed(bytes: bytes)
        }
        return buffer
    }

    /// A buffer for `count` 32-bit values.
    func makeBuffer(count: Int, options: MTLResourceOptions = .storageModePrivate) throws -> MTLBuffer {
        let bytes = count * MemoryLayout<UInt32>.stride
        guard let buffer = device.makeBuffer(length: bytes, options: options) else {
            throw RadixMetalError.allocationFailed(bytes: bytes)
        }
        return buffer
    }

    func read<Element>(_ buffer: MTLBuffer, count: Int, as type: Element.Type = Element.self) -> [Element] {
        Array(UnsafeBufferPointer(start: buffer.contents().bindMemory(to: type, capacity: count), count: count))
    }

    static func validate(count: Int) throws {
        guard (0...maximumCount).contains(count) else {
            throw RadixMetalError.invalidInput("\(count) elements; the limit is \(maximumCount)")
        }
    }

    /// Checks the count and that every buffer holds that many 32-bit values.
    static func validate(count: Int, buffers: MTLBuffer?...) throws {
        try validate(count: count)
        for case let buffer? in buffers where buffer.length < count * MemoryLayout<UInt32>.stride {
            throw RadixMetalError.invalidInput("a buffer of \(buffer.length) bytes cannot hold \(count) values")
        }
    }
}

extension MTLComputeCommandEncoder {
    func setBuffers(_ buffers: MTLBuffer...) {
        for (index, buffer) in buffers.enumerated() {
            setBuffer(buffer, offset: 0, index: index)
        }
    }

    func setParameters<Parameters>(_ parameters: Parameters, index: Int) {
        withUnsafeBytes(of: parameters) { setBytes($0.baseAddress!, length: $0.count, index: index) }
    }
}
