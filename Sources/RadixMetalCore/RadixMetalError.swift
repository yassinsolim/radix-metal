public enum RadixMetalError: Error, Equatable, CustomStringConvertible {
    case noDevice
    case unsupportedDevice(String)
    case library(String)
    case allocationFailed(bytes: Int)
    case commandFailed(String)
    case invalidInput(String)

    public var description: String {
        switch self {
        case .noDevice: return "no Metal GPU is available"
        case .unsupportedDevice(let detail): return "this GPU cannot run the kernels: \(detail)"
        case .library(let detail): return "could not load the Metal library: \(detail)"
        case .allocationFailed(let bytes): return "could not allocate a Metal buffer of \(bytes) bytes"
        case .commandFailed(let detail): return "the GPU reported an error: \(detail)"
        case .invalidInput(let detail): return detail
        }
    }
}
