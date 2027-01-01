import Foundation

/// The Metal Shading Language source, bundled for compilation at run time.
public enum ShaderSource {
    public static func primitives() throws -> String {
        let name = "Shaders/Primitives.metal"
        let candidates = [Bundle.module.resourceURL, Bundle.module.bundleURL]
            .compactMap { $0?.appendingPathComponent(name) }
        guard let url = candidates.first(where: { FileManager.default.fileExists(atPath: $0.path) }) else {
            throw CocoaError(.fileNoSuchFile, userInfo: [NSFilePathErrorKey: name])
        }
        return try String(contentsOf: url, encoding: .utf8)
    }
}
