import Foundation
import Metal

extension RadixMetalContext {
    /// Whether the GPU belongs to a virtual machine or the iOS simulator. Results are valid there,
    /// but timings do not describe a real device.
    public var isVirtualGPU: Bool {
        #if targetEnvironment(simulator)
        return true
        #else
        return device.name.localizedCaseInsensitiveContains("paravirtual")
        #endif
    }

    /// The GPU's name and highest Apple family, such as "Apple M2 (Apple8)".
    public var deviceSummary: String {
        let families: [(MTLGPUFamily, String)] = [
            (.apple9, "Apple9"), (.apple8, "Apple8"), (.apple7, "Apple7"), (.apple6, "Apple6"), (.apple5, "Apple5"),
        ]
        guard let family = families.first(where: { device.supportsFamily($0.0) })?.1 else { return device.name }
        return "\(device.name) (\(family))"
    }
}
