import RadixMetalCore
import SwiftUI

@main
struct RadixMetalApp: App {
    private let context = Result { try RadixMetalContext(library: .appDefault) }

    var body: some Scene {
        WindowGroup {
            Group {
                switch context {
                case .success(let context): DashboardView(context: context)
                case .failure(let error):
                    ContentUnavailableView(
                        "Metal Is Not Available", systemImage: "exclamationmark.triangle",
                        description: Text(String(describing: error)))
                }
            }
            .preferredColorScheme(.dark)
            .tint(.teal)
        }
        #if os(macOS)
        .defaultSize(width: 860, height: 760)
        #endif
    }
}

struct DashboardView: View {
    let context: RadixMetalContext

    var body: some View {
        TabView {
            SortView(context: context)
                .tabItem { Label("Radix Sort", systemImage: "chart.bar.fill") }
            HashGridView(context: context)
                .tabItem { Label("Hash Grid", systemImage: "circle.grid.3x3.fill") }
            ParityView(context: context)
                .tabItem { Label("Parity", systemImage: "checkmark.seal") }
        }
        #if os(macOS)
        .padding()
        #endif
    }
}
