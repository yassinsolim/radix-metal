import RadixMetalCore
import SwiftUI

struct ParityView: View {
    let context: RadixMetalContext
    @State private var results: [VerificationSuite.Result] = []
    @State private var isRunning = false

    private let checks = VerificationSuite.Check.allCases

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            VStack(alignment: .leading, spacing: 4) {
                Text(title).font(.title2.bold()).accessibilityIdentifier("parity-title")
                Text("Runs every primitive on \(context.device.name) and compares the output with the CPU reference, bit for bit.")
                    .font(.subheadline).foregroundStyle(.secondary)
            }
            Button(isRunning ? "Verifying…" : "Verify this GPU", systemImage: "checkmark.seal") {
                Task { await verify() }
            }
            .buttonStyle(.borderedProminent)
            .disabled(isRunning)
            List(Array(checks.enumerated()), id: \.element) { index, check in
                row(check, result: index < results.count ? results[index] : nil,
                    isActive: isRunning && index == results.count)
            }
            .listStyle(.plain)
        }
        .padding()
    }

    private var title: String {
        if isRunning { return "Checking \(results.count + 1) of \(checks.count)" }
        if results.isEmpty { return "GPU parity" }
        let passed = results.filter(\.passed).count
        return passed == checks.count ? "All \(passed) primitives match" : "\(checks.count - passed) primitives differ"
    }

    private func row(_ check: VerificationSuite.Check, result: VerificationSuite.Result?, isActive: Bool) -> some View {
        HStack {
            VStack(alignment: .leading, spacing: 2) {
                Text(check.rawValue)
                if let result {
                    Text(result.failures.first ?? "\(result.cases) inputs, \(result.elements.formatted()) elements")
                        .font(.caption)
                        .foregroundStyle(result.passed ? AnyShapeStyle(.secondary) : AnyShapeStyle(.red))
                }
            }
            Spacer()
            if isActive {
                ProgressView().controlSize(.small)
            } else if let result {
                Image(systemName: result.passed ? "checkmark.circle.fill" : "xmark.octagon.fill")
                    .foregroundStyle(result.passed ? .green : .red)
                    .accessibilityLabel(result.passed ? "Match" : "Differs")
            }
        }
    }

    private func verify() async {
        isRunning = true
        results = []
        let suite = VerificationSuite(seed: UInt64.random(in: 0...UInt64.max))
        for check in checks {
            let context = context
            results.append(await Task.detached { suite.run(check, on: context) }.value)
        }
        isRunning = false
    }
}
