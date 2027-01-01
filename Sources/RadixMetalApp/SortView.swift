import Observation
import RadixMetalCore
import SwiftUI

@MainActor @Observable
final class SortModel {
    static let count = 48

    /// The input followed by the state after each pass. Values are original positions.
    private(set) var states: [RadixPass] = []
    private(set) var matchesReference = false
    private(set) var error: String?
    var step = 0
    var hasDuplicates = false { didSet { shuffle() } }

    private let context: RadixMetalContext
    private var generator = SeededGenerator(seed: UInt64.random(in: 0...UInt64.max))

    init(context: RadixMetalContext) {
        self.context = context
        shuffle()
    }

    var current: RadixPass { states[step] }
    var lastStep: Int { states.count - 1 }

    func shuffle() {
        let pattern: KeyPattern = hasDuplicates ? .duplicates : .random
        let keys = pattern.keys(count: Self.count, using: &generator)
        let values = keys.indices.map { UInt32($0) }
        step = 0
        states = [RadixPass(shift: 0, keys: keys, values: values)]
        do {
            let passes = try context.radixSortPasses(keys: keys, values: values)
            matchesReference = passes == Reference.radixPasses(keys: keys, values: values)
            states += passes
            error = nil
        } catch {
            self.error = String(describing: error)
        }
    }
}

struct SortView: View {
    @State private var model: SortModel
    @State private var isPlaying = false
    private let deviceName: String

    init(context: RadixMetalContext) {
        _model = State(initialValue: SortModel(context: context))
        deviceName = context.device.name
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            VStack(alignment: .leading, spacing: 4) {
                Text(title).font(.title2.bold()).accessibilityIdentifier("sort-title")
                Text(subtitle).font(.subheadline).foregroundStyle(.secondary)
            }
            // Only the bars move; fading text would overlap itself.
            .transaction { $0.animation = nil }
            bars
            histogram
            controls
            if let error = model.error {
                Label(error, systemImage: "xmark.octagon").foregroundStyle(.red)
            } else {
                Label(model.matchesReference ? "All passes match the CPU reference" : "A pass differs from the CPU reference",
                      systemImage: model.matchesReference ? "checkmark.circle" : "xmark.octagon")
                    .font(.footnote)
                    .foregroundStyle(model.matchesReference ? AnyShapeStyle(.secondary) : AnyShapeStyle(.red))
                    .help("Computed on \(deviceName)")
            }
        }
        .padding()
        .task(id: isPlaying) {
            guard isPlaying else { return }
            if model.step == model.lastStep { move(to: 0) }
            while model.step < model.lastStep {
                try? await Task.sleep(for: .seconds(0.9))
                if Task.isCancelled { return }
                move(to: model.step + 1)
            }
            isPlaying = false
        }
    }

    private var title: String {
        model.step == 0 ? "Unsorted input" : "Pass \(model.step) of 8"
    }

    private var subtitle: String {
        switch model.step {
        case 0: return "\(SortModel.count) random 32-bit keys. Colors show the lowest 4 bits."
        case 8: return "Ordered by bits 28–31, so the keys are now sorted."
        default: return "Ordered by bits \(model.current.shift)–\(model.current.shift + 3). Equal digits kept their order."
        }
    }

    private func digit(_ key: UInt32) -> Int {
        Int(key >> UInt32(model.current.shift)) & 15
    }

    private func color(_ digit: Int) -> Color {
        Color(hue: Double(digit) / 18, saturation: 0.7, brightness: 0.95)
    }

    private func move(to step: Int) {
        withAnimation(.spring(duration: 0.6)) { model.step = step }
    }

    private var bars: some View {
        GeometryReader { geometry in
            let slot = geometry.size.width / CGFloat(SortModel.count)
            // Identified by original position, so each bar travels to its new place.
            let items = zip(model.current.values, model.current.keys).enumerated()
                .map { (slot: $0.offset, id: $0.element.0, key: $0.element.1) }
                .sorted { $0.id < $1.id }
            ForEach(items, id: \.id) { item in
                let height = max(3, geometry.size.height * CGFloat(item.key) / CGFloat(UInt32.max))
                RoundedRectangle(cornerRadius: 2)
                    .fill(color(digit(item.key)))
                    .frame(width: max(1, slot - 2), height: height)
                    .position(x: (CGFloat(item.slot) + 0.5) * slot, y: geometry.size.height - height / 2)
            }
        }
        .accessibilityElement()
        .accessibilityLabel("Keys in their current order")
    }

    private var histogram: some View {
        let counts = model.current.keys.reduce(into: [Int](repeating: 0, count: 16)) { $0[digit($1)] += 1 }
        return VStack(alignment: .leading, spacing: 6) {
            Text("Keys per digit").font(.caption).foregroundStyle(.secondary)
            HStack(spacing: 3) {
                ForEach(0..<16, id: \.self) { digit in
                    VStack(spacing: 2) {
                        Text(String(digit, radix: 16, uppercase: true)).font(.caption.monospaced().bold())
                            .foregroundStyle(color(digit))
                        Text("\(counts[digit])").font(.caption2.monospacedDigit())
                            .foregroundStyle(counts[digit] == 0 ? .tertiary : .primary)
                    }
                    .frame(maxWidth: .infinity)
                    .padding(.vertical, 5)
                    .background(.quaternary.opacity(0.5), in: RoundedRectangle(cornerRadius: 5))
                    .accessibilityElement(children: .ignore)
                    .accessibilityLabel("Digit \(String(digit, radix: 16)): \(counts[digit]) keys")
                }
            }
        }
        .transaction { $0.animation = nil }
    }

    private var controls: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Button("Previous pass", systemImage: "backward.frame.fill") { move(to: model.step - 1) }
                    .disabled(model.step == 0 || isPlaying)
                Button(isPlaying ? "Pause" : "Play", systemImage: isPlaying ? "pause.fill" : "play.fill") {
                    isPlaying.toggle()
                }
                .disabled(model.lastStep == 0)
                Button("Next pass", systemImage: "forward.frame.fill") { move(to: model.step + 1) }
                    .disabled(model.step == model.lastStep || isPlaying)
                Spacer()
                Button("New keys", systemImage: "shuffle") {
                    isPlaying = false
                    withAnimation { model.shuffle() }
                }
                .labelStyle(.titleAndIcon)
            }
            .labelStyle(.iconOnly)
            .buttonStyle(.bordered)
            Toggle("Use only five different keys", isOn: $model.hasDuplicates)
                .disabled(isPlaying)
        }
    }
}
