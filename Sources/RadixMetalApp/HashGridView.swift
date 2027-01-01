import Observation
import RadixMetalCore
import SwiftUI

/// Points in the unit square. Each search is one short GPU job, so it runs on the main actor.
@MainActor @Observable
final class HashGridModel {
    static let count = 1500

    private(set) var points: [SIMD2<Float>] = []
    private(set) var neighbors: [UInt32] = []
    private(set) var matchesReference = false
    private(set) var error: String?
    var query = SIMD2<Float>(0.5, 0.5) { didSet { search() } }
    var radius: Float = 0.12 { didSet { rebuild() } }

    private let context: RadixMetalContext
    private var grid: SpatialHashGrid?

    init(context: RadixMetalContext) {
        self.context = context
        scatter()
    }

    func scatter() {
        points = (0..<Self.count).map { _ in SIMD2(Float.random(in: 0..<1), Float.random(in: 0..<1)) }
        rebuild()
    }

    private func rebuild() {
        do {
            grid = try SpatialHashGrid(context: context, positions: points, cellSize: radius)
            search()
        } catch {
            fail(error)
        }
    }

    private func search() {
        guard let grid else { return }
        do {
            neighbors = try grid.neighbors(of: query, radius: radius)
            matchesReference = neighbors == Reference.neighbors(of: query, in: points, radius: radius)
            error = nil
        } catch {
            fail(error)
        }
    }

    private func fail(_ error: Error) {
        neighbors = []
        self.error = String(describing: error)
    }
}

struct HashGridView: View {
    @State private var model: HashGridModel

    init(context: RadixMetalContext) {
        _model = State(initialValue: HashGridModel(context: context))
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            VStack(alignment: .leading, spacing: 4) {
                Text("\(model.neighbors.count) neighbors").font(.title2.bold().monospacedDigit())
                    .accessibilityIdentifier("neighbor-count")
                Text("Drag in the square to search around another point. \(HashGridModel.count) particles; cells are as wide as the radius.")
                    .font(.subheadline).foregroundStyle(.secondary)
            }
            field
                .aspectRatio(1, contentMode: .fit)
                .frame(maxWidth: .infinity)
            HStack {
                Text("Radius")
                Slider(value: $model.radius, in: 0.03...0.3) { Text("Radius") }
                    .labelsHidden()
                Button("Scatter", systemImage: "shuffle") { model.scatter() }
                    .buttonStyle(.bordered)
            }
            if let error = model.error {
                Label(error, systemImage: "xmark.octagon").foregroundStyle(.red)
            } else {
                Label(model.matchesReference ? "Matches a brute-force CPU search" : "Differs from a brute-force CPU search",
                      systemImage: model.matchesReference ? "checkmark.circle" : "xmark.octagon")
                    .font(.footnote)
                    .foregroundStyle(model.matchesReference ? AnyShapeStyle(.secondary) : AnyShapeStyle(.red))
            }
            Spacer(minLength: 0)
        }
        .padding()
    }

    private var field: some View {
        GeometryReader { geometry in
            let side = geometry.size.width
            Canvas { graphics, _ in draw(in: graphics, side: side) }
                .background(.black.opacity(0.4))
                .clipShape(RoundedRectangle(cornerRadius: 10))
                .contentShape(Rectangle())
                .gesture(DragGesture(minimumDistance: 0).onChanged { drag in
                    let position = SIMD2(Float(drag.location.x / side), Float(drag.location.y / side))
                    model.query = position.clamped(lowerBound: .zero, upperBound: .one)
                })
                .accessibilityElement()
                .accessibilityLabel("Particle field")
        }
    }

    private func draw(in graphics: GraphicsContext, side: CGFloat) {
        func place(_ point: SIMD2<Float>) -> CGPoint {
            CGPoint(x: CGFloat(point.x) * side, y: CGFloat(point.y) * side)
        }
        let cell = CGFloat(model.radius) * side
        let query = place(model.query)

        // The cells that the search visits, then all cell borders.
        let column = (query.x / cell).rounded(.down)
        let row = (query.y / cell).rounded(.down)
        graphics.fill(
            Path(CGRect(x: (column - 1) * cell, y: (row - 1) * cell, width: 3 * cell, height: 3 * cell)),
            with: .color(.teal.opacity(0.12)))
        var lines = Path()
        for offset in stride(from: 0, through: side, by: cell) {
            lines.move(to: CGPoint(x: offset, y: 0))
            lines.addLine(to: CGPoint(x: offset, y: side))
            lines.move(to: CGPoint(x: 0, y: offset))
            lines.addLine(to: CGPoint(x: side, y: offset))
        }
        graphics.stroke(lines, with: .color(.white.opacity(0.12)), lineWidth: 0.5)

        var others = Path()
        var near = Path()
        let highlighted = Set(model.neighbors)
        for (index, point) in model.points.enumerated() {
            let center = place(point)
            if highlighted.contains(UInt32(index)) {
                near.addEllipse(in: CGRect(x: center.x - 3, y: center.y - 3, width: 6, height: 6))
            } else {
                others.addEllipse(in: CGRect(x: center.x - 1.5, y: center.y - 1.5, width: 3, height: 3))
            }
        }
        graphics.fill(others, with: .color(.gray))
        graphics.fill(near, with: .color(.orange))
        graphics.stroke(
            Path(ellipseIn: CGRect(x: query.x - cell, y: query.y - cell, width: 2 * cell, height: 2 * cell)),
            with: .color(.orange), lineWidth: 1.5)
        graphics.fill(
            Path(ellipseIn: CGRect(x: query.x - 4, y: query.y - 4, width: 8, height: 8)), with: .color(.white))
    }
}
