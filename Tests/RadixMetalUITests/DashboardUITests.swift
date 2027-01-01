import XCTest

final class DashboardUITests: XCTestCase {
    private var app: XCUIApplication!

    @MainActor
    override func setUp() async throws {
        continueAfterFailure = false
        app = XCUIApplication()
        app.launch()
    }

    @MainActor
    private func capture(_ name: String) {
        let attachment = XCTAttachment(screenshot: app.screenshot())
        attachment.name = name
        attachment.lifetime = .keepAlways
        add(attachment)
    }

    @MainActor
    func testSteppingThroughTheSort() {
        let title = app.staticTexts["sort-title"]
        XCTAssertTrue(title.waitForExistence(timeout: 60))
        XCTAssertEqual(title.label, "Unsorted input")
        XCTAssertTrue(app.staticTexts["All passes match the CPU reference"].exists)
        let next = app.buttons["Next pass"]
        for pass in 1...8 {
            next.tap()
            XCTAssertEqual(title.label, "Pass \(pass) of 8")
            if pass == 4 {
                Thread.sleep(forTimeInterval: 1) // lets the bars settle
                capture("sort")
            }
        }
        XCTAssertFalse(next.isEnabled)
    }

    @MainActor
    func testDraggingTheQueryPointChangesTheNeighbors() {
        app.tabBars.buttons["Hash Grid"].tap()
        let count = app.staticTexts["neighbor-count"]
        XCTAssertTrue(count.waitForExistence(timeout: 60))
        let atCenter = count.label
        let field = app.descendants(matching: .any)["Particle field"].firstMatch
        // A corner sees about a quarter of the circle, so the count must fall.
        field.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.5))
            .press(forDuration: 0.1, thenDragTo: field.coordinate(withNormalizedOffset: CGVector(dx: 0.02, dy: 0.02)))
        XCTAssertNotEqual(count.label, atCenter)
        XCTAssertTrue(app.staticTexts["Matches a brute-force CPU search"].exists)
        field.coordinate(withNormalizedOffset: CGVector(dx: 0.4, dy: 0.6)).tap()
        capture("grid")
    }

    @MainActor
    func testParityVerification() {
        app.tabBars.buttons["Parity"].tap()
        app.buttons["Verify this GPU"].tap()
        XCTAssertTrue(app.staticTexts["All 9 primitives match"].waitForExistence(timeout: 300))
        capture("parity")
    }
}
