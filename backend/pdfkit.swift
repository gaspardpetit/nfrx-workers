import Foundation
import PDFKit

guard let document = PDFDocument(url: URL(fileURLWithPath: CommandLine.arguments[1])), !document.isLocked else { exit(2) }
for arg in CommandLine.arguments.dropFirst(2) {
    guard let index = Int(arg), let page = document.page(at: index) else { exit(2) }
    let bounds = page.bounds(for: .cropBox)
    let lines = page.selection(for: bounds)?.selectionsByLine() ?? []
    let boxes: [[String: Any]] = lines.map { line in
        let rect = line.bounds(for: page)
        return ["text": line.string ?? "", "label": "line", "coordinate": [
            (rect.minX - bounds.minX) / bounds.width, (bounds.maxY - rect.maxY) / bounds.height,
            (rect.maxX - bounds.minX) / bounds.width, (bounds.maxY - rect.minY) / bounds.height
        ]]
    }
    let data = try JSONSerialization.data(withJSONObject: boxes)
    print(String(decoding: data, as: UTF8.self))
}
