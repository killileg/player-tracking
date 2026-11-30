import Foundation
import Vision

func recognize(_ path: String, candidates: Int) throws -> [[String: Any]] {
    let request = VNRecognizeTextRequest()
    request.recognitionLevel = .accurate
    request.usesLanguageCorrection = false
    request.recognitionLanguages = ["en-US", "es-ES", "fr-FR"]
    try VNImageRequestHandler(url: URL(fileURLWithPath: path)).perform([request])
    return (request.results ?? []).flatMap { observation in
        let box = observation.boundingBox
        return observation.topCandidates(candidates).enumerated().map { rank, text in
            ["text": text.string, "confidence": text.confidence, "rank": rank,
             "box": [box.minX, 1 - box.maxY, box.width, box.height]]
        }
    }
}

do {
    let args = CommandLine.arguments
    let result: Any
    if args.count == 3 && args[1] == "--batch" {
        let data = try Data(contentsOf: URL(fileURLWithPath: args[2]))
        let files = try JSONDecoder().decode([String].self, from: data)
        result = try files.map { try recognize($0, candidates: 4) }
    } else if args.count == 2 {
        result = try recognize(args[1], candidates: 1)
    } else {
        throw NSError(domain: "Expected an image path or --batch manifest.json", code: 1)
    }
    FileHandle.standardOutput.write(try JSONSerialization.data(withJSONObject: result, options: [.sortedKeys]))
} catch {
    FileHandle.standardError.write(Data("OCR failed: \(error.localizedDescription)\n".utf8))
    exit(1)
}
