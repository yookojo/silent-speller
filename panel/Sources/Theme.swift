// Visual tokens (UI.md) and the variable-weight Atkinson Hyperlegible Next font.
import SwiftUI
import AppKit
import CoreText

enum ThemeKind: String { case frost, night }

struct Theme {
    let kind: ThemeKind
    let ink: Color, quiet: Color, highlight: Color, commit: Color, undo: Color
    let glassTint: NSColor          // tint over the desktop blur
    let opaque: Color               // Reduce Transparency fallback surface
    let rimTop: Double, rimBottom: Double
    let shadow: NSColor
    let poolOpacity: Double

    static func of(_ k: ThemeKind) -> Theme { k == .frost ? frost : night }

    static let frost = Theme(
        kind: .frost,
        ink: Color(hex: 0x1C1F26), quiet: Color(hex: 0xA3A9B7), highlight: Color(hex: 0x5B6CFF),
        commit: Color(hex: 0xFF6A1F), undo: Color(hex: 0xE5484D),
        glassTint: NSColor(white: 1, alpha: 0.6), opaque: Color(hex: 0xF4F6FB),
        rimTop: 0.75, rimBottom: 0.25,
        shadow: NSColor(red: 60/255, green: 70/255, blue: 120/255, alpha: 0.20), poolOpacity: 0.16)

    static let night = Theme(
        kind: .night,
        ink: Color(hex: 0xEEF0FF), quiet: Color(hex: 0x7D84A6), highlight: Color(hex: 0x8FA2FF),
        commit: Color(hex: 0xFF9A4D), undo: Color(hex: 0xFF7B7B),
        glassTint: NSColor(red: 22/255, green: 26/255, blue: 48/255, alpha: 0.58), opaque: Color(hex: 0x161A30),
        rimTop: 0.14, rimBottom: 0.04,
        shadow: NSColor(red: 5/255, green: 8/255, blue: 30/255, alpha: 0.45), poolOpacity: 0.22)
}

extension Color {
    init(hex: UInt32, alpha: Double = 1) {
        self.init(.sRGB, red: Double((hex >> 16) & 0xFF) / 255, green: Double((hex >> 8) & 0xFF) / 255,
                  blue: Double(hex & 0xFF) / 255, opacity: alpha)
    }
}

/// Linear blend of two colors in sRGB.
func mix(_ a: Color, _ b: Color, _ t: Double) -> Color {
    let ca = NSColor(a).usingColorSpace(.sRGB)!, cb = NSColor(b).usingColorSpace(.sRGB)!
    let t = max(0, min(1, t))
    return Color(.sRGB,
                 red: Double(ca.redComponent + (cb.redComponent - ca.redComponent) * t),
                 green: Double(ca.greenComponent + (cb.greenComponent - ca.greenComponent) * t),
                 blue: Double(ca.blueComponent + (cb.blueComponent - ca.blueComponent) * t),
                 opacity: Double(ca.alphaComponent + (cb.alphaComponent - ca.alphaComponent) * t))
}

enum TypeFace {
    private static var base: CTFontDescriptor? = {
        guard let url = Bundle.main.url(forResource: "AtkinsonHyperlegibleNext", withExtension: "ttf")
            ?? fallbackURL() else { return nil }
        CTFontManagerRegisterFontsForURL(url as CFURL, .process, nil)
        let descs = CTFontManagerCreateFontDescriptorsFromURL(url as CFURL) as? [CTFontDescriptor]
        return descs?.first
    }()
    private static var cache: [String: Font] = [:]
    private static let wghtTag = 0x77676874  // 'wght'

    private static func fallbackURL() -> URL? {
        // When run unbundled (render mode from the build dir), look next to the sources.
        let p = URL(fileURLWithPath: CommandLine.arguments[0]).deletingLastPathComponent()
            .appendingPathComponent("../Resources/AtkinsonHyperlegibleNext.ttf").standardized
        return FileManager.default.fileExists(atPath: p.path) ? p : nil
    }

    static func ctFont(_ size: CGFloat, _ weight: Double) -> CTFont {
        let w = max(200, min(800, weight))
        guard let base else { return CTFontCreateUIFontForLanguage(.system, size, nil)! }
        let d = CTFontDescriptorCreateCopyWithVariation(base, wghtTag as CFNumber, CGFloat(w))
        return CTFontCreateWithFontDescriptor(d, size, nil)
    }

    /// Font at an exact variable weight (quantized to 5 units and cached).
    static func font(_ size: CGFloat, _ weight: Double) -> Font {
        let q = (weight / 5).rounded() * 5
        let key = "\(size)-\(q)"
        if let f = cache[key] { return f }
        let f = Font(ctFont(size, q))
        cache[key] = f
        return f
    }
}
