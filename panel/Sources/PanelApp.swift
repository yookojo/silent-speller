// Floating glass panel (NSPanel + NSGlassEffectView) hosting the SwiftUI speller content.
// Python drives it over UDP; see Model.swift. Render mode writes PNGs of canned states:
//   Panel.app/Contents/MacOS/Panel --render states.json outdir wallpaper.png
import AppKit
import SwiftUI
import Combine

let CORNER: CGFloat = 34
let SHADOW_PAD: CGFloat = 70
let INTRO_PANEL: CGFloat = 0.52   // share of the screen height the panel may use in intro mode

/// Glass rim: 1px inner edge, brightest at the top.
struct Rim: View {
    let theme: Theme
    let k: CGFloat
    var body: some View {
        RoundedRectangle(cornerRadius: CORNER * k, style: .continuous)
            .strokeBorder(LinearGradient(colors: [.white.opacity(theme.rimTop), .white.opacity(theme.rimBottom)],
                                         startPoint: .top, endPoint: .bottom), lineWidth: 1)
    }
}

struct PanelRoot: View {
    @ObservedObject var model: PanelModel
    let k: CGFloat
    let opaque: Bool
    var body: some View {
        let theme = Theme.of(model.theme)
        SpellerContent(model: model, m: Metrics(k: k))
            .background {
                if opaque { RoundedRectangle(cornerRadius: CORNER * k, style: .continuous).fill(theme.opaque) }
            }
            .overlay(Rim(theme: theme, k: k))
    }
}

/// Intro mode: the typed text alone, as large as the screen allows.
struct IntroText: View {
    @ObservedObject var model: PanelModel
    let k: CGFloat
    let maxChars: Int
    var body: some View {
        let theme = Theme.of(model.theme)
        TypedText(text: model.state.text, m: Metrics(k: k), theme: theme, hideLast: false,
                  flash: model.freeze?.flash ?? model.flash, ghost: model.ghost?.char, ghostOut: model.ghostOut,
                  maxChars: maxChars)
    }
}

final class GlassPanel: NSPanel {
    override var canBecomeKey: Bool { true }
    override var canBecomeMain: Bool { true }
}

final class AppDelegate: NSObject, NSApplicationDelegate {
    let model = PanelModel()
    let motion = MotionStreamer()
    var link: Link!
    var panel: GlassPanel!
    var hosting: NSHostingView<PanelRoot>!
    var glassHolder: NSView!
    var shadowLayer = CALayer()
    var bag = Set<AnyCancellable>()
    var scale: CGFloat = 1
    var fullscreen = false   // f key or --fullscreen: cover the whole screen, panel scaled up and centered
    var laidOut = CGSize.zero   // content size at the last layout()
    var scaleCap = CGFloat.infinity   // presentation scale only shrinks within a mode, so the panel doesn't jump while typing
    var reserveTop: CGFloat = 0  // --reserve-top N: keep N points free at the top of the screen (camera box for filming)

    func applicationDidFinishLaunching(_ note: Notification) {
        let args = CommandLine.arguments
        if let i = args.firstIndex(of: "--render"), args.count > i + 3 {
            Renderer.run(statesPath: args[i + 1], outDir: args[i + 2], wallpaper: args[i + 3])
            NSApp.terminate(nil); return
        }
        if args.contains("--night") { model.theme = .night }
        if args.contains("--present") { model.presentation = true }
        if args.contains("--fullscreen") { fullscreen = true }
        if let i = args.firstIndex(of: "--reserve-top"), args.count > i + 1, let n = Double(args[i + 1]) {
            reserveTop = CGFloat(max(0, n))
        }
        if args.contains("--intro") { model.intro = true; model.presentation = false; fullscreen = true }
        link = Link(model: model)
        link.start()
        buildPanel()
        if !args.contains("--no-motion") {
            motion.start()
            NSApp.activate(ignoringOtherApps: true)
            panel.makeKeyAndOrderFront(nil)
        }
        model.onLayoutChange = { [weak self] in DispatchQueue.main.async { self?.layout() } }
        model.$theme.dropFirst().sink { [weak self] _ in DispatchQueue.main.async { self?.layout() } }.store(in: &bag)
        // Presentation content grows as data arrives (belief chart, IG curve, prediction, Beta curves):
        // re-fit when the content's natural size no longer matches the laid-out size.
        model.$state.debounce(for: .milliseconds(250), scheduler: RunLoop.main).sink { [weak self] _ in
            guard let self, self.model.presentation || self.fullscreen, !self.model.intro, let h = self.hosting else { return }
            let fs = h.fittingSize
            if abs(fs.height - self.laidOut.height) > 6 || abs(fs.width - self.laidOut.width) > 6 { self.layout() }
        }.store(in: &bag)
        NotificationCenter.default.addObserver(forName: NSWorkspace.accessibilityDisplayOptionsDidChangeNotification,
                                               object: nil, queue: .main) { [weak self] _ in self?.layout() }
        NSEvent.addLocalMonitorForEvents(matching: .keyDown) { [weak self] e in self?.key(e) ?? e }
        Timer.scheduledTimer(withTimeInterval: 1.0, repeats: true) { [weak self] _ in
            if self?.model.presentation == true { NSCursor.setHiddenUntilMouseMoves(true) }
        }
    }

    /// Area full-screen mode covers: the whole screen, or with --reserve-top everything below the reserved strip.
    private func fullFrame(_ screen: NSScreen) -> NSRect {
        let f = screen.frame
        guard reserveTop > 0, !model.intro else { return f }
        let top = screen.visibleFrame.maxY - reserveTop
        return NSRect(x: f.minX, y: f.minY, width: f.width, height: max(100, top - f.minY))
    }

    private func presentationScale(content: CGSize) -> CGFloat {
        guard model.presentation || fullscreen, let screen = NSScreen.main else { return 1 }
        if model.intro {   // the panel gets the lower part of the screen, under the big text
            let f = screen.frame
            return min(f.width * 0.9 / content.width, f.height * INTRO_PANEL / content.height)
        }
        if fullscreen {
            let f = fullFrame(screen)
            return min((f.width - 2 * SHADOW_PAD) * 0.95 / content.width, (f.height - 2 * SHADOW_PAD) * 0.95 / content.height)
        }
        let v = screen.visibleFrame
        return min(1.5, (v.width - 2 * SHADOW_PAD) * 0.92 / content.width,
                   (v.height - reserveTop - 2 * SHADOW_PAD) * 0.96 / content.height)
    }

    func buildPanel() {
        panel = GlassPanel(contentRect: .zero, styleMask: [.borderless],
                           backing: .buffered, defer: false)
        panel.level = .floating
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary]
        panel.isOpaque = false
        panel.backgroundColor = .clear
        panel.hasShadow = false
        panel.isMovableByWindowBackground = true
        panel.hidesOnDeactivate = false
        layout(center: true)
        panel.orderFrontRegardless()
    }

    /// (Re)build the glass + content for the current theme/scale and resize the window.
    func layout(center: Bool = false) {
        let reduceTransparency = NSWorkspace.shared.accessibilityDisplayShouldReduceTransparency
        let theme = Theme.of(model.theme)
        // measure at k = 1, then pick the presentation scale
        let probe = NSHostingView(rootView: PanelRoot(model: model, k: 1, opaque: reduceTransparency))
        var natural = probe.fittingSize
        // Presentation mode grows to ~750 pt tall (at k = 1) once the belief chart, IG curve, prediction and
        // Beta curves have data; size for that from the start so the panel doesn't shrink mid-session.
        if model.presentation && !model.intro { natural.height = max(natural.height, 750) }
        scale = min(presentationScale(content: natural), scaleCap)
        hosting = NSHostingView(rootView: PanelRoot(model: model, k: scale, opaque: reduceTransparency))
        var size = hosting.fittingSize
        // Content doesn't grow exactly linearly with k, so check the real size and shrink until it fits.
        if (model.presentation || fullscreen) && !model.intro, let screen = NSScreen.main {
            let area = fullscreen ? fullFrame(screen) : screen.visibleFrame
            let availW = area.width - 2 * SHADOW_PAD
            let availH = area.height - (fullscreen ? 0 : reserveTop) - 2 * SHADOW_PAD
            for _ in 0..<5 {
                let r = min(availW / size.width, availH / size.height)
                if r >= 1 { break }
                scale *= r * 0.97
                hosting = NSHostingView(rootView: PanelRoot(model: model, k: scale, opaque: reduceTransparency))
                size = hosting.fittingSize
            }
            scaleCap = scale
        }
        laidOut = size
        let screenFrame = NSScreen.main.map(fullFrame) ?? .zero
        let full = fullscreen && screenFrame.width > 0
        let winSize = full ? screenFrame.size
            : NSSize(width: size.width + 2 * SHADOW_PAD, height: size.height + 2 * SHADOW_PAD)

        let root = NSView(frame: NSRect(origin: .zero, size: winSize))
        root.wantsLayer = true
        let lowerH = winSize.height * (INTRO_PANEL + 0.06)
        let panelRect = full
            ? NSRect(x: ((winSize.width - size.width) / 2).rounded(),
                     y: model.intro ? ((lowerH - size.height) / 2).rounded() : ((winSize.height - size.height) / 2).rounded(),
                     width: size.width, height: size.height)
            : NSRect(x: SHADOW_PAD, y: SHADOW_PAD, width: size.width, height: size.height)
        if full {
            // backdrop: the desktop blurred and tinted, so the glass panel still has something to sit on
            let back = NSVisualEffectView(frame: root.bounds)
            back.blendingMode = .behindWindow
            back.material = .fullScreenUI
            back.state = .active
            back.appearance = NSAppearance(named: theme.kind == .frost ? .aqua : .darkAqua)
            let tint = NSView(frame: back.bounds)
            tint.wantsLayer = true
            tint.layer?.backgroundColor = theme.glassTint.cgColor
            back.addSubview(tint)
            root.addSubview(back)
        }
        if full && model.intro {
            // the typed text across the top of the screen: font about 15% of the screen height
            let fontPt = winSize.height * 0.15
            let k = fontPt / 46
            let w = winSize.width * 0.9
            let chars = max(8, Int(w / (fontPt * 0.56)) - 1)
            let big = NSHostingView(rootView: IntroText(model: model, k: k, maxChars: chars))
            let h = 62 * k
            big.frame = NSRect(x: winSize.width * 0.05, y: lowerH + (winSize.height - lowerH - h) / 2, width: w, height: h)
            root.addSubview(big)
        }

        // One large, soft, cool-tinted shadow, masked so it never darkens the glass itself.
        let shadowHost = NSView(frame: root.bounds)
        shadowHost.wantsLayer = true
        shadowLayer = CALayer()
        shadowLayer.frame = root.bounds
        let rr = CGPath(roundedRect: panelRect.offsetBy(dx: 0, dy: -14), cornerWidth: CORNER * scale,
                        cornerHeight: CORNER * scale, transform: nil)
        shadowLayer.shadowPath = rr
        shadowLayer.shadowColor = theme.shadow.cgColor
        shadowLayer.shadowOpacity = 1
        shadowLayer.shadowRadius = 34
        shadowLayer.shadowOffset = .zero
        let mask = CAShapeLayer()
        let mp = CGMutablePath()
        mp.addRect(root.bounds)
        mp.addPath(CGPath(roundedRect: panelRect, cornerWidth: CORNER * scale, cornerHeight: CORNER * scale, transform: nil))
        mask.path = mp
        mask.fillRule = .evenOdd
        shadowLayer.mask = mask
        shadowHost.layer?.addSublayer(shadowLayer)
        root.addSubview(shadowHost)

        hosting.frame = NSRect(origin: .zero, size: size)
        if reduceTransparency {
            hosting.frame = panelRect
            root.addSubview(hosting)
        } else if #available(macOS 26.0, *) {
            let glass = NSGlassEffectView(frame: panelRect)
            glass.cornerRadius = CORNER * scale
            glass.style = .regular
            glass.tintColor = theme.glassTint
            glass.contentView = hosting
            root.addSubview(glass)
        } else {
            let fx = NSVisualEffectView(frame: panelRect)
            fx.blendingMode = .behindWindow
            fx.material = theme.kind == .frost ? .popover : .hudWindow
            fx.state = .active   // keep the blur live when another app has focus
            fx.wantsLayer = true
            fx.layer?.cornerRadius = CORNER * scale
            fx.layer?.masksToBounds = true
            let tint = NSView(frame: fx.bounds)
            tint.wantsLayer = true
            tint.layer?.backgroundColor = theme.glassTint.cgColor
            fx.addSubview(tint)
            fx.addSubview(hosting)
            root.addSubview(fx)
        }

        let old = panel.frame
        let wasFull = old.size == screenFrame.size && screenFrame.width > 0 && !full
        panel.contentView = root
        var frame = NSRect(origin: old.origin, size: winSize)
        panel.level = full ? NSWindow.Level(rawValue: NSWindow.Level.mainMenu.rawValue + 1) : .floating
        panel.isMovableByWindowBackground = !full
        if full {
            frame.origin = screenFrame.origin
        } else if reserveTop > 0, let screen = NSScreen.main {
            // centered across, top edge just under the reserved strip (re-applied on every resize)
            let v = screen.visibleFrame
            frame.origin = NSPoint(x: v.midX - winSize.width / 2,
                                   y: max(v.minY, v.maxY - reserveTop + SHADOW_PAD - winSize.height))
        } else if center || wasFull, let screen = NSScreen.main {
            frame.origin = NSPoint(x: screen.visibleFrame.midX - winSize.width / 2,
                                   y: screen.visibleFrame.midY - winSize.height / 2)
        } else {
            frame.origin.y = old.maxY - winSize.height  // keep the top edge anchored
        }
        panel.setFrame(frame, display: true)
    }

    func showToast(_ msg: String) {
        model.toast = msg
        DispatchQueue.main.asyncAfter(deadline: .now() + 1.8) { [weak self] in
            if self?.model.toast == msg { self?.model.toast = nil }
        }
    }

    func key(_ e: NSEvent) -> NSEvent? {
        let ch = e.charactersIgnoringModifiers?.lowercased()
        if ch == "?" || ch == "/" || ch == "h" { model.showHelp.toggle(); return nil }
        if model.showHelp {   // while the sheet is open, Esc or any other key just closes it
            model.showHelp = false
            if e.keyCode == 53 { return nil }
        }
        switch ch {
        case " ": link.sendKey("start")
        case "p": scaleCap = .infinity; model.presentation.toggle(); link.sendKey("present"); layout()
        case "t": model.theme = model.theme == .frost ? .night : .frost; link.sendKey("theme")
        case "r": link.sendKey("replay")
        case "f": scaleCap = .infinity; fullscreen.toggle(); layout()
        case "i":   // intro: big typed text on top, the speller smaller underneath
            model.intro.toggle()
            if model.intro { fullscreen = true; model.presentation = false }
            layout()
        case "g": link.sendKey("gesture")
        case "c":   // copy the typed text so it can be pasted anywhere
            let t = model.state.text.trimmingCharacters(in: .whitespaces)
            if !t.isEmpty {
                NSPasteboard.general.clearContents()
                NSPasteboard.general.setString(t, forType: .string)
            }
            showToast(t.isEmpty ? "Nothing typed yet" : "Copied. Paste anywhere with ⌘V")
        case "q": NSApp.terminate(nil)
        default:
            if e.keyCode == 53 { link.sendKey("pause") } else { return e }
        }
        return nil
    }
}

// MARK: - Render mode (for design critique; simulates the glass over the wallpaper)

struct RenderEntry: Decodable {
    let name: String
    let theme: String
    let presentation: Bool
    let state: PanelState
    let freeze: Freeze?
    var help: Bool? = nil
    var toast: String? = nil
}

struct RenderScene: View {
    @ObservedObject var model: PanelModel
    let k: CGFloat
    let size: CGSize
    let wallpaper: NSImage
    var body: some View {
        let theme = Theme.of(model.theme)
        let pad = SHADOW_PAD
        let canvas = CGSize(width: size.width + 2 * pad, height: size.height + 2 * pad)
        let shape = RoundedRectangle(cornerRadius: CORNER * k, style: .continuous)
        ZStack(alignment: .topLeading) {
            Image(nsImage: wallpaper).resizable().scaledToFill().frame(width: canvas.width, height: canvas.height).clipped()
            shape.fill(Color(nsColor: theme.shadow)).frame(width: size.width, height: size.height)
                .blur(radius: 30).offset(x: pad, y: pad + 16)
            Image(nsImage: wallpaper).resizable().scaledToFill().frame(width: canvas.width, height: canvas.height)
                .blur(radius: 28).saturation(1.5).clipped()
                .mask(shape.frame(width: size.width, height: size.height).offset(x: pad, y: pad)
                        .frame(width: canvas.width, height: canvas.height, alignment: .topLeading))
            shape.fill(Color(nsColor: theme.glassTint)).frame(width: size.width, height: size.height).offset(x: pad, y: pad)
            PanelRoot(model: model, k: k, opaque: false).frame(width: size.width, height: size.height).offset(x: pad, y: pad)
        }
        .frame(width: canvas.width, height: canvas.height, alignment: .topLeading)
    }
}

enum Renderer {
    @MainActor static func run(statesPath: String, outDir: String, wallpaper: String) {
        guard let data = FileManager.default.contents(atPath: statesPath),
              let entries = try? JSONDecoder().decode([RenderEntry].self, from: data),
              let wp = NSImage(contentsOfFile: wallpaper) else {
            print("render: could not read inputs"); return
        }
        try? FileManager.default.createDirectory(atPath: outDir, withIntermediateDirectories: true)
        for e in entries {
            let model = PanelModel()
            model.theme = ThemeKind(rawValue: e.theme) ?? .frost
            model.presentation = e.presentation
            model.freeze = e.freeze ?? Freeze()
            model.state = e.state
            model.showHelp = e.help ?? false
            model.toast = e.toast
            let k: CGFloat = e.presentation ? 1.25 : 1
            let size = NSHostingView(rootView: PanelRoot(model: model, k: k, opaque: false)).fittingSize
            let r = ImageRenderer(content: RenderScene(model: model, k: k, size: size, wallpaper: wp))
            r.scale = 2
            guard let cg = r.cgImage else { print("render failed: \(e.name)"); continue }
            let rep = NSBitmapImageRep(cgImage: cg)
            let url = URL(fileURLWithPath: outDir).appendingPathComponent("\(e.name).png")
            try? rep.representation(using: .png, properties: [:])?.write(to: url)
            print("wrote \(url.path)")
        }
    }
}

@main
enum Main {
    static func main() {
        let app = NSApplication.shared
        let delegate = AppDelegate()
        app.delegate = delegate
        app.setActivationPolicy(CommandLine.arguments.contains("--render") ? .prohibited : .accessory)
        app.run()
    }
}
