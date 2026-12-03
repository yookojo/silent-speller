// The speller content: typed text, the 7×4 probability alphabet, response line, instruction.
import SwiftUI

struct Metrics {
    let k: CGFloat
    var pad: CGFloat { 46 * k }
    var textSize: CGFloat { 46 * k }
    var textRow: CGFloat { 62 * k }
    var cellW: CGFloat { 74 * k }
    var cellH: CGFloat { 70 * k }
    var letterSize: CGFloat { 40 * k }
    var gridW: CGFloat { cellW * 7 }
    var gridH: CGFloat { cellH * 4 }
    var instrSize: CGFloat { 17 * k }
    var sideW: CGFloat { 300 * k }
    var colW: CGFloat { 318 * k }       // presentation columns
    // gathered layout: question label, one big row of the lit letters, small alphabet map
    var askLabel: CGFloat { 30 * k }
    var rowH: CGFloat { 120 * k }
    var bigSize: CGFloat { 68 * k }
    var mapSize: CGFloat { 24 * k }
    var mapCellW: CGFloat { gridW / 14 }
    var mapCellH: CGFloat { 40 * k }
    var mapTop: CGFloat { askLabel + rowH + 30 * k }
    var maxChars: Int { 18 }
}

/// Posterior -> visual level in [0, 1] on a log scale (1/500 -> 0, 1/2 -> 1).
func level(_ p: Double) -> Double {
    let lo = log10(0.002), hi = log10(0.5)
    return max(0, min(1, (log10(max(p, 1e-9)) - lo) / (hi - lo)))
}

func topIndices(_ post: [Double]) -> Set<Int> {
    let order = post.indices.sorted { post[$0] > post[$1] }
    var s: Set<Int> = [order[0]]
    if post[order[1]] >= 0.12 { s.insert(order[1]) }
    return s
}

// MARK: - Symbols

struct SpaceGlyph: Shape {
    func path(in r: CGRect) -> Path {
        var p = Path()
        let w = r.width * 0.56, h = r.height * 0.16
        let x0 = r.midX - w / 2, x1 = r.midX + w / 2, yb = r.midY + r.height * 0.16
        p.move(to: CGPoint(x: x0, y: yb - h)); p.addLine(to: CGPoint(x: x0, y: yb))
        p.addLine(to: CGPoint(x: x1, y: yb)); p.addLine(to: CGPoint(x: x1, y: yb - h))
        return p
    }
}

struct BackGlyph: Shape {
    func path(in r: CGRect) -> Path {
        var p = Path()
        let w = r.width * 0.62, h = r.height * 0.40
        let x0 = r.midX - w / 2, x1 = r.midX + w / 2, y0 = r.midY - h / 2 + r.height * 0.04, y1 = y0 + h
        let tip = x0 + w * 0.26
        p.move(to: CGPoint(x: x0, y: (y0 + y1) / 2))
        p.addLine(to: CGPoint(x: tip, y: y0)); p.addLine(to: CGPoint(x: x1, y: y0))
        p.addLine(to: CGPoint(x: x1, y: y1)); p.addLine(to: CGPoint(x: tip, y: y1)); p.closeSubpath()
        let cx = tip + (x1 - tip) * 0.5, cy = (y0 + y1) / 2, d = h * 0.2
        p.move(to: CGPoint(x: cx - d, y: cy - d)); p.addLine(to: CGPoint(x: cx + d, y: cy + d))
        p.move(to: CGPoint(x: cx + d, y: cy - d)); p.addLine(to: CGPoint(x: cx - d, y: cy + d))
        return p
    }
}

/// One symbol drawn straight on the glass. Weight and opacity carry probability.
struct SymbolMark: View, Animatable {
    let symbol: Int
    var lvl: Double
    var lit: Double
    var top: Double
    let size: CGFloat
    let theme: Theme
    var tint: Color? = nil
    var floor: Double = 0.26

    var animatableData: AnimatablePair<Double, AnimatablePair<Double, Double>> {
        get { .init(lvl, .init(lit, top)) }
        set { lvl = newValue.first; lit = newValue.second.first; top = newValue.second.second }
    }

    var body: some View {
        let weight = 250 + 450 * lvl
        let base = mix(mix(theme.quiet, theme.ink, lvl * 0.85), theme.ink, top)
        let color = tint ?? mix(base, theme.highlight, lit)
        // lit letters keep a legible floor so the asked-about group reads clearly on video
        let opacity = max(floor + (1 - floor) * lvl, top, 0.62 * lit)
        Group {
            if symbol < 26 {
                Text(SYMBOLS[symbol]).font(TypeFace.font(size, weight))
            } else {
                let lw = size * (0.035 + 0.05 * lvl)
                let style = StrokeStyle(lineWidth: max(1.5, lw), lineCap: .round, lineJoin: .round)
                Group {
                    if symbol == SPACE_IDX { SpaceGlyph().stroke(style: style) }
                    else { BackGlyph().stroke(style: style) }
                }
                .frame(width: size * 1.1, height: size * 1.1)
            }
        }
        .foregroundStyle(color)
        .opacity(opacity)
    }
}

// MARK: - Grid with glow pool

struct GlowPool: View {
    let lit: [Bool]
    let m: Metrics
    let theme: Theme
    let pulse: Double
    var body: some View {
        Canvas { ctx, _ in
            for i in 0..<28 where lit[i] {
                let c = CGPoint(x: (CGFloat(i % 7) + 0.5) * m.cellW, y: (CGFloat(i / 7) + 0.5) * m.cellH)
                let r = m.cellW * 0.58
                ctx.fill(Path(ellipseIn: CGRect(x: c.x - r, y: c.y - r, width: 2 * r, height: 2 * r)),
                         with: .color(theme.highlight))
            }
        }
        .frame(width: m.gridW, height: m.gridH)
        .blur(radius: 20 * m.k)
        .opacity(theme.poolOpacity * (1 + 1.3 * pulse))
        .scaleEffect(1 + 0.05 * pulse)
    }
}

struct LetterGrid: View {
    let state: PanelState
    let m: Metrics
    let theme: Theme
    let pulse: Double
    let hidden: Int?

    var body: some View {
        let top = topIndices(state.post)
        ZStack(alignment: .topLeading) {
            GlowPool(lit: state.lit, m: m, theme: theme, pulse: pulse)
            ForEach(0..<28, id: \.self) { i in
                SymbolMark(symbol: i, lvl: level(state.post[i]), lit: state.lit[i] ? 1 : 0,
                           top: top.contains(i) ? 1 : 0, size: m.letterSize, theme: theme)
                    .frame(width: m.cellW, height: m.cellH)
                    .offset(x: CGFloat(i % 7) * m.cellW, y: CGFloat(i / 7) * m.cellH)
            }
        }
        .frame(width: m.gridW, height: m.gridH, alignment: .topLeading)
        .animation(.easeInOut(duration: 0.2), value: state.post)
        .animation(.easeInOut(duration: 0.2), value: state.lit)
    }
}

// MARK: - Typed text

struct TypedText: View {
    let text: String
    let m: Metrics
    let theme: Theme
    let hideLast: Bool
    let flash: Double
    let ghost: String?
    let ghostOut: Bool
    var bits: [Double]? = nil   // presentation mode: surprisal per typed character
    var maxChars: Int? = nil

    var body: some View {
        let cap = maxChars ?? m.maxChars
        let shown = text.count > cap ? "…" + String(text.suffix(cap - 1)) : text
        let prefix = String(shown.dropLast()), last = shown.last.map(String.init) ?? ""
        let font = TypeFace.font(m.textSize, 300)
        HStack(alignment: .firstTextBaseline, spacing: 0) {
            Text(nbsp(prefix)).font(font).foregroundStyle(theme.ink)
            Text(nbsp(last)).font(font)
                .foregroundStyle(mix(theme.ink, theme.commit, flash))
                .opacity(hideLast ? 0 : 1)
                .anchorPreference(key: LastCharKey.self, value: .bounds) { $0 }
            if let g = ghost {
                Text(nbsp(g)).font(font).foregroundStyle(theme.undo)
                    .offset(x: ghostOut ? 18 * m.k : 0)
                    .opacity(ghostOut ? 0 : 1)
            }
            Caret(m: m, theme: theme)
        }
        .background(alignment: .leading) {
            if let bits {
                // align bits with the characters on screen ("…" when the start is cut off has none)
                let tail = Array(bits.suffix(text.count))
                let shownBits: [Double?] = text.count > cap
                    ? [nil] + tail.suffix(cap - 1).map { Optional($0) } : tail.map { Optional($0) }
                SurpriseBars(shown: shown, bits: shownBits, font: font, m: m, theme: theme)
            }
        }
        .frame(maxWidth: .infinity, minHeight: m.textRow, alignment: .leading)
    }

    private func nbsp(_ s: String) -> String { s.replacingOccurrences(of: " ", with: "\u{00A0}") }
}

struct Caret: View {
    let m: Metrics
    let theme: Theme
    var body: some View {
        RoundedRectangle(cornerRadius: 1.5 * m.k)
            .fill(theme.ink.opacity(0.55))
            .frame(width: 2.5 * m.k, height: m.textSize * 0.82)
            .padding(.leading, 3 * m.k)
            .alignmentGuide(.firstTextBaseline) { d in d.height * 0.86 }
    }
}

struct LastCharKey: PreferenceKey {
    static var defaultValue: Anchor<CGRect>? = nil
    static func reduce(value: inout Anchor<CGRect>?, nextValue: () -> Anchor<CGRect>?) { value = nextValue() ?? value }
}

// MARK: - Response line and bottom line

struct ResponseLine: View {
    let state: PanelState
    let m: Metrics
    let theme: Theme
    let frozen: Double?

    var body: some View {
        TimelineView(.animation(paused: state.phase != "asking" || frozen != nil)) { _ in
            let f = fraction()
            GeometryReader { g in
                ZStack(alignment: .leading) {
                    Capsule().fill(theme.quiet.opacity(theme.kind == .frost ? 0.28 : 0.30))
                    Capsule().fill(theme.highlight).frame(width: g.size.width * f)
                }
            }
            .frame(height: 3 * m.k)
        }
    }

    private func fraction() -> CGFloat {
        if let frozen { return CGFloat(frozen) }
        guard state.phase == "asking", let t0 = state.window_t0, let d = state.window_dur, d > 0 else { return 0 }
        return CGFloat(max(0, min(1, (ProcessInfo.processInfo.systemUptime - t0) / d)))
    }
}

struct BottomLine: View {
    let state: PanelState
    let m: Metrics
    let theme: Theme
    var body: some View {
        if let msg = state.status {
            let tint = state.status_kind == "info" ? theme.highlight : theme.undo
            Text(msg)
                .font(TypeFace.font(m.instrSize, 450))
                .foregroundStyle(theme.ink)
                .padding(.horizontal, 16 * m.k).padding(.vertical, 8 * m.k)
                .background(Capsule().fill(tint.opacity(theme.kind == .frost ? 0.13 : 0.24)))
        } else {
            Text(state.instruction)
                .font(TypeFace.font(m.instrSize, 400))
                .foregroundStyle(theme.ink.opacity(0.62))
                .padding(.vertical, 8 * m.k)
        }
    }
}

// MARK: - The whole panel content

struct SpellerContent: View {
    @ObservedObject var model: PanelModel
    let m: Metrics

    var body: some View {
        let theme = Theme.of(model.theme)
        let fz = model.freeze
        let flash = fz?.flash ?? model.flash
        let pulse = fz?.pulse ?? model.pulse
        let flyerSym = fz?.flyer_symbol ?? model.flyer?.symbol
        let hideLast = fz?.flyer_symbol != nil ? true : model.hideLast
        HStack(alignment: .top, spacing: 44 * m.k) {
            VStack(alignment: .leading, spacing: 0) {
                if !model.intro {   // intro mode draws the typed text big, outside the panel
                HStack {
                    TypedText(text: model.state.text, m: m, theme: theme, hideLast: hideLast, flash: flash,
                              ghost: fz?.ghost ?? model.ghost?.char,
                              ghostOut: fz?.ghost_t.map { $0 > 0.5 } ?? model.ghostOut,
                              bits: model.presentation ? model.state.present?.bits : nil,
                              maxChars: fz?.max_chars)
                    if let label = model.state.label {
                        Text(label).font(TypeFace.font(14 * m.k, 450)).foregroundStyle(theme.ink.opacity(0.7))
                            .padding(.horizontal, 12 * m.k).padding(.vertical, 6 * m.k)
                            .background(Capsule().fill(theme.highlight.opacity(0.12)))
                    }
                }
                .frame(width: m.gridW)
                .opacity(model.state.mode == "record" ? 0 : 1)
                .overlay(alignment: .leading) {
                    if model.state.mode == "record" { RecordHeader(state: model.state, m: m, theme: theme) }
                }
                Spacer().frame(height: 26 * m.k)
                }
                if model.state.mode == "record" {
                    RecordCue(state: model.state, m: m, theme: theme, pulse: pulse)
                } else {
                    GatheredQuestion(state: model.state, m: m, theme: theme, pulse: pulse)
                }
                Spacer().frame(height: 24 * m.k)
                ResponseLine(state: model.state, m: m, theme: theme, frozen: fz?.progress)
                    .frame(width: m.gridW)
                Spacer().frame(height: 14 * m.k)
                HStack(alignment: .center) {
                    BottomLine(state: model.state, m: m, theme: theme)
                    Spacer(minLength: 12 * m.k)
                    if !model.presentation, model.state.phase == "idle" || model.state.phase == "paused" {
                        ShortcutHint(m: m, theme: theme)
                    }
                }
                .frame(width: m.gridW, alignment: .leading)
                if model.presentation, model.state.mode != "record", let pr = model.state.present, pr.ig_curve != nil {
                    QuestionCurve(pr: pr, m: m, theme: theme)
                        .frame(width: m.gridW)
                        .padding(.top, 34 * m.k)
                }
            }
            if model.presentation {
                SideArea(state: model.state, m: m, theme: theme)
                    .padding(.top, 10 * m.k)
            }
        }
        .padding(m.pad)
        .overlay {
            if model.showHelp {
                ShortcutSheet(m: m, theme: theme, recording: model.state.mode == "record")
                    .transition(.opacity)
            }
        }
        .animation(.easeOut(duration: 0.15), value: model.showHelp)
        .overlay(alignment: .top) {
            if let t = model.toast {
                Text(t).font(TypeFace.font(m.instrSize * 0.95, 550)).foregroundStyle(theme.ink)
                    .padding(.horizontal, 18 * m.k).padding(.vertical, 9 * m.k)
                    .background(Capsule().fill(theme.kind == .frost ? Color(hex: 0xF7F8FD).opacity(0.97) : Color(hex: 0x1A1E36).opacity(0.97)))
                    .overlay(Capsule().strokeBorder(theme.quiet.opacity(0.3), lineWidth: 1))
                    .padding(.top, 14 * m.k)
                    .transition(.opacity.combined(with: .move(edge: .top)))
            }
        }
        .animation(.easeOut(duration: 0.2), value: model.toast)
        .overlayPreferenceValue(LastCharKey.self) { lastAnchor in
            GeometryReader { geo in
                if let sym = flyerSym, let la = lastAnchor {
                    FlyerView(symbol: sym, model: model, m: m, theme: theme, target: geo[la],
                              start: mapCenter(sym, m), frozenT: fz?.flyer_t)
                }
            }
        }
    }
}

struct GridKey: PreferenceKey {
    static var defaultValue: Anchor<CGRect>? = nil
    static func reduce(value: inout Anchor<CGRect>?, nextValue: () -> Anchor<CGRect>?) { value = nextValue() ?? value }
}

/// The hero motion: a committed symbol glides from its grid cell into the typed text.
struct FlyerView: View {
    let symbol: Int
    @ObservedObject var model: PanelModel
    let m: Metrics
    let theme: Theme
    let target: CGRect
    let start: CGPoint
    let frozenT: Double?
    @State private var landed = false

    var body: some View {
        let t = frozenT ?? (landed ? 1 : 0)
        let end = CGPoint(x: target.midX, y: target.midY)
        let scale: CGFloat = m.mapSize / m.letterSize + (m.textSize / m.letterSize - m.mapSize / m.letterSize) * CGFloat(t)
        SymbolMark(symbol: symbol, lvl: 1.0 - 0.55 * t, lit: 0, top: 1, size: m.letterSize, theme: theme,
                   tint: theme.commit)
            .scaleEffect(scale)
            .position(x: start.x + (end.x - start.x) * CGFloat(t), y: start.y + (end.y - start.y) * CGFloat(t))
            .onAppear {
                guard frozenT == nil else { return }
                withAnimation(.spring(response: 0.4, dampingFraction: 0.86)) { landed = true }
            }
    }
}


// MARK: - Guided recording (calibration / pilot)

struct RecordHeader: View {
    let state: PanelState
    let m: Metrics
    let theme: Theme
    var body: some View {
        if (state.total ?? 0) > 0 {
        HStack(alignment: .firstTextBaseline, spacing: 10 * m.k) {
            Text("\(state.count ?? 0)").font(TypeFace.font(m.textSize, 250)).foregroundStyle(theme.ink)

            Text("of \(state.total ?? 0)").font(TypeFace.font(17 * m.k, 400)).foregroundStyle(theme.ink.opacity(0.6))
        }
        }
    }
}

struct RecordCue: View {
    let state: PanelState
    let m: Metrics
    let theme: Theme
    let pulse: Double
    var body: some View {
        let active = state.cue_active ?? false
        let gesture = state.cue_kind == "gesture"
        let color = gesture ? theme.highlight : theme.ink
        ZStack {
            if gesture {
                Ellipse().fill(theme.highlight)
                    .frame(width: m.gridW * 0.62, height: m.gridH * 0.55)
                    .blur(radius: 36 * m.k)
                    .opacity(active ? theme.poolOpacity * 1.6 * (1 + pulse) : 0)
            }
            VStack(spacing: 14 * m.k) {
                Text(state.cue ?? "")
                    .font(TypeFace.font(96 * m.k, active ? (gesture ? 620 : 300) : 260))
                    .lineLimit(1).minimumScaleFactor(0.45)
                    .frame(width: m.gridW)
                    .foregroundStyle(active ? color : theme.quiet)
                    .opacity(active ? 1 : 0.75)
                Text(state.cue_sub ?? (active ? (gesture ? "Now" : (state.cue == "Rest" ? "Stay still" : "Don’t clench")) : "Get ready"))
                    .font(TypeFace.font(18 * m.k, 450))
                    .foregroundStyle(theme.ink.opacity(active ? 0.7 : 0.45))
            }
        }
        .frame(width: m.gridW, height: m.gridH)
        .animation(.easeInOut(duration: 0.18), value: active)
        .animation(.easeInOut(duration: 0.18), value: state.cue)
    }
}


// MARK: - Gathered question: the lit letters in one big row, plus a small alphabet map

/// Center of a symbol in the small map, in panel coordinates.
func mapCenter(_ i: Int, _ m: Metrics) -> CGPoint {
    let originY = m.pad + m.textRow + 26 * m.k + m.mapTop
    return CGPoint(x: m.pad + (CGFloat(i % 14) + 0.5) * m.mapCellW,
                   y: originY + (CGFloat(i / 14) + 0.5) * m.mapCellH)
}

struct GatheredQuestion: View {
    let state: PanelState
    let m: Metrics
    let theme: Theme
    let pulse: Double

    var body: some View {
        let lit = (0..<28).filter { state.lit[$0] }
        let asking = !lit.isEmpty
        let top = topIndices(state.post)
        VStack(spacing: 0) {
            Text(asking ? "Is your letter here?" : " ")
                .font(TypeFace.font(19 * m.k, 450))
                .foregroundStyle(theme.ink.opacity(0.6))
                .frame(height: m.askLabel)
            ZStack {
                if asking {
                    Capsule().fill(theme.highlight)
                        .frame(width: min(m.gridW, CGFloat(lit.count) * m.bigSize * 1.15 + 60 * m.k), height: m.rowH * 0.62)
                        .blur(radius: 26 * m.k)
                        .opacity(theme.poolOpacity * (1 + 1.3 * pulse))
                        .scaleEffect(1 + 0.05 * pulse)
                }
                // shrink the row so up to 7 letters (0.9 wide + 0.55 gaps each) stay inside the card
                let perRow = CGFloat(min(lit.count, 7))
                let fit = m.gridW * 0.94 / max(1, perRow * 0.9 + (perRow - 1) * 0.55)
                let size = min(lit.count > 7 ? m.bigSize * 0.62 : m.bigSize, fit)
                FlowRow(items: lit, perRow: 7, spacing: size * 0.55) { i in
                    SymbolMark(symbol: i, lvl: 0.75, lit: 0, top: 1, size: size, theme: theme, tint: theme.highlight)
                        .frame(width: size * 0.9, height: size * 1.1)
                }
            }
            .frame(width: m.gridW, height: m.rowH)
            .animation(.easeInOut(duration: 0.2), value: state.lit)
            Spacer().frame(height: 30 * m.k)
            // the small map: whole alphabet, weight = probability, lit letters in blue
            ZStack(alignment: .topLeading) {
                ForEach(0..<28, id: \.self) { i in
                    SymbolMark(symbol: i, lvl: level(state.post[i]), lit: state.lit[i] ? 1 : 0,
                               top: top.contains(i) ? 1 : 0, size: m.mapSize, theme: theme, floor: 0.45)
                        .frame(width: m.mapCellW, height: m.mapCellH)
                        .offset(x: CGFloat(i % 14) * m.mapCellW, y: CGFloat(i / 14) * m.mapCellH)
                }
            }
            .frame(width: m.gridW, height: 2 * m.mapCellH, alignment: .topLeading)
            .animation(.easeInOut(duration: 0.2), value: state.post)
            .animation(.easeInOut(duration: 0.2), value: state.lit)
        }
        .frame(width: m.gridW, height: m.gridH)
    }
}

/// Centered rows of at most `perRow` items.
struct FlowRow<Content: View>: View {
    let items: [Int]
    let perRow: Int
    let spacing: CGFloat
    @ViewBuilder let content: (Int) -> Content
    var body: some View {
        let rows = stride(from: 0, to: items.count, by: perRow).map { Array(items[$0..<min($0 + perRow, items.count)]) }
        VStack(spacing: spacing * 0.3) {
            ForEach(rows.indices, id: \.self) { r in
                HStack(spacing: spacing) { ForEach(rows[r], id: \.self) { content($0) } }
            }
        }
    }
}


// MARK: - Keyboard shortcuts (? key)

/// One key cap, drawn like a small physical key.
struct KeyCap: View {
    let label: String
    let m: Metrics
    let theme: Theme
    var body: some View {
        Text(label)
            .font(TypeFace.font(14 * m.k, 600))
            .foregroundStyle(theme.ink)
            .frame(minWidth: 30 * m.k, minHeight: 28 * m.k)
            .padding(.horizontal, label.count > 1 ? 8 * m.k : 0)
            .background(RoundedRectangle(cornerRadius: 7 * m.k, style: .continuous)
                .fill(theme.kind == .frost ? Color.white.opacity(0.85) : Color.white.opacity(0.10)))
            .overlay(RoundedRectangle(cornerRadius: 7 * m.k, style: .continuous)
                .strokeBorder(theme.quiet.opacity(0.45), lineWidth: 1))
            .shadow(color: .black.opacity(theme.kind == .frost ? 0.08 : 0.3), radius: 0, y: 1.5 * m.k)
    }
}

/// Faint hint in the bottom-right corner while idle or paused.
struct ShortcutHint: View {
    let m: Metrics
    let theme: Theme
    var body: some View {
        HStack(spacing: 8 * m.k) {
            KeyCap(label: "?", m: m, theme: theme)
            Text("Shortcuts").font(TypeFace.font(m.instrSize * 0.9, 450)).foregroundStyle(theme.ink.opacity(0.5))
        }
        .fixedSize()
    }
}

/// Full list of keys, grouped. Shown over the panel; any key closes it.
struct ShortcutSheet: View {
    let m: Metrics
    let theme: Theme
    let recording: Bool

    private var groups: [(String, [(String, String)])] {
        if recording {
            return [("Recording", [("Space", "Start, pause, or skip a break"), ("Esc", "Pause"), ("Q", "Quit")]),
                    ("Help", [("?", "Show or hide this list")])]
        }
        return [
            ("Typing", [("Space", "Start or pause"), ("Esc", "Pause"), ("C", "Copy typed text"), ("G", "Clench (practice mode)")]),
            ("See the math", [("P", "Show the probability"), ("R", "Replay last letter slowly")]),
            ("View", [("F", "Full screen"), ("T", "Light or dark theme"), ("I", "Big typed text")]),
            ("App", [("?", "Show or hide this list"), ("Q", "Quit")]),
        ]
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 18 * m.k) {
            HStack(alignment: .firstTextBaseline) {
                Text("Keyboard shortcuts").font(TypeFace.font(24 * m.k, 600)).foregroundStyle(theme.ink)
                Spacer()
                Text("Click the panel first so it hears the keys")
                    .font(TypeFace.font(13 * m.k, 400)).foregroundStyle(theme.ink.opacity(0.5))
            }
            HStack(alignment: .top, spacing: 36 * m.k) {
                ForEach(0..<2, id: \.self) { col in
                    VStack(alignment: .leading, spacing: 18 * m.k) {
                        ForEach(Array(groups.enumerated()).filter { $0.offset % 2 == col }, id: \.offset) { _, g in
                            VStack(alignment: .leading, spacing: 9 * m.k) {
                                Text(g.0.uppercased()).font(TypeFace.font(12 * m.k, 650))
                                    .tracking(1.2 * m.k).foregroundStyle(theme.highlight)
                                ForEach(g.1, id: \.0) { k in
                                    HStack(spacing: 6 * m.k) {
                                        KeyCap(label: k.0, m: m, theme: theme).frame(width: 58 * m.k, alignment: .leading)
                                        Text(k.1).font(TypeFace.font(15 * m.k, 420)).foregroundStyle(theme.ink.opacity(0.85)).fixedSize()
                                    }
                                }
                            }
                        }
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                }
            }
            Text("Press any key to close").font(TypeFace.font(13 * m.k, 400)).foregroundStyle(theme.ink.opacity(0.45))
        }
        .padding(30 * m.k)
        .frame(width: m.gridW + 40 * m.k)
        .background(RoundedRectangle(cornerRadius: 24 * m.k, style: .continuous)
            .fill(theme.kind == .frost ? Color(hex: 0xF7F8FD).opacity(0.97) : Color(hex: 0x1A1E36).opacity(0.97)))
        .overlay(RoundedRectangle(cornerRadius: 24 * m.k, style: .continuous)
            .strokeBorder(theme.quiet.opacity(0.3), lineWidth: 1))
        .shadow(color: .black.opacity(0.18), radius: 24 * m.k, y: 8 * m.k)
    }
}
