// Presentation mode side area: two columns on the same glass layer (UI.md: no second panel, no cards).
//   Belief:  the next-letter posterior, how it moved gesture by gesture, and the last Bayes update.
//   Session: bits per gesture against the channel limit, speed, the north-star equation, and the
//            detector's miss / false-alarm rates as Beta posteriors learned while typing.
import SwiftUI

// MARK: - Small shared pieces

struct Caption: View {
    let text: String
    let m: Metrics
    let theme: Theme
    var body: some View {
        Text(text).font(TypeFace.font(15 * m.k, 450)).foregroundStyle(theme.ink.opacity(0.6))
    }
}

struct Note: View {
    let text: String
    let m: Metrics
    let theme: Theme
    var body: some View {
        Text(text).font(TypeFace.font(13.5 * m.k, 400)).foregroundStyle(theme.ink.opacity(0.58))
            .fixedSize(horizontal: false, vertical: true)
    }
}

/// ref1's treatment: a big ExtraLight number with a small unit beside it.
struct StatLine: View {
    let value: String
    let unit: String
    let m: Metrics
    let theme: Theme
    var size: CGFloat = 46
    var body: some View {
        HStack(alignment: .firstTextBaseline, spacing: 8 * m.k) {
            Text(value).font(TypeFace.font(size * m.k, 220)).foregroundStyle(theme.ink).monospacedDigit()
            Text(unit).font(TypeFace.font(15 * m.k, 400)).foregroundStyle(theme.ink.opacity(0.6))
        }
    }
}

func symbolName(_ i: Int) -> String {
    i == SPACE_IDX ? "space" : i == BACK_IDX ? "backspace" : SYMBOLS[i]
}

func pct(_ p: Double) -> String { p < 0.01 ? "<1%" : "\(Int((p * 100).rounded()))%" }

func fmt(_ x: Double) -> String {
    x >= 10 ? String(format: "%.0f", x) : x >= 1 ? String(format: "%.1f", x) : String(format: "%.2f", x)
}

// MARK: - Left column: belief

struct PosteriorBars: View {
    let state: PanelState
    let m: Metrics
    let theme: Theme
    var body: some View {
        let order = state.post.indices.sorted { state.post[$0] > state.post[$1] }.prefix(5)
        VStack(alignment: .leading, spacing: 7 * m.k) {
            ForEach(Array(order), id: \.self) { i in
                HStack(spacing: 12 * m.k) {
                    SymbolMark(symbol: i, lvl: 0.7, lit: state.lit[i] ? 1 : 0, top: 1, size: 22 * m.k, theme: theme)
                        .frame(width: 24 * m.k, height: 24 * m.k)
                    GeometryReader { g in
                        ZStack(alignment: .leading) {
                            Capsule().fill(theme.quiet.opacity(0.18))
                            Capsule().fill(state.lit[i] ? theme.highlight : theme.ink.opacity(0.78))
                                .frame(width: max(6 * m.k, g.size.width * state.post[i]))
                        }
                    }
                    .frame(height: 6 * m.k)
                    Text(pct(state.post[i])).font(TypeFace.font(15 * m.k, 400)).monospacedDigit()
                        .foregroundStyle(theme.ink.opacity(0.7))
                        .frame(width: 44 * m.k, alignment: .trailing)
                }
            }
        }
        .animation(.easeInOut(duration: 0.2), value: state.post)
    }
}

/// Posterior of the top candidates after each gesture (0 = the language-model prior),
/// with the commit threshold and one mark per gesture underneath.
struct BeliefChart: View {
    let pr: Present
    let m: Metrics
    let theme: Theme

    var body: some View {
        let steps = max(pr.answers.count, 5)      // fixed spacing for short letters, so it doesn't stretch
        let h = 112 * m.k, top = 8 * m.k, labelW = 30 * m.k, markH = 26 * m.k, gut = 50 * m.k
        GeometryReader { g in
            let w = g.size.width - labelW - gut
            let x = { (i: Int) -> CGFloat in gut + w * CGFloat(i) / CGFloat(steps) }
            let y = { (p: Double) -> CGFloat in top + chartY(p, h) }
            let line = { (yy: CGFloat) in Path { p in p.move(to: CGPoint(x: gut, y: yy)); p.addLine(to: CGPoint(x: gut + w, y: yy)) } }
            ZStack(alignment: .topLeading) {
                // baseline, log-scale gridlines (so early, small shifts stay visible) and the commit threshold
                line(top + h).stroke(theme.quiet.opacity(0.45), lineWidth: 1.5)
                ForEach([0.01, 0.1], id: \.self) { v in line(y(v)).stroke(theme.quiet.opacity(0.22), lineWidth: 1) }
                line(y(pr.tau)).stroke(theme.quiet.opacity(0.7), style: StrokeStyle(lineWidth: 1.5, dash: [4 * m.k, 5 * m.k]))
                // y-axis gutter
                ForEach([(pr.tau, "commit"), (0.1, "10%"), (0.01, "1%")], id: \.1) { v, label in
                    Text(label).font(TypeFace.font(12 * m.k, 450)).foregroundStyle(theme.ink.opacity(0.5))
                        .fixedSize()
                        .frame(width: gut - 10 * m.k, alignment: .trailing)
                        .position(x: (gut - 10 * m.k) / 2, y: y(v))
                }
                // candidates, weakest first so the leader draws on top
                ForEach(Array(pr.traj.enumerated().reversed()), id: \.element.sym) { rank, t in
                    let lead = rank == 0
                    let color = lead ? (pr.done != nil ? theme.commit : theme.ink) : theme.quiet
                    Path { p in
                        for (i, v) in t.p.enumerated() {
                            let pt = CGPoint(x: x(i), y: y(v))
                            if i == 0 { p.move(to: pt) } else { p.addLine(to: pt) }
                        }
                    }
                    .stroke(color.opacity(lead ? 1 : 0.85),
                            style: StrokeStyle(lineWidth: (lead ? 2.6 : 1.8) * m.k, lineCap: .round, lineJoin: .round))
                    ForEach(Array(t.p.enumerated()), id: \.offset) { i, v in
                        Circle().fill(color).frame(width: (lead ? 6 : 4.5) * m.k, height: (lead ? 6 : 4.5) * m.k)
                            .position(x: x(i), y: y(v))
                    }
                    if let last = t.p.last {
                        SymbolMark(symbol: t.sym, lvl: lead ? 0.8 : 0.45, lit: 0, top: lead ? 1 : 0,
                                   size: (lead ? 19 : 16) * m.k, theme: theme, tint: lead ? color : nil, floor: 0.6)
                            .frame(width: 22 * m.k, height: 22 * m.k)
                            .position(x: x(t.p.count - 1) + 17 * m.k, y: labelY(y(last), rank: rank))
                    }
                }
                // one mark per gesture: filled = clench detected, ring = still
                ForEach(Array(pr.answers.enumerated()), id: \.offset) { i, a in
                    Group {
                        if a.yes {
                            Circle().fill(theme.highlight).opacity(max(0.45, a.conf))
                        } else {
                            Circle().strokeBorder(theme.quiet, lineWidth: 1.6)
                        }
                    }
                    .frame(width: 10 * m.k, height: 10 * m.k)
                    .position(x: x(i + 1), y: top + h + markH * 0.62)
                }
                Text("prior").font(TypeFace.font(12 * m.k, 450)).foregroundStyle(theme.ink.opacity(0.5))
                    .position(x: x(0), y: top + h + markH * 0.62)
            }
        }
        .frame(height: top + h + markH)
    }

    /// Keep end labels apart (at least one label height) and inside the plot.
    private func labelY(_ y: CGFloat, rank: Int) -> CGFloat {
        let h = 112 * m.k, top = 8 * m.k, gap = 19 * m.k, lo = top, hi = top + h - 6 * m.k
        var ys = pr.traj.map { min(hi, max(lo, top + chartY($0.p.last ?? 0, h))) }
        let order = ys.indices.sorted { ys[$0] < ys[$1] }
        for _ in 0..<4 {   // push down, then pull back up from the bottom edge
            for j in 1..<max(1, order.count) where ys[order[j]] - ys[order[j - 1]] < gap {
                ys[order[j]] = ys[order[j - 1]] + gap
            }
            if let last = order.last, ys[last] > hi {
                ys[last] = hi
                for j in stride(from: order.count - 2, through: 0, by: -1) where ys[order[j + 1]] - ys[order[j]] < gap {
                    ys[order[j]] = ys[order[j + 1]] - gap
                }
            }
        }
        return ys[rank]
    }
}

/// Log scale from 0.5% (bottom) to 100% (top).
func chartY(_ p: Double, _ h: CGFloat) -> CGFloat {
    let lo = log10(0.005)
    let t = (log10(max(p, 0.005)) - lo) / (0 - lo)
    return h * CGFloat(1 - min(1, max(0, t)))
}

/// The last gesture's Bayes update as a likelihood ratio: how much the lit letters gained on the rest.
struct UpdateLine: View {
    let pr: Present
    let m: Metrics
    let theme: Theme
    var body: some View {
        VStack(alignment: .leading, spacing: 4 * m.k) {
            Caption(text: "Last gesture", m: m, theme: theme)
            if let u = pr.update {
                let lr = u.like_in / max(u.like_out, 1e-9)
                let seen = u.yes ? "clench" : "still"
                StatLine(value: lr >= 1 ? "×\(fmt(lr))" : "÷\(fmt(1 / lr))",
                         unit: lr >= 1 ? "lit letters, relative to the rest" : "lit letters, relative to the rest",
                         m: m, theme: theme, size: 38)
                if u.soft {
                    Note(text: String(format: "Detector output p = %.2f, so the ratio is p ÷ (1 − p) = %.2f ÷ %.2f",
                                      u.like_in, u.like_in, u.like_out), m: m, theme: theme)
                } else {
                    Note(text: String(format: "P(%@ | lit) ÷ P(%@ | not lit) = %.2f ÷ %.2f",
                                      seen, seen, u.like_in, u.like_out), m: m, theme: theme)
                }
            } else {
                Note(text: "No gestures yet. The bars are the language model’s prior.", m: m, theme: theme)
                    .padding(.top, 4 * m.k)
            }
        }
    }
}

struct BeliefColumn: View {
    let state: PanelState
    let m: Metrics
    let theme: Theme
    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            Caption(text: "Next letter", m: m, theme: theme).padding(.bottom, 12 * m.k)
            PosteriorBars(state: state, m: m, theme: theme)
            if let pr = state.present {
                HStack(alignment: .firstTextBaseline) {
                    Caption(text: pr.done.map { "How \(symbolName($0)) was chosen" } ?? "This letter", m: m, theme: theme)
                    Spacer()
                    Text(String(format: "%.1f bits left", pr.entropy)).font(TypeFace.font(13.5 * m.k, 400))
                        .monospacedDigit().foregroundStyle(theme.ink.opacity(0.58))
                }
                .padding(.top, 30 * m.k).padding(.bottom, 14 * m.k)
                BeliefChart(pr: pr, m: m, theme: theme)
                UpdateLine(pr: pr, m: m, theme: theme).padding(.top, 22 * m.k)
            }
        }
        .frame(width: m.colW, alignment: .leading)
    }
}

// MARK: - Right column: session

/// How close the session's bits per gesture come to the channel's limit (the denominator's ceiling).
struct LimitMeter: View {
    let bpg: Double
    let capacity: Double
    let m: Metrics
    let theme: Theme
    var body: some View {
        let frac = max(0, min(1, bpg / max(capacity, 1e-9)))
        VStack(alignment: .leading, spacing: 6 * m.k) {
            GeometryReader { g in
                ZStack(alignment: .leading) {
                    Capsule().fill(theme.quiet.opacity(0.18))
                    Capsule().fill(theme.ink.opacity(0.78)).frame(width: max(6 * m.k, g.size.width * frac))
                }
            }
            .frame(height: 6 * m.k)
            .animation(.easeInOut(duration: 0.3), value: frac)
            Note(text: String(format: "%d%% of the channel’s limit, %.2f bits", Int((frac * 100).rounded()), capacity),
                 m: m, theme: theme)
        }
    }
}

func betaCurve(_ a: Double, _ b: Double, n: Int = 160, xmax: Double) -> (xs: [Double], ys: [Double], lo: Double, hi: Double) {
    // density on [0, 1] for the interval, plotted on [0, xmax]
    let grid = 2000
    var cdf = [Double](repeating: 0, count: grid + 1)
    func logpdf(_ x: Double) -> Double { (a - 1) * log(max(x, 1e-12)) + (b - 1) * log(max(1 - x, 1e-12)) }
    let peak = logpdf(min(max((a - 1) / max(a + b - 2, 1e-9), 1e-6), 1 - 1e-6))
    for i in 1...grid {
        let x = (Double(i) - 0.5) / Double(grid)
        cdf[i] = cdf[i - 1] + exp(logpdf(x) - peak)
    }
    let total = cdf[grid]
    let lo = Double(cdf.firstIndex { $0 >= 0.025 * total } ?? 0) / Double(grid)
    let hi = Double(cdf.firstIndex { $0 >= 0.975 * total } ?? grid) / Double(grid)
    let xs = (0...n).map { xmax * Double($0) / Double(n) }
    let ys = xs.map { exp(logpdf($0) - peak) }
    return (xs, ys, lo, hi)
}

struct BetaRow: View {
    let name: String
    let ab: [Double]
    let xmax: Double
    let m: Metrics
    let theme: Theme
    var body: some View {
        let a = ab[0], b = ab[1]
        let c = betaCurve(a, b, xmax: xmax)
        let mean = a / (a + b)
        VStack(alignment: .leading, spacing: 4 * m.k) {
            HStack(alignment: .firstTextBaseline, spacing: 8 * m.k) {
                Text(pct(mean)).font(TypeFace.font(30 * m.k, 250)).foregroundStyle(theme.ink).monospacedDigit()
                Text(name).font(TypeFace.font(15 * m.k, 400)).foregroundStyle(theme.ink.opacity(0.6))
                Spacer()
                Text("95% in \(pct(c.lo))–\(pct(c.hi))").font(TypeFace.font(13 * m.k, 400)).monospacedDigit()
                    .foregroundStyle(theme.ink.opacity(0.55))
            }
            GeometryReader { g in
                let w = g.size.width, h = g.size.height
                let pt = { (i: Int) in CGPoint(x: w * CGFloat(c.xs[i] / xmax), y: h * CGFloat(1 - c.ys[i])) }
                ZStack {
                    // 95% credible interval, filled under the curve
                    Path { p in
                        let idx = c.xs.indices.filter { c.xs[$0] >= c.lo && c.xs[$0] <= c.hi }
                        guard let f = idx.first, let l = idx.last else { return }
                        p.move(to: CGPoint(x: pt(f).x, y: h))
                        for i in f...l { p.addLine(to: pt(i)) }
                        p.addLine(to: CGPoint(x: pt(l).x, y: h)); p.closeSubpath()
                    }
                    .fill(theme.ink.opacity(theme.kind == .frost ? 0.10 : 0.16))
                    Path { p in
                        p.move(to: pt(0))
                        for i in c.xs.indices.dropFirst() { p.addLine(to: pt(i)) }
                    }
                    .stroke(theme.ink.opacity(0.75), style: StrokeStyle(lineWidth: 1.8 * m.k, lineJoin: .round))
                    Path { p in p.move(to: CGPoint(x: 0, y: h)); p.addLine(to: CGPoint(x: w, y: h)) }
                        .stroke(theme.quiet.opacity(0.45), lineWidth: 1.5)
                }
            }
            .frame(height: 30 * m.k)
            .animation(.easeInOut(duration: 0.3), value: ab)
        }
    }
}

struct DetectorRates: View {
    let pr: Present
    let m: Metrics
    let theme: Theme
    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack(alignment: .firstTextBaseline) {
                Caption(text: "Detector error rates", m: m, theme: theme)
                Spacer()
                Note(text: pr.beta.n == 1 ? "1 answer learned" : "\(pr.beta.n) answers learned", m: m, theme: theme)
            }
            .padding(.bottom, 8 * m.k)
            let xmax = min(1, max(0.4, max(betaHi(pr.beta.m), betaHi(pr.beta.f)) * 1.15))
            HStack(alignment: .top, spacing: 22 * m.k) {
                BetaMini(name: "miss", ab: pr.beta.m, xmax: xmax, m: m, theme: theme)
                BetaMini(name: "false alarm", ab: pr.beta.f, xmax: xmax, m: m, theme: theme)
            }
        }
    }
    private func betaHi(_ ab: [Double]) -> Double { betaCurve(ab[0], ab[1], n: 2, xmax: 1).hi }
}

/// One Beta posterior: mean, 95% credible interval, and the density with the interval shaded.
struct BetaMini: View {
    let name: String
    let ab: [Double]
    let xmax: Double
    let m: Metrics
    let theme: Theme
    var body: some View {
        let a = ab[0], b = ab[1]
        let c = betaCurve(a, b, xmax: xmax)
        VStack(alignment: .leading, spacing: 3 * m.k) {
            HStack(alignment: .firstTextBaseline, spacing: 6 * m.k) {
                Text(pct(a / (a + b))).font(TypeFace.font(30 * m.k, 250)).foregroundStyle(theme.ink).monospacedDigit()
                Text(name).font(TypeFace.font(14 * m.k, 400)).foregroundStyle(theme.ink.opacity(0.6))
            }
            Note(text: "95% in \(pct(c.lo))–\(pct(c.hi))", m: m, theme: theme)
            GeometryReader { g in
                let w = g.size.width, h = g.size.height
                let pt = { (i: Int) in CGPoint(x: w * CGFloat(c.xs[i] / xmax), y: h * CGFloat(1 - c.ys[i])) }
                ZStack {
                    Path { p in
                        let idx = c.xs.indices.filter { c.xs[$0] >= c.lo && c.xs[$0] <= c.hi }
                        guard let f = idx.first, let l = idx.last else { return }
                        p.move(to: CGPoint(x: pt(f).x, y: h))
                        for i in f...l { p.addLine(to: pt(i)) }
                        p.addLine(to: CGPoint(x: pt(l).x, y: h)); p.closeSubpath()
                    }
                    .fill(theme.ink.opacity(theme.kind == .frost ? 0.10 : 0.16))
                    Path { p in
                        p.move(to: pt(0))
                        for i in c.xs.indices.dropFirst() { p.addLine(to: pt(i)) }
                    }
                    .stroke(theme.ink.opacity(0.75), style: StrokeStyle(lineWidth: 1.8 * m.k, lineJoin: .round))
                    Path { p in p.move(to: CGPoint(x: 0, y: h)); p.addLine(to: CGPoint(x: w, y: h)) }
                        .stroke(theme.quiet.opacity(0.45), lineWidth: 1.5)
                }
            }
            .frame(height: 30 * m.k)
            .padding(.top, 4 * m.k)
            .animation(.easeInOut(duration: 0.3), value: ab)
            HStack {
                Note(text: "0%", m: m, theme: theme)
                Spacer()
                Note(text: pct(xmax), m: m, theme: theme)
            }
        }
    }
}

struct SessionColumn: View {
    let state: PanelState
    let m: Metrics
    let theme: Theme
    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            if let s = state.stats {
                if let b = s.bits_per_gesture {
                    StatLine(value: String(format: "%.2f", b), unit: "bits per gesture", m: m, theme: theme)
                }
                if let pr = state.present, let b = s.bits_per_gesture {
                    LimitMeter(bpg: b, capacity: pr.capacity, m: m, theme: theme).padding(.top, 10 * m.k)
                }
                StatLine(value: s.chars_per_min.map { String(format: "%.1f", $0) } ?? "–",
                         unit: "characters per minute", m: m, theme: theme)
                    .padding(.top, 22 * m.k)
                if let g = s.gestures_per_letter, let need = s.bits_needed, let b = s.bits_per_gesture {
                    StatLine(value: String(format: "%.1f", g), unit: "gestures per letter, predicted", m: m, theme: theme)
                        .padding(.top, 18 * m.k)
                    Note(text: String(format: "≈ %.2f bits needed ÷ %.2f bits per gesture", need, b), m: m, theme: theme)
                    if let pr = state.present, let bits = pr.bits, !bits.isEmpty {
                        Note(text: String(format: "Typed so far: %.2f bits needed per letter", bits.reduce(0, +) / Double(bits.count)),
                             m: m, theme: theme).padding(.top, 2 * m.k)
                    }
                    if let p = state.present?.pred {
                        Caption(text: "Prediction vs reality", m: m, theme: theme).padding(.top, 20 * m.k).padding(.bottom, 8 * m.k)
                        PredictionLine(p: p, m: m, theme: theme)
                    }
                    if let pr = state.present {
                        DetectorRates(pr: pr, m: m, theme: theme).padding(.top, 26 * m.k)
                    }
                }
            }
        }
        .frame(width: m.colW, alignment: .leading)
    }
}

struct SideArea: View {
    let state: PanelState
    let m: Metrics
    let theme: Theme
    var body: some View {
        HStack(alignment: .top, spacing: 44 * m.k) {
            BeliefColumn(state: state, m: m, theme: theme)
            SessionColumn(state: state, m: m, theme: theme)
        }
    }
}

// MARK: - Why this group: information gain of a yes/no question through this detector

struct QuestionCurve: View {
    let pr: Present
    let m: Metrics
    let theme: Theme
    var body: some View {
        let curve = pr.ig_curve ?? []
        let top = max(curve.max() ?? 0, 0.01) * 1.12
        let h = 70 * m.k
        let igAt = { (q: Double) -> Double in
            guard curve.count > 1 else { return 0 }
            let x = max(0, min(1, q)) * Double(curve.count - 1)
            let i = min(Int(x), curve.count - 2), t = x - Double(i)
            return curve[i] * (1 - t) + curve[i + 1] * t
        }
        VStack(alignment: .leading, spacing: 0) {
            HStack(alignment: .firstTextBaseline) {
                Caption(text: "Why this group", m: m, theme: theme)
                Spacer()
                if let q = pr.q {
                    Note(text: String(format: "This question %.2f bits. Best possible %.2f, at %@ lit.",
                                      igAt(q), curve.max() ?? 0, pct(pr.q_star ?? 0.5)), m: m, theme: theme)
                }
            }
            .padding(.bottom, 10 * m.k)
            GeometryReader { g in
                let w = g.size.width
                let pt = { (q: Double, v: Double) in CGPoint(x: w * q, y: h * CGFloat(1 - v / top)) }
                let pts = curve.indices.map { pt(Double($0) / Double(max(curve.count - 1, 1)), curve[$0]) }
                ZStack(alignment: .topLeading) {
                    Path { p in
                        guard let f = pts.first, let l = pts.last else { return }
                        p.move(to: CGPoint(x: f.x, y: h)); pts.forEach { p.addLine(to: $0) }
                        p.addLine(to: CGPoint(x: l.x, y: h)); p.closeSubpath()
                    }
                    .fill(theme.ink.opacity(theme.kind == .frost ? 0.06 : 0.10))
                    Path { p in
                        guard let f = pts.first else { return }
                        p.move(to: f); pts.dropFirst().forEach { p.addLine(to: $0) }
                    }
                    .stroke(theme.ink.opacity(0.7), style: StrokeStyle(lineWidth: 2 * m.k, lineJoin: .round))
                    Path { p in p.move(to: CGPoint(x: 0, y: h)); p.addLine(to: CGPoint(x: w, y: h)) }
                        .stroke(theme.quiet.opacity(0.45), lineWidth: 1.5)
                    if let qs = pr.q_star {
                        Path { p in p.move(to: CGPoint(x: w * qs, y: h)); p.addLine(to: pt(qs, igAt(qs))) }
                            .stroke(theme.quiet.opacity(0.8), style: StrokeStyle(lineWidth: 1.5, dash: [4 * m.k, 4 * m.k]))
                    }
                    if let q = pr.q {
                        let c = pt(q, igAt(q))
                        Circle().fill(theme.highlight).frame(width: 26 * m.k, height: 26 * m.k)
                            .blur(radius: 8 * m.k).opacity(0.45).position(c)
                        Circle().fill(theme.highlight).frame(width: 11 * m.k, height: 11 * m.k).position(c)
                    }
                }
                .animation(.spring(response: 0.45, dampingFraction: 0.85), value: pr.q)
            }
            .frame(height: h)
            ZStack(alignment: .topLeading) {
                GeometryReader { g in
                    let w = g.size.width
                    Note(text: "0%", m: m, theme: theme).position(x: 10 * m.k, y: 9 * m.k)
                    Note(text: "50%", m: m, theme: theme).position(x: w / 2, y: 9 * m.k)
                    Note(text: "100%", m: m, theme: theme).position(x: w - 16 * m.k, y: 9 * m.k)
                    if let qs = pr.q_star, abs(qs - 0.5) > 0.04 {
                        Text("q*").font(TypeFace.font(12.5 * m.k, 500)).foregroundStyle(theme.ink.opacity(0.6))
                            .position(x: w * qs, y: 9 * m.k)
                    }
                }
            }
            .frame(height: 20 * m.k)
            Note(text: "Share of the probability in the lit group, and the bits one gesture is expected to give",
                 m: m, theme: theme)
        }
    }
}

// MARK: - Prediction vs reality: simulated band (CLT) and measured mean (bootstrap CI)

struct PredictionLine: View {
    let p: Prediction
    let m: Metrics
    let theme: Theme
    var body: some View {
        let hiX = max(8, ceil(max(p.band_hi ?? 0, p.hi ?? 0, p.mu * 1.8)))
        VStack(alignment: .leading, spacing: 6 * m.k) {
            GeometryReader { g in
                let w = g.size.width
                let x = { (v: Double) in w * CGFloat(min(max(v / hiX, 0), 1)) }
                let mid: CGFloat = 13 * m.k
                ZStack(alignment: .topLeading) {
                    Path { q in q.move(to: CGPoint(x: 0, y: mid)); q.addLine(to: CGPoint(x: w, y: mid)) }
                        .stroke(theme.quiet.opacity(0.4), lineWidth: 1.5)
                    if let lo = p.band_lo, let hi = p.band_hi {
                        Capsule().fill(theme.ink.opacity(theme.kind == .frost ? 0.13 : 0.2))
                            .frame(width: max(8 * m.k, x(hi) - x(lo)), height: 16 * m.k)
                            .position(x: (x(lo) + x(hi)) / 2, y: mid)
                    }
                    Rectangle().fill(theme.ink.opacity(0.45)).frame(width: 2, height: 22 * m.k)
                        .position(x: x(p.mu), y: mid)
                    if let mean = p.mean, let lo = p.lo, let hi = p.hi {
                        Path { q in q.move(to: CGPoint(x: x(lo), y: mid)); q.addLine(to: CGPoint(x: x(hi), y: mid)) }
                            .stroke(theme.ink, style: StrokeStyle(lineWidth: 2.2 * m.k, lineCap: .round))
                        Circle().fill(theme.ink).frame(width: 11 * m.k, height: 11 * m.k).position(x: x(mean), y: mid)
                    }
                }
                .animation(.easeInOut(duration: 0.35), value: p)
            }
            .frame(height: 26 * m.k)
            HStack {
                Note(text: "0", m: m, theme: theme)
                Spacer()
                Note(text: "\(Int(hiX)) gestures per letter", m: m, theme: theme)
            }
            if let lo = p.band_lo, let hi = p.band_hi {
                Note(text: String(format: "Band: simulated %.1f, 95%% range for %d letters %.1f–%.1f", p.mu, p.n, lo, hi),
                     m: m, theme: theme)
            } else {
                Note(text: String(format: "Simulation of this setup predicts %.1f. Type a letter to compare.", p.mu),
                     m: m, theme: theme)
            }
            if let mean = p.mean, let lo = p.lo, let hi = p.hi {
                let inside = (p.band_lo ?? 0) <= mean && mean <= (p.band_hi ?? 99)
                Note(text: String(format: "Dot: measured %.1f, bootstrap 95%% CI %.1f–%.1f", mean, lo, hi), m: m, theme: theme)
                Text(inside ? "Inside the prediction" : "Outside the prediction")
                    .font(TypeFace.font(15 * m.k, 500)).foregroundStyle(theme.ink.opacity(0.8)).padding(.top, 2 * m.k)
            }
        }
    }
}

// MARK: - Surprise of each typed letter, hung under the typed text

struct SurpriseBars: View {
    let shown: String
    let bits: [Double?]
    let font: Font
    let m: Metrics
    let theme: Theme
    var body: some View {
        HStack(alignment: .firstTextBaseline, spacing: 0) {
            ForEach(Array(shown.enumerated()), id: \.offset) { i, c in
                Text(String(c) == " " ? "\u{00A0}" : String(c)).font(font).hidden()
                    .overlay(alignment: .bottom) {
                        if i < bits.count, let b = bits[i] {
                            // thin bar hanging down from a shared line: taller = more surprising letter
                            Capsule().fill(theme.ink.opacity(theme.kind == .frost ? 0.34 : 0.45))
                                .frame(width: 4 * m.k, height: max(3 * m.k, 22 * m.k * CGFloat(min(b, 8) / 8)))
                                .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .top)
                                .frame(height: 22 * m.k)
                                .offset(y: 26 * m.k)
                        }
                    }
            }
            if !shown.isEmpty {
                Text("bits each letter cost").font(TypeFace.font(12 * m.k, 450)).foregroundStyle(theme.ink.opacity(0.45))
                    .fixedSize().hidden()
                    .overlay(alignment: .topLeading) {
                        Text("bits each letter cost").font(TypeFace.font(12 * m.k, 450))
                            .foregroundStyle(theme.ink.opacity(0.45)).fixedSize()
                            .offset(x: 10 * m.k, y: 28 * m.k)
                    }
            }
        }
    }
}
