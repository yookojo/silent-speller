// State received from Python (source of truth) and local animation state.
import Foundation
import SwiftUI
import AppKit

let SYMBOLS: [String] = (97...122).map { String(UnicodeScalar($0)!) } + [" ", "<"]
let SPACE_IDX = 26, BACK_IDX = 27
let PANEL_PORT: UInt16 = 9110   // Python -> panel
let KEYS_PORT: UInt16 = 9111    // panel -> Python

struct Stats: Codable, Equatable {
    var bits_per_gesture: Double?
    var chars_per_min: Double?
    var bits_needed: Double?
    var gestures_per_letter: Double?   // predicted (north-star)
    var measured_gpl: Double?          // measured so far
}

/// Presentation mode: the Bayes story of one letter plus the session's channel.
struct Trajectory: Codable, Equatable { var sym: Int; var p: [Double] }
struct Answer: Codable, Equatable { var yes: Bool; var conf: Double }
struct Update: Codable, Equatable { var yes: Bool; var like_in: Double; var like_out: Double; var soft: Bool }
struct Betas: Codable, Equatable { var m: [Double]; var f: [Double]; var n: Int }
struct Present: Codable, Equatable {
    var done: Int?              // letter just committed (nil = letter in progress)
    var tau: Double
    var entropy: Double         // bits of uncertainty left about this letter
    var traj: [Trajectory]      // top candidates: posterior after each gesture (index 0 = prior)
    var answers: [Answer]
    var update: Update?         // likelihoods used by the last gesture's Bayes update
    var bpg: [Double]           // expected bits per question, recent questions
    var capacity: Double        // channel limit, bits per gesture
    var beta: Betas             // Beta posteriors on miss and false-alarm rates
    var q: Double? = nil        // highlighted posterior mass of the current question
    var q_star: Double? = nil   // information-maximizing mass for this channel
    var ig_curve: [Double]? = nil  // IG(q) on 51 evenly spaced q in [0, 1]
    var bits: [Double]? = nil   // surprisal of each typed character, -log2 P_LM
    var lm_bits: Double? = nil  // the LM's held-out bits per character
    var pred: Prediction? = nil
}
struct Prediction: Codable, Equatable {
    var mu: Double              // simulated mean gestures per commit
    var n: Int                  // commits measured so far
    var n_sim: Int
    var band_lo: Double? = nil  // CLT 95% band for the mean of n commits
    var band_hi: Double? = nil
    var mean: Double? = nil     // measured mean and percentile-bootstrap 95% CI
    var lo: Double? = nil
    var hi: Double? = nil
}

struct PanelState: Codable, Equatable {
    var text: String = ""
    var post: [Double] = Array(repeating: 1.0 / 28, count: 28)
    var lit: [Bool] = Array(repeating: false, count: 28)
    var phase: String = "idle"            // idle | asking | thinking | paused
    var window_t0: Double? = nil          // host uptime (same clock as Python monotonic)
    var window_dur: Double? = nil
    var instruction: String = "Clench once to start."
    var status: String? = nil
    var status_kind: String? = nil        // warn | info
    var stats: Stats? = nil
    var label: String? = nil              // e.g. "Replay at 0.5× speed"
    var theme: String? = nil              // frost | night
    var presentation: Bool? = nil
    var present: Present? = nil
    // record mode (guided calibration): the grid is replaced by one big cue
    var mode: String? = nil               // nil = speller | record
    var cue: String? = nil                // e.g. "Clench", "Rest"
    var cue_kind: String? = nil           // gesture | rest
    var cue_active: Bool? = nil           // false = get ready (preview), true = do it now
    var cue_sub: String? = nil            // optional line under the cue (overrides Now / Don't clench)
    var count: Int? = nil
    var total: Int? = nil
}

/// Frozen animation values, used only by render mode to capture mid-animation states.
struct Freeze: Codable, Equatable {
    var progress: Double? = nil      // response line fill 0...1
    var flyer_symbol: Int? = nil     // commit glide in flight
    var flyer_t: Double? = nil       // 0 = at grid cell, 1 = landed
    var flash: Double? = nil         // 0...1 commit color on last typed char
    var pulse: Double? = nil         // 0...1 gesture pulse on glow pool
    var ghost: String? = nil         // backspace ghost char
    var ghost_t: Double? = nil       // 0...1 ghost slide-out
    var max_chars: Int? = nil        // typed text shown before "…" (title card needs the whole line)
}

struct Flyer: Equatable { let id = UUID(); let symbol: Int }
struct Ghost: Equatable { let id = UUID(); let char: String }

final class PanelModel: ObservableObject {
    @Published var state = PanelState()
    @Published var theme: ThemeKind = .frost
    @Published var presentation = false
    @Published var showHelp = false        // ? key: keyboard shortcuts sheet
    @Published var toast: String? = nil     // short confirmation, e.g. "Copied"
    @Published var intro = false           // video intro: the typed text is the biggest thing on screen
    @Published var flyer: Flyer? = nil
    @Published var hideLast = false
    @Published var flash: Double = 0       // 1 = Commit color, 0 = Ink
    @Published var pulse: Double = 0
    @Published var ghost: Ghost? = nil
    @Published var ghostOut = false
    var freeze: Freeze? = nil
    var reduceMotion: Bool { NSWorkspace.shared.accessibilityDisplayShouldReduceMotion }
    var onLayoutChange: (() -> Void)?

    func apply(_ s: PanelState) {
        if let t = s.theme, let k = ThemeKind(rawValue: t), k != theme { theme = k }
        if let p = s.presentation, p != presentation { presentation = p; onLayoutChange?() }
        state = s
    }

    func event(_ name: String, symbol: Int?, char: String?) {
        switch name {
        case "gesture":
            withAnimation(.easeOut(duration: 0.18)) { pulse = 1 }
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.2) {
                withAnimation(.easeInOut(duration: 0.55)) { self.pulse = 0 }
            }
        case "commit":
            guard let sym = symbol else { return }
            if reduceMotion || intro {   // intro: the letter appears at once in the big text, no glide
                flash = 1
                withAnimation(.easeOut(duration: 0.6).delay(0.15)) { flash = 0 }
                return
            }
            hideLast = true
            flyer = Flyer(symbol: sym)
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.42) {
                self.flyer = nil
                self.hideLast = false
                self.flash = 1
                withAnimation(.easeOut(duration: 0.7).delay(0.12)) { self.flash = 0 }
            }
        case "backspace":
            let g = Ghost(char: char ?? "")
            ghost = g; ghostOut = false
            if reduceMotion {
                DispatchQueue.main.asyncAfter(deadline: .now() + 0.25) { if self.ghost == g { self.ghost = nil } }
                return
            }
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.12) {
                withAnimation(.easeIn(duration: 0.32)) { self.ghostOut = true }
            }
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.5) { if self.ghost == g { self.ghost = nil } }
        default: break
        }
    }
}

// MARK: - UDP link with Python (POSIX sockets, background thread)

final class Link {
    private var fd: Int32 = -1
    private let model: PanelModel

    init(model: PanelModel) { self.model = model }

    func start() {
        fd = socket(AF_INET, SOCK_DGRAM, 0)
        var yes: Int32 = 1
        setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &yes, socklen_t(MemoryLayout<Int32>.size))
        var addr = sockaddr_in()
        addr.sin_family = sa_family_t(AF_INET)
        addr.sin_port = PANEL_PORT.bigEndian
        addr.sin_addr.s_addr = inet_addr("127.0.0.1")
        let ok = withUnsafePointer(to: &addr) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { bind(fd, $0, socklen_t(MemoryLayout<sockaddr_in>.size)) }
        }
        guard ok == 0 else { NSLog("panel: could not bind UDP \(PANEL_PORT)"); return }
        Thread.detachNewThread { [weak self] in self?.loop() }
    }

    private func loop() {
        var buf = [UInt8](repeating: 0, count: 65536)
        while true {
            let n = recv(fd, &buf, buf.count, 0)
            if n <= 0 { continue }
            let data = Data(buf[0..<n])
            guard let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { continue }
            if (obj["type"] as? String) == "event" {
                let name = obj["name"] as? String ?? ""
                let sym = obj["symbol"] as? Int
                let ch = obj["char"] as? String
                DispatchQueue.main.async { self.model.event(name, symbol: sym, char: ch) }
            } else if let s = try? JSONDecoder().decode(PanelState.self, from: data) {
                DispatchQueue.main.async { self.model.apply(s) }
            }
        }
    }

    func sendKey(_ key: String) {
        let s = socket(AF_INET, SOCK_DGRAM, 0)
        defer { close(s) }
        var addr = sockaddr_in()
        addr.sin_family = sa_family_t(AF_INET)
        addr.sin_port = KEYS_PORT.bigEndian
        addr.sin_addr.s_addr = inet_addr("127.0.0.1")
        let msg = Array("{\"key\":\"\(key)\"}".utf8)
        _ = withUnsafePointer(to: &addr) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                sendto(s, msg, msg.count, 0, $0, socklen_t(MemoryLayout<sockaddr_in>.size))
            }
        }
    }
}
