// AirPods motion reader inside the panel app. macOS delivers headphone motion only to the
// ACTIVE app, so the app the user interacts with (this panel) must be the one reading it.
// Same UDP format/port (9109) and CSV log as Ears.app.
import Foundation
import CoreMotion
import Network
import AppKit
import SwiftUI

final class MotionStreamer: NSObject, ObservableObject, CMHeadphoneMotionManagerDelegate {
    private let manager = CMHeadphoneMotionManager()
    private let queue: OperationQueue = {
        let q = OperationQueue()
        q.name = "ears.motion"
        q.maxConcurrentOperationCount = 1
        q.qualityOfService = .userInteractive
        return q
    }()
    private var udp: NWConnection?
    private var logHandle: FileHandle?
    private var activity: NSObjectProtocol?
    private var stampTimes: [Double] = []      // recent motion timestamps (motion queue only)
    private var plotBuffer: [Double] = []      // recent |rotation rate| (motion queue only)
    private var sampleCount = 0

    @Published var available = false
    @Published var connected = false
    @Published var streaming = false
    @Published var rateHz: Double = 0
    @Published var location = "unknown"
    @Published var samples = 0
    @Published var plot: [Double] = []
    @Published var logPath = ""
    @Published var lastError = ""
    @Published var port: UInt16 = 9109

    override init() {
        super.init()
        manager.delegate = self
        available = manager.isDeviceMotionAvailable
    }

    static func sessionsDir() -> URL {
        if let env = ProcessInfo.processInfo.environment["EARS_DATA_DIR"] {
            return URL(fileURLWithPath: env)
        }
        // Default: <repo>/data/streams, assuming the app sits in <repo>/ears/build/
        let app = Bundle.main.bundleURL   // <repo>/panel/build/Panel.app
        return app.deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent().appendingPathComponent("data/streams")
    }

    func start() {
        guard !streaming else { return }
        available = manager.isDeviceMotionAvailable
        guard available else { lastError = "Headphone motion not available (are AirPods Pro the audio output?)"; return }

        // UDP to the Python side
        let conn = NWConnection(host: "127.0.0.1", port: NWEndpoint.Port(rawValue: port)!, using: .udp)
        conn.start(queue: .global(qos: .userInteractive))
        udp = conn

        // Raw CSV log (every sample, regardless of whether Python is listening)
        let dir = MotionStreamer.sessionsDir()
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let fmt = DateFormatter(); fmt.dateFormat = "yyyyMMdd-HHmmss"
        let url = dir.appendingPathComponent("stream-\(fmt.string(from: Date())).csv")
        FileManager.default.createFile(atPath: url.path, contents: nil)
        logHandle = try? FileHandle(forWritingTo: url)
        logHandle?.write("t,tu,ax,ay,az,rx,ry,rz,pitch,roll,yaw,qx,qy,qz,qw,sensor_location\n".data(using: .utf8)!)
        logPath = url.path

        activity = ProcessInfo.processInfo.beginActivity(
            options: [.userInitiated, .idleSystemSleepDisabled, .latencyCritical],
            reason: "Streaming headphone motion")

        sampleCount = 0
        stampTimes.removeAll(); plotBuffer.removeAll()
        manager.startDeviceMotionUpdates(to: queue) { [weak self] motion, error in
            guard let self else { return }
            if let error { DispatchQueue.main.async { self.lastError = error.localizedDescription }; return }
            guard let m = motion else { return }
            self.handle(m)
        }
        streaming = true
        lastError = ""
    }

    func stop() {
        manager.stopDeviceMotionUpdates()
        udp?.cancel(); udp = nil
        try? logHandle?.close(); logHandle = nil
        if let a = activity { ProcessInfo.processInfo.endActivity(a); activity = nil }
        streaming = false
    }

    private func locString(_ m: CMDeviceMotion) -> String {
        switch m.sensorLocation {
        case .headphoneLeft: return "left"
        case .headphoneRight: return "right"
        case .default: return "default"
        @unknown default: return "unknown"
        }
    }

    private func handle(_ m: CMDeviceMotion) {
        let tu = ProcessInfo.processInfo.systemUptime
        let a = m.userAcceleration, r = m.rotationRate, q = m.attitude.quaternion
        let loc = locString(m)
        let vals: [Double] = [m.timestamp, tu, a.x, a.y, a.z, r.x, r.y, r.z,
                              m.attitude.pitch, m.attitude.roll, m.attitude.yaw, q.x, q.y, q.z, q.w]
        let csv = vals.map { String(format: "%.6f", $0) }.joined(separator: ",") + ",\(loc)\n"
        logHandle?.write(csv.data(using: .utf8)!)

        let json = String(format:
            "{\"t\":%.6f,\"tu\":%.6f,\"ax\":%.6f,\"ay\":%.6f,\"az\":%.6f,\"rx\":%.6f,\"ry\":%.6f,\"rz\":%.6f,\"pitch\":%.6f,\"roll\":%.6f,\"yaw\":%.6f,\"qx\":%.6f,\"qy\":%.6f,\"qz\":%.6f,\"qw\":%.6f,\"loc\":\"%@\"}",
            vals[0], vals[1], vals[2], vals[3], vals[4], vals[5], vals[6], vals[7],
            vals[8], vals[9], vals[10], vals[11], vals[12], vals[13], vals[14], loc)
        udp?.send(content: json.data(using: .utf8), completion: .contentProcessed { _ in })

        // Rate over the last ~2 s of motion timestamps; plot of |rotation rate|.
        sampleCount += 1
        stampTimes.append(m.timestamp)
        while let first = stampTimes.first, m.timestamp - first > 2.0 { stampTimes.removeFirst() }
        plotBuffer.append(sqrt(r.x * r.x + r.y * r.y + r.z * r.z))
        if plotBuffer.count > 300 { plotBuffer.removeFirst(plotBuffer.count - 300) }

        if sampleCount % 5 == 0 {
            let span = (stampTimes.last ?? 0) - (stampTimes.first ?? 0)
            let rate = span > 0 ? Double(stampTimes.count - 1) / span : 0
            let snapshot = plotBuffer, n = sampleCount
            DispatchQueue.main.async {
                self.rateHz = rate; self.location = loc; self.samples = n; self.plot = snapshot
            }
        }
    }

    private func sendEvent(_ name: String) {
        let tu = ProcessInfo.processInfo.systemUptime
        let json = String(format: "{\"event\":\"%@\",\"tu\":%.6f}", name, tu)
        udp?.send(content: json.data(using: .utf8), completion: .contentProcessed { _ in })
        logHandle?.write("# \(name) \(tu)\n".data(using: .utf8)!)
    }

    // CMHeadphoneMotionManagerDelegate (called off the main thread)
    func headphoneMotionManagerDidConnect(_ manager: CMHeadphoneMotionManager) {
        sendEvent("connect")
        DispatchQueue.main.async { self.connected = true }
    }
    func headphoneMotionManagerDidDisconnect(_ manager: CMHeadphoneMotionManager) {
        sendEvent("disconnect")
        DispatchQueue.main.async { self.connected = false }
    }
}

