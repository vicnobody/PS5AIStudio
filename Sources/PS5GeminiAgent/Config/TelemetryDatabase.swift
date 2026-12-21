import Foundation
import SQLite3

public struct TelemetryLogEntry: Sendable {
    public let source: String
    public let step: Int
    public let model: String
    public let scene: String
    public let latencyMs: Int
    public let r2: Int
    public let l2: Int
    public let leftX: Int
    public let leftY: Int
    public let rightX: Int
    public let rightY: Int
    public let buttons: String
    public let pixelDiff: Double
    public let stuckSeconds: Double
    public let watchdogActive: Bool
    public let speedPolicy: String
    public let summary: String
    public let prompt: String
    public let rawOutput: String
    public let errorMsg: String

    public init(
        source: String,
        step: Int = 0,
        model: String = "",
        scene: String = "",
        latencyMs: Int = 0,
        r2: Int = 0,
        l2: Int = 0,
        leftX: Int = 0,
        leftY: Int = 0,
        rightX: Int = 0,
        rightY: Int = 0,
        buttons: String = "",
        pixelDiff: Double = 0,
        stuckSeconds: Double = 0,
        watchdogActive: Bool = false,
        speedPolicy: String = "",
        summary: String = "",
        prompt: String = "",
        rawOutput: String = "",
        errorMsg: String = ""
    ) {
        self.source = source
        self.step = step
        self.model = model
        self.scene = scene
        self.latencyMs = latencyMs
        self.r2 = r2
        self.l2 = l2
        self.leftX = leftX
        self.leftY = leftY
        self.rightX = rightX
        self.rightY = rightY
        self.buttons = buttons
        self.pixelDiff = pixelDiff
        self.stuckSeconds = stuckSeconds
        self.watchdogActive = watchdogActive
        self.speedPolicy = speedPolicy
        self.summary = summary
        self.prompt = prompt
        self.rawOutput = rawOutput
        self.errorMsg = errorMsg
    }
}

/// Zero-dependency native SQLite3 WAL-mode telemetry logger.
/// Records every fast loop, slow vision loop, Google Meta-Agent call, DualSense TX packet,
/// Watchdog trigger, and error indexed by timestamp (`ts_ms`) so the agent can query & debug directly.
public final class TelemetryDatabase: @unchecked Sendable {
    public static var defaultPath: String {
        if let envRoot = ProcessInfo.processInfo.environment["PS5_STUDIO_ROOT"], !envRoot.isEmpty {
            return "\(envRoot)/telemetry.sqlite"
        }
        if let projectDir = Bundle.main.infoDictionary?["PS5StudioProjectDir"] as? String,
           !projectDir.isEmpty,
           FileManager.default.fileExists(atPath: projectDir) {
            return "\(projectDir)/telemetry.sqlite"
        }
        return "\(FileManager.default.currentDirectoryPath)/telemetry.sqlite"
    }
    public static let shared = TelemetryDatabase(path: defaultPath)

    public let dbPath: String
    public let sessionID: String
    private let queue = DispatchQueue(label: "com.ps5gemini.telemetry.sqlite", qos: .utility)
    private var db: OpaquePointer?
    private let isoFormatter: ISO8601DateFormatter = {
        let f = ISO8601DateFormatter()
        f.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        return f
    }()

    public init(path: String = TelemetryDatabase.defaultPath) {
        self.dbPath = path
        self.sessionID = String(UUID().uuidString.prefix(8))
        queue.sync {
            self.openAndMigrate()
        }
    }

    deinit {
        queue.sync {
            if let db = self.db {
                sqlite3_close(db)
                self.db = nil
            }
        }
    }

    private func openAndMigrate() {
        let dir = URL(fileURLWithPath: dbPath).deletingLastPathComponent()
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)

        var handle: OpaquePointer?
        if sqlite3_open_v2(dbPath, &handle, SQLITE_OPEN_CREATE | SQLITE_OPEN_READWRITE | SQLITE_OPEN_FULLMUTEX, nil) != SQLITE_OK {
            return
        }
        self.db = handle

        let schema = """
        PRAGMA journal_mode=WAL;
        PRAGMA synchronous=NORMAL;
        CREATE TABLE IF NOT EXISTS events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts_ms INTEGER NOT NULL,
            iso_time TEXT NOT NULL,
            session_id TEXT NOT NULL,
            source TEXT NOT NULL,
            step INTEGER DEFAULT 0,
            model TEXT DEFAULT '',
            scene TEXT DEFAULT '',
            latency_ms INTEGER DEFAULT 0,
            r2 INTEGER DEFAULT 0,
            l2 INTEGER DEFAULT 0,
            left_x INTEGER DEFAULT 0,
            left_y INTEGER DEFAULT 0,
            right_x INTEGER DEFAULT 0,
            right_y INTEGER DEFAULT 0,
            buttons TEXT DEFAULT '',
            pixel_diff REAL DEFAULT 0,
            stuck_s REAL DEFAULT 0,
            watchdog_active INTEGER DEFAULT 0,
            speed_policy TEXT DEFAULT '',
            summary TEXT DEFAULT '',
            prompt TEXT DEFAULT '',
            raw_output TEXT DEFAULT '',
            error_msg TEXT DEFAULT ''
        );
        CREATE INDEX IF NOT EXISTS idx_events_ts ON events(ts_ms DESC);
        CREATE INDEX IF NOT EXISTS idx_events_source ON events(source, ts_ms DESC);
        """
        sqlite3_exec(handle, schema, nil, nil, nil)
    }

    public func log(_ entry: TelemetryLogEntry) {
        let now = Date()
        let tsMs = Int64((now.timeIntervalSince1970 * 1000.0).rounded())
        let iso = isoFormatter.string(from: now)
        let sid = sessionID

        queue.async { [weak self] in
            guard let self, let db = self.db else { return }
            let sql = """
            INSERT INTO events (
                ts_ms, iso_time, session_id, source, step, model, scene, latency_ms,
                r2, l2, left_x, left_y, right_x, right_y, buttons,
                pixel_diff, stuck_s, watchdog_active, speed_policy,
                summary, prompt, raw_output, error_msg
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """
            var stmt: OpaquePointer?
            guard sqlite3_prepare_v2(db, sql, -1, &stmt, nil) == SQLITE_OK, let stmt else { return }
            defer { sqlite3_finalize(stmt) }

            let transient = unsafeBitCast(-1, to: sqlite3_destructor_type.self)
            sqlite3_bind_int64(stmt, 1, tsMs)
            sqlite3_bind_text(stmt, 2, iso, -1, transient)
            sqlite3_bind_text(stmt, 3, sid, -1, transient)
            sqlite3_bind_text(stmt, 4, entry.source, -1, transient)
            sqlite3_bind_int(stmt, 5, Int32(entry.step))
            sqlite3_bind_text(stmt, 6, entry.model, -1, transient)
            sqlite3_bind_text(stmt, 7, entry.scene, -1, transient)
            sqlite3_bind_int(stmt, 8, Int32(entry.latencyMs))
            sqlite3_bind_int(stmt, 9, Int32(entry.r2))
            sqlite3_bind_int(stmt, 10, Int32(entry.l2))
            sqlite3_bind_int(stmt, 11, Int32(entry.leftX))
            sqlite3_bind_int(stmt, 12, Int32(entry.leftY))
            sqlite3_bind_int(stmt, 13, Int32(entry.rightX))
            sqlite3_bind_int(stmt, 14, Int32(entry.rightY))
            sqlite3_bind_text(stmt, 15, entry.buttons, -1, transient)
            sqlite3_bind_double(stmt, 16, entry.pixelDiff)
            sqlite3_bind_double(stmt, 17, entry.stuckSeconds)
            sqlite3_bind_int(stmt, 18, entry.watchdogActive ? 1 : 0)
            sqlite3_bind_text(stmt, 19, entry.speedPolicy, -1, transient)
            sqlite3_bind_text(stmt, 20, entry.summary, -1, transient)
            sqlite3_bind_text(stmt, 21, String(entry.prompt.prefix(4000)), -1, transient)
            sqlite3_bind_text(stmt, 22, String(entry.rawOutput.prefix(8000)), -1, transient)
            sqlite3_bind_text(stmt, 23, String(entry.errorMsg.prefix(1000)), -1, transient)

            sqlite3_step(stmt)
        }
    }

    public func flushSync() {
        queue.sync {}
    }

    public func rowCount() -> Int {
        queue.sync {
            guard let db = self.db else { return 0 }
            var stmt: OpaquePointer?
            guard sqlite3_prepare_v2(db, "SELECT COUNT(*) FROM events;", -1, &stmt, nil) == SQLITE_OK, let stmt else { return 0 }
            defer { sqlite3_finalize(stmt) }
            if sqlite3_step(stmt) == SQLITE_ROW {
                return Int(sqlite3_column_int64(stmt, 0))
            }
            return 0
        }
    }
}
