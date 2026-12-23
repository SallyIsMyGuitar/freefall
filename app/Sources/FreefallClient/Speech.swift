import AVFoundation
import Foundation
import FreefallCore

/// Spoken replies: every `say` line is spoken as it arrives.
///
/// The default engine is the on-device voice (AVSpeechSynthesizer): no key,
/// no network. The optional cloud voice uses the OpenAI key the app already
/// keeps for the brain, or Mistral's voice its key; both stream and start
/// playing on the first chunk.
/// It is off by default and falls back to the on-device voice without a key.
/// `stop()` silences either engine at once (talk shortcut, Esc).
public protocol SpeechEngine: AnyObject {
    var name: String { get }
    /// Queue one line; lines play in order.
    func speak(_ text: String)
    /// Stop now and drop everything queued.
    func stop()
}

/// What the user picked in Settings > Voice.
public struct SpeechSettings: Equatable, Sendable {
    public enum Engine: String, CaseIterable, Sendable {
        case system  // on-device, default
        case openai  // cloud, optional
        case mistral  // cloud, optional

        /// Keychain account = env var name of the voice's key; nil on this Mac.
        public var keyAccount: String? {
            switch self {
            case .system: return nil
            case .openai: return "OPENAI_API_KEY"
            case .mistral: return "MISTRAL_API_KEY"
            }
        }
    }

    /// Spoken replies are opt-in: off unless the user turned them on.
    public var enabled = false
    public var engine: Engine = .system
    /// On-device: an AVSpeechSynthesisVoice identifier (nil = the system
    /// voice for the user's language). Cloud: an OpenAI voice name
    /// or a Mistral voice id.
    public var voice: String?
    /// 0...1, 0.5 is normal speed.
    public var rate: Double = 0.5

    public init(enabled: Bool = false, engine: Engine = .system, voice: String? = nil, rate: Double = 0.5) {
        self.enabled = enabled
        self.engine = engine
        self.voice = voice
        self.rate = rate
    }

    public static let cloudVoices = ["alloy", "ash", "coral", "echo", "fable", "nova", "onyx", "sage", "shimmer"]

    /// Some of Mistral's preset voices (docs.mistral.ai, Voices), German first; the first is the default.
    public static let mistralVoices: [(id: String, name: String)] = [
        ("voice_481", "Heidi (German)"), ("voice_3158", "Jonas (German)"),
        ("voice_478", "Sheila (English, US)"), ("voice_485", "Rob (English, US)"),
        ("voice_1787", "Mary (English, UK)"), ("voice_1788", "David (English, UK)"),
        ("voice_592", "Marie (French)"), ("voice_3159", "Julien (French)"),
        ("voice_483", "Elena (Spanish)"), ("voice_482", "Lorenzo (Italian)"),
    ]
}

public enum Speech {
    /// The engine for these settings, or nil when voice is off. A cloud
    /// voice needs its company's key (`key`); without one the on-device voice speaks.
    public static func make(_ s: SpeechSettings, key: () -> String?) -> SpeechEngine? {
        guard s.enabled else { return nil }
        let local = SystemSpeech(voice: s.engine == .system ? s.voice : nil, rate: s.rate)
        guard s.engine != .system, let secret = key()?.trimmingCharacters(in: .whitespacesAndNewlines), !secret.isEmpty else {
            return local
        }
        switch s.engine {
        case .system: return local
        case .openai:
            let voice = s.voice.flatMap { SpeechSettings.cloudVoices.contains($0) ? $0 : nil } ?? "alloy"
            return OpenAISpeech(key: secret, voice: voice, rate: s.rate, fallback: local)
        case .mistral:
            let known = SpeechSettings.mistralVoices.map(\.id)
            let voice = s.voice.flatMap { known.contains($0) ? $0 : nil } ?? known[0]
            return MistralSpeech(key: secret, voice: voice, fallback: local)
        }
    }
}

// MARK: - On-device

public final class SystemSpeech: SpeechEngine {
    public let name = "system"
    let synth = AVSpeechSynthesizer()
    let voice: AVSpeechSynthesisVoice?
    let rate: Float

    public init(voice: String? = nil, rate: Double = 0.5) {
        self.voice = voice.flatMap { AVSpeechSynthesisVoice(identifier: $0) }
        // AVSpeechUtterance's own scale: 0...1, default 0.5.
        let lo = Double(AVSpeechUtteranceMinimumSpeechRate), hi = Double(AVSpeechUtteranceMaximumSpeechRate)
        self.rate = Float(lo + (hi - lo) * min(1, max(0, rate)))
    }

    /// The utterance `speak` plays for a line; nil for a blank one.
    public func utterance(_ text: String) -> AVSpeechUtterance? {
        let t = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !t.isEmpty else { return nil }
        let u = AVSpeechUtterance(string: t)
        u.voice = voice
        u.rate = rate
        return u
    }

    public func speak(_ text: String) {
        guard let u = utterance(text) else { return }
        synth.speak(u)  // queued after anything still speaking
    }

    public func stop() { synth.stopSpeaking(at: .immediate) }

    /// Installed voices for the Settings picker: (identifier, "Name (language)").
    public static var voices: [(id: String, name: String)] {
        AVSpeechSynthesisVoice.speechVoices()
            .sorted { ($0.language, $0.name) < ($1.language, $1.name) }
            .map { ($0.identifier, "\($0.name) (\($0.language))") }
    }
}

// MARK: - Cloud, streamed

/// Where streamed PCM16 24 kHz mono audio goes. `VoicePlayer` plays it.
public protocol PCMSink: AnyObject {
    func play(_ pcm: Data)
    func flush()
}

extension VoicePlayer: PCMSink {}

/// What the cloud voices share: one line at a time, played while it streams,
/// spoken on this Mac when the service fails. A subclass says how to ask for
/// a line and how to read PCM16 out of the answer.
public class CloudSpeech: SpeechEngine {
    public var name: String { "cloud" }
    /// 100 ms of PCM16 at 24 kHz: the first chunk played, and each after it.
    static let chunkBytes = 4_800

    /// Bytes of the response body as they arrive; throws on a non-2xx status.
    public typealias Fetch = (URLRequest) -> AsyncThrowingStream<Data, Error>

    let key: String
    let voice: String
    let sink: PCMSink
    let fetch: Fetch
    let fallback: SpeechEngine?
    /// Plain-words errors (never the key), for the client log.
    public var onError: ((String) -> Void)?

    private let lock = NSLock()
    private var queue: [String] = []
    private var worker: Task<Void, Never>?
    private var generation = 0

    init(key: String, voice: String, sink: PCMSink, fallback: SpeechEngine?, fetch: @escaping Fetch) {
        self.key = key
        self.voice = voice
        self.sink = sink
        self.fallback = fallback
        self.fetch = fetch
    }

    /// The request that speaks one line.
    public func request(for text: String) -> URLRequest {
        fatalError("a CloudSpeech subclass makes the request")
    }

    /// A reader for one answer: pieces of the body in, PCM16 out.
    func makeDecoder() -> (Data) throws -> Data { { $0 } }

    /// The request both services take: a key and a JSON body.
    func post(_ url: URL, _ body: [String: Any]) -> URLRequest {
        var r = URLRequest(url: url)
        r.httpMethod = "POST"
        r.timeoutInterval = 20
        r.setValue("Bearer \(key)", forHTTPHeaderField: "Authorization")
        r.setValue("application/json", forHTTPHeaderField: "Content-Type")
        r.httpBody = try? JSONSerialization.data(withJSONObject: body, options: [.sortedKeys])
        return r
    }

    public func speak(_ text: String) {
        let t = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !t.isEmpty else { return }
        lock.lock()
        queue.append(String(t.prefix(4_000)))
        let start = worker == nil
        let gen = generation
        if start { worker = Task { [weak self] in await self?.drain(gen) } }
        lock.unlock()
    }

    public func stop() {
        lock.lock()
        generation += 1
        queue.removeAll()
        worker?.cancel()
        worker = nil
        lock.unlock()
        sink.flush()
        fallback?.stop()
    }

    func next(_ gen: Int) -> String? {
        lock.lock()
        defer { lock.unlock() }
        guard gen == generation, !queue.isEmpty else {
            if gen == generation { worker = nil }
            return nil
        }
        return queue.removeFirst()
    }

    func current(_ gen: Int) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        return gen == generation && !Task.isCancelled
    }

    /// One line at a time; each line's audio is scheduled while it streams,
    /// so the player starts on the first chunk and lines stay in order.
    func drain(_ gen: Int) async {
        while let text = next(gen) {
            var pending = Data()
            var played = false
            let decode = makeDecoder()
            do {
                for try await bytes in fetch(request(for: text)) {
                    guard current(gen) else { return }
                    pending.append(try decode(bytes))
                    while pending.count >= Self.chunkBytes {
                        sink.play(pending.prefix(Self.chunkBytes))
                        pending.removeFirst(Self.chunkBytes)
                        played = true
                    }
                }
                guard current(gen) else { return }
                let even = pending.count - pending.count % 2
                if even > 0 { sink.play(pending.prefix(even)); played = true }
                if !played { throw FetchError.noAudio }
            } catch {
                guard current(gen) else { return }
                onError?("cloud voice failed: \(Self.describe(error)); using the on-device voice")
                if !played { fallback?.speak(text) }
            }
        }
    }

    public enum FetchError: Error, Equatable { case status(Int), noAudio }

    static func describe(_ error: Error) -> String {
        if case FetchError.status(let code) = error { return "HTTP \(code)" }
        return (error as? URLError).map { "network error \($0.code.rawValue)" } ?? "error"
    }

    /// URLSession streaming: yields the body in pieces as they arrive.
    public static func urlSessionFetch(_ request: URLRequest) -> AsyncThrowingStream<Data, Error> {
        AsyncThrowingStream { continuation in
            let task = Task {
                do {
                    let (bytes, response) = try await URLSession.shared.bytes(for: request)
                    if let http = response as? HTTPURLResponse, !(200..<300).contains(http.statusCode) {
                        throw FetchError.status(http.statusCode)
                    }
                    var buf = Data()
                    buf.reserveCapacity(chunkBytes)
                    for try await b in bytes {
                        buf.append(b)
                        if buf.count >= chunkBytes {
                            continuation.yield(buf)
                            buf = Data()
                            buf.reserveCapacity(chunkBytes)
                        }
                    }
                    if !buf.isEmpty { continuation.yield(buf) }
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }
}

public final class OpenAISpeech: CloudSpeech {
    public override var name: String { "openai" }
    public static let endpoint = URL(string: "https://api.openai.com/v1/audio/speech")!
    public static let model = "gpt-4o-mini-tts"
    let speed: Double

    public init(key: String, voice: String = "alloy", rate: Double = 0.5, sink: PCMSink = VoicePlayer(),
                fallback: SpeechEngine? = nil, fetch: @escaping Fetch = CloudSpeech.urlSessionFetch) {
        // 0.5 -> 1x; 0 -> 0.5x; 1 -> 2x (the API takes 0.25...4).
        speed = pow(2, (min(1, max(0, rate)) - 0.5) * 2)
        super.init(key: key, voice: voice, sink: sink, fallback: fallback, fetch: fetch)
    }

    public override func request(for text: String) -> URLRequest {
        post(Self.endpoint, ["model": Self.model, "input": text, "voice": voice, "response_format": "pcm",
                             "speed": (speed * 100).rounded() / 100])
    }
}

/// Voxtral. The API has no speed setting, so the rate slider does not apply.
public final class MistralSpeech: CloudSpeech {
    public override var name: String { "mistral" }
    public static let endpoint = URL(string: "https://api.mistral.ai/v1/audio/speech")!
    public static let model = "voxtral-mini-tts-3-1"

    public override init(key: String, voice: String, sink: PCMSink = VoicePlayer(), fallback: SpeechEngine? = nil,
                         fetch: @escaping Fetch = CloudSpeech.urlSessionFetch) {
        super.init(key: key, voice: voice, sink: sink, fallback: fallback, fetch: fetch)
    }

    public override func request(for text: String) -> URLRequest {
        post(Self.endpoint, ["model": Self.model, "input": text, "voice_id": voice, "response_format": "wav",
                             "stream": true])
    }

    override func makeDecoder() -> (Data) throws -> Data {
        var audio = MistralSpeechAudio()
        return { try audio.feed($0) }
    }
}
