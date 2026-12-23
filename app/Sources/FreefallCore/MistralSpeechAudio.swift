import Foundation

/// Mistral's streamed speech, turned into the PCM16 24 kHz mono the player
/// takes. The answer is server-sent events (`speech.audio.delta` with base64
/// audio); joined in order they are one WAV file. WAV is asked for because
/// its header names the sample type, which the API leaves open for raw PCM.
public struct MistralSpeechAudio {
    public enum Failure: Error, Equatable {
        /// An error event in the stream, or a line that is not audio.
        case stream
        /// A WAV this player cannot take (not 24 kHz mono, an unknown sample type).
        case format
    }

    enum Sample { case int16, float32 }

    static let rate = 24_000

    private var lines = Data()  // the body so far, up to the last whole line
    private var wav = Data()  // audio not turned into samples yet
    private var sample: Sample?  // nil until the WAV header was read
    private var left = Int.max  // bytes of the data chunk still to come

    public init() {}

    /// PCM16 for the next piece of the response body (may be empty).
    public mutating func feed(_ body: Data) throws -> Data {
        lines.append(body)
        while let end = lines.firstIndex(of: 0x0A) {
            let line = String(decoding: lines[lines.startIndex..<end], as: UTF8.self)
                .trimmingCharacters(in: .whitespacesAndNewlines)
            lines = Data(lines[lines.index(after: end)...])
            guard line.hasPrefix("data:") else { continue }
            let payload = line.dropFirst(5).trimmingCharacters(in: .whitespaces)
            if payload.isEmpty || payload == "[DONE]" { continue }
            guard let event = (try? JSONSerialization.jsonObject(with: Data(payload.utf8))) as? [String: Any] else {
                throw Failure.stream
            }
            if let audio = event["audio_data"] as? String {
                guard let bytes = Data(base64Encoded: audio) else { throw Failure.stream }
                wav.append(bytes)
            } else if event["error"] != nil || (event["type"] as? String)?.contains("error") == true {
                throw Failure.stream
            }
        }
        return try samples()
    }

    private mutating func samples() throws -> Data {
        if sample == nil {
            guard let header = try Self.header(wav) else { return Data() }
            sample = header.sample
            left = header.dataBytes
            wav = Data(wav.dropFirst(header.length))
        }
        let width = sample == .float32 ? 4 : 2
        let take = min(wav.count, left) / width * width
        guard take > 0 else { return Data() }
        let raw = Data(wav.prefix(take))
        wav = Data(wav.dropFirst(take))
        if left != Int.max { left -= take }
        return sample == .float32 ? Self.int16(fromFloat32: raw) : raw
    }

    /// The WAV header at the start of `d`: nil while it is incomplete.
    static func header(_ d: Data) throws -> (sample: Sample, length: Int, dataBytes: Int)? {
        let b = [UInt8](d.prefix(4096))
        func u16(_ i: Int) -> Int { Int(b[i]) | Int(b[i + 1]) << 8 }
        func u32(_ i: Int) -> Int { u16(i) | u16(i + 2) << 16 }
        func tag(_ i: Int) -> String { String(decoding: b[i..<i + 4], as: UTF8.self) }
        guard b.count >= 12 else { return nil }
        guard tag(0) == "RIFF", tag(8) == "WAVE" else { throw Failure.format }
        var i = 12
        var sample: Sample?
        while i + 8 <= b.count {
            let size = u32(i + 4), body = i + 8
            if tag(i) == "data" {
                guard let sample else { throw Failure.format }
                // A streamed WAV cannot know its length: 0 or a huge size means "until the end".
                return (sample, body, size == 0 || size >= 0x7FFF_0000 ? Int.max : size)
            }
            if tag(i) == "fmt " {
                guard size >= 16 else { throw Failure.format }
                guard body + size <= b.count else { break }
                var format = u16(body)
                if format == 0xFFFE, size >= 26 { format = u16(body + 24) }  // WAVE_FORMAT_EXTENSIBLE
                guard u16(body + 2) == 1, u32(body + 4) == rate else { throw Failure.format }
                switch (format, u16(body + 14)) {
                case (1, 16): sample = .int16
                case (3, 32): sample = .float32
                default: throw Failure.format
                }
            }
            i = body + size + size % 2
        }
        if d.count >= 4096 { throw Failure.format }  // no audio in the first 4 KB
        return nil
    }

    static func int16(fromFloat32 raw: Data) -> Data {
        let b = [UInt8](raw)
        var out = Data(capacity: b.count / 2)
        for i in stride(from: 0, to: b.count - 3, by: 4) {
            let bits = UInt32(b[i]) | UInt32(b[i + 1]) << 8 | UInt32(b[i + 2]) << 16 | UInt32(b[i + 3]) << 24
            let f = Float(bitPattern: bits)
            let v = Int16(max(-1, min(1, f.isFinite ? f : 0)) * 32_767)
            let u = UInt16(bitPattern: v)
            out.append(UInt8(u & 0xFF))
            out.append(UInt8(u >> 8))
        }
        return out
    }
}
