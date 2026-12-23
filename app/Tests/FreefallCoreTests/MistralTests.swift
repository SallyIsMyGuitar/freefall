import Foundation
import Testing
@testable import FreefallCore

/// The Mistral provider and the audio of its spoken replies.
@Suite struct MistralTests {
    @Test func mistralIsAProviderWithBothModelsAndItsOwnKey() {
        let p = BrainLaunch.provider(named: "Mistral")
        #expect(BrainLaunch.spec(provider: "Mistral", model: "") == "mistral:mistral-5-flash")
        #expect(p.modelChoices.map(\.id) == ["mistral-5-flash", "mistral-5-nano"])
        #expect(BrainLaunch.keyAccounts.contains("MISTRAL_API_KEY"))
        #expect(BrainLaunch.brainKeyAccounts(provider: "Mistral", liveProvider: "").contains("MISTRAL_API_KEY"))
        let check = KeyCheck.request(provider: "Mistral", key: "k")
        #expect(check?.url?.absoluteString == "https://api.mistral.ai/v1/models")
        #expect(check?.value(forHTTPHeaderField: "Authorization") == "Bearer k")
    }

    @Test func mistralIsNamedForScreenAndVoice() {
        #expect(Disclosure.recipients(provider: "Mistral", model: "mistral-5-nano", liveProvider: nil, openAIKey: false,
                                      brainSpecs: ["mistral:voxtral-mini-transcribe-3-1", "local"]) == ["Mistral"])
        #expect(Disclosure.recipients(provider: "Anthropic", liveProvider: nil, openAIKey: false,
                                      voiceCompany: "Mistral") == ["Anthropic", "Mistral"])
    }

    // MARK: Streamed WAV

    static func le(_ v: Int, _ n: Int) -> [UInt8] { (0..<n).map { UInt8(v >> (8 * $0) & 0xFF) } }

    static func wav(format: Int, bits: Int, rate: Int = 24_000, size: Int, _ samples: [UInt8]) -> Data {
        var b = Array("RIFF".utf8) + le(0xFFFF_FFFF, 4) + Array("WAVEfmt ".utf8) + le(16, 4) + le(format, 2) + le(1, 2)
        b += le(rate, 4) + le(rate * bits / 8, 4) + le(bits / 8, 2) + le(bits, 2)
        return Data(b + Array("data".utf8) + le(size, 4) + samples)
    }

    static func events(_ audio: Data, piece: Int) -> Data {
        var out = ""
        for i in stride(from: 0, to: audio.count, by: piece) {
            let part = audio.subdata(in: i..<min(audio.count, i + piece)).base64EncodedString()
            out += "event: speech.audio.delta\ndata: {\"type\":\"speech.audio.delta\",\"audio_data\":\"\(part)\"}\n\n"
        }
        return Data((out + "event: speech.audio.done\ndata: {\"type\":\"speech.audio.done\",\"usage\":{}}\n\n").utf8)
    }

    /// The body arrives in pieces that split lines, the header and samples.
    static func decode(_ body: Data, by n: Int) throws -> Data {
        var audio = MistralSpeechAudio()
        var out = Data()
        for i in stride(from: 0, to: body.count, by: n) { out += try audio.feed(body.subdata(in: i..<min(body.count, i + n))) }
        return out
    }

    @Test func int16WavPassesThrough() throws {
        let samples: [UInt8] = [1, 0, 2, 0, 3, 0, 4, 0]
        // A trailing chunk after a data chunk of known size is not audio.
        let known = Self.wav(format: 1, bits: 16, size: 8, samples + Array("LIST".utf8))
        #expect(try Self.decode(Self.events(known, piece: 5), by: 7) == Data(samples))
        let open = Self.wav(format: 1, bits: 16, size: 0xFFFF_FFFF, samples)
        #expect(try Self.decode(Self.events(open, piece: 5), by: 7) == Data(samples))
    }

    @Test func float32WavBecomesInt16() throws {
        let floats: [Float] = [0, 1, -1, 2, .nan]
        let raw = floats.flatMap { Self.le(Int($0.bitPattern), 4) }
        let out = try Self.decode(Self.events(Self.wav(format: 3, bits: 32, size: 0, raw), piece: 9), by: 11)
        #expect([UInt8](out) == [0, 0, 0xFF, 0x7F, 0x01, 0x80, 0xFF, 0x7F, 0, 0])
    }

    @Test func otherAnswersFailInsteadOfPlayingNoise() {
        #expect(throws: MistralSpeechAudio.Failure.format) {
            try Self.decode(Self.events(Self.wav(format: 1, bits: 16, rate: 16_000, size: 2, [1, 0]), piece: 99), by: 99)
        }
        #expect(throws: MistralSpeechAudio.Failure.format) {
            try Self.decode(Self.events(Data("ID3 this is an mp3".utf8), piece: 99), by: 99)
        }
        #expect(throws: MistralSpeechAudio.Failure.stream) {
            try Self.decode(Data("data: {\"type\":\"error\",\"message\":\"x\"}\n\n".utf8), by: 99)
        }
    }
}
