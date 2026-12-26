#pragma once

#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

// Local speech-to-text (whisper.cpp, RU by default).
//
// The transcriber is loaded once (model in models/) and reused, guarded by a
// mutex because a whisper_context is not thread-safe. Audio is supplied as
// mono 16 kHz float PCM, decoded by Audio (WAV natively, other containers via
// FFmpeg).
class Transcriber
{
public:
    struct Segment
    {
        int64_t start_ms{0};
        int64_t end_ms{0};
        std::string text;
    };

    struct Transcript
    {
        bool ok{false};
        std::string error;
        std::string language;
        std::string text;
        std::vector<Segment> segments;
        // True when the wall-clock budget stopped transcription; any segments
        // completed before the deadline are still returned in `text`/`segments`.
        bool timed_out{false};
        // True when only the first `max_audio_seconds` of the input were sent.
        bool duration_limited{false};
    };

    struct TranscribeOptions
    {
        // 0 -> use the loaded stt.max_duration_seconds.
        int max_audio_seconds{0};
        // 0 -> use the loaded stt.timeout_seconds (0 disables the deadline).
        double timeout_seconds{0.0};
        // Optional UI/task progress callback, 0..100.
        std::function<void(int)> progress_callback;
    };

    Transcriber() = default;
    ~Transcriber();

    Transcriber(const Transcriber&) = delete;
    Transcriber& operator=(const Transcriber&) = delete;

    bool load(const std::string& model_path,
              const std::string& language,
              int threads,
              int max_duration_seconds,
              std::string* error = nullptr);

    bool isLoaded() const { return loaded_; }
    const std::string& lastError() const { return error_; }
    // Wall-clock budget used when TranscribeOptions::timeout_seconds is 0.
    void setTimeoutSeconds(double seconds);
    double timeoutSeconds() const { return timeout_seconds_; }

    Transcript transcribePcm(const std::vector<float>& pcm16k);
    Transcript transcribePcm(const std::vector<float>& pcm16k,
                             const TranscribeOptions& options);
    static bool isCompiledIn();

private:
    void* ctx_{nullptr}; // whisper_context*
    std::mutex mutex_;
    bool loaded_{false};
    std::string error_;
    std::string language_{"ru"};
    int threads_{4};
    int max_duration_seconds_{3600};
    double timeout_seconds_{120.0};
};
