#pragma once

#include <cstdint>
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

    Transcript transcribePcm(const std::vector<float>& pcm16k);
    static bool isCompiledIn();

private:
    void* ctx_{nullptr}; // whisper_context*
    std::mutex mutex_;
    bool loaded_{false};
    std::string error_;
    std::string language_{"ru"};
    int threads_{4};
    int max_duration_seconds_{3600};
};
