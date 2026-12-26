#include "Transcriber.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <filesystem>
#include <sstream>

#include <logging/Logger.h>

#ifdef HAVE_WHISPER
#include <whisper.h>
#endif

namespace fs = std::filesystem;

namespace
{
    std::string trimCopy(const std::string& s)
    {
        std::size_t begin = 0;
        while (begin < s.size() && std::isspace(static_cast<unsigned char>(s[begin])))
            ++begin;
        std::size_t end = s.size();
        while (end > begin && std::isspace(static_cast<unsigned char>(s[end - 1])))
            --end;
        return s.substr(begin, end - begin);
    }

#ifdef HAVE_WHISPER
    struct WhisperAbortState
    {
        std::chrono::steady_clock::time_point deadline{};
        bool has_deadline{false};
        std::atomic<bool> aborted{false};
    };

    bool whisperAbortCallback(void* data)
    {
        auto* state = static_cast<WhisperAbortState*>(data);
        if (!state || !state->has_deadline)
            return false;
        if (std::chrono::steady_clock::now() >= state->deadline)
        {
            state->aborted.store(true);
            return true;
        }
        return false;
    }

    struct WhisperProgressState
    {
        const std::function<void(int)>* callback{nullptr};
        int last_logged{-10};
    };

    void whisperProgressCallback(whisper_context* /*ctx*/, whisper_state* /*state*/,
                                 int progress, void* data)
    {
        auto* progress_state = static_cast<WhisperProgressState*>(data);
        if (!progress_state)
            return;
        if (progress >= progress_state->last_logged + 10 || progress >= 100)
        {
            LOG_INFO("Speech-to-text progress: {}%", progress);
            progress_state->last_logged = progress;
        }
        if (progress_state->callback && *progress_state->callback)
            (*progress_state->callback)(progress);
    }
#endif

    std::string resolveModelPath(const std::string& path)
    {
        std::vector<std::string> candidates = {
            path,
            "./models/" + fs::path(path).filename().string(),
            "/usr/share/emotionai/models/" + fs::path(path).filename().string()};
        std::error_code ec;
        for (const auto& candidate : candidates)
        {
            if (fs::is_regular_file(candidate, ec))
                return candidate;
        }
        return "";
    }
}

bool Transcriber::isCompiledIn()
{
#ifdef HAVE_WHISPER
    return true;
#else
    return false;
#endif
}

Transcriber::~Transcriber()
{
#ifdef HAVE_WHISPER
    if (ctx_)
    {
        whisper_free(static_cast<whisper_context*>(ctx_));
        ctx_ = nullptr;
    }
#endif
}

bool Transcriber::load(const std::string& model_path,
                       const std::string& language,
                       int threads,
                       int max_duration_seconds,
                       std::string* error)
{
    loaded_ = false;
    error_.clear();
    language_ = language.empty() ? "ru" : language;
    threads_ = std::max(1, threads);
    max_duration_seconds_ = std::max(1, max_duration_seconds);

#ifndef HAVE_WHISPER
    error_ = "Speech-to-text support is not compiled in (whisper.cpp missing)";
    if (error)
        *error = error_;
    LOG_WARN("{}", error_);
    return false;
#else
    try
    {
        const std::string resolved = resolveModelPath(model_path);
        if (resolved.empty())
        {
            error_ = "Whisper model not found: " + model_path;
            if (error)
                *error = error_;
            LOG_WARN("{}", error_);
            return false;
        }

        whisper_context_params params = whisper_context_default_params();
        params.use_gpu = false;
        whisper_context* ctx = whisper_init_from_file_with_params(resolved.c_str(), params);
        if (!ctx)
        {
            error_ = "Failed to initialize whisper model: " + resolved;
            if (error)
                *error = error_;
            LOG_ERROR("{}", error_);
            return false;
        }
        if (ctx_)
            whisper_free(static_cast<whisper_context*>(ctx_));
        ctx_ = ctx;
        loaded_ = true;
        LOG_INFO("Speech-to-text model loaded: {} (language={}, threads={})",
                 resolved, language_, threads_);
        return true;
    }
    catch (const std::exception& e)
    {
        error_ = std::string("Failed to load whisper model: ") + e.what();
        if (error)
            *error = error_;
        LOG_ERROR("{}", error_);
        loaded_ = false;
        return false;
    }
#endif
}

void Transcriber::setTimeoutSeconds(double seconds)
{
    timeout_seconds_ = seconds > 0.0 ? seconds : 0.0;
}

Transcriber::Transcript Transcriber::transcribePcm(const std::vector<float>& pcm16k)
{
    return transcribePcm(pcm16k, TranscribeOptions{});
}

Transcriber::Transcript Transcriber::transcribePcm(const std::vector<float>& pcm16k,
                                                   const TranscribeOptions& options)
{
    Transcript transcript;
    transcript.language = language_;

#ifndef HAVE_WHISPER
    transcript.error = "speech_to_text_unavailable";
    return transcript;
#else
    if (!loaded_ || !ctx_)
    {
        transcript.error = error_.empty() ? "speech_to_text_unavailable" : error_;
        return transcript;
    }
    if (pcm16k.empty())
    {
        transcript.error = "empty_audio";
        return transcript;
    }

    try
    {
        const int max_audio_seconds = options.max_audio_seconds > 0
            ? options.max_audio_seconds : max_duration_seconds_;
        const std::size_t max_samples =
            static_cast<std::size_t>(std::max(1, max_audio_seconds)) * 16000u;
        const std::size_t sample_count = std::min(pcm16k.size(), max_samples);
        transcript.duration_limited = pcm16k.size() > sample_count;

        const double timeout = options.timeout_seconds > 0.0
            ? options.timeout_seconds : timeout_seconds_;
        WhisperAbortState abort_state;
        if (timeout > 0.0)
        {
            abort_state.has_deadline = true;
            abort_state.deadline = std::chrono::steady_clock::now() +
                std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                    std::chrono::duration<double>(timeout));
        }

        std::lock_guard<std::mutex> lock(mutex_);
        whisper_context* ctx = static_cast<whisper_context*>(ctx_);

        whisper_full_params params = whisper_full_default_params(WHISPER_SAMPLING_GREEDY);
        params.n_threads = threads_;
        params.translate = false;
        params.no_context = true;
        params.single_segment = false;
        params.print_special = false;
        params.print_progress = false;
        params.print_realtime = false;
        params.print_timestamps = false;
        if (language_ != "auto" && !language_.empty())
        {
            params.language = language_.c_str();
            params.detect_language = false;
        }
        else
        {
            params.language = nullptr;
            params.detect_language = true;
        }

        WhisperProgressState progress_state;
        progress_state.callback = &options.progress_callback;
        params.progress_callback = &whisperProgressCallback;
        params.progress_callback_user_data = &progress_state;
        params.abort_callback = &whisperAbortCallback;
        params.abort_callback_user_data = &abort_state;

        const double audio_seconds = static_cast<double>(sample_count) / 16000.0;
        LOG_INFO("Speech-to-text started: {:.1f}s audio, max_seconds={}, timeout_seconds={}, "
                 "duration_limited={}, threads={}",
                 audio_seconds, max_audio_seconds, timeout,
                 transcript.duration_limited, threads_);

        const auto started = std::chrono::steady_clock::now();
        const int rc = whisper_full(ctx, params, pcm16k.data(),
                                    static_cast<int>(sample_count));
        const double elapsed_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - started).count();
        transcript.timed_out = abort_state.aborted.load();

        if (rc != 0 && !transcript.timed_out)
        {
            transcript.error = "whisper_full_failed";
            LOG_ERROR("Whisper transcription failed (rc={})", rc);
            return transcript;
        }

        const int n_segments = whisper_full_n_segments(ctx);
        std::string full_text;
        for (int i = 0; i < n_segments; ++i)
        {
            const char* raw = whisper_full_get_segment_text(ctx, i);
            std::string segment_text = raw ? trimCopy(raw) : "";
            if (segment_text.empty())
                continue;

            Segment segment;
            segment.start_ms = whisper_full_get_segment_t0(ctx, i) * 10;
            segment.end_ms = whisper_full_get_segment_t1(ctx, i) * 10;
            segment.text = segment_text;
            transcript.segments.push_back(std::move(segment));

            if (!full_text.empty())
                full_text.push_back(' ');
            full_text += segment_text;
        }

        transcript.text = full_text;
        if (transcript.timed_out && transcript.segments.empty())
        {
            transcript.error = "transcription_timed_out";
            transcript.ok = false;
            LOG_WARN("Speech-to-text timed out after {:.0f} ms with no completed segments "
                     "(audio={:.1f}s, timeout={:.0f}s)",
                     elapsed_ms, audio_seconds, timeout);
            return transcript;
        }

        transcript.ok = true;
        if (transcript.timed_out)
        {
            LOG_WARN("Speech-to-text timed out after {:.0f} ms; returning partial transcript "
                     "(segments={}, chars={}, audio={:.1f}s, timeout={:.0f}s)",
                     elapsed_ms, transcript.segments.size(), transcript.text.size(),
                     audio_seconds, timeout);
        }
        else
        {
            LOG_INFO("Speech-to-text finished in {:.0f} ms (segments={}, chars={}, "
                     "duration_limited={})",
                     elapsed_ms, transcript.segments.size(), transcript.text.size(),
                     transcript.duration_limited);
        }
        return transcript;
    }
    catch (const std::exception& e)
    {
        transcript.error = std::string("transcription_failed: ") + e.what();
        LOG_ERROR("{}", transcript.error);
        return transcript;
    }
#endif
}
