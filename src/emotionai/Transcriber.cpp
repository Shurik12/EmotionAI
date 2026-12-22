#include "Transcriber.h"

#include <algorithm>
#include <cctype>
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

Transcriber::Transcript Transcriber::transcribePcm(const std::vector<float>& pcm16k)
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
        const std::size_t max_samples =
            static_cast<std::size_t>(max_duration_seconds_) * 16000u;
        const std::size_t sample_count = std::min(pcm16k.size(), max_samples);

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

        const int rc = whisper_full(ctx, params, pcm16k.data(),
                                    static_cast<int>(sample_count));
        if (rc != 0)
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
        transcript.ok = true;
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
