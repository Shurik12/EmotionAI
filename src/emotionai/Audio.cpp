#include <spdlog/spdlog.h>
#include <fmt/format.h>
#include <nlohmann/json.hpp>
#include <filesystem>
#include <fstream>
#include <cmath>
#include <algorithm>
#include <numeric>
#include <set>
#include <cstring>

#include <torch/script.h>
#include <common/base64.h>
#include <config/Config.h>
#include <logging/Logger.h>
#include <audio/LibrosaFeatureExtractor.h>
#include <audio/AudioFeatures.h>
#include <audio/BurnoutAnalyzer.h>
#include "Audio.h"

#ifdef HAVE_FFMPEG
extern "C" {
    #include <libavcodec/avcodec.h>
    #include <libavformat/avformat.h>
    #include <libavutil/avutil.h>
    #include <libswresample/swresample.h>
    #include <libavutil/opt.h>
    #include <libavutil/channel_layout.h>
}
#endif

namespace fs = std::filesystem;

//=============================================================================
// Burnout helpers (window aggregation / insufficient results)
//=============================================================================
namespace {

// Result used whenever the burnout path has no usable speech to score.
nlohmann::json makeBurnoutInsufficient(const std::string& reason) {
    audio::Result insufficient;
    insufficient.state = audio::State::INSUFFICIENT_DATA;
    insufficient.error = reason;
    insufficient.recommendations = {"analysis_failed_retry"};
    return insufficient.toJson();
}

// Per-key robust aggregate of several JSON objects (one per audio window).
// Numeric fields and numeric strings are both accepted; non-numeric fields are
// skipped. mode is "mean" (anything else -> median).
nlohmann::json aggregateJsonObjects(
    const std::vector<nlohmann::json>& objects, const std::string& mode) {
    nlohmann::json out = nlohmann::json::object();
    if (objects.empty()) return out;

    std::set<std::string> keys;
    for (const auto& obj : objects) {
        if (obj.is_object()) {
            for (const auto& [key, _] : obj.items()) keys.insert(key);
        }
    }

    for (const auto& key : keys) {
        std::vector<double> values;
        for (const auto& obj : objects) {
            if (!obj.contains(key)) continue;
            const auto& v = obj[key];
            if (v.is_number()) {
                values.push_back(v.get<double>());
            } else if (v.is_string()) {
                try { values.push_back(std::stod(v.get<std::string>())); }
                catch (...) { /* skip non-numeric string */ }
            }
        }
        if (values.empty()) continue;

        std::sort(values.begin(), values.end());
        double agg;
        if (mode == "mean") {
            agg = std::accumulate(values.begin(), values.end(), 0.0) / values.size();
        } else {
            const size_t m = values.size() / 2;
            agg = (values.size() % 2) ? values[m] : 0.5 * (values[m - 1] + values[m]);
        }
        out[key] = agg;
    }
    return out;
}

}  // namespace

//=============================================================================
// WAV Header
//=============================================================================
struct WavHeader {
    char chunk_id[4];
    uint32_t chunk_size;
    char format[4];
    char subchunk1_id[4];
    uint32_t subchunk1_size;
    uint16_t audio_format;
    uint16_t num_channels;
    uint32_t sample_rate;
    uint32_t byte_rate;
    uint16_t block_align;
    uint16_t bits_per_sample;
    char subchunk2_id[4];
    uint32_t subchunk2_size;
};

//=============================================================================
// Static Member Initialization
//=============================================================================
const std::vector<std::string> Audio::EMOTION_LABELS = {
    "anger", "disgust", "enthusiasm", "fear", "happiness", "neutral", "sadness"
};

//=============================================================================
// Construction / Destruction
//=============================================================================
Audio::Audio(const std::string &filename)
    : filename_(filename)
{
    #ifdef HAVE_FFMPEG
    avformat_network_init();
    #endif
    
    LOG_INFO("Loading audio file: {}", filename);
    loaded_ = load_audio_file(filename);
    
    if (loaded_) {
        LOG_INFO("Audio loaded: {} samples, {} Hz, {} channels, {:.2f}s", 
                 audio_data_.size(), sample_rate_, channels_, get_duration());
    } else {
        LOG_ERROR("Failed to load audio: {}", error_);
    }
}

Audio::Audio(const std::vector<float> &audio_data, int sample_rate)
    : audio_data_(audio_data), sample_rate_(sample_rate), channels_(1), loaded_(true)
{
    #ifdef HAVE_FFMPEG
    avformat_network_init();
    #endif
    LOG_INFO("Audio from data: {} samples, {} Hz", audio_data_.size(), sample_rate_);
}

Audio::~Audio() 
{ 
    cleanup_ffmpeg_resources(); 
}

void Audio::cleanup_ffmpeg_resources()
{
    #ifdef HAVE_FFMPEG
    if (swr_ctx_) { 
        swr_free(&swr_ctx_); 
        swr_ctx_ = nullptr; 
    }
    if (codec_ctx_) { 
        avcodec_free_context(&codec_ctx_); 
        codec_ctx_ = nullptr; 
    }
    if (format_ctx_) { 
        avformat_close_input(&format_ctx_); 
        format_ctx_ = nullptr; 
    }
    #endif
}

double Audio::get_duration() const
{
    return (sample_rate_ > 0 && !audio_data_.empty()) 
        ? static_cast<double>(audio_data_.size()) / sample_rate_ 
        : 0.0;
}

//=============================================================================
// File Loading
//=============================================================================
bool Audio::load_audio_file(const std::string &filename)
{
    try {
        if (!fs::exists(filename)) {
            error_ = "File not found: " + filename;
            LOG_ERROR("{}", error_);
            return false;
        }

        std::string ext = fs::path(filename).extension().string();
        std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
        if (!ext.empty() && ext[0] == '.') {
            ext = ext.substr(1);
        }

        if (ext == "wav") {
            return load_wav_file(filename);
        }

#ifdef HAVE_FFMPEG
        // Support MP3 and other formats via FFmpeg
        if (ext == "mp3" || ext == "flac" || ext == "m4a" || ext == "aac" || 
            ext == "ogg" || ext == "opus" || ext == "wma") {
            return decode_audio_file(filename);
        }
        // Try FFmpeg for any other format as well
        return decode_audio_file(filename);
#else
        error_ = "Only WAV files supported (FFmpeg not available)";
        LOG_ERROR("{}", error_);
        return false;
#endif
    } catch (const std::exception& e) {
        error_ = std::string("Error loading audio: ") + e.what();
        LOG_ERROR("{}", error_);
        return false;
    }
}

bool Audio::load_wav_file(const std::string &filename)
{
    std::ifstream file(filename, std::ios::binary);
    if (!file.is_open()) {
        error_ = "Failed to open file";
        LOG_ERROR("{}", error_);
        return false;
    }

    file.seekg(0, std::ios::end);
    long long file_size = static_cast<long long>(file.tellg());
    file.seekg(0, std::ios::beg);

    WavHeader header;
    file.read(reinterpret_cast<char*>(&header), sizeof(header));

    if (strncmp(header.chunk_id, "RIFF", 4) != 0 || 
        strncmp(header.format, "WAVE", 4) != 0) {
        error_ = "Invalid WAV file";
        LOG_ERROR("{}", error_);
        return false;
    }

    sample_rate_ = header.sample_rate;
    channels_ = header.num_channels;
    int bytes_per_sample = header.bits_per_sample / 8;

    auto [found, data_pos, data_size] = find_data_chunk(file, header);
    if (!found) {
        error_ = "Could not find audio data chunk";
        LOG_ERROR("{}", error_);
        return false;
    }

    file.seekg(data_pos, std::ios::beg);
    int num_samples = data_size / (bytes_per_sample * channels_);
    if (num_samples <= 0) {
        error_ = "Invalid audio data size";
        LOG_ERROR("{}", error_);
        return false;
    }

    std::vector<int16_t> int_data(num_samples * channels_);
    file.read(reinterpret_cast<char*>(int_data.data()), data_size);

    size_t bytes_read = file.gcount();
    if (bytes_read == 0) {
        error_ = "Failed to read audio data";
        LOG_ERROR("{}", error_);
        return false;
    }

    int actual_samples = bytes_read / (bytes_per_sample * channels_);
    audio_data_.resize(actual_samples * channels_);
    for (size_t i = 0; i < audio_data_.size(); ++i) {
        audio_data_[i] = int_data[i] / 32768.0f;
    }

    if (channels_ == 2) {
        std::vector<float> mono(audio_data_.size() / 2);
        for (size_t i = 0; i < mono.size(); ++i) {
            mono[i] = (audio_data_[2*i] + audio_data_[2*i+1]) / 2.0f;
        }
        audio_data_ = std::move(mono);
        channels_ = 1;
    }

    LOG_INFO("Loaded WAV: {} samples, {} Hz, {} channels", 
             audio_data_.size(), sample_rate_, channels_);
    
    return !audio_data_.empty();
}

std::tuple<bool, long long, uint32_t> Audio::find_data_chunk(std::ifstream& file, const WavHeader& header)
{
    if (strncmp(header.subchunk2_id, "data", 4) == 0) {
        return {true, sizeof(WavHeader), header.subchunk2_size};
    }

    long long fmt_end = 12 + 8 + header.subchunk1_size;
    if (header.subchunk1_size % 2 != 0) {
        fmt_end += 1;
    }
    
    file.seekg(fmt_end, std::ios::beg);
    
    file.seekg(0, std::ios::end);
    long long file_size = file.tellg();
    file.seekg(fmt_end, std::ios::beg);
    
    while (file.tellg() < file_size - 8) {
        char id[5] = {0};
        uint32_t size;
        
        if (!file.read(id, 4)) break;
        if (!file.read(reinterpret_cast<char*>(&size), 4)) break;
            
        if (std::string(id, 4) == "data") {
            return {true, static_cast<long long>(file.tellg()), size};
        }
        
        long long skip = size;
        if (size % 2 != 0) skip += 1;
        file.seekg(skip, std::ios::cur);
    }
    
    return {false, 0, 0};
}

#ifdef HAVE_FFMPEG

bool Audio::decode_audio_file(const std::string &filename)
{
    LOG_INFO("Decoding audio file with FFmpeg: {}", filename);
    
    int ret;
    
    // Open input file
    if ((ret = avformat_open_input(&format_ctx_, filename.c_str(), nullptr, nullptr)) < 0) {
        char errbuf[AV_ERROR_MAX_STRING_SIZE];
        av_strerror(ret, errbuf, sizeof(errbuf));
        error_ = "Failed to open input file: " + std::string(errbuf);
        LOG_ERROR("{}", error_);
        return false;
    }
    
    // Find stream info
    if ((ret = avformat_find_stream_info(format_ctx_, nullptr)) < 0) {
        char errbuf[AV_ERROR_MAX_STRING_SIZE];
        av_strerror(ret, errbuf, sizeof(errbuf));
        error_ = "Failed to find stream info: " + std::string(errbuf);
        LOG_ERROR("{}", error_);
        return false;
    }
    
    // Find audio stream
    int audio_stream_idx = -1;
    for (unsigned int i = 0; i < format_ctx_->nb_streams; i++) {
        if (format_ctx_->streams[i]->codecpar->codec_type == AVMEDIA_TYPE_AUDIO) {
            audio_stream_idx = i;
            break;
        }
    }
    
    if (audio_stream_idx == -1) {
        error_ = "No audio stream found";
        LOG_ERROR("{}", error_);
        return false;
    }
    
    AVCodecParameters* codecpar = format_ctx_->streams[audio_stream_idx]->codecpar;
    
    // Find decoder
    const AVCodec* codec = avcodec_find_decoder(codecpar->codec_id);
    if (!codec) {
        error_ = "Codec not found";
        LOG_ERROR("{}", error_);
        return false;
    }
    
    // Allocate codec context
    codec_ctx_ = avcodec_alloc_context3(codec);
    if (!codec_ctx_) {
        error_ = "Failed to allocate codec context";
        LOG_ERROR("{}", error_);
        return false;
    }
    
    // Copy codec parameters
    if ((ret = avcodec_parameters_to_context(codec_ctx_, codecpar)) < 0) {
        char errbuf[AV_ERROR_MAX_STRING_SIZE];
        av_strerror(ret, errbuf, sizeof(errbuf));
        error_ = "Failed to copy codec params: " + std::string(errbuf);
        LOG_ERROR("{}", error_);
        return false;
    }
    
    // Open codec
    if ((ret = avcodec_open2(codec_ctx_, codec, nullptr)) < 0) {
        char errbuf[AV_ERROR_MAX_STRING_SIZE];
        av_strerror(ret, errbuf, sizeof(errbuf));
        error_ = "Failed to open codec: " + std::string(errbuf);
        LOG_ERROR("{}", error_);
        return false;
    }
    
    // Get audio info using the channel-layout API where available;
    // AVCodecContext::channels is deprecated since FFmpeg 5.1.
    int input_sample_rate = codec_ctx_->sample_rate;
    AVSampleFormat input_sample_fmt = codec_ctx_->sample_fmt;
#if LIBAVCODEC_VERSION_INT >= AV_VERSION_INT(59, 24, 0)
    int input_channels = codec_ctx_->ch_layout.nb_channels;
#else
    int input_channels = codec_ctx_->channels;
#endif
    
    // Get channel layout using new API
    AVChannelLayout input_ch_layout;
    av_channel_layout_default(&input_ch_layout, input_channels);
    
    // If codec has a specific layout, use it
    #if LIBAVCODEC_VERSION_INT >= AV_VERSION_INT(59, 24, 0)
    if (codec_ctx_->ch_layout.nb_channels > 0) {
        av_channel_layout_copy(&input_ch_layout, &codec_ctx_->ch_layout);
    }
    #endif
    
    LOG_INFO("Input audio: {} Hz, {} channels, sample format: {}", 
             input_sample_rate, input_channels, av_get_sample_fmt_name(input_sample_fmt));
    
    // Configure resampler to convert to mono float
    AVChannelLayout target_ch_layout;
    av_channel_layout_default(&target_ch_layout, 1); // Mono
    int target_channels = 1;
    int target_sample_rate = 16000;
    AVSampleFormat target_sample_fmt = AV_SAMPLE_FMT_FLT;
    
    // Create resampler context
    swr_ctx_ = swr_alloc();
    if (!swr_ctx_) {
        error_ = "Failed to allocate resampler context";
        LOG_ERROR("{}", error_);
        return false;
    }
    
    // Set resampler options using new API
    #if LIBSWRESAMPLE_VERSION_INT >= AV_VERSION_INT(4, 0, 0)
    av_opt_set_chlayout(swr_ctx_, "in_chlayout", &input_ch_layout, 0);
    av_opt_set_chlayout(swr_ctx_, "out_chlayout", &target_ch_layout, 0);
    #else
    // Fallback for older FFmpeg versions
    int64_t input_ch_layout_old = input_ch_layout.u.mask;
    int64_t target_ch_layout_old = target_ch_layout.u.mask;
    av_opt_set_int(swr_ctx_, "in_channel_layout", input_ch_layout_old, 0);
    av_opt_set_int(swr_ctx_, "out_channel_layout", target_ch_layout_old, 0);
    #endif
    
    av_opt_set_int(swr_ctx_, "in_sample_rate", input_sample_rate, 0);
    av_opt_set_int(swr_ctx_, "out_sample_rate", target_sample_rate, 0);
    av_opt_set_sample_fmt(swr_ctx_, "in_sample_fmt", input_sample_fmt, 0);
    av_opt_set_sample_fmt(swr_ctx_, "out_sample_fmt", target_sample_fmt, 0);
    
    // Initialize resampler
    if ((ret = swr_init(swr_ctx_)) < 0) {
        char errbuf[AV_ERROR_MAX_STRING_SIZE];
        av_strerror(ret, errbuf, sizeof(errbuf));
        error_ = "Failed to initialize resampler: " + std::string(errbuf);
        LOG_ERROR("{}", error_);
        return false;
    }
    
    // Allocate packet and frame
    AVPacket* packet = av_packet_alloc();
    AVFrame* frame = av_frame_alloc();
    if (!packet || !frame) {
        error_ = "Failed to allocate packet or frame";
        LOG_ERROR("{}", error_);
        av_packet_free(&packet);
        av_frame_free(&frame);
        return false;
    }
    
    // Buffer for converted audio
    std::vector<float> all_samples;
    int total_samples = 0;
    
    // Read and decode frames
    while (av_read_frame(format_ctx_, packet) >= 0) {
        if (packet->stream_index != audio_stream_idx) {
            av_packet_unref(packet);
            continue;
        }
        
        ret = avcodec_send_packet(codec_ctx_, packet);
        if (ret < 0) {
            av_packet_unref(packet);
            continue;
        }
        
        while (ret >= 0) {
            ret = avcodec_receive_frame(codec_ctx_, frame);
            if (ret == AVERROR(EAGAIN) || ret == AVERROR_EOF) {
                break;
            } else if (ret < 0) {
                break;
            }
            
            // Resample frame
            int out_samples = swr_convert(swr_ctx_, nullptr, 0, 
                                          (const uint8_t**)frame->data, frame->nb_samples);
            if (out_samples < 0) {
                av_frame_unref(frame);
                continue;
            }
            
            // Get enough buffer for resampled data
            int max_out_samples = frame->nb_samples * target_sample_rate / input_sample_rate + 1024;
            std::vector<float> buffer(max_out_samples * target_channels);
            
            uint8_t* out_data[1] = { reinterpret_cast<uint8_t*>(buffer.data()) };
            
            out_samples = swr_convert(swr_ctx_, out_data, max_out_samples,
                                      (const uint8_t**)frame->data, frame->nb_samples);
            
            if (out_samples > 0) {
                // Append to all_samples
                all_samples.insert(all_samples.end(), buffer.data(), buffer.data() + out_samples);
                total_samples += out_samples;
            }
            
            av_frame_unref(frame);
        }
        av_packet_unref(packet);
    }
    
    // Flush resampler
    int out_samples = swr_convert(swr_ctx_, nullptr, 0, nullptr, 0);
    if (out_samples > 0) {
        int max_out_samples = out_samples + 1024;
        std::vector<float> buffer(max_out_samples * target_channels);
        uint8_t* out_data[1] = { reinterpret_cast<uint8_t*>(buffer.data()) };
        
        out_samples = swr_convert(swr_ctx_, out_data, max_out_samples, nullptr, 0);
        if (out_samples > 0) {
            all_samples.insert(all_samples.end(), buffer.data(), buffer.data() + out_samples);
            total_samples += out_samples;
        }
    }
    
    // Clean up
    av_packet_free(&packet);
    av_frame_free(&frame);
    
    if (all_samples.empty()) {
        error_ = "No audio data extracted";
        LOG_ERROR("{}", error_);
        return false;
    }
    
    // Store audio data
    audio_data_ = std::move(all_samples);
    sample_rate_ = target_sample_rate;
    channels_ = target_channels;
    
    LOG_INFO("Decoded audio: {} samples, {} Hz, {} channels, {:.2f}s", 
             audio_data_.size(), sample_rate_, channels_, 
             static_cast<double>(audio_data_.size()) / sample_rate_);
    
    return true;
}

// Keep the old method for backward compatibility
bool Audio::decode_audio_stream()
{
    if (filename_.empty()) {
        error_ = "No filename available for decoding";
        LOG_ERROR("{}", error_);
        return false;
    }
    return decode_audio_file(filename_);
}
#endif

namespace audio
{
    std::vector<float> linearResample(const std::vector<float>& src, int src_rate, int target_rate)
    {
        if (src_rate <= 0 || src_rate == target_rate || src.empty()) {
            return src;
        }

        float ratio = static_cast<float>(target_rate) / src_rate;
        std::vector<float> resampled(static_cast<size_t>(src.size() * ratio));

        for (size_t i = 0; i < resampled.size(); ++i) {
            float pos = i / ratio;
            size_t idx = static_cast<size_t>(pos);
            float frac = pos - idx;

            if (idx < src.size() - 1) {
                resampled[i] = src[idx] * (1 - frac) + src[idx + 1] * frac;
            } else if (idx < src.size()) {
                resampled[i] = src[idx];
            }
        }

        return resampled;
    }
} // namespace audio

std::vector<float> Audio::resample_audio(int target_sr) const
{
    return audio::linearResample(audio_data_, sample_rate_, target_sr);
}

std::vector<float> Audio::prepare_audio() const
{
    if (!loaded_ || audio_data_.empty()) {
        return {};
    }
    
    // Resample to 16kHz
    std::vector<float> audio = resample_audio(TARGET_SR);
    
    // Normalize
    float max_val = 0.0f;
    for (float sample : audio) {
        if (std::abs(sample) > max_val) max_val = std::abs(sample);
    }
    if (max_val > 1.0f) {
        for (float& sample : audio) {
            sample /= max_val;
        }
    }
    
    // Check duration constraints
    double duration = static_cast<double>(audio.size()) / TARGET_SR;
    if (duration > MAX_DURATION) {
        LOG_WARN("Audio too long ({}s), truncating to {}s", duration, MAX_DURATION);
        audio.resize(TARGET_SR * MAX_DURATION);
    }
    if (duration < MIN_DURATION) {
        LOG_WARN("Audio too short ({}s), padding to {}s", duration, MIN_DURATION);
        audio.resize(TARGET_SR * MIN_DURATION, 0.0f);
    }
    
    return audio;
}

nlohmann::json Audio::process_audio(torch::jit::Module* audio_model)
{
    nlohmann::json result;
    
    try {
        if (!audio_model) {
            throw std::runtime_error("Audio model not provided");
        }
        
        if (!loaded_ || audio_data_.empty()) {
            throw std::runtime_error("Audio not loaded: " + error_);
        }

        LOG_INFO("Processing audio with WavLM: {} samples, {} Hz, {:.2f}s", 
                 audio_data_.size(), sample_rate_, get_duration());

        // Prepare audio (resample, normalize, truncate/pad)
        std::vector<float> audio = prepare_audio();
        
        // Create tensor
        torch::Tensor input_tensor = torch::from_blob(
            audio.data(), 
            {1, static_cast<int64_t>(audio.size())}, 
            torch::kFloat
        ).clone();

        LOG_INFO("Running WavLM inference on {} samples ({:.2f}s)", 
                 audio.size(), static_cast<double>(audio.size()) / TARGET_SR);

        // Run inference
        audio_model->eval();
        torch::NoGradGuard no_grad;
        
        std::vector<torch::jit::IValue> inputs;
        inputs.push_back(input_tensor);
        
        torch::Tensor output = audio_model->forward(inputs).toTensor();
        
        auto scores = torch::softmax(output, 1).squeeze().to(torch::kCPU);
        int predicted_class = output.argmax(1).item<int>();
        
        std::vector<float> probs(scores.data_ptr<float>(), 
                                 scores.data_ptr<float>() + scores.numel());

        std::string emotion = (predicted_class < EMOTION_LABELS.size()) 
            ? EMOTION_LABELS[predicted_class] 
            : "unknown";
        
        // Build result
        result["main_prediction"] = {
            {"index", predicted_class},
            {"label", emotion},
            {"probability", probs[predicted_class]}
        };

        nlohmann::json probs_json;
        for (size_t i = 0; i < probs.size() && i < EMOTION_LABELS.size(); ++i) {
            probs_json[EMOTION_LABELS[i]] = fmt::format("{:.4f}", probs[i]);
        }
        result["additional_probs"] = probs_json;
        
        // Add metadata
        result["model"] = "wavlm-emotion-russian-resd";
        result["duration_seconds"] = static_cast<double>(audio.size()) / TARGET_SR;
        result["sample_rate"] = TARGET_SR;

        LOG_INFO("WavLM predicted: {} ({:.1f}%)", emotion, probs[predicted_class] * 100);

    } catch (const c10::Error& e) {
        LOG_ERROR("LibTorch error in WavLM: {}", e.what());
        result["error"] = std::string("LibTorch error: ") + e.what();
        result["error_type"] = "libtorch";
    } catch (const std::exception& e) {
        LOG_ERROR("WavLM processing error: {}", e.what());
        result["error"] = e.what();
        result["error_type"] = "std_exception";
    }
    
    return result;
}

std::vector<float> Audio::pcm_16k_mono() const
{
    if (!loaded_ || audio_data_.empty() || sample_rate_ <= 0) {
        return {};
    }
    std::vector<float> pcm = audio::linearResample(audio_data_, sample_rate_, 16000);
    if (pcm.empty()) {
        return {};
    }
    // WAV decoding leaves 16-bit PCM in [-1, 1); FFmpeg's float output can
    // exceed it. Normalize peaks above 1 the same way the burnout path does.
    float peak = 0.0f;
    for (float sample : pcm) {
        peak = std::max(peak, std::abs(sample));
    }
    if (peak > 1.0f) {
        for (float& sample : pcm) {
            sample /= peak;
        }
    }
    return pcm;
}

audio::AcousticFeatures Audio::extract_acoustic_features() const
{
    if (!loaded_ || audio_data_.empty()) {
        LOG_WARN("Cannot extract features: audio not loaded");
        return audio::AcousticFeatures{};
    }
    
    std::vector<float> audio = prepare_audio();
    
    audio::LibrosaFeatureExtractor::Config config;
    config.sample_rate = TARGET_SR;
    // Burnout scoring consumes only the scalar groups (pitch, intensity,
    // pauses, speech rate, voice activity). The Mel spectrogram and MFCCs
    // are not part of the five-component model, so the burnout path does
    // not pay for them; they remain available via extractAllFeatures().
    return audio::LibrosaFeatureExtractor::extractAcousticFeaturesOnly(audio, config);
}

nlohmann::json Audio::add_burnout_analysis(
    const nlohmann::json& emotion_result,
    const nlohmann::json& baseline,
    const audio::AcousticFeatures* acoustic_features)
{
    nlohmann::json result = emotion_result;
    
    try {
        const audio::BurnoutConfig cfg = Config::instance().burnout();

        // Add acoustic features if provided
        if (acoustic_features) {
            result["acoustic_features"] = acoustic_features->toJson();

            // Speech-activity gate: no usable voice means no score. WavLM
            // returns near-uniform probabilities on silence/noise, and
            // scoring that against any baseline yields a confident-looking
            // number that reflects the baseline, not the speaker.
            if (acoustic_features->voice_activity_ratio < cfg.min_voice_activity_ratio) {
                result["burnout_analysis"] = makeBurnoutInsufficient("insufficient_speech");
                LOG_WARN("Burnout skipped: voice_activity_ratio {:.3f} < {:.3f}",
                         acoustic_features->voice_activity_ratio,
                         cfg.min_voice_activity_ratio);
                return result;
            }
        }

        // Default baseline is the empirically calibrated population median,
        // used only when the caller did not supply a stored per-user baseline.
        const nlohmann::json default_baseline = cfg.defaultBaselineJson();

        // Run burnout analysis
        audio::BurnoutAnalyzer analyzer;

        // audio_quality is a proxy for how long the recording is. A clip of a
        // few seconds is far less reliable than a full call, so ramp it 0..1
        // over the configured threshold instead of using a clamped constant.
        // (duration_seconds is set by the caller: the window length on the
        // multi-window path, the true duration on the single-shot path.)
        const double duration = result.value("duration_seconds", 0.0);
        const double threshold = cfg.duration_confidence_threshold_s > 0.0
            ? cfg.duration_confidence_threshold_s : 30.0;
        const double audio_quality = std::min(1.0, std::max(0.0, duration / threshold));
        const double baseline_reliability = baseline.empty() ? 0.3 : 0.7;

        const nlohmann::json& baseline_to_use = baseline.empty() ? default_baseline : baseline;

        // The analyzer's confidence term uses history.size() as "how many
        // independent samples scored". On the multi-window path that's the
        // number of usable windows; on the single-shot path it's 1.
        const int windows_scored = result.value("burnout_windows_scored", 1);
        std::vector<nlohmann::json> history(static_cast<size_t>(
            std::max(1, windows_scored)));

        auto burnout_result = analyzer.analyze(
            result,
            baseline_to_use,
            history,
            audio_quality,
            baseline_reliability
        );
        
        result["burnout_analysis"] = burnout_result.toJson();
        
        LOG_INFO("Burnout analysis added: state={}, score={:.1f}", 
                 audio::stateToString(burnout_result.state), burnout_result.score);
                 
    } catch (const std::exception& e) {
        LOG_ERROR("Error adding burnout analysis: {}", e.what());
        result["burnout_error"] = e.what();
    }
    
    return result;
}

nlohmann::json Audio::process_audio_with_burnout(
    torch::jit::Module* audio_model,
    const nlohmann::json& baseline)
{
    if (!audio_model) {
        return {{"error", "Audio model not provided"}, {"error_type", "config"}};
    }
    if (!loaded_ || audio_data_.empty()) {
        return {{"error", error_.empty() ? "Audio not loaded" : error_},
                {"error_type", "audio_load"}};
    }

    const audio::BurnoutConfig cfg = Config::instance().burnout();

    // Model-domain PCM (16 kHz), resampled and normalized once so windows are
    // directly comparable. Audio::prepare_audio() is not used here because it
    // truncates to the first MAX_DURATION seconds.
    std::vector<float> pcm = resample_audio(TARGET_SR);
    if (pcm.empty()) {
        return {{"error", "Audio decoded to empty data"}, {"error_type", "audio_load"}};
    }
    float peak = 0.0f;
    for (float sample : pcm) peak = std::max(peak, std::abs(sample));
    if (peak > 1.0f) {
        for (float& sample : pcm) sample /= peak;
    }

    const double window_seconds = (cfg.window_seconds > 0.0)
        ? cfg.window_seconds : static_cast<double>(MAX_DURATION);
    const size_t window_samples =
        static_cast<size_t>(std::llround(window_seconds * TARGET_SR));
    double duration = static_cast<double>(pcm.size()) / TARGET_SR;
    if (duration < MIN_DURATION) {
        pcm.resize(static_cast<size_t>(TARGET_SR * MIN_DURATION), 0.0f);
        duration = MIN_DURATION;
    }

    // Evenly spaced windows across the WHOLE recording. The previous path
    // scored only the first 10 s, which is often an atypical slice (silence,
    // greeting) of a multi-minute call.
    int window_count = 1;
    if (cfg.max_windows > 1 && duration > window_seconds) {
        window_count = static_cast<int>(std::ceil(duration / window_seconds));
        window_count = std::min(window_count, cfg.max_windows);
    }

    audio::LibrosaFeatureExtractor::Config feature_config;
    feature_config.sample_rate = TARGET_SR;

    std::vector<nlohmann::json> window_probs;
    std::vector<nlohmann::json> window_features;
    int skipped = 0;

    for (int i = 0; i < window_count; ++i) {
        const double frac = (window_count == 1)
            ? 0.0 : static_cast<double>(i) / (window_count - 1);
        const double start_s = frac * std::max(0.0, duration - window_seconds);
        const size_t start = static_cast<size_t>(std::llround(start_s * TARGET_SR));
        if (start >= pcm.size()) continue;
        const size_t take = std::min(window_samples, pcm.size() - start);

        std::vector<float> window(pcm.begin() + static_cast<long>(start),
                                  pcm.begin() + static_cast<long>(start + take));

        audio::AcousticFeatures features =
            audio::LibrosaFeatureExtractor::extractAcousticFeaturesOnly(window, feature_config);

        if (features.voice_activity_ratio < cfg.min_voice_activity_ratio) {
            ++skipped;
            continue;
        }

        Audio window_audio(window, TARGET_SR);
        nlohmann::json emotion = window_audio.process_audio(audio_model);
        if (emotion.contains("error") ||
            !emotion.contains("additional_probs")) {
            LOG_WARN("Burnout window {} produced no usable emotion output", i);
            ++skipped;
            continue;
        }

        window_probs.push_back(emotion["additional_probs"]);
        window_features.push_back(features.toJson());
    }

    LOG_INFO("Burnout: {} window(s) scored, {} skipped (of {}), duration {:.1f}s",
             window_probs.size(), skipped, window_count, duration);

    const int min_valid = std::max(1, cfg.min_valid_windows);
    if (static_cast<int>(window_probs.size()) < min_valid) {
        nlohmann::json result = {
            {"model", "wavlm-emotion-russian-resd"},
            {"duration_seconds", duration},
            {"sample_rate", TARGET_SR},
            {"windows_total", window_count},
            {"windows_scored", static_cast<int>(window_probs.size())}
        };
        result["burnout_analysis"] = makeBurnoutInsufficient("insufficient_speech");
        LOG_WARN("Burnout insufficient: {} valid window(s) < {} required",
                 window_probs.size(), min_valid);
        return result;
    }

    const nlohmann::json agg_probs_num =
        aggregateJsonObjects(window_probs, cfg.aggregation);
    nlohmann::json agg_probs = nlohmann::json::object();
    std::string top_label = "neutral";
    double top_prob = -1.0;
    for (const auto& [key, value] : agg_probs_num.items()) {
        const double p = value.get<double>();
        agg_probs[key] = fmt::format("{:.4f}", p);
        if (p > top_prob) {
            top_prob = p;
            top_label = key;
        }
    }

    audio::AcousticFeatures agg_features = audio::AcousticFeatures::fromJson(
        aggregateJsonObjects(window_features, cfg.aggregation));

    nlohmann::json emotion_result = {
        {"main_prediction", {
            {"label", top_label},
            {"probability", top_prob < 0.0 ? 0.0 : top_prob}
        }},
        {"additional_probs", std::move(agg_probs)},
        {"model", "wavlm-emotion-russian-resd"},
        // The true recording length, not the (fixed) window length. Confidence
        // ramps with duration, so a 2-minute call must not score the same as a
        // 5-second clip. window_seconds is the per-window WavLM ceiling only.
        {"duration_seconds", duration},
        {"sample_rate", TARGET_SR},
        {"windows_total", window_count},
        {"windows_scored", static_cast<int>(window_probs.size())}
    };

    nlohmann::json result = add_burnout_analysis(emotion_result, baseline, &agg_features);
    result["burnout_windows_total"] = window_count;
    result["burnout_windows_scored"] = static_cast<int>(window_probs.size());

    LOG_INFO("Audio processing with burnout complete: {} window(s)",
             window_probs.size());

    return result;
}

nlohmann::json Audio::mime_bundle_repr() const
{
    nlohmann::json bundle;
    try {
        std::string audio_str(reinterpret_cast<const char*>(audio_data_.data()), 
                              audio_data_.size() * sizeof(float));
        bundle["audio/raw"] = base64_encode(audio_str);
        bundle["sample_rate"] = sample_rate_;
        bundle["channels"] = channels_;
        bundle["duration"] = get_duration();
    } catch (const std::exception& e) {
        LOG_ERROR("mime_bundle_repr error: {}", e.what());
    }
    return bundle;
}