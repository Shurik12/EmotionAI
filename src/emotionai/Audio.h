#pragma once

#include <string>
#include <vector>
#include <nlohmann/json.hpp>
#include <torch/script.h>
#include <fstream>
#include <audio/AudioFeatures.h>
#include <audio/BurnoutAnalyzer.h>

namespace audio
{
    // Linear interpolation resample. Shared by Audio::resample_audio and
    // FileProcessor::resampleToModelRate so the algorithm lives in one place.
    std::vector<float> linearResample(const std::vector<float>& src, int src_rate, int target_rate);
}

// Forward declarations for FFmpeg
struct AVFormatContext;
struct AVCodecContext;
struct SwrContext;

// Forward declaration for WavHeader
struct WavHeader;

class Audio
{
public:
    // Constructor from filename
    explicit Audio(const std::string &filename);
    
    // Constructor from audio data
    Audio(const std::vector<float> &audio_data, int sample_rate);
    
    ~Audio();

    // Getters
    const std::vector<float>& get_audio_data() const { return audio_data_; }
    int get_sample_rate() const { return sample_rate_; }
    int get_channels() const { return channels_; }
    double get_duration() const;
    bool is_loaded() const { return loaded_; }
    const std::string& get_error() const { return error_; }

    // Process audio with PyTorch model (WavLM) - returns emotion analysis
    nlohmann::json process_audio(torch::jit::Module* audio_model);
    
    nlohmann::json process_audio_with_burnout(
        torch::jit::Module* audio_model,
        const nlohmann::json& baseline = {}
    );
    
    audio::AcousticFeatures extract_acoustic_features() const;

    // Mono 16 kHz PCM normalized to [-1, 1], without the 10 s model window
    // truncation. Used by the speech-to-text stage.
    std::vector<float> pcm_16k_mono() const;
    
    static nlohmann::json add_burnout_analysis(
        const nlohmann::json& emotion_result,
        const nlohmann::json& baseline = {},
        const audio::AcousticFeatures* acoustic_features = nullptr
    );
    
    // Get MIME bundle representation
    nlohmann::json mime_bundle_repr() const;

    // WavLM output label order (indexes into main_prediction); needed by
    // callers that run their own batched inference (external-influence
    // pipeline) and must map class indexes exactly like process_audio.
    static const std::vector<std::string>& emotion_labels() { return EMOTION_LABELS; }

private:
    // Core data
    std::vector<float> audio_data_;
    int sample_rate_ = 0;
    int channels_ = 0;
    bool loaded_ = false;
    std::string error_;
    std::string filename_;  // Store filename for FFmpeg decoding
    
    // FFmpeg resources
    AVFormatContext* format_ctx_ = nullptr;
    AVCodecContext* codec_ctx_ = nullptr;
    SwrContext* swr_ctx_ = nullptr;
    
    // Helper methods
    bool load_audio_file(const std::string &filename);
    bool load_wav_file(const std::string &filename);
    bool decode_audio_file(const std::string &filename);  // New method for FFmpeg decoding
    bool decode_audio_stream();  // Kept for backward compatibility
    void cleanup_ffmpeg_resources();
    
    // WAV parsing helper
    std::tuple<bool, long long, uint32_t> find_data_chunk(std::ifstream& file, const WavHeader& header);
    
    // Audio preprocessing
    std::vector<float> resample_audio(int target_sr) const;
    
    std::vector<float> prepare_audio() const;
    
    // Constants for WavLM
    static constexpr int TARGET_SR = 16000;
    static constexpr int MAX_DURATION = 10;
    static constexpr int MIN_DURATION = 1;
    
    // Emotion labels from WavLM model
    static const std::vector<std::string> EMOTION_LABELS;
};