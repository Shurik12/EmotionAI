#pragma once

#include <string>
#include <vector>
#include <memory>
#include <functional>
#include <mutex>
#include <opencv2/opencv.hpp>
#include <nlohmann/json.hpp>
#include <emotiefflib/facial_analysis.h>
#include <db/DragonflyManager.h>
#include <emotionai/Image.h>
#include <emotionai/Audio.h>
#include <emotionai/ReviewScorer.h>
#include <emotionai/TextEmotionAnalyzer.h>
#include <emotionai/Transcriber.h>
#include <storage/FileStorage.h>
#include <torch/script.h>
#include <audio/BurnoutModels.h>
#include <audio/BurnoutAnalyzer.h>
#include <ai/DepressionScorer.h>

namespace emotionai
{
    namespace ai
    {
        class AIClient;
    }
}

class FileProcessor
{
public:
    explicit FileProcessor(std::shared_ptr<DragonflyManager> dragonfly_manager,
                           std::shared_ptr<FileStorage> file_storage);
    ~FileProcessor() = default;

    // Delete copy/move constructors
    FileProcessor(const FileProcessor&) = delete;
    FileProcessor& operator=(const FileProcessor&) = delete;
    FileProcessor(FileProcessor&&) = delete;
    FileProcessor& operator=(FileProcessor&&) = delete;

    // Public API
    bool allowed_file(const std::string& filename);
    // Image or video only (no audio) — used by the review route, which needs
    // facial emotion output and therefore cannot score audio.
    bool allowed_visual_file(const std::string& filename);
    // self_score >= 1 attaches an emotion-based "review" object to the final
    // status (computed in the same write as complete:true, so a poll can never
    // observe a completed task without its review payload).
    void process_file(const std::string& task_id, const std::string& filepath,
                      const std::string& filename, double self_score = -1.0);

    // Analyze one image frame held in memory (no disk, no task status). Used by
    // the Focus camera session endpoint; returns the core "result" object
    // ({main_prediction, additional_probs}) synchronously for the caller.
    nlohmann::json process_image_frame(const std::vector<uint8_t>& bytes);

    // ============ NEW: Burnout API ============
    // Process audio with burnout analysis
    nlohmann::json process_audio_with_burnout(
        const std::string& task_id,
        const std::string& filepath,
        const std::string& filename,
        const nlohmann::json& baseline = {}
    );
    
    // Analyze burnout from existing emotion result
    audio::Result analyze_burnout_from_result(
        const nlohmann::json& emotion_result,
        const nlohmann::json& baseline = {}
    );
    
    // Save user baseline. Returns false when the write failed (the caller must
    // not report success).
    bool save_user_baseline(
        const std::string& user_id,
        const nlohmann::json& baseline
    );
    
    // Get user baseline
    nlohmann::json get_user_baseline(const std::string& user_id);

    // Delete a user's baseline (used by the device-revoke / data-deletion path)
    bool delete_user_baseline(const std::string& user_id);
    // =========================================

    // ============ Text emotion analysis (local offline RuBERT) ============
    bool is_text_model_loaded() const { return text_model_loaded_; }
    bool is_stt_loaded() const { return stt_loaded_; }
    nlohmann::json analyze_text(const std::string& text);
    // =========================================================================

    // ============ NEW: External influence (scam signal) API ============
    // Split one call recording into consecutive windows and compute the
    // external-influence signal over them. Returns the full analysis
    // envelope (fragment records + result), saved to storage as well.
    nlohmann::json process_external_influence(
        const std::string& task_id,
        const std::string& filepath,
        const std::string& filename,
        const nlohmann::json& baseline = {}
    );

    // Re-run the status logic on stored fragment records (no model re-run)
    // with a (user) baseline and context flags. Expects the analysis data
    // envelope: {fragments: [...], audio_quality: ...}.
    nlohmann::json analyze_external_influence(
        const nlohmann::json& analysis_data,
        const nlohmann::json& baseline = {},
        const std::vector<std::string>& context_flags = {}
    );
    // ===========================================

    // ============ Image/video second stage ============
    // Optional, non-owning. The stage reads the single ai.mode switch from
    // Config on every upload: "local" runs the built-in scorer with no client,
    // "ai" needs this client, "false" disables the stage. The client is owned
    // by Server and attached only for "ai" mode with a usable provider.
    void setAIClient(emotionai::ai::AIClient* client) { ai_client_ = client; }
    // ======================================================

    // Getters
    EmotiEffLib::EmotiEffLibRecognizer* get_emotion_recognizer() const { return fer_.get(); }
    torch::jit::Module* get_audio_torch_model() { return audio_torch_model_.get(); }
    bool is_model_loaded() const { return model_loaded_; }
    bool is_audio_model_loaded() const { return audio_model_loaded_; }

private:
    // Constants
    static constexpr int MIN_VIDEO_FRAMES = 10;
    static constexpr int MAX_BATCH_VIDEO_FRAMES = 20;

    // Dependencies
    std::shared_ptr<DragonflyManager> dragonfly_manager_;
    std::shared_ptr<FileStorage> file_storage_;
    emotionai::ai::AIClient* ai_client_{nullptr}; // non-owning, owned by Server

    // Models
    std::unique_ptr<EmotiEffLib::EmotiEffLibRecognizer> fer_;
    std::unique_ptr<torch::jit::Module> audio_torch_model_;
    std::unique_ptr<TextEmotionAnalyzer> text_analyzer_;
    std::unique_ptr<Transcriber> transcriber_;
    std::mutex model_mutex_;
    
    bool model_loaded_ = false;
    bool audio_model_loaded_ = false;
    bool text_model_loaded_ = false;
    bool stt_loaded_ = false;

    // Initialization
    void initialize_models();
    bool load_image_model(const std::string& model_path, const std::string& backend);
    bool load_audio_model(const std::string& model_path);

    // Best-effort internal stage for standard audio/video uploads: decode the
    // audio track, transcribe (whisper.cpp, RU) and run the text-emotion model.
    // The result is written to storage as internal/media_text_<task_id>.json
    // and deliberately neither returned by the upload API nor served by
    // /api/results yet.
    void analyze_media_text(const std::string& task_id, const std::string& filepath);

    // File type detection
    static bool is_audio_file(const std::string& filename);
    static std::string get_file_extension(const std::string& filename);
    static bool has_extension(const std::string& filename, const std::vector<std::string>& extensions);

    // Processing methods
    nlohmann::json process_audio_file(const std::string& task_id, const std::string& filepath, const std::string& filename);
    nlohmann::json process_image_file(const std::string& task_id, const std::string& filepath, const std::string& filename);
    nlohmann::json process_video_file(const std::string& task_id, const std::string& filepath, const std::string& filename);
    std::pair<cv::Mat, nlohmann::json> process_image(const cv::Mat& image);

    // Adds target["ai_analysis"] from the given per-emotion probabilities.
    // No-op when no AI client is attached or the model returns nothing.
    void addAIAnalysis(nlohmann::json& target,
                       const nlohmann::json& emotions,
                       const std::string& task_id);

    // Frame processing helpers
    struct FrameResult {
        cv::Mat frame;
        nlohmann::json result;
        std::string storage_path;
        int frame_number;
        double timestamp;
    };
    FrameResult process_video_frame(const cv::Mat& frame, int frame_number, double fps, 
                                     const std::string& task_id);

    // Video processing helpers
    nlohmann::json extract_video_metadata(cv::VideoCapture& cap);
    std::string save_frame_to_storage(const cv::Mat& frame, const std::string& task_id, int frame_index);
    void save_json_to_storage(const nlohmann::json& data, const std::string& task_id, const std::string& prefix);
    std::vector<uint8_t> mat_to_vector(const cv::Mat& mat);

    // Statistics helpers
    nlohmann::json calculate_statistics(const std::vector<double>& values);
    nlohmann::json calculate_average_emotions(const std::vector<nlohmann::json>& frame_results);

    // Cleanup
    void cleanup_file(const std::string& filepath);
    void update_task_status(const std::string& task_id, const nlohmann::json& status);
};