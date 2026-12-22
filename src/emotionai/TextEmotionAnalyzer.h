#pragma once

#include <memory>
#include <mutex>
#include <string>

#include <nlohmann/json.hpp>
#include <torch/script.h>

#include "BertTokenizer.h"

// Local offline Russian text-emotion analyzer.
//
// Model: TorchScript-exported RuBERT fine-tuned on CEDR-M7 (see
// training/export_text_emotion.py). The exported graph already applies
// softmax and reorders probabilities to the canonical unified 9-label scale
// (see EmotionScale.h), so this class only handles tokenization, chunking of
// long inputs and aggregation.
class TextEmotionAnalyzer
{
public:
    TextEmotionAnalyzer() = default;
    ~TextEmotionAnalyzer() = default;

    TextEmotionAnalyzer(const TextEmotionAnalyzer&) = delete;
    TextEmotionAnalyzer& operator=(const TextEmotionAnalyzer&) = delete;

    // Loads the TorchScript model and WordPiece vocab. Returns false and fills
    // `error` on failure.
    bool load(const std::string& model_path,
              const std::string& tokenizer_path,
              const std::string& model_name,
              int max_seq_length,
              int max_input_chars,
              std::string* error = nullptr);

    bool isLoaded() const { return loaded_; }
    const std::string& lastError() const { return error_; }

    // Returns the analysis JSON on success. On failure returns an object with
    // {"error": ..., "error_type": "..."}.
    nlohmann::json analyze(const std::string& text);

private:
    std::unique_ptr<torch::jit::Module> module_;
    BertWordPieceTokenizer tokenizer_;
    std::mutex mutex_;

    bool loaded_ = false;
    std::string model_name_;
    std::string error_;
    int max_seq_length_ = 512;
    int max_input_chars_ = 20000;

    std::vector<std::string> splitIntoChunks(const std::string& text) const;
    std::vector<float> runChunk(const std::vector<int64_t>& input_ids);
};
