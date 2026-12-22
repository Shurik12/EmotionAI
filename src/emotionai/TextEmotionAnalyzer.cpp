#include "TextEmotionAnalyzer.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <numeric>
#include <sstream>

#include <fmt/format.h>
#include <logging/Logger.h>

#include "EmotionScale.h"

namespace fs = std::filesystem;

namespace
{
    std::string trim(const std::string& s)
    {
        std::size_t begin = 0;
        while (begin < s.size() && std::isspace(static_cast<unsigned char>(s[begin])))
            ++begin;
        std::size_t end = s.size();
        while (end > begin && std::isspace(static_cast<unsigned char>(s[end - 1])))
            --end;
        return s.substr(begin, end - begin);
    }

    std::vector<std::string> splitWhitespace(const std::string& text)
    {
        std::vector<std::string> words;
        std::string current;
        for (unsigned char c : text)
        {
            if (std::isspace(c))
            {
                if (!current.empty())
                {
                    words.push_back(current);
                    current.clear();
                }
            }
            else
            {
                current.push_back(static_cast<char>(c));
            }
        }
        if (!current.empty())
            words.push_back(current);
        return words;
    }
}

bool TextEmotionAnalyzer::load(const std::string& model_path,
                               const std::string& tokenizer_path,
                               const std::string& model_name,
                               int max_seq_length,
                               int max_input_chars,
                               std::string* error)
{
    loaded_ = false;
    error_.clear();
    model_name_ = model_name;
    max_seq_length_ = std::max(8, max_seq_length);
    max_input_chars_ = std::max(1, max_input_chars);

    try
    {
        // Match the same search pattern as the other local models: exact path,
        // ./models/<basename>, /usr/share/emotionai/models/<basename>.
        auto resolve = [](const std::string& path) -> std::string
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
        };

        const std::string resolved_model = resolve(model_path);
        if (resolved_model.empty())
        {
            error_ = "Text emotion model not found: " + model_path;
            if (error)
                *error = error_;
            return false;
        }
        const std::string resolved_vocab = resolve(tokenizer_path);
        if (resolved_vocab.empty())
        {
            error_ = "Text emotion tokenizer vocab not found: " + tokenizer_path;
            if (error)
                *error = error_;
            return false;
        }

        std::string tok_error;
        if (!tokenizer_.load(resolved_vocab, &tok_error))
        {
            error_ = tok_error;
            if (error)
                *error = error_;
            return false;
        }

        auto module = torch::jit::load(resolved_model);
        module.eval();
        module_ = std::make_unique<torch::jit::Module>(std::move(module));
        loaded_ = true;
        LOG_INFO("Text emotion model loaded: {} (vocab: {})", resolved_model, resolved_vocab);
        return true;
    }
    catch (const std::exception& e)
    {
        error_ = std::string("Failed to load text emotion model: ") + e.what();
        if (error)
            *error = error_;
        LOG_ERROR("{}", error_);
        loaded_ = false;
        return false;
    }
}

std::vector<std::string> TextEmotionAnalyzer::splitIntoChunks(const std::string& text) const
{
    // Split into whitespace words and greedily pack them into chunks of at
    // most (max_seq_length - 2) WordPiece tokens, leaving room for [CLS]/[SEP].
    // Terminal truncation handles the pathological case of a single word
    // longer than the whole window.
    const std::size_t budget = static_cast<std::size_t>(std::max(1, max_seq_length_ - 2));
    const auto words = splitWhitespace(text);

    std::vector<std::string> chunks;
    std::string current;
    std::size_t current_tokens = 0;

    for (const auto& word : words)
    {
        const std::size_t word_tokens = tokenizer_.tokenize(word).size();
        if (current_tokens > 0 && current_tokens + word_tokens > budget)
        {
            chunks.push_back(current);
            current.clear();
            current_tokens = 0;
        }
        if (!current.empty())
            current.push_back(' ');
        current += word;
        current_tokens += word_tokens;
    }
    if (!current.empty())
        chunks.push_back(current);
    return chunks;
}

std::vector<float> TextEmotionAnalyzer::runChunk(const std::vector<int64_t>& input_ids)
{
    const int64_t seq_len = static_cast<int64_t>(input_ids.size());
    auto options = torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU);
    torch::Tensor ids = torch::from_blob(
                            const_cast<int64_t*>(input_ids.data()),
                            {1, seq_len}, options)
                            .clone();
    torch::Tensor mask = torch::ones({1, seq_len}, options);
    torch::Tensor types = torch::zeros({1, seq_len}, options);

    torch::NoGradGuard no_grad;
    std::vector<torch::jit::IValue> inputs;
    inputs.emplace_back(ids);
    inputs.emplace_back(mask);
    inputs.emplace_back(types);
    torch::Tensor output = module_->forward(inputs).toTensor().to(torch::kCPU);

    if (output.dim() != 2 || output.size(1) != static_cast<int64_t>(emotionai::scale::canonicalLabels().size()))
    {
        throw std::runtime_error("Unexpected text emotion model output shape");
    }
    const int n = static_cast<int>(output.size(1));
    const float* data = output.data_ptr<float>();
    return std::vector<float>(data, data + n);
}

nlohmann::json TextEmotionAnalyzer::analyze(const std::string& raw_text)
{
    if (!loaded_ || !module_)
    {
        return {{"error", "Text emotion model not loaded"}, {"error_type", "model_unavailable"}};
    }

    std::string text = trim(raw_text);
    if (text.empty())
    {
        return {{"error", "Text must not be empty"}, {"error_type", "validation"}};
    }

    bool truncated = false;
    if (static_cast<int>(text.size()) > max_input_chars_)
    {
        // Cut on a UTF-8 boundary so we never pass a broken character.
        std::size_t cut = static_cast<std::size_t>(max_input_chars_);
        while (cut > 0 && (static_cast<unsigned char>(text[cut]) & 0xC0) == 0x80)
            --cut;
        text.resize(cut);
        truncated = true;
        LOG_WARN("Text input truncated to {} bytes for analysis", text.size());
    }

    try
    {
        const auto chunks = splitIntoChunks(text);
        if (chunks.empty())
        {
            return {{"error", "Text must not be empty"}, {"error_type", "validation"}};
        }

        const std::size_t n_labels = emotionai::scale::canonicalLabels().size();
        std::vector<double> sums(n_labels, 0.0);
        int scored_chunks = 0;

        for (const auto& chunk : chunks)
        {
            auto enc = tokenizer_.encode(chunk, static_cast<std::size_t>(max_seq_length_));
            if (enc.input_ids.empty())
                continue;
            std::vector<float> probs;
            {
                std::lock_guard<std::mutex> lock(mutex_);
                probs = runChunk(enc.input_ids);
            }
            if (probs.size() != n_labels)
                continue;
            for (std::size_t i = 0; i < n_labels; ++i)
                sums[i] += static_cast<double>(probs[i]);
            ++scored_chunks;
        }

        if (scored_chunks == 0)
        {
            return {{"error", "Text emotion inference failed"}, {"error_type", "inference"}};
        }

        nlohmann::json probs_json = nlohmann::json::object();
        const auto& labels = emotionai::scale::canonicalLabels();
        for (std::size_t i = 0; i < n_labels; ++i)
        {
            const double avg = sums[i] / static_cast<double>(scored_chunks);
            probs_json[labels[i]] = fmt::format("{:.4f}", avg);
        }

        nlohmann::json result = {
            {"type", "text"},
            {"model", model_name_},
            {"scale", "unified"},
            {"main_prediction", emotionai::scale::mainPrediction(probs_json)},
            {"additional_probs", probs_json},
            {"text_length", static_cast<int>(text.size())},
            {"chunks_analyzed", scored_chunks},
            {"truncated", truncated}};

        LOG_INFO("Text emotion analysis: chunks={}, main={}({:.2f})",
                 scored_chunks,
                 result["main_prediction"].value("label", ""),
                 result["main_prediction"].value("probability", 0.0));
        return result;
    }
    catch (const std::exception& e)
    {
        LOG_ERROR("Text emotion analysis failed: {}", e.what());
        return {{"error", std::string("Text emotion analysis failed: ") + e.what()},
                {"error_type", "inference"}};
    }
}
