#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

// Minimal BERT WordPiece tokenizer used by the local Russian text-emotion
// model (BertTokenizer: do_lower_case=false, basic tokenization + WordPiece).
// Mirrors transformers' BertTokenizer closely enough for Russian text:
// control chars are dropped, whitespace normalized, punctuation split into
// separate tokens, and every word greedily split into the longest vocabulary
// subwords (with the "##" continuation prefix).
class BertWordPieceTokenizer
{
public:
    struct Encoding
    {
        std::vector<int64_t> input_ids;
        std::vector<int64_t> attention_mask;
        std::vector<int64_t> token_type_ids;
    };

    bool load(const std::string& vocab_path, std::string* error = nullptr);
    bool isLoaded() const { return loaded_; }

    Encoding encode(const std::string& text, std::size_t max_length) const;

    // Exposed for tests/diagnostics.
    std::vector<std::string> tokenize(const std::string& text) const;

private:
    std::unordered_map<std::string, int64_t> vocab_;
    int64_t pad_id_ = 0;
    int64_t unk_id_ = 100;
    int64_t cls_id_ = 101;
    int64_t sep_id_ = 102;
    bool loaded_ = false;

    std::vector<std::string> basicTokenize(const std::string& text) const;
    std::vector<int64_t> wordPiece(const std::string& token) const;
};
