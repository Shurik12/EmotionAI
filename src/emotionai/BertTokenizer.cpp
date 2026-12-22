#include "BertTokenizer.h"

#include <fstream>
#include <iterator>

namespace
{
    // ---- UTF-8 helpers -----------------------------------------------------
    std::vector<uint32_t> toCodepoints(const std::string& s)
    {
        std::vector<uint32_t> out;
        out.reserve(s.size());
        for (std::size_t i = 0; i < s.size();)
        {
            unsigned char c = static_cast<unsigned char>(s[i]);
            uint32_t cp = 0;
            std::size_t len = 1;
            if (c < 0x80)
            {
                cp = c;
            }
            else if ((c & 0xE0) == 0xC0 && i + 1 < s.size())
            {
                cp = ((c & 0x1F) << 6) | (static_cast<unsigned char>(s[i + 1]) & 0x3F);
                len = 2;
            }
            else if ((c & 0xF0) == 0xE0 && i + 2 < s.size())
            {
                cp = ((c & 0x0F) << 12) |
                     ((static_cast<unsigned char>(s[i + 1]) & 0x3F) << 6) |
                     (static_cast<unsigned char>(s[i + 2]) & 0x3F);
                len = 3;
            }
            else if ((c & 0xF8) == 0xF0 && i + 3 < s.size())
            {
                cp = ((c & 0x07) << 18) |
                     ((static_cast<unsigned char>(s[i + 1]) & 0x3F) << 12) |
                     ((static_cast<unsigned char>(s[i + 2]) & 0x3F) << 6) |
                     (static_cast<unsigned char>(s[i + 3]) & 0x3F);
                len = 4;
            }
            else
            {
                // Invalid byte: treat as U+FFFD and advance one byte.
                cp = 0xFFFD;
            }
            out.push_back(cp);
            i += len;
        }
        return out;
    }

    void appendUtf8(std::string& out, uint32_t cp)
    {
        if (cp < 0x80)
        {
            out.push_back(static_cast<char>(cp));
        }
        else if (cp < 0x800)
        {
            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
        else if (cp < 0x10000)
        {
            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
        else
        {
            out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    }

    std::string fromCodepoints(const std::vector<uint32_t>& cps, std::size_t begin, std::size_t end)
    {
        std::string out;
        out.reserve((end - begin) * 2);
        for (std::size_t i = begin; i < end; ++i)
            appendUtf8(out, cps[i]);
        return out;
    }

    bool isWhitespace(uint32_t cp)
    {
        return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' ||
               cp == 0x00A0 || cp == 0x1680 ||
               (cp >= 0x2000 && cp <= 0x200A) ||
               cp == 0x2028 || cp == 0x2029 || cp == 0x202F ||
               cp == 0x205F || cp == 0x3000;
    }

    bool isControl(uint32_t cp)
    {
        if (cp == '\t' || cp == '\n' || cp == '\r')
            return false;
        if (cp < 0x20 || (cp >= 0x7F && cp <= 0x9F))
            return true;
        if (cp >= 0x200B && cp <= 0x200F)
            return true;
        if (cp == 0x2028 || cp == 0x2029 || cp == 0xFEFF)
            return true;
        return false;
    }

    bool isPunctuation(uint32_t cp)
    {
        // ASCII punctuation.
        if ((cp >= 33 && cp <= 47) || (cp >= 58 && cp <= 64) ||
            (cp >= 91 && cp <= 96) || (cp >= 123 && cp <= 126))
            return true;
        // Common Unicode punctuation (general punctuation, dashes, quotes,
        // CJK/fullwidth forms, Latin-1 punctuation).
        if (cp == 0xA1 || cp == 0xAB || cp == 0xB7 || cp == 0xBB || cp == 0xBF)
            return true;
        if ((cp >= 0x2010 && cp <= 0x2027) ||
            (cp >= 0x2030 && cp <= 0x205E) ||
            (cp >= 0x3001 && cp <= 0x303F) ||
            (cp >= 0xFE10 && cp <= 0xFE1F) ||
            (cp >= 0xFE30 && cp <= 0xFE6F) ||
            (cp >= 0xFF01 && cp <= 0xFF0F) ||
            (cp >= 0xFF1A && cp <= 0xFF20) ||
            (cp >= 0xFF3B && cp <= 0xFF40) ||
            (cp >= 0xFF5B && cp <= 0xFF65))
            return true;
        return false;
    }
}

bool BertWordPieceTokenizer::load(const std::string& vocab_path, std::string* error)
{
    std::ifstream in(vocab_path);
    if (!in.is_open())
    {
        if (error)
            *error = "Cannot open tokenizer vocab: " + vocab_path;
        loaded_ = false;
        return false;
    }

    vocab_.clear();
    std::string line;
    int64_t index = 0;
    while (std::getline(in, line))
    {
        if (!line.empty() && line.back() == '\r')
            line.pop_back();
        vocab_[line] = index;
        if (line == "[PAD]")
            pad_id_ = index;
        else if (line == "[UNK]")
            unk_id_ = index;
        else if (line == "[CLS]")
            cls_id_ = index;
        else if (line == "[SEP]")
            sep_id_ = index;
        ++index;
    }

    loaded_ = !vocab_.empty();
    if (!loaded_ && error)
        *error = "Tokenizer vocab is empty: " + vocab_path;
    return loaded_;
}

std::vector<std::string> BertWordPieceTokenizer::basicTokenize(const std::string& text) const
{
    std::vector<uint32_t> cleaned;
    // _clean_text: drop control chars, map whitespace to a single space.
    bool last_space = false;
    for (uint32_t cp : toCodepoints(text))
    {
        if (cp == 0 || cp == 0xFFFD)
            continue;
        if (isControl(cp))
            continue;
        if (isWhitespace(cp))
        {
            if (!last_space)
            {
                cleaned.push_back(' ');
                last_space = true;
            }
            continue;
        }
        last_space = false;
        cleaned.push_back(cp);
    }

    // Split on spaces, then split punctuation into standalone tokens.
    std::vector<std::string> tokens;
    std::size_t i = 0;
    while (i < cleaned.size())
    {
        if (cleaned[i] == ' ')
        {
            ++i;
            continue;
        }
        std::vector<uint32_t> current;
        while (i < cleaned.size() && cleaned[i] != ' ')
        {
            uint32_t cp = cleaned[i];
            if (isPunctuation(cp))
            {
                if (!current.empty())
                {
                    tokens.push_back(fromCodepoints(current, 0, current.size()));
                    current.clear();
                }
                std::string punct;
                appendUtf8(punct, cp);
                tokens.push_back(std::move(punct));
            }
            else
            {
                current.push_back(cp);
            }
            ++i;
        }
        if (!current.empty())
            tokens.push_back(fromCodepoints(current, 0, current.size()));
    }
    return tokens;
}

std::vector<int64_t> BertWordPieceTokenizer::wordPiece(const std::string& token) const
{
    const auto cps = toCodepoints(token);
    if (cps.size() > 100)
        return {unk_id_};

    std::vector<int64_t> sub_ids;
    std::size_t start = 0;
    while (start < cps.size())
    {
        std::size_t end = cps.size();
        bool found = false;
        while (start < end)
        {
            std::string candidate = fromCodepoints(cps, start, end);
            if (start > 0)
                candidate = "##" + candidate;
            auto it = vocab_.find(candidate);
            if (it != vocab_.end())
            {
                sub_ids.push_back(it->second);
                start = end;
                found = true;
                break;
            }
            --end;
        }
        if (!found)
            return {unk_id_};
    }
    return sub_ids;
}

std::vector<std::string> BertWordPieceTokenizer::tokenize(const std::string& text) const
{
    std::vector<std::string> out;
    for (const auto& token : basicTokenize(text))
    {
        const auto cps = toCodepoints(token);
        if (cps.size() > 100)
        {
            out.push_back("[UNK]");
            continue;
        }
        std::size_t start = 0;
        bool bad = false;
        std::vector<std::string> pieces;
        while (start < cps.size())
        {
            std::size_t end = cps.size();
            bool found = false;
            while (start < end)
            {
                std::string candidate = fromCodepoints(cps, start, end);
                if (start > 0)
                    candidate = "##" + candidate;
                if (vocab_.find(candidate) != vocab_.end())
                {
                    pieces.push_back(candidate);
                    start = end;
                    found = true;
                    break;
                }
                --end;
            }
            if (!found)
            {
                bad = true;
                break;
            }
        }
        if (bad)
            out.push_back("[UNK]");
        else
            out.insert(out.end(), pieces.begin(), pieces.end());
    }
    return out;
}

BertWordPieceTokenizer::Encoding BertWordPieceTokenizer::encode(const std::string& text,
                                                                std::size_t max_length) const
{
    Encoding enc;
    if (!loaded_ || max_length < 2)
        return enc;

    std::vector<int64_t> ids;
    ids.push_back(cls_id_);
    for (const auto& token : basicTokenize(text))
    {
        auto pieces = wordPiece(token);
        ids.insert(ids.end(), pieces.begin(), pieces.end());
    }
    if (ids.size() + 1 > max_length)
        ids.resize(max_length - 1);
    ids.push_back(sep_id_);

    enc.input_ids = ids;
    enc.attention_mask.assign(ids.size(), 1);
    enc.token_type_ids.assign(ids.size(), 0);
    return enc;
}
