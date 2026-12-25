#include "ScamCueLexicon.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <unordered_set>

namespace audio {

namespace {

constexpr int kMaxPatternGap = 2;

// Decode UTF-8 codepoints, lower-case Cyrillic/Latin, normalize ё -> е and
// split into tokens of letters/digits. Punctuation and whitespace separate
// tokens; this makes phrase matching independent of case and punctuation.
std::vector<std::string> tokenizeRu(const std::string& input)
{
    std::vector<std::string> tokens;
    std::string current;

    auto flush = [&]() {
        if (!current.empty()) {
            tokens.push_back(std::move(current));
            current.clear();
        }
    };

    auto appendUtf8 = [&](uint32_t cp) {
        if (cp < 0x80) {
            current.push_back(static_cast<char>(cp));
        } else if (cp < 0x800) {
            current.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            current.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            current.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            current.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            current.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    };

    for (std::size_t i = 0; i < input.size();)
    {
        unsigned char c = static_cast<unsigned char>(input[i]);
        uint32_t cp = 0;
        std::size_t len = 1;
        if (c < 0x80)
        {
            cp = c;
        }
        else if ((c & 0xE0) == 0xC0 && i + 1 < input.size())
        {
            cp = ((c & 0x1F) << 6) | (static_cast<unsigned char>(input[i + 1]) & 0x3F);
            len = 2;
        }
        else if ((c & 0xF0) == 0xE0 && i + 2 < input.size())
        {
            cp = ((c & 0x0F) << 12) |
                 ((static_cast<unsigned char>(input[i + 1]) & 0x3F) << 6) |
                 (static_cast<unsigned char>(input[i + 2]) & 0x3F);
            len = 3;
        }
        else if ((c & 0xF8) == 0xF0 && i + 3 < input.size())
        {
            cp = ((c & 0x07) << 18) |
                 ((static_cast<unsigned char>(input[i + 1]) & 0x3F) << 12) |
                 ((static_cast<unsigned char>(input[i + 2]) & 0x3F) << 6) |
                 (static_cast<unsigned char>(input[i + 3]) & 0x3F);
            len = 4;
        }
        else
        {
            cp = 0xFFFD;
        }
        i += len;

        // Lower-case ASCII and Cyrillic; normalize ё/Ё to е.
        if (cp >= 'A' && cp <= 'Z')
            cp = cp - 'A' + 'a';
        else if (cp >= 0x0410 && cp <= 0x042F)
            cp = cp - 0x0410 + 0x0430;
        else if (cp == 0x0401 || cp == 0x0451)
            cp = 0x0435;

        const bool isWord =
            (cp >= 'a' && cp <= 'z') ||
            (cp >= '0' && cp <= '9') ||
            (cp >= 0x0430 && cp <= 0x044F);
        if (isWord)
        {
            appendUtf8(cp);
        }
        else
        {
            flush();
        }
    }
    flush();
    return tokens;
}

bool isExactWord(const std::string& token)
{
    static const std::unordered_set<std::string> exact = {
        "в", "во", "на", "не", "ни", "по", "из", "за", "от", "до", "с", "со",
        "к", "ко", "у", "о", "об", "про", "для", "при", "без", "через", "после",
        "перед", "над", "под", "и", "а", "но", "или", "же", "бы", "то", "так",
        "что", "как", "вы", "вам", "вас", "ваш", "ваша", "ваши", "мы", "я",
        "он", "она", "они", "это", "этот", "эта", "эти", "там", "тут", "его",
        "ее", "их", "мне", "меня", "тебе", "тебя", "сейчас", "прямо"
    };
    return exact.count(token) > 0;
}

bool tokenMatches(const std::string& token, const std::string& stem)
{
    if (stem.empty())
        return false;
    if (isExactWord(stem))
        return token == stem;
    // Prefix match for content words (Russian inflection endings vary).
    return token.size() >= stem.size() &&
           token.compare(0, stem.size(), stem) == 0;
}

using Pattern = std::vector<std::string>;

// Ordered token-prefix pattern. Each next stem must occur within
// kMaxPatternGap intervening tokens, so "вам сейчас скажут" matches
// {"вам", "скажут"} and "никому об этом не говорите" matches
// {"никому", "не", "говор"}.
bool matchesPattern(const std::vector<std::string>& tokens, const Pattern& pattern)
{
    if (pattern.empty())
        return false;
    for (std::size_t start = 0; start < tokens.size(); ++start)
    {
        if (!tokenMatches(tokens[start], pattern[0]))
            continue;
        std::size_t pos = start + 1;
        bool ok = true;
        for (std::size_t k = 1; k < pattern.size(); ++k)
        {
            bool found = false;
            const std::size_t limit = std::min(
                tokens.size(), pos + static_cast<std::size_t>(kMaxPatternGap + 1));
            for (std::size_t j = pos; j < limit; ++j)
            {
                if (tokenMatches(tokens[j], pattern[k]))
                {
                    pos = j + 1;
                    found = true;
                    break;
                }
            }
            if (!found)
            {
                ok = false;
                break;
            }
        }
        if (ok)
            return true;
    }
    return false;
}

struct Category {
    const char* code;
    double weight;
    std::vector<Pattern> patterns;
};

const std::vector<Category>& categories()
{
    static const std::vector<Category> cats = {
        {"SAFE_ACCOUNT", 1.0, {
            {"безопасн", "счет"},
            {"резервн", "счет"},
            {"защищенн", "счет"},
            {"безопасн", "карт"},
        }},
        {"CODE_DISCLOSURE", 1.0, {
            {"код", "смс"},
            {"код", "сообщени"},
            {"код", "подтверждени"},
            {"назови", "код"},
            {"продиктуй", "код"},
            {"скажи", "код"},
            {"сообщи", "код"},
        }},
        {"SECRECY", 0.8, {
            {"никому", "не", "говор"},
            {"не", "сообщай"},
            {"не", "рассказывай"},
            {"конфиденциальн"},
            {"только", "между", "нами"},
            {"секретн"},
            {"тайно"},
        }},
        {"THIRD_PARTY_INSTRUCTIONS", 1.0, {
            {"вам", "скажут"},
            {"вам", "продиктуют"},
            {"вам", "позвонят"},
            {"вам", "напишут"},
            {"делайте", "что", "говорят"},
            {"делайте", "что", "скажут"},
            {"передайте", "код"},
            {"передайте", "данные"},
            {"вам", "продиктуют", "код"},
        }},
        {"AUTHORITY_IMPERSONATION", 0.85, {
            {"служб", "безопасност"},
            {"сотрудник", "банк"},
            {"представител", "банк"},
            {"полици"},
            {"фсб"},
            {"следственн"},
            {"следовател"},
            {"прокуратур"},
            {"госуслуг"},
            {"налогов"},
            {"центробанк"},
            {"министерств"},
        }},
        {"URGENCY", 0.6, {
            {"срочн"},
            {"немедленн"},
            {"прямо", "сейчас"},
            {"быстрее"},
            {"врем", "ограничен"},
            {"не", "отключай"},
            {"оставайтесь", "на", "линии"},
            {"тороп"},
            {"счет", "идет", "на"},
        }},
        {"PAYMENT_TRANSFER", 0.7, {
            {"перевед", "деньг"},
            {"перевед", "средств"},
            {"перевести", "деньг"},
            {"реквизит"},
            {"получател"},
            {"номер", "карт"},
            {"на", "этот", "номер"},
            {"на", "карту"},
            {"снять", "наличн"},
            {"обналич"},
            {"пополнить", "счет"},
            {"оплатить", "штраф"},
            {"оплатить", "сбор"},
        }},
        {"REMOTE_ACCESS", 0.9, {
            {"удаленн", "доступ"},
            {"установи", "приложени"},
            {"anydesk"},
            {"teamviewer"},
            {"rustdesk"},
            {"по", "ссылк"},
            {"пройдите", "по", "ссылк"},
            {"скачивай"},
        }},
        {"PRIZE_REFUND", 0.6, {
            {"выигрыш"},
            {"компенсаци"},
            {"возврат", "денег"},
            {"вернуть", "деньги"},
            {"верн", "деньги"},
            {"бонус"},
            {"приз"},
        }},
        {"THREAT_LEGAL", 0.8, {
            {"деньги", "под", "угрозой"},
            {"уголовн"},
            {"возбуждено", "дело"},
            {"вас", "подозревают"},
            {"мошенник"},
            {"блокировк", "счет"},
            {"проверк", "счет"},
        }},
    };
    return cats;
}

} // namespace

ScamCueResult detectScamCues(const std::string& transcript, double saturation)
{
    ScamCueResult result;
    if (transcript.empty())
        return result;
    if (saturation <= 0.0)
        saturation = 1.5;

    const auto tokens = tokenizeRu(transcript);
    if (tokens.empty())
        return result;

    for (const auto& category : categories())
    {
        bool matched = false;
        for (const auto& pattern : category.patterns)
        {
            if (matchesPattern(tokens, pattern))
            {
                matched = true;
                break;
            }
        }
        if (matched)
        {
            result.categories.push_back(category.code);
            result.raw_weight += category.weight;
        }
    }

    // Sort strongest categories first for stable presentation.
    std::sort(result.categories.begin(), result.categories.end());
    result.score = 1.0 - std::exp(-result.raw_weight / saturation);
    return result;
}

} // namespace audio
