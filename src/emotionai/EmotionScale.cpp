#include "EmotionScale.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <unordered_map>
#include <fmt/format.h>

namespace emotionai
{
    namespace scale
    {
        const std::vector<std::string>& canonicalLabels()
        {
            static const std::vector<std::string> labels = {
                "anger", "contempt", "disgust", "enthusiasm", "fear",
                "happiness", "neutral", "sadness", "surprise"};
            return labels;
        }

        std::string canonicalize(const std::string& label)
        {
            std::string key;
            key.reserve(label.size());
            for (unsigned char c : label)
            {
                key.push_back(static_cast<char>(std::tolower(c)));
            }
            while (!key.empty() && (key.front() == ' ' || key.front() == '\t'))
                key.erase(key.begin());
            while (!key.empty() && (key.back() == ' ' || key.back() == '\t'))
                key.pop_back();

            static const std::unordered_map<std::string, std::string> aliases = {
                {"angry", "anger"},
                {"hate", "anger"},
                {"disgusted", "disgust"},
                {"joy", "happiness"},
                {"happy", "happiness"},
                {"no_emotion", "neutral"},
                {"sad", "sadness"},
                {"surprised", "surprise"},
                {"enthusiastic", "enthusiasm"},
                {"afraid", "fear"},
                {"scared", "fear"},
                {"interested", "enthusiasm"},
            };
            auto it = aliases.find(key);
            return it == aliases.end() ? key : it->second;
        }

        static double numericValue(const nlohmann::json& value)
        {
            if (value.is_number())
                return value.get<double>();
            if (value.is_string())
            {
                try
                {
                    return std::stod(value.get<std::string>());
                }
                catch (...)
                {
                    return 0.0;
                }
            }
            return 0.0;
        }

        nlohmann::json toCanonical(const nlohmann::json& raw_probs)
        {
            std::unordered_map<std::string, double> sums;
            for (const auto& label : canonicalLabels())
                sums[label] = 0.0;

            if (raw_probs.is_object())
            {
                for (const auto& [key, value] : raw_probs.items())
                {
                    const std::string label = canonicalize(key);
                    // Ignore regression heads and unknown labels.
                    if (!sums.count(label))
                        continue;
                    sums[label] += numericValue(value);
                }
            }

            nlohmann::json out = nlohmann::json::object();
            for (const auto& label : canonicalLabels())
            {
                out[label] = fmt::format("{:.4f}", sums[label]);
            }
            return out;
        }

        nlohmann::json mainPrediction(const nlohmann::json& canonical_probs)
        {
            std::string top_label = "neutral";
            double top_prob = -1.0;
            bool any = false;
            if (canonical_probs.is_object())
            {
                for (const auto& [key, value] : canonical_probs.items())
                {
                    const double p = numericValue(value);
                    if (!any || p > top_prob)
                    {
                        top_prob = p;
                        top_label = key;
                        any = true;
                    }
                }
            }
            if (!any || top_prob <= 0.0)
            {
                top_prob = 0.0;
                top_label = "neutral";
            }
            return {{"label", top_label}, {"probability", top_prob}};
        }
    }
}
