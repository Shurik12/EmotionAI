#include "ExternalInfluenceAnalyzer.h"
#include "ScamCueLexicon.h"
#include <algorithm>
#include <cmath>
#include <cctype>
#include <unordered_map>
#include <logging/Logger.h>
#include <emotionai/EmotionScale.h>

namespace audio {

namespace {

constexpr const char* COMPONENT_NEGATIVE_ACTIVATION = "negativeActivation";
constexpr const char* COMPONENT_PAUSE_TEMPO_DEVIATION = "pauseTempoDeviation";
constexpr const char* COMPONENT_PROSODIC_DEVIATION = "prosodicDeviation";
constexpr const char* COMPONENT_POSITIVE_AFFECT_LOSS = "positiveAffectLoss";

// Read a numeric (or stringified numeric) field from json.
double jsonNumber(const nlohmann::json& data, const std::string& key, double default_val) {
    if (!data.is_object() || !data.contains(key)) {
        return default_val;
    }
    const auto& value = data[key];
    if (value.is_number()) {
        return value.get<double>();
    }
    if (value.is_string()) {
        try {
            return std::stod(value.get<std::string>());
        } catch (...) {
            return default_val;
        }
    }
    return default_val;
}

bool isFlagIn(const std::string& flag, const std::vector<std::string>& list) {
    return std::find(list.begin(), list.end(), flag) != list.end();
}

std::string trimText(const std::string& s) {
    std::size_t begin = 0;
    while (begin < s.size() && std::isspace(static_cast<unsigned char>(s[begin]))) ++begin;
    std::size_t end = s.size();
    while (end > begin && std::isspace(static_cast<unsigned char>(s[end - 1]))) --end;
    return s.substr(begin, end - begin);
}

int utf8CharCount(const std::string& s) {
    int count = 0;
    for (unsigned char c : s) {
        if ((c & 0xC0) != 0x80) ++count;
    }
    return count;
}

double sigmoid(double x) {
    if (x >= 0.0) {
        const double e = std::exp(-x);
        return 1.0 / (1.0 + e);
    }
    const double e = std::exp(x);
    return e / (1.0 + e);
}

double parseProbValue(const nlohmann::json& value) {
    if (value.is_number()) return value.get<double>();
    if (value.is_string()) {
        try {
            return std::stod(value.get<std::string>());
        } catch (...) {
            return 0.0;
        }
    }
    return 0.0;
}

// Extract canonical probability map from a container that has
// `additional_probs` (audio fragment, text model result) or directly maps
// emotion labels to probabilities.
std::unordered_map<std::string, double> extractCanonicalProbs(const nlohmann::json& container) {
    std::unordered_map<std::string, double> out;
    if (!container.is_object()) return out;

    const nlohmann::json* probs = &container;
    if (container.contains("additional_probs") && container["additional_probs"].is_object()) {
        probs = &container["additional_probs"];
    } else if (container.contains("emotion") && container["emotion"].is_object()) {
        return extractCanonicalProbs(container["emotion"]);
    } else if (container.contains("text_emotion") && container["text_emotion"].is_object()) {
        return extractCanonicalProbs(container["text_emotion"]);
    } else if (container.contains("text_analysis") && container["text_analysis"].is_object()) {
        return extractCanonicalProbs(container["text_analysis"]);
    }

    for (const auto& [key, value] : probs->items()) {
        const std::string label = emotionai::scale::canonicalize(key);
        if (label == "valence" || label == "arousal") continue;
        const auto& canonicalLabels = emotionai::scale::canonicalLabels();
        if (std::find(canonicalLabels.begin(), canonicalLabels.end(), label) == canonicalLabels.end())
            continue;
        out[label] += parseProbValue(value);
    }
    return out;
}

struct TextModality {
    bool transcriptAvailable = false;
    int transcriptChars = 0;
    bool emotionAvailable = false;
    double emotionRisk = 0.0;
    double scamCueRisk = 0.0;
    std::vector<std::string> scamCueCategories;
};

TextModality analyzeTextModality(const nlohmann::json& text_data,
                                 const ExternalInfluenceConfig& cfg) {
    TextModality out;

    std::string transcript;
    if (text_data.is_string()) {
        transcript = text_data.get<std::string>();
    } else if (text_data.is_object()) {
        if (text_data.contains("transcript") && text_data["transcript"].is_string()) {
            transcript = text_data["transcript"].get<std::string>();
        } else if (text_data.contains("text") && text_data["text"].is_string()) {
            transcript = text_data["text"].get<std::string>();
        }
    }
    transcript = trimText(transcript);
    if (!transcript.empty()) {
        out.transcriptAvailable = true;
        out.transcriptChars = utf8CharCount(transcript);
        const ScamCueResult cues = detectScamCues(transcript, cfg.scam_cue_saturation);
        out.scamCueRisk = cues.score;
        out.scamCueCategories = cues.categories;
    }

    // Text emotion is optional: the transcript alone can still carry scam cues
    // when the local text-emotion model is unavailable.
    if (text_data.is_object()) {
        auto probs = extractCanonicalProbs(text_data);
        // Also accept a result nested as text_data.emotion / text_emotion.
        if (probs.empty() && text_data.contains("emotion"))
            probs = extractCanonicalProbs(text_data["emotion"]);
        if (probs.empty() && text_data.contains("text_emotion"))
            probs = extractCanonicalProbs(text_data["text_emotion"]);
        if (probs.empty() && text_data.contains("text_analysis"))
            probs = extractCanonicalProbs(text_data["text_analysis"]);

        double total = 0.0;
        for (const auto& [label, value] : probs) total += value;
        if (!probs.empty() && total > 0.0) {
            out.emotionAvailable = true;
            const double anger = probs.count("anger") ? probs.at("anger") : 0.0;
            const double fear = probs.count("fear") ? probs.at("fear") : 0.0;
            const double disgust = probs.count("disgust") ? probs.at("disgust") : 0.0;
            const double contempt = probs.count("contempt") ? probs.at("contempt") : 0.0;
            const double sadness = probs.count("sadness") ? probs.at("sadness") : 0.0;
            const double happiness = probs.count("happiness") ? probs.at("happiness") : 0.0;
            const double enthusiasm = probs.count("enthusiasm") ? probs.at("enthusiasm") : 0.0;
            const double negative = anger + fear + disgust + 0.7 * contempt;
            const double positive = happiness + enthusiasm;
            out.emotionRisk = std::clamp(negative + 0.35 * sadness - 0.35 * positive, 0.0, 1.0);
        }
    }
    return out;
}

} // namespace

ExternalInfluenceAnalyzer::ExternalInfluenceAnalyzer() = default;

ExternalInfluenceAnalyzer::ExternalInfluenceAnalyzer(const ExternalInfluenceConfig& config)
    : cfg_(config) {}

double ExternalInfluenceAnalyzer::clamp01(double value) {
    return std::max(0.0, std::min(1.0, value));
}

double ExternalInfluenceAnalyzer::deviationMagnitude(
    double baseline_val, double current_val, double deadzone, double saturation)
{
    if (baseline_val <= 0.0) {
        return (current_val > 0.05) ? 1.0 : 0.0;
    }
    if (saturation <= deadzone) {
        saturation = deadzone + 0.01;
    }
    double rel = std::abs(current_val - baseline_val) / baseline_val;
    if (rel <= deadzone) return 0.0;
    if (rel >= saturation) return 1.0;
    return (rel - deadzone) / (saturation - deadzone);
}

//=============================================================================
// Probability canonicalization
//
// The WavLM model emits "anger"/"happiness" (Audio.cpp EMOTION_LABELS) while
// BurnoutAnalyzer component math reads "angry"/"happy". Both spellings are
// added to every probability container so the shared BurnoutAnalyzer methods
// see consistent keys regardless of the source model.
//=============================================================================
nlohmann::json ExternalInfluenceAnalyzer::canonicalizeProbs(const nlohmann::json& data)
{
    nlohmann::json copy = data;

    auto addAliases = [](nlohmann::json& probs) {
        if (!probs.is_object()) return;
        auto alias = [&probs](const std::string& from, const std::string& to) {
            if (!probs.contains(to) && probs.contains(from)) {
                probs[to] = probs[from];
            }
        };
        alias("anger", "angry");
        alias("angry", "anger");
        alias("happiness", "happy");
        alias("happy", "happiness");
    };

    if (copy.contains("model_results") && copy["model_results"].is_array() &&
        !copy["model_results"].empty() &&
        copy["model_results"][0].contains("all_probabilities")) {
        addAliases(copy["model_results"][0]["all_probabilities"]);
    }
    if (copy.contains("additional_probs")) {
        addAliases(copy["additional_probs"]);
    }
    if (copy.contains("detailed_analysis") && copy["detailed_analysis"].is_object()) {
        for (auto& [key, value] : copy["detailed_analysis"].items()) {
            if (value.is_object() && key.find("probabilities") != std::string::npos) {
                addAliases(value);
            }
        }
    }
    return copy;
}

// True when any of the given emotions is present in any probability container.
bool ExternalInfluenceAnalyzer::containerHasEmotion(
    const nlohmann::json& data, const std::vector<std::string>& emotions)
{
    auto containerHasAny = [&emotions](const nlohmann::json& probs) {
        if (!probs.is_object()) return false;
        for (const auto& emotion : emotions) {
            if (probs.contains(emotion)) return true;
        }
        return false;
    };

    if (data.contains("model_results") && data["model_results"].is_array() &&
        !data["model_results"].empty() &&
        data["model_results"][0].contains("all_probabilities") &&
        containerHasAny(data["model_results"][0]["all_probabilities"])) {
        return true;
    }
    if (data.contains("additional_probs") && containerHasAny(data["additional_probs"])) {
        return true;
    }
    if (data.contains("detailed_analysis") && data["detailed_analysis"].is_object()) {
        for (auto& [key, value] : data["detailed_analysis"].items()) {
            if (value.is_object() && key.find("probabilities") != std::string::npos &&
                containerHasAny(value)) {
                return true;
            }
        }
    }
    return false;
}

//=============================================================================
// Per-fragment component calculation
//=============================================================================
ExternalInfluenceAnalyzer::FragmentAnalysis ExternalInfluenceAnalyzer::analyzeFragment(
    const nlohmann::json& fragment,
    const nlohmann::json& canonical_baseline,
    BurnoutAnalyzer& burnout) const
{
    FragmentAnalysis result;

    if (fragment.contains("error")) {
        LOG_WARN("External influence: skipping fragment with error: {}",
                 fragment["error"].dump());
        return result;
    }
    if (!fragment.contains("acoustic_features") ||
        !fragment["acoustic_features"].is_object()) {
        LOG_WARN("External influence: skipping fragment without acoustic features");
        return result;
    }

    const nlohmann::json current = canonicalizeProbs(fragment);
    const nlohmann::json& base = canonical_baseline;

    const bool hasNegative = containerHasEmotion(current, {"angry", "fear", "disgust"}) &&
                              containerHasEmotion(base, {"angry", "fear", "disgust"});
    const bool hasAffect = containerHasEmotion(current, {"happy"}) &&
                           containerHasEmotion(base, {"happy"});

    const auto& cur_feat = fragment["acoustic_features"];
    const nlohmann::json* base_feat = nullptr;
    if (base.contains("acoustic_features") && base["acoustic_features"].is_object()) {
        base_feat = &base["acoustic_features"];
    }

    const auto feature = [&cur_feat](const char* key, double default_val) {
        return jsonNumber(cur_feat, key, default_val);
    };
    const auto baseVal = [base_feat](const char* key, double default_val) {
        return base_feat ? jsonNumber(*base_feat, key, default_val) : default_val;
    };

    // ---- Pause/tempo deviation: two-sided magnitude across pause structure
    //      and speech rate (deviation counts in BOTH directions) ----
    const double w_ratio = cfg_.attr_pause_ratio;
    const double w_mean = cfg_.attr_pause_mean_duration;
    const double w_max = cfg_.attr_pause_max_duration;
    const double w_speech = cfg_.attr_speech_rate;

    const double base_speech = baseVal("speech_rate", 0.0);
    const bool speech_usable = feature("speech_rate", 0.0) > 0.0 && base_speech > 0.0;
    // A pause/tempo reference exists when the baseline carries any of the
    // pause attributes (mirrors BurnoutAnalyzer's "no speech_rate" branch).
    const bool pause_ref_usable =
        baseVal("pause_ratio", 0.0) > 0.0 ||
        baseVal("pause_mean_duration", 0.0) > 0.0 ||
        baseVal("pause_max_duration", 0.0) > 0.0 ||
        speech_usable;

    double dev_ratio = 0.0, dev_mean = 0.0, dev_max = 0.0, dev_speech = 0.0;
    double usable_pause_weights = 0.0;
    if (pause_ref_usable) {
        if (baseVal("pause_ratio", 0.0) > 0.0) {
            dev_ratio = deviationMagnitude(
                baseVal("pause_ratio", 0.0), feature("pause_ratio", 0.0),
                cfg_.pause_tempo_deadzone, cfg_.pause_tempo_saturation);
            usable_pause_weights += w_ratio;
        }
        if (baseVal("pause_mean_duration", 0.0) > 0.0) {
            dev_mean = deviationMagnitude(
                baseVal("pause_mean_duration", 0.0), feature("pause_mean_duration", 0.0),
                cfg_.pause_tempo_deadzone, cfg_.pause_tempo_saturation);
            usable_pause_weights += w_mean;
        }
        if (baseVal("pause_max_duration", 0.0) > 0.0) {
            dev_max = deviationMagnitude(
                baseVal("pause_max_duration", 0.0), feature("pause_max_duration", 0.0),
                cfg_.pause_tempo_deadzone, cfg_.pause_tempo_saturation);
            usable_pause_weights += w_max;
        }
        if (speech_usable) {
            dev_speech = deviationMagnitude(
                base_speech, feature("speech_rate", 0.0),
                cfg_.pause_tempo_deadzone, cfg_.pause_tempo_saturation);
            usable_pause_weights += w_speech;
        }
        if (usable_pause_weights > 0.0) {
            result.pauseTempoDeviation = clamp01(
                (w_ratio * dev_ratio + w_mean * dev_mean + w_max * dev_max +
                 w_speech * dev_speech) / usable_pause_weights);
        }
    }

    // ---- Prosodic deviation: two-sided magnitude of pitch/range/intensity ----
    const double p_var = cfg_.attr_pitch_variation;
    const double p_range = cfg_.attr_pitch_range;
    const double p_int = cfg_.attr_intensity_variation;

    const bool prosodic_ref_usable =
        baseVal("pitch_variation", 0.0) > 0.0 ||
        baseVal("pitch_range", 0.0) > 0.0 ||
        baseVal("intensity_variation", 0.0) > 0.0;

    double dev_pitch_var = 0.0, dev_pitch_range = 0.0, dev_intensity_var = 0.0;
    double usable_prosodic_weights = 0.0;
    if (prosodic_ref_usable) {
        if (baseVal("pitch_variation", 0.0) > 0.0) {
            dev_pitch_var = deviationMagnitude(
                baseVal("pitch_variation", 0.0), feature("pitch_variation", 0.0),
                cfg_.prosodic_deadzone, cfg_.prosodic_saturation);
            usable_prosodic_weights += p_var;
        }
        if (baseVal("pitch_range", 0.0) > 0.0) {
            dev_pitch_range = deviationMagnitude(
                baseVal("pitch_range", 0.0), feature("pitch_range", 0.0),
                cfg_.prosodic_deadzone, cfg_.prosodic_saturation);
            usable_prosodic_weights += p_range;
        }
        if (baseVal("intensity_variation", 0.0) > 0.0) {
            dev_intensity_var = deviationMagnitude(
                baseVal("intensity_variation", 0.0), feature("intensity_variation", 0.0),
                cfg_.prosodic_deadzone, cfg_.prosodic_saturation);
            usable_prosodic_weights += p_int;
        }
        if (usable_prosodic_weights > 0.0) {
            result.prosodicDeviation = clamp01(
                (p_var * dev_pitch_var + p_range * dev_pitch_range +
                 p_int * dev_intensity_var) / usable_prosodic_weights);
        }
    }

    // ---- Emotion components delegated to the shared burnout math ----
    result.negativeActivation = hasNegative
        ? clamp01(burnout.calculateNegativeActivation(current, base))
        : 0.0;
    if (hasAffect) {
        result.positiveAffectLoss = clamp01(burnout.calculatePositiveAffectLoss(current, base));
    } else {
        result.positiveAffectLoss = -1.0;  // absent marker
    }

    result.valid = hasNegative && pause_ref_usable && prosodic_ref_usable;
    return result;
}

//=============================================================================
// Main analysis
//=============================================================================
ExternalInfluenceResult ExternalInfluenceAnalyzer::analyze(
    const nlohmann::json& fragments,
    const nlohmann::json& baseline,
    double audio_quality,
    const std::vector<std::string>& context_flags,
    const nlohmann::json& burnout_config,
    const nlohmann::json& text_data) const
{
    ExternalInfluenceResult result;
    result.audioQuality = clamp01(audio_quality);
    result.contextFlags = context_flags;
    result.totalFragmentCount = fragments.is_array()
        ? static_cast<int>(fragments.size()) : 0;

    // When no per-user baseline is supplied, fall back to the SAME calibrated
    // population baseline the burnout path uses (BurnoutConfig::defaultBaselineJson),
    // not the stale hardcoded getDefaultBaseline(). The two analyzers score the
    // same WavLM model on the same 8 kHz call data, so they must agree on what
    // "normal" looks like. A caller-supplied burnout_config JSON (the parsed
    // `burnout:` section) overrides the built-in defaults so the fallback
    // tracks any operator-tuned baseline; an empty one means "use defaults".
    BurnoutConfig burnout_cfg;
    if (!burnout_config.is_null() && !burnout_config.empty()) {
        burnout_cfg.fromJson(burnout_config);
    }
    const nlohmann::json default_baseline = burnout_cfg.defaultBaselineJson();
    const nlohmann::json& baseline_to_use = baseline.empty() ? default_baseline : baseline;
    result.baselineReliability = baseline.empty()
        ? cfg_.default_baseline_reliability
        : cfg_.stored_baseline_reliability;
    // Canonicalized once: the per-fragment pass compares every window
    // against this same baseline.
    const nlohmann::json canonical_baseline = canonicalizeProbs(baseline_to_use);

    // Context evidence (spec section 6)
    for (const auto& flag : context_flags) {
        if (isFlagIn(flag, cfg_.strong_flags)) {
            ++result.strongContextCount;
        } else if (isFlagIn(flag, cfg_.moderate_flags)) {
            ++result.moderateContextCount;
        } else {
            LOG_WARN("External influence: ignoring unknown context flag '{}'", flag);
        }
    }
    result.contextConfirmed =
        result.strongContextCount >= cfg_.strong_context_required ||
        result.moderateContextCount >= cfg_.moderate_context_required;

    // Per-fragment components (spec sections 2-3). An empty fragment set is
    // not an early return: the sufficiency gates below still evaluate so an
    // INSUFFICIENT_DATA result carries the true reason for the UI.
    BurnoutAnalyzer burnout;
    std::vector<FragmentAnalysis> analyses;
    analyses.reserve(result.totalFragmentCount);

    double model_prob_sum = 0.0;
    double coverage_sum = 0.0;
    std::unordered_map<std::string, double> audio_prob_sum;
    int audio_prob_count = 0;
    for (const auto& fragment : fragments) {
        FragmentAnalysis fa = analyzeFragment(fragment, canonical_baseline, burnout);
        if (!fa.valid) {
            LOG_WARN("External influence: fragment invalid (no usable components)");
            continue;
        }
        analyses.push_back(fa);
        model_prob_sum += jsonNumber(fragment, "model_probability", 0.0);
        coverage_sum += jsonNumber(
            fragment["acoustic_features"], "voice_activity_ratio", 0.0);
        const auto frag_probs = extractCanonicalProbs(fragment);
        if (!frag_probs.empty()) {
            for (const auto& [label, value] : frag_probs) {
                audio_prob_sum[label] += value;
            }
            ++audio_prob_count;
        }
    }

    result.fragmentCount = static_cast<int>(analyses.size());
    result.meanModelProbability = analyses.empty()
        ? 0.0 : model_prob_sum / analyses.size();
    result.speechCoverage = analyses.empty()
        ? 0.0 : coverage_sum / analyses.size();

    const double confidence = clamp01(
        cfg_.confidence_weight_audio_quality * result.audioQuality +
        cfg_.confidence_weight_baseline_reliability * result.baselineReliability +
        cfg_.confidence_weight_model_probability * result.meanModelProbability +
        cfg_.confidence_weight_speech_coverage * result.speechCoverage);
    result.confidence = confidence;

    // Fragment score with the config weights; the weighted sum is divided by
    // the weights of the PRESENT components, so a missing positiveAffectLoss
    // normalizes by 0.95 exactly as the spec requires.
    const auto fragmentScore = [this](const FragmentAnalysis& fa) {
        const double w_sum =
            cfg_.weight_negative_activation +
            cfg_.weight_pause_tempo_deviation +
            cfg_.weight_prosodic_deviation +
            (fa.positiveAffectLoss >= 0.0 ? cfg_.weight_positive_affect_loss : 0.0);
        if (w_sum <= 0.0) return 0.0;
        double score =
            cfg_.weight_negative_activation * fa.negativeActivation +
            cfg_.weight_pause_tempo_deviation * fa.pauseTempoDeviation +
            cfg_.weight_prosodic_deviation * fa.prosodicDeviation;
        if (fa.positiveAffectLoss >= 0.0) {
            score += cfg_.weight_positive_affect_loss * fa.positiveAffectLoss;
        }
        return clamp01(score / w_sum);
    };

    result.fragmentScores.reserve(analyses.size());
    for (const auto& fa : analyses) {
        result.fragmentScores.push_back(fragmentScore(fa));
    }

    // Rolling median windows (spec section 4). Scoring runs on whatever was
    // valid even below min_valid_fragments so rejected sets still show their
    // timeline in the UI; the effective window shrinks to the fragment count.
    const int window = std::max(1, std::min(cfg_.window_size,
                                            static_cast<int>(analyses.size())));
    result.windowSize = window;
    if (!analyses.empty()) {
        const int num_windows = static_cast<int>(analyses.size()) - window + 1;
        const auto windowMedian = [&result, window](int start) {
            std::vector<double> vals(result.fragmentScores.begin() + start,
                                     result.fragmentScores.begin() + start + window);
            std::sort(vals.begin(), vals.end());
            return (window % 2 == 1)
                ? vals[window / 2]
                : (vals[window / 2 - 1] + vals[window / 2]) / 2.0;
        };

        result.rollingScores.reserve(num_windows);
        double best = -1.0;
        for (int i = 0; i < num_windows; ++i) {
            const double med = windowMedian(i);
            result.rollingScores.push_back(med);
            if (med > best) {
                best = med;
                result.bestWindowIndex = i;
            }
        }
        result.score = clamp01(best);

        // Pattern stability on the best window (first argmax)
        int combined_count = 0;
        double mean_neg = 0.0, mean_pause = 0.0, mean_prosodic = 0.0, mean_affect = 0.0;
        for (int i = result.bestWindowIndex; i < result.bestWindowIndex + window; ++i) {
            const auto& fa = analyses[i];
            const bool emotional = fa.negativeActivation >= cfg_.component_high_threshold;
            const bool speech = fa.pauseTempoDeviation >= cfg_.component_high_threshold ||
                                fa.prosodicDeviation >= cfg_.component_high_threshold;
            if (emotional && speech) {
                ++combined_count;
            }
            mean_neg += fa.negativeActivation;
            mean_pause += fa.pauseTempoDeviation;
            mean_prosodic += fa.prosodicDeviation;
            mean_affect += (fa.positiveAffectLoss >= 0.0) ? fa.positiveAffectLoss : 0.0;
        }
        result.persistentPattern =
            combined_count >= cfg_.persistence_required;

        result.components[COMPONENT_NEGATIVE_ACTIVATION] = mean_neg / window;
        result.components[COMPONENT_PAUSE_TEMPO_DEVIATION] = mean_pause / window;
        result.components[COMPONENT_PROSODIC_DEVIATION] = mean_prosodic / window;
        result.components[COMPONENT_POSITIVE_AFFECT_LOSS] = mean_affect / window;

        // topFactors: dominant components first, then pattern evidence
        std::vector<std::pair<double, std::string>> by_value = {
            {result.components[COMPONENT_NEGATIVE_ACTIVATION], "NEGATIVE_ACTIVATION_HIGH"},
            {result.components[COMPONENT_PAUSE_TEMPO_DEVIATION], "PAUSE_TEMPO_DEVIATION"},
            {result.components[COMPONENT_PROSODIC_DEVIATION], "PROSODIC_DEVIATION"},
            {result.components[COMPONENT_POSITIVE_AFFECT_LOSS], "POSITIVE_AFFECT_LOSS_HIGH"}
        };
        std::sort(by_value.begin(), by_value.end(),
                  [](const auto& a, const auto& b) { return a.first > b.first; });
        for (const auto& [value, code] : by_value) {
            if (value >= cfg_.component_high_threshold) {
                result.topFactors.push_back(code);
            }
        }
        if (result.persistentPattern) {
            result.topFactors.push_back("PERSISTENT_PATTERN");
        }
        if (result.contextConfirmed) {
            result.topFactors.push_back("CONTEXT_CONFIRMED");
        }
    }

    // Audio-only legacy signal index (kept separately; `score` below becomes
    // the multimodal fraud probability).
    result.audioSignalScore = result.score;

    // Audio emotion mean over valid fragments (diagnostics + absolute excess).
    for (const auto& label : emotionai::scale::canonicalLabels()) {
        result.audioEmotionMean[label] = audio_prob_count > 0
            ? audio_prob_sum[label] / audio_prob_count : 0.0;
    }

    // Audio-only sufficiency gates (spec section 5), kept as `audioSufficient`
    // and as the fallback reason when no other modality is usable.
    if (result.audioQuality < cfg_.audio_quality_min - 1e-9) {
        result.insufficientReason = "low_audio_quality";
    } else if (result.fragmentCount < cfg_.min_valid_fragments) {
        result.insufficientReason =
            (analyses.empty() && result.totalFragmentCount > 0)
                ? "no_valid_fragments" : "too_few_fragments";
    } else if (confidence < cfg_.confidence_min - 1e-9) {
        result.insufficientReason = "low_confidence";
    }
    result.audioSufficient = result.insufficientReason.empty();

    // ---- Audio emotion + speech behavior risks ----
    const auto component = [&result](const char* key) {
        auto it = result.components.find(key);
        return it == result.components.end() ? 0.0 : it->second;
    };
    const double neg_activation = component(COMPONENT_NEGATIVE_ACTIVATION);
    const double pos_loss = component(COMPONENT_POSITIVE_AFFECT_LOSS);
    const double pause_tempo = component(COMPONENT_PAUSE_TEMPO_DEVIATION);
    const double prosodic = component(COMPONENT_PROSODIC_DEVIATION);

    const auto baseline_probs = extractCanonicalProbs(canonical_baseline);
    auto probOf = [](const std::unordered_map<std::string, double>& m,
                     const std::string& key) {
        auto it = m.find(key);
        return it == m.end() ? 0.0 : it->second;
    };
    const double base_neg = probOf(baseline_probs, "anger") +
                            probOf(baseline_probs, "fear") +
                            probOf(baseline_probs, "disgust");
    double mean_neg_audio = 0.0;
    if (audio_prob_count > 0) {
        mean_neg_audio = (audio_prob_sum["anger"] + audio_prob_sum["fear"] +
                          audio_prob_sum["disgust"]) / audio_prob_count;
    }
    const double abs_neg_excess = base_neg > 0.0
        ? clamp01((mean_neg_audio - base_neg) / 0.30)
        : (mean_neg_audio > 0.05 ? 1.0 : 0.0);
    result.audioEmotionRisk = analyses.empty()
        ? 0.0
        : clamp01(0.70 * neg_activation + 0.20 * pos_loss + 0.10 * abs_neg_excess);
    result.speechBehaviorRisk = analyses.empty()
        ? 0.0
        : clamp01(0.55 * pause_tempo + 0.45 * prosodic);

    // ---- Explicit context flags risk ----
    if (result.strongContextCount > 0) {
        result.contextRisk = 1.0;
    } else if (result.moderateContextCount >= std::max(1, cfg_.moderate_context_required)) {
        result.contextRisk = 0.8;
    } else if (result.moderateContextCount > 0) {
        result.contextRisk = 0.4;
    }

    // ---- Transcript + text emotion modality ----
    const TextModality text = analyzeTextModality(text_data, cfg_);
    result.transcriptAvailable = text.transcriptAvailable;
    result.transcriptChars = text.transcriptChars;
    result.textEmotionAvailable = text.emotionAvailable;
    result.textEmotionRisk = text.emotionRisk;
    result.scamCueRisk = text.scamCueRisk;
    result.scamCueCategories = text.scamCueCategories;
    result.textSufficient =
        text.transcriptAvailable && text.transcriptChars >= cfg_.min_transcript_chars;

    // ---- Noisy-OR multimodal evidence (missing modalities do not vote) ----
    // Each modality contributes up to its weight; a calm voice therefore does
    // not cancel explicit scam phrases in the transcript.
    const bool audio_active = !analyses.empty();
    const bool context_active = result.strongContextCount > 0 || result.moderateContextCount > 0;
    double no_hit_probability = 1.0;
    double weight_sum = 0.0;
    auto apply_modality = [&no_hit_probability, &weight_sum](double weight, double risk) {
        const double contribution = std::clamp(weight * risk, 0.0, 0.99);
        no_hit_probability *= (1.0 - contribution);
        weight_sum += weight;
    };
    if (audio_active) {
        apply_modality(cfg_.fraud_weight_audio_emotion, result.audioEmotionRisk);
        apply_modality(cfg_.fraud_weight_speech_behavior, result.speechBehaviorRisk);
    }
    if (text.emotionAvailable) {
        apply_modality(cfg_.fraud_weight_text_emotion, text.emotionRisk);
    }
    if (text.transcriptAvailable) {
        apply_modality(cfg_.fraud_weight_scam_cues, text.scamCueRisk);
    }
    if (context_active) {
        apply_modality(cfg_.fraud_weight_context_flags, result.contextRisk);
    }

    const double evidence = weight_sum > 0.0
        ? clamp01(1.0 - no_hit_probability) : 0.0;
    const double fraud_probability = sigmoid(
        cfg_.fraud_logistic_slope * (evidence - cfg_.fraud_logistic_midpoint));

    result.fraudEvidence = evidence;
    result.fraudDecisionThreshold = cfg_.fraud_decision_threshold;

    // A verdict needs at least one usable modality. Audio gates may fail on a
    // short/noisy clip while the transcript still carries enough signal (and
    // vice versa: explicit context flags can corroborate an audio-only call).
    const bool context_sufficient = result.contextConfirmed &&
        (result.strongContextCount > 0 || result.moderateContextCount > 0);
    const bool sufficient = result.audioSufficient || result.textSufficient ||
                            context_sufficient;
    if (!sufficient || weight_sum <= 0.0) {
        if (result.insufficientReason.empty()) {
            result.insufficientReason = "no_input_data";
        }
        result.status = ExternalInfluenceStatus::INSUFFICIENT_DATA;
        result.managerAction = managerActionForStatus(result.status);
        result.score = 0.0;
        result.fraudProbability = 0.0;
        result.fraudVerdict = "insufficient_data";
        result.isFraud = false;
        LOG_INFO("External influence: INSUFFICIENT_DATA ({}), evidence={:.2f}, "
                 "confidence={:.2f}, fragments={}/{}, transcript_chars={}",
                 result.insufficientReason, evidence, result.confidence,
                 result.fragmentCount, result.totalFragmentCount,
                 result.transcriptChars);
        return result;
    }

    // A usable transcript (or context corroboration) can lift a clip that
    // failed the audio-only quality/fragment gates.
    result.insufficientReason.clear();
    result.fraudProbability = fraud_probability;
    result.fraudVerdict = fraud_probability >= cfg_.fraud_decision_threshold
        ? "fraud" : "not_fraud";
    result.isFraud = result.fraudVerdict == "fraud";
    result.score = fraud_probability;

    // Severity ladder follows the fraud probability (0..1).
    const double score = result.score;
    if (score < cfg_.score_low_max) {
        result.status = ExternalInfluenceStatus::LOW;
    } else if (score < cfg_.score_elevated_max) {
        result.status = ExternalInfluenceStatus::ELEVATED_TENSION;
    } else if (score < cfg_.score_possible_max) {
        result.status = ExternalInfluenceStatus::POSSIBLE_EXTERNAL_PRESSURE;
    } else if (score < cfg_.score_probable_max) {
        result.status = ExternalInfluenceStatus::PROBABLE_EXTERNAL_INFLUENCE;
    } else {
        result.status = ExternalInfluenceStatus::HIGH_EXTERNAL_INFLUENCE_RISK;
    }
    result.managerAction = managerActionForStatus(result.status);

    // Reason codes for explainability / UI.
    auto addFactor = [&result](const std::string& code) {
        if (std::find(result.topFactors.begin(), result.topFactors.end(), code) ==
            result.topFactors.end()) {
            result.topFactors.push_back(code);
        }
    };
    auto addReason = [&result](const std::string& code) {
        if (std::find(result.fraudReasons.begin(), result.fraudReasons.end(), code) ==
            result.fraudReasons.end()) {
            result.fraudReasons.push_back(code);
        }
    };
    if (neg_activation >= cfg_.component_high_threshold) {
        addReason("AUDIO_NEGATIVE_EMOTION");
    }
    if (pause_tempo >= cfg_.component_high_threshold) {
        addReason("AUDIO_PAUSE_TEMPO_DEVIATION");
    }
    if (prosodic >= cfg_.component_high_threshold) {
        addReason("AUDIO_PROSODIC_DEVIATION");
    }
    if (result.persistentPattern) {
        addReason("AUDIO_PERSISTENT_PATTERN");
    }
    if (text.emotionAvailable && text.emotionRisk >= cfg_.component_high_threshold) {
        addReason("TEXT_NEGATIVE_EMOTION");
        addFactor("TEXT_NEGATIVE_EMOTION");
    }
    if (text.transcriptAvailable && text.scamCueRisk >= cfg_.component_high_threshold) {
        addReason("TEXT_SCAM_CUES");
        addFactor("SCAM_CUES_DETECTED");
    }
    for (const auto& cue : text.scamCueCategories) {
        addReason(cue);
    }
    if (result.contextConfirmed) {
        addReason("CONTEXT_CONFIRMED");
        addFactor("CONTEXT_CONFIRMED");
    }

    LOG_INFO("External influence result: fraud={} (p={:.2f}, evidence={:.2f}), "
             "status={}, audio_emotion={:.2f}, speech_behavior={:.2f}, "
             "text_emotion={:.2f}, scam_cues={:.2f}, context={:.2f}, "
             "fragments={}/{}, transcript_chars={}, cues={}",
             result.fraudVerdict, result.fraudProbability, result.fraudEvidence,
             statusToString(result.status), result.audioEmotionRisk,
             result.speechBehaviorRisk, result.textEmotionRisk,
             result.scamCueRisk, result.contextRisk,
             result.fragmentCount, result.totalFragmentCount,
             result.transcriptChars, result.scamCueCategories.size());

    return result;
}

} // namespace audio
