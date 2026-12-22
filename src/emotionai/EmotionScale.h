#pragma once

#include <string>
#include <vector>
#include <nlohmann/json.hpp>

// Unified emotion scale shared by the text-emotion model and the
// audio/video transcript analysis stage.
//
// The upstream models disagree slightly:
//   - WavLM audio + RuBERT CEDR-M7 text: anger, disgust, enthusiasm, fear,
//     happiness, neutral, sadness
//   - EmotiEffLib image (8-class): anger, contempt, disgust, fear, happiness,
//     neutral, sadness, surprise (+ valence/arousal regression heads)
//
// The unified scale is the union of those label sets. Every modality emits
// all canonical keys (missing classes are zero), so consumers see one schema.
// Keep in sync with training/export_text_emotion.py CANONICAL_LABELS.
namespace emotionai
{
    namespace scale
    {
        const std::vector<std::string>& canonicalLabels();
        std::string canonicalize(const std::string& label);

        // Convert a probability map (numbers or numeric strings, any known
        // label spellings) into the canonical 9-label map with formatted
        // string probabilities. Missing labels are "0.0000".
        nlohmann::json toCanonical(const nlohmann::json& raw_probs);

        // Build main_prediction {label, probability} from a canonical map,
        // skipping zero-probability slots. Falls back to neutral.
        nlohmann::json mainPrediction(const nlohmann::json& canonical_probs);
    }
}
