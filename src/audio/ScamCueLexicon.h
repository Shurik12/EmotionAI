#pragma once

#include <string>
#include <vector>

namespace audio {

// Result of scanning a Russian call transcript for social-engineering /
// scam-pressure cues. Cues are grouped into semantic categories so repeated
// mentions of the same idea count once.
struct ScamCueResult {
    double score = 0.0;                       // 0..1 saturating risk
    double raw_weight = 0.0;                  // sum of matched category weights
    std::vector<std::string> categories;      // matched category codes
};

// Normalize + tokenize Russian text and detect known scam cue patterns.
// `saturation` controls how quickly multiple categories saturate the score:
// score = 1 - exp(-raw_weight / saturation).
ScamCueResult detectScamCues(const std::string& transcript,
                             double saturation = 1.5);

} // namespace audio
