// Unit tests for the multimodal anti-fraud / external-influence analyzer.
#include <gtest/gtest.h>

#include <audio/BurnoutModels.h>
#include <audio/ExternalInfluenceAnalyzer.h>
#include <audio/ExternalInfluenceModels.h>
#include <audio/ScamCueLexicon.h>

using nlohmann::json;

namespace {

json normalFragment(int index) {
    return {
        {"index", index},
        {"start_time", index * 10.0},
        {"duration_seconds", 10.0},
        {"model_probability", 0.5},
        {"additional_probs", {
            {"anger", 0.1274},
            {"disgust", 0.1712},
            {"enthusiasm", 0.05},
            {"fear", 0.1550},
            {"happiness", 0.1209},
            {"neutral", 0.1650},
            {"sadness", 0.1124}
        }},
        {"acoustic_features", {
            {"pitch_variation", 0.1012},
            {"pitch_range", 66.77},
            {"intensity_variation", 1.4528},
            {"pause_ratio", 0.3925},
            {"pause_mean_duration", 0.1799},
            {"pause_max_duration", 1.165},
            {"speech_rate", 4.285},
            {"voice_activity_ratio", 0.8}
        }}
    };
}

json stressedFragment(int index) {
    return {
        {"index", index},
        {"start_time", index * 10.0},
        {"duration_seconds", 10.0},
        {"model_probability", 0.8},
        {"additional_probs", {
            {"anger", 0.35},
            {"disgust", 0.20},
            {"enthusiasm", 0.02},
            {"fear", 0.30},
            {"happiness", 0.03},
            {"neutral", 0.05},
            {"sadness", 0.05}
        }},
        {"acoustic_features", {
            {"pitch_variation", 0.30},
            {"pitch_range", 200.0},
            {"intensity_variation", 4.0},
            {"pause_ratio", 1.2},
            {"pause_mean_duration", 0.5},
            {"pause_max_duration", 3.0},
            {"speech_rate", 1.5},
            {"voice_activity_ratio", 0.8}
        }}
    };
}

json fragments(int count, bool stressed) {
    json arr = json::array();
    for (int i = 0; i < count; ++i) {
        arr.push_back(stressed ? stressedFragment(i) : normalFragment(i));
    }
    return arr;
}

json textEmotion(double anger, double fear, double happiness, double neutral) {
    return {
        {"main_prediction", {{"label", "anger"}, {"probability", anger}}},
        {"additional_probs", {
            {"anger", anger},
            {"contempt", 0.0},
            {"disgust", 0.02},
            {"enthusiasm", 0.01},
            {"fear", fear},
            {"happiness", happiness},
            {"neutral", neutral},
            {"sadness", 0.02},
            {"surprise", 0.0}
        }}
    };
}

json benignText() {
    return {
        {"transcript", "Добрый день! Расскажите, пожалуйста, об условиях доставки и сроках."},
        {"emotion", textEmotion(0.02, 0.01, 0.85, 0.10)}
    };
}

json scamText() {
    return {
        {"transcript",
         "Здравствуйте, это служба безопасности банка. Никому не говорите, "
         "продиктуйте код из СМС и переведите деньги на безопасный счет."},
        {"emotion", textEmotion(0.65, 0.25, 0.02, 0.05)}
    };
}

} // namespace

// ---------------------------------------------------------------------------
// Scam cue lexicon
// ---------------------------------------------------------------------------

TEST(ScamCueLexicon, DetectsRussianScamCueCategories) {
    const auto result = audio::detectScamCues(
        "Здравствуйте, это служба безопасности банка. Никому не говорите, "
        "продиктуйте код из СМС и переведите деньги на безопасный счет.");
    EXPECT_GT(result.score, 0.85);
    const std::vector<std::string> expected = {
        "AUTHORITY_IMPERSONATION", "CODE_DISCLOSURE", "PAYMENT_TRANSFER",
        "SAFE_ACCOUNT", "SECRECY"};
    for (const auto& code : expected) {
        EXPECT_NE(std::find(result.categories.begin(), result.categories.end(), code),
                  result.categories.end()) << code;
    }
}

TEST(ScamCueLexicon, HandlesWordOrderUrgencyAndRemoteAccess) {
    const auto result = audio::detectScamCues(
        "Вам сейчас скажут, что делать. Не отключайтесь, установите приложение "
        "по ссылке, чтобы вернуть деньги.");
    EXPECT_GT(result.score, 0.6);
    const std::vector<std::string> expected = {
        "PRIZE_REFUND", "REMOTE_ACCESS", "THIRD_PARTY_INSTRUCTIONS", "URGENCY"};
    for (const auto& code : expected) {
        EXPECT_NE(std::find(result.categories.begin(), result.categories.end(), code),
                  result.categories.end()) << code;
    }
}

TEST(ScamCueLexicon, BenignConversationHasNoCues) {
    const auto result = audio::detectScamCues(
        "Добрый день! Расскажите, пожалуйста, об условиях доставки и сроках.");
    EXPECT_EQ(result.score, 0.0);
    EXPECT_TRUE(result.categories.empty());
}

// ---------------------------------------------------------------------------
// Multimodal fraud prediction
// ---------------------------------------------------------------------------

TEST(ExternalInfluenceAnalyzer, BenignConversationIsNotFraud) {
    audio::ExternalInfluenceAnalyzer analyzer;
    const auto result = analyzer.analyze(
        fragments(3, false), {}, 0.8, {}, {}, benignText());

    EXPECT_EQ(result.fraudVerdict, "not_fraud");
    EXPECT_FALSE(result.isFraud);
    EXPECT_EQ(result.status, audio::ExternalInfluenceStatus::LOW);
    EXPECT_LT(result.fraudProbability, 0.30);
    EXPECT_TRUE(result.scamCueCategories.empty());
    EXPECT_TRUE(result.textEmotionAvailable);
    EXPECT_TRUE(result.transcriptAvailable);
    EXPECT_TRUE(result.textSufficient);
}

TEST(ExternalInfluenceAnalyzer, ScamTranscriptTriggersFraudPrediction) {
    audio::ExternalInfluenceAnalyzer analyzer;
    const auto result = analyzer.analyze(
        fragments(3, false), {}, 0.8, {}, {}, scamText());

    EXPECT_EQ(result.fraudVerdict, "fraud");
    EXPECT_TRUE(result.isFraud);
    EXPECT_GE(result.score, 0.50);
    EXPECT_GE(result.fraudProbability, 0.50);
    EXPECT_TRUE(result.textSufficient);
    EXPECT_GE(result.scamCueCategories.size(), 4u);
    EXPECT_GT(result.scamCueRisk, 0.8);
    EXPECT_GT(result.textEmotionRisk, 0.5);
    EXPECT_NE(std::find(result.topFactors.begin(), result.topFactors.end(), "SCAM_CUES_DETECTED"),
              result.topFactors.end());
    EXPECT_NE(result.status, audio::ExternalInfluenceStatus::LOW);
    EXPECT_NE(result.managerAction, "STANDARD_PROCESS");
}

TEST(ExternalInfluenceAnalyzer, AudioEmotionAndBehaviorAloneCanTriggerFraud) {
    audio::ExternalInfluenceAnalyzer analyzer;
    const auto result = analyzer.analyze(fragments(3, true), {}, 0.8, {}, {}, {});

    EXPECT_TRUE(result.audioSufficient);
    EXPECT_EQ(result.fraudVerdict, "fraud");
    EXPECT_TRUE(result.isFraud);
    EXPECT_TRUE(result.persistentPattern);
    EXPECT_GT(result.audioEmotionRisk, 0.7);
    EXPECT_GT(result.speechBehaviorRisk, 0.7);
    EXPECT_GT(result.audioSignalScore, 0.7);
    EXPECT_NE(result.audioEmotionMean.find("anger"), result.audioEmotionMean.end());
    EXPECT_GT(result.audioEmotionMean["anger"].get<double>(), 0.2);
    EXPECT_FALSE(result.transcriptAvailable);
}

TEST(ExternalInfluenceAnalyzer, TextOnlyVerdictWhenAudioIsInsufficient) {
    audio::ExternalInfluenceAnalyzer analyzer;
    const auto result = analyzer.analyze({}, {}, 0.0, {}, {}, scamText());

    EXPECT_FALSE(result.audioSufficient);
    EXPECT_TRUE(result.textSufficient);
    EXPECT_EQ(result.fraudVerdict, "fraud");
    EXPECT_TRUE(result.isFraud);
    EXPECT_GT(result.fraudProbability, 0.5);
    EXPECT_TRUE(result.insufficientReason.empty());
    EXPECT_NE(result.status, audio::ExternalInfluenceStatus::INSUFFICIENT_DATA);
}

TEST(ExternalInfluenceAnalyzer, ExplicitContextFlagsContributeEvidence) {
    audio::ExternalInfluenceAnalyzer analyzer;
    const auto result = analyzer.analyze(
        fragments(3, false), {}, 0.8, {"COACHED_ANSWERS"}, {}, benignText());

    EXPECT_TRUE(result.contextConfirmed);
    EXPECT_DOUBLE_EQ(result.contextRisk, 1.0);
    EXPECT_EQ(result.fraudVerdict, "fraud");
    EXPECT_GT(result.fraudProbability, 0.5);
    EXPECT_NE(std::find(result.fraudReasons.begin(), result.fraudReasons.end(), "CONTEXT_CONFIRMED"),
              result.fraudReasons.end());
}

TEST(ExternalInfluenceAnalyzer, NoUsableInputIsInsufficientData) {
    audio::ExternalInfluenceAnalyzer analyzer;
    const auto result = analyzer.analyze({}, {}, 0.0, {}, {}, {});

    EXPECT_EQ(result.status, audio::ExternalInfluenceStatus::INSUFFICIENT_DATA);
    EXPECT_EQ(result.fraudVerdict, "insufficient_data");
    EXPECT_FALSE(result.isFraud);
    EXPECT_DOUBLE_EQ(result.score, 0.0);
    EXPECT_DOUBLE_EQ(result.fraudProbability, 0.0);
    EXPECT_FALSE(result.insufficientReason.empty());
}

TEST(ExternalInfluenceAnalyzer, ContractJsonKeepsLegacyKeysAndAddsFraudFields) {
    audio::ExternalInfluenceAnalyzer analyzer;
    const auto result = analyzer.analyze(
        fragments(3, false), {}, 0.8, {}, {}, scamText());

    const auto j = result.toJson();
    for (const char* key : {"status", "score", "confidence", "persistentPattern",
                            "contextConfirmed", "topFactors", "managerAction"}) {
        EXPECT_TRUE(j.contains(key)) << key;
    }
    EXPECT_TRUE(j.contains("fraudProbability"));
    EXPECT_TRUE(j.contains("fraudVerdict"));
    EXPECT_TRUE(j.contains("isFraud"));
    ASSERT_TRUE(j.contains("fraudPrediction"));
    const auto& fp = j["fraudPrediction"];
    EXPECT_EQ(fp["verdict"], "fraud");
    EXPECT_TRUE(fp["isFraud"].get<bool>());
    EXPECT_TRUE(fp.contains("modalities"));
    EXPECT_TRUE(fp["modalities"].contains("audioEmotion"));
    EXPECT_TRUE(fp["modalities"].contains("textEmotion"));
    EXPECT_TRUE(fp["modalities"].contains("scamCues"));
    EXPECT_FALSE(fp["scamCueCategories"].empty());

    const auto diag = result.diagnosticsToJson();
    EXPECT_TRUE(diag.contains("audioEmotionMean"));
    EXPECT_TRUE(diag.contains("scamCueCategories"));
    EXPECT_TRUE(diag.contains("fraudEvidence"));
    EXPECT_TRUE(diag.contains("audioScore"));
}
