#include <gtest/gtest.h>

#include <emotionai/EmotionScale.h>

using nlohmann::json;

TEST(EmotionScale, HasNineCanonicalLabels) {
    const auto& labels = emotionai::scale::canonicalLabels();
    ASSERT_EQ(labels.size(), 9u);
    EXPECT_EQ(labels.front(), "anger");
    EXPECT_EQ(labels.back(), "surprise");
}

TEST(EmotionScale, ToCanonicalMapsAliasesAndFillsMissingLabels) {
    const json raw = {
        {"joy", "0.70"},
        {"sadness", 0.20},
        {"enthusiasm", 0.10},
        {"valence", 0.5}, // regression head must be ignored
    };
    const json canonical = emotionai::scale::toCanonical(raw);

    EXPECT_EQ(canonical.size(), 9u);
    EXPECT_EQ(canonical["happiness"], "0.7000");
    EXPECT_EQ(canonical["sadness"], "0.2000");
    EXPECT_EQ(canonical["enthusiasm"], "0.1000");
    EXPECT_EQ(canonical["anger"], "0.0000");
    EXPECT_EQ(canonical["surprise"], "0.0000");
    EXPECT_FALSE(canonical.contains("valence"));
}

TEST(EmotionScale, ToCanonicalMergesDuplicateAliases) {
    const json raw = {{"happiness", 0.4}, {"joy", "0.3"}};
    const json canonical = emotionai::scale::toCanonical(raw);
    EXPECT_EQ(canonical["happiness"], "0.7000");
}

TEST(EmotionScale, MainPredictionPicksHighestAndFallsBackToNeutral) {
    json probs = {{"anger", "0.1000"}, {"sadness", "0.8000"}, {"neutral", "0.1000"}};
    const json main = emotionai::scale::mainPrediction(probs);
    EXPECT_EQ(main["label"], "sadness");
    EXPECT_NEAR(main["probability"].get<double>(), 0.8, 1e-9);

    json zeros = {{"anger", "0.0000"}, {"neutral", "0.0000"}};
    const json fallback = emotionai::scale::mainPrediction(zeros);
    EXPECT_EQ(fallback["label"], "neutral");
    EXPECT_DOUBLE_EQ(fallback["probability"].get<double>(), 0.0);
}
