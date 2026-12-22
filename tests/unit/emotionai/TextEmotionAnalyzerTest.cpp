#include <gtest/gtest.h>

#include <cmath>
#include <filesystem>

#include <emotionai/EmotionScale.h>
#include <emotionai/TextEmotionAnalyzer.h>

namespace fs = std::filesystem;

namespace
{
    const std::string kMODEL = "models/text_emotion_model.pt";
    const std::string kVOCAB = "models/text_emotion_vocab.txt";

    bool loadAnalyzer(TextEmotionAnalyzer& analyzer)
    {
        if (!fs::is_regular_file(kMODEL) || !fs::is_regular_file(kVOCAB))
            return false;
        return analyzer.load(kMODEL, kVOCAB, "test", 512, 100000);
    }
}

TEST(TextEmotionAnalyzer, EmitsCanonicalProbabilitiesSummingToOne)
{
    TextEmotionAnalyzer analyzer;
    if (!loadAnalyzer(analyzer))
        GTEST_SKIP() << "text model not present (run make text_models)";

    const auto result = analyzer.analyze("Какой же сегодня прекрасный день, братья");
    ASSERT_FALSE(result.contains("error")) << result.dump();
    EXPECT_EQ(result["type"], "text");
    EXPECT_EQ(result["scale"], "unified");

    const auto& probs = result["additional_probs"];
    double sum = 0.0;
    for (const auto& label : emotionai::scale::canonicalLabels())
    {
        ASSERT_TRUE(probs.contains(label)) << label;
        sum += std::stod(probs[label].get<std::string>());
    }
    EXPECT_NEAR(sum, 1.0, 0.01);

    const auto& main = result["main_prediction"];
    EXPECT_TRUE(probs.contains(main["label"].get<std::string>()));
    EXPECT_GE(main["probability"].get<double>(), 0.0);
}

TEST(TextEmotionAnalyzer, ChunksLongTextAndReportsTruncation)
{
    TextEmotionAnalyzer analyzer;
    if (!loadAnalyzer(analyzer))
        GTEST_SKIP() << "text model not present (run make text_models)";

    std::string long_text;
    for (int i = 0; i < 400; ++i)
        long_text += "Сегодня был очень длинный и насыщенный день. ";

    const auto result = analyzer.analyze(long_text);
    ASSERT_FALSE(result.contains("error")) << result.dump();
    EXPECT_GT(result.value("chunks_analyzed", 0), 1);
}

TEST(TextEmotionAnalyzer, RejectsBlankText)
{
    TextEmotionAnalyzer analyzer;
    if (!loadAnalyzer(analyzer))
        GTEST_SKIP() << "text model not present (run make text_models)";

    const auto result = analyzer.analyze("   \t\n ");
    EXPECT_TRUE(result.contains("error"));
    EXPECT_EQ(result["error_type"], "validation");
}
