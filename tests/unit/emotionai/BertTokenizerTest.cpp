#include <gtest/gtest.h>

#include <filesystem>
#include <vector>

#include <emotionai/BertTokenizer.h>

namespace fs = std::filesystem;

namespace
{
    const std::string kVOCAB = "models/text_emotion_vocab.txt";

    bool loadTokenizer(BertWordPieceTokenizer& tokenizer)
    {
        if (!fs::is_regular_file(kVOCAB))
            return false;
        return tokenizer.load(kVOCAB);
    }
}

TEST(BertTokenizer, MatchesHuggingFaceIdsForRussianText)
{
    BertWordPieceTokenizer tokenizer;
    if (!loadTokenizer(tokenizer))
        GTEST_SKIP() << "text_emotion_vocab.txt not present (run make text_models)";

    // Expected IDs generated with transformers AutoTokenizer for
    // Aniemore/rubert-base-emotion-russian-cedr-m7.
    const std::vector<int64_t> expected = {
        101, 9257, 34087, 845, 12245, 128, 10235, 18900, 7777, 102};
    const auto enc = tokenizer.encode("Не хочу в школу, всё надоело", 64);
    EXPECT_EQ(enc.input_ids, expected);
    EXPECT_EQ(enc.attention_mask.size(), expected.size());
    EXPECT_EQ(enc.token_type_ids.size(), expected.size());
}

TEST(BertTokenizer, SplitsUnicodePunctuationAndUnknownEmoji)
{
    BertWordPieceTokenizer tokenizer;
    if (!loadTokenizer(tokenizer))
        GTEST_SKIP() << "text_emotion_vocab.txt not present (run make text_models)";

    const std::vector<int64_t> expected = {
        101, 77527, 901, 3998, 15873, 304, 85051, 326, 132, 132, 132,
        851, 21526, 53583, 100, 102};
    const auto enc = tokenizer.encode("Привет — это тест «цитата»... и эмодзи 🙂", 64);
    EXPECT_EQ(enc.input_ids, expected);
}

TEST(BertTokenizer, EmptyTextAndTruncation)
{
    BertWordPieceTokenizer tokenizer;
    if (!loadTokenizer(tokenizer))
        GTEST_SKIP() << "text_emotion_vocab.txt not present (run make text_models)";

    const auto empty = tokenizer.encode("", 64);
    EXPECT_EQ(empty.input_ids, (std::vector<int64_t>{101, 102}));

    const auto truncated = tokenizer.encode("Не хочу в школу, всё надоело", 6);
    ASSERT_EQ(truncated.input_ids.size(), 6u);
    EXPECT_EQ(truncated.input_ids.front(), 101);
    EXPECT_EQ(truncated.input_ids.back(), 102);
}
