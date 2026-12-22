#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include <emotionai/Transcriber.h>

TEST(Transcriber, ReportsMissingModelWithoutCrashing)
{
    Transcriber transcriber;
    std::string error;
    EXPECT_FALSE(transcriber.load("models/does-not-exist-whisper.bin", "ru", 1, 60, &error));
    EXPECT_FALSE(transcriber.isLoaded());
    EXPECT_FALSE(error.empty());

    const auto transcript = transcriber.transcribePcm(std::vector<float>(16000, 0.0f));
    EXPECT_FALSE(transcript.ok);
}

TEST(Transcriber, RejectsEmptyPcm)
{
    Transcriber transcriber;
    const auto transcript = transcriber.transcribePcm({});
    EXPECT_FALSE(transcript.ok);
}

#include <cstdlib>
#include <filesystem>
#include <emotionai/Audio.h>

TEST(TranscriberSmoke, TranscribesSpeechSample)
{
    const char* model = std::getenv("EMOTIONAI_WHISPER_MODEL");
    const std::string sample = "contrib/whisper.cpp/samples/jfk.wav";
    if (!model || !std::filesystem::is_regular_file(sample))
        GTEST_SKIP() << "set EMOTIONAI_WHISPER_MODEL and provide samples/jfk.wav";

    Transcriber transcriber;
    std::string error;
    ASSERT_TRUE(transcriber.load(model, "en", 8, 60, &error)) << error;

    Audio audio(sample);
    ASSERT_TRUE(audio.is_loaded());
    auto pcm = audio.pcm_16k_mono();
    auto transcript = transcriber.transcribePcm(pcm);
    ASSERT_TRUE(transcript.ok) << transcript.error;
    std::cout << "TRANSCRIPT: " << transcript.text << std::endl;
    EXPECT_FALSE(transcript.text.empty());
}
