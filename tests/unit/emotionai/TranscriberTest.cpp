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

TEST(TranscriberSmoke, DeadlineStopsLongTranscription)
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

    Transcriber::TranscribeOptions options;
    options.timeout_seconds = 0.25;
    const auto started = std::chrono::steady_clock::now();
    auto transcript = transcriber.transcribePcm(audio.pcm_16k_mono(), options);
    const double elapsed_s = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - started).count();

    EXPECT_TRUE(transcript.timed_out);
    // The deadline is checked at whisper/ggml granularity, so it may overshoot
    // by one encoder window; it still must not run the whole transcription.
    EXPECT_LT(elapsed_s, 30.0);
    // Either nothing completed before the deadline (error set) or a partial
    // transcript was returned.
    EXPECT_TRUE(transcript.ok || !transcript.error.empty());
}
