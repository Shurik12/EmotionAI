#include "Config.h"
#include <spdlog/spdlog.h>
#include <fmt/format.h>
#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <iostream>

namespace fs = std::filesystem;
Config::Config()
{
    // All initialization is done in ConfigData struct with default values
}

Config &Config::instance()
{
    static Config instance;
    return instance;
}

bool Config::loadFromFile(const std::string &config_path)
{
    std::lock_guard<std::mutex> lock(config_mutex_);

    try
    {
        config_file_path_ = config_path;

        if (!fs::exists(config_path))
        {
            spdlog::warn("Configuration file not found: {}", config_path);
            loaded_.store(false);
            return false;
        }

        YAML::Node root = YAML::LoadFile(config_path);
        ConfigData new_data;

        if (root["server"])
        {
            const auto &server = root["server"];
            new_data.server.host = server["host"].as<std::string>(new_data.server.host);
            new_data.server.port = server["port"].as<int>(new_data.server.port);
        }

        if (root["paths"])
        {
            const auto &paths = root["paths"];
            // Configs (template, test, docker) use `paths.upload`; older
            // files used `paths.uploads`. Accept both, prefer `upload`.
            new_data.paths.uploads = paths["upload"].as<std::string>(
                paths["uploads"].as<std::string>(new_data.paths.uploads));
            new_data.paths.results = paths["results"].as<std::string>(new_data.paths.results);
            new_data.paths.logs = paths["logs"].as<std::string>(new_data.paths.logs);
            new_data.paths.frontend = paths["frontend"].as<std::string>(new_data.paths.frontend);
        }

        if (root["app"])
        {
            const auto &app = root["app"];
            new_data.app.max_content_length = app["max_content_length"].as<int>(new_data.app.max_content_length);
            new_data.app.upload_chunk_size = app["upload_chunk_size"].as<int>(new_data.app.upload_chunk_size);
            new_data.app.task_expiration = app["task_expiration"].as<int>(new_data.app.task_expiration);
            new_data.app.application_expiration = app["application_expiration"].as<int>(new_data.app.application_expiration);

            if (app["allowed_extensions"])
            {
                new_data.app.allowed_extensions = app["allowed_extensions"].as<std::vector<std::string>>();
            }
            if (app["emotion_categories"])
            {
                new_data.app.emotion_categories = app["emotion_categories"].as<std::vector<std::string>>();
            }
        }

        if (root["logging"])
        {
            const auto &logging = root["logging"];
            new_data.logging.level = logging["level"].as<std::string>(new_data.logging.level);
            new_data.logging.max_file_size = logging["max_file_size"].as<int>(new_data.logging.max_file_size);
            new_data.logging.max_files = logging["max_files"].as<int>(new_data.logging.max_files);
            new_data.logging.console_enabled = logging["console_enabled"].as<bool>(new_data.logging.console_enabled);
            new_data.logging.file_enabled = logging["file_enabled"].as<bool>(new_data.logging.file_enabled);
            new_data.logging.pattern = logging["pattern"].as<std::string>(new_data.logging.pattern);
            new_data.logging.file_pattern = logging["file_pattern"].as<std::string>(new_data.logging.file_pattern);
            new_data.logging.flush_on_level = logging["flush_on_level"].as<std::string>(new_data.logging.flush_on_level);
        }

        if (root["redis"])
        {
            const auto &redis = root["redis"];
            new_data.redis.host = redis["host"].as<std::string>(new_data.redis.host);
            new_data.redis.port = redis["port"].as<int>(new_data.redis.port);
            new_data.redis.db = redis["db"].as<int>(new_data.redis.db);
            new_data.redis.password = redis["password"].as<std::string>(new_data.redis.password);
        }

        if (root["dragonfly"])
        {
            const auto &dragonfly = root["dragonfly"];
            new_data.dragonfly.host = dragonfly["host"].as<std::string>(new_data.dragonfly.host);
            new_data.dragonfly.port = dragonfly["port"].as<int>(new_data.dragonfly.port);
            new_data.dragonfly.db = dragonfly["db"].as<int>(new_data.dragonfly.db);
            new_data.dragonfly.password = dragonfly["password"].as<std::string>(new_data.dragonfly.password);
        }

        if (root["mtcnn"])
        {
            const auto &mtcnn = root["mtcnn"];
            new_data.mtcnn.keep_all = mtcnn["keep_all"].as<bool>(new_data.mtcnn.keep_all);
            new_data.mtcnn.post_process = mtcnn["post_process"].as<bool>(new_data.mtcnn.post_process);
            new_data.mtcnn.min_face_size = mtcnn["min_face_size"].as<int>(new_data.mtcnn.min_face_size);
            new_data.mtcnn.device = mtcnn["device"].as<std::string>(new_data.mtcnn.device);
        }

        if (root["model"])
        {
            const auto &model = root["model"];
            new_data.model.backend = model["backend"].as<std::string>(new_data.model.backend);
            new_data.model.emotion_model_path = model["emotion_model_path"].as<std::string>(new_data.model.emotion_model_path);
            new_data.model.audio_model_path = model["audio_model_path"].as<std::string>(new_data.model.audio_model_path);
            new_data.model.face_detection_models_path = model["face_detection_models_path"].as<std::string>(new_data.model.face_detection_models_path);
        }

        if (root["text"])
        {
            const auto &text = root["text"];
            auto &cfg = new_data.text;
            cfg.enabled = text["enabled"].as<bool>(cfg.enabled);
            cfg.model_path = text["model_path"].as<std::string>(cfg.model_path);
            cfg.tokenizer_path = text["tokenizer_path"].as<std::string>(cfg.tokenizer_path);
            cfg.model_name = text["model_name"].as<std::string>(cfg.model_name);
            cfg.max_input_chars = text["max_input_chars"].as<int>(cfg.max_input_chars);
            cfg.max_seq_length = text["max_seq_length"].as<int>(cfg.max_seq_length);
            cfg.media_analysis = text["media_analysis"].as<bool>(cfg.media_analysis);
        }

        if (root["stt"])
        {
            const auto &stt = root["stt"];
            auto &cfg = new_data.stt;
            cfg.enabled = stt["enabled"].as<bool>(cfg.enabled);
            cfg.model_path = stt["model_path"].as<std::string>(cfg.model_path);
            cfg.language = stt["language"].as<std::string>(cfg.language);
            cfg.threads = stt["threads"].as<int>(cfg.threads);
            cfg.max_duration_seconds = stt["max_duration_seconds"].as<int>(cfg.max_duration_seconds);
            cfg.timeout_seconds = stt["timeout_seconds"].as<double>(cfg.timeout_seconds);
        }

        if (root["cluster"])
        {
            const auto &cluster = root["cluster"];
            new_data.cluster.enabled = cluster["enabled"].as<bool>(new_data.cluster.enabled);
            new_data.cluster.name = cluster["name"].as<std::string>(new_data.cluster.name);
            new_data.cluster.instance_id = cluster["instance_id"].as<std::string>(new_data.cluster.instance_id);
            new_data.cluster.heartbeat_interval = cluster["heartbeat_interval"].as<int>(new_data.cluster.heartbeat_interval);
            new_data.cluster.instance_timeout = cluster["instance_timeout"].as<int>(new_data.cluster.instance_timeout);
            new_data.cluster.leader_election_interval = cluster["leader_election_interval"].as<int>(new_data.cluster.leader_election_interval);
            new_data.cluster.auto_cleanup = cluster["auto_cleanup"].as<bool>(new_data.cluster.auto_cleanup);
        }

        if (root["task_management"])
        {
            const auto &task_management = root["task_management"];
            new_data.task_management.cache_ttl = task_management["cache_ttl"].as<int>(new_data.task_management.cache_ttl);
            new_data.task_management.max_cache_size = task_management["max_cache_size"].as<int>(new_data.task_management.max_cache_size);
            new_data.task_management.batch_size = task_management["batch_size"].as<int>(new_data.task_management.batch_size);
            new_data.task_management.batch_timeout_ms = task_management["batch_timeout_ms"].as<int>(new_data.task_management.batch_timeout_ms);
        }

        if (root["storage"])
        {
            const auto &storage = root["storage"];
            new_data.storage.type = storage["type"].as<std::string>(new_data.storage.type);
            new_data.storage.base_path = storage["base_path"].as<std::string>(new_data.storage.base_path);
            new_data.storage.s3_endpoint = storage["s3_endpoint"].as<std::string>(new_data.storage.s3_endpoint);
            new_data.storage.s3_access_key = storage["s3_access_key"].as<std::string>(new_data.storage.s3_access_key);
            new_data.storage.s3_secret_key = storage["s3_secret_key"].as<std::string>(new_data.storage.s3_secret_key);
            new_data.storage.s3_bucket = storage["s3_bucket"].as<std::string>(new_data.storage.s3_bucket);
            new_data.storage.s3_region = storage["s3_region"].as<std::string>(new_data.storage.s3_region);
            new_data.storage.s3_use_ssl = storage["s3_use_ssl"].as<bool>(new_data.storage.s3_use_ssl);
        }

        if (root["ai"])
        {
            const auto &ai = root["ai"];

            // `ai.mode` is the single tri-state switch: "ai", "local" or
            // "false" (YAML `false` arrives here as the scalar "false").
            auto parse_mode = [](const YAML::Node &node, AIConfig::Mode &out)
            {
                if (!node || !node.IsScalar())
                    return false;
                std::string value = node.Scalar();
                std::transform(value.begin(), value.end(), value.begin(),
                               [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
                if (value == "ai" || value == "true" || value == "on" || value == "yes")
                {
                    out = AIConfig::Mode::Ai;
                    return true;
                }
                if (value == "local")
                {
                    out = AIConfig::Mode::Local;
                    return true;
                }
                if (value == "false" || value == "off" || value == "no" ||
                    value == "none" || value == "0")
                {
                    out = AIConfig::Mode::Off;
                    return true;
                }
                return false;
            };

            AIConfig::Mode mode = AIConfig::Mode::Off;
            if (ai["mode"])
            {
                if (!parse_mode(ai["mode"], mode))
                    spdlog::warn("Unknown ai.mode value, AI and local interpretation disabled");
            }
            else if (ai["enabled"] || ai["depression_mode"])
            {
                // Backwards compatibility with the old
                // `enabled` + `depression_mode` pair. Local historically
                // worked even when `enabled` was false, so it wins.
                AIConfig::Mode parsed = AIConfig::Mode::Off;
                const bool legacy_local =
                    ai["depression_mode"] && parse_mode(ai["depression_mode"], parsed) &&
                    parsed == AIConfig::Mode::Local;
                if (legacy_local)
                    mode = AIConfig::Mode::Local;
                else if (ai["enabled"] && !parse_mode(ai["enabled"], mode) && ai["depression_mode"])
                    parse_mode(ai["depression_mode"], mode);
                spdlog::warn("ai.enabled/depression_mode are deprecated; use ai.mode: ai|local|false");
            }
            new_data.ai.mode = mode;

            new_data.ai.base_url = ai["base_url"].as<std::string>(new_data.ai.base_url);
            new_data.ai.model = ai["model"].as<std::string>(new_data.ai.model);
            new_data.ai.api_key = ai["api_key"].as<std::string>(new_data.ai.api_key);
            new_data.ai.verify_ssl = ai["verify_ssl"].as<bool>(new_data.ai.verify_ssl);
            new_data.ai.timeout_seconds = ai["timeout_seconds"].as<long>(new_data.ai.timeout_seconds);
            new_data.ai.connect_timeout_seconds = ai["connect_timeout_seconds"].as<long>(new_data.ai.connect_timeout_seconds);
            new_data.ai.media_timeout_seconds = ai["media_timeout_seconds"].as<long>(new_data.ai.media_timeout_seconds);
        }

        if (root["external_influence"])
        {
            const auto &ei = root["external_influence"];
            auto &cfg = new_data.external_influence;

            cfg.fragment_seconds = ei["fragment_seconds"].as<double>(cfg.fragment_seconds);
            cfg.max_fragments = ei["max_fragments"].as<int>(cfg.max_fragments);
            cfg.min_tail_ratio = ei["min_tail_ratio"].as<double>(cfg.min_tail_ratio);

            cfg.min_valid_fragments = ei["min_valid_fragments"].as<int>(cfg.min_valid_fragments);
            cfg.confidence_min = ei["confidence_min"].as<double>(cfg.confidence_min);
            cfg.audio_quality_min = ei["audio_quality_min"].as<double>(cfg.audio_quality_min);

            cfg.weight_negative_activation = ei["weight_negative_activation"].as<double>(cfg.weight_negative_activation);
            cfg.weight_pause_tempo_deviation = ei["weight_pause_tempo_deviation"].as<double>(cfg.weight_pause_tempo_deviation);
            cfg.weight_prosodic_deviation = ei["weight_prosodic_deviation"].as<double>(cfg.weight_prosodic_deviation);
            cfg.weight_positive_affect_loss = ei["weight_positive_affect_loss"].as<double>(cfg.weight_positive_affect_loss);

            cfg.pause_tempo_deadzone = ei["pause_tempo_deadzone"].as<double>(cfg.pause_tempo_deadzone);
            cfg.pause_tempo_saturation = ei["pause_tempo_saturation"].as<double>(cfg.pause_tempo_saturation);
            cfg.prosodic_deadzone = ei["prosodic_deadzone"].as<double>(cfg.prosodic_deadzone);
            cfg.prosodic_saturation = ei["prosodic_saturation"].as<double>(cfg.prosodic_saturation);

            cfg.attr_pause_ratio = ei["attr_pause_ratio"].as<double>(cfg.attr_pause_ratio);
            cfg.attr_pause_mean_duration = ei["attr_pause_mean_duration"].as<double>(cfg.attr_pause_mean_duration);
            cfg.attr_pause_max_duration = ei["attr_pause_max_duration"].as<double>(cfg.attr_pause_max_duration);
            cfg.attr_speech_rate = ei["attr_speech_rate"].as<double>(cfg.attr_speech_rate);
            cfg.attr_pitch_variation = ei["attr_pitch_variation"].as<double>(cfg.attr_pitch_variation);
            cfg.attr_pitch_range = ei["attr_pitch_range"].as<double>(cfg.attr_pitch_range);
            cfg.attr_intensity_variation = ei["attr_intensity_variation"].as<double>(cfg.attr_intensity_variation);

            cfg.window_size = ei["window_size"].as<int>(cfg.window_size);
            cfg.persistence_required = ei["persistence_required"].as<int>(cfg.persistence_required);
            cfg.component_high_threshold = ei["component_high_threshold"].as<double>(cfg.component_high_threshold);

            cfg.score_low_max = ei["score_low_max"].as<double>(cfg.score_low_max);
            cfg.score_elevated_max = ei["score_elevated_max"].as<double>(cfg.score_elevated_max);
            cfg.score_possible_max = ei["score_possible_max"].as<double>(cfg.score_possible_max);
            cfg.score_probable_max = ei["score_probable_max"].as<double>(cfg.score_probable_max);

            cfg.strong_context_required = ei["strong_context_required"].as<int>(cfg.strong_context_required);
            cfg.moderate_context_required = ei["moderate_context_required"].as<int>(cfg.moderate_context_required);
            if (ei["strong_flags"])
                cfg.strong_flags = ei["strong_flags"].as<std::vector<std::string>>(cfg.strong_flags);
            if (ei["moderate_flags"])
                cfg.moderate_flags = ei["moderate_flags"].as<std::vector<std::string>>(cfg.moderate_flags);

            cfg.confidence_weight_audio_quality = ei["confidence_weight_audio_quality"].as<double>(cfg.confidence_weight_audio_quality);
            cfg.confidence_weight_baseline_reliability = ei["confidence_weight_baseline_reliability"].as<double>(cfg.confidence_weight_baseline_reliability);
            cfg.confidence_weight_model_probability = ei["confidence_weight_model_probability"].as<double>(cfg.confidence_weight_model_probability);
            cfg.confidence_weight_speech_coverage = ei["confidence_weight_speech_coverage"].as<double>(cfg.confidence_weight_speech_coverage);
            cfg.default_baseline_reliability = ei["default_baseline_reliability"].as<double>(cfg.default_baseline_reliability);
            cfg.stored_baseline_reliability = ei["stored_baseline_reliability"].as<double>(cfg.stored_baseline_reliability);

            cfg.use_transcript = ei["use_transcript"].as<bool>(cfg.use_transcript);
            cfg.min_transcript_chars = ei["min_transcript_chars"].as<int>(cfg.min_transcript_chars);
            cfg.max_transcript_seconds = ei["max_transcript_seconds"].as<int>(cfg.max_transcript_seconds);

            cfg.fraud_weight_audio_emotion = ei["fraud_weight_audio_emotion"].as<double>(cfg.fraud_weight_audio_emotion);
            cfg.fraud_weight_speech_behavior = ei["fraud_weight_speech_behavior"].as<double>(cfg.fraud_weight_speech_behavior);
            cfg.fraud_weight_text_emotion = ei["fraud_weight_text_emotion"].as<double>(cfg.fraud_weight_text_emotion);
            cfg.fraud_weight_scam_cues = ei["fraud_weight_scam_cues"].as<double>(cfg.fraud_weight_scam_cues);
            cfg.fraud_weight_context_flags = ei["fraud_weight_context_flags"].as<double>(cfg.fraud_weight_context_flags);
            cfg.fraud_logistic_slope = ei["fraud_logistic_slope"].as<double>(cfg.fraud_logistic_slope);
            cfg.fraud_logistic_midpoint = ei["fraud_logistic_midpoint"].as<double>(cfg.fraud_logistic_midpoint);
            cfg.fraud_decision_threshold = ei["fraud_decision_threshold"].as<double>(cfg.fraud_decision_threshold);
            cfg.scam_cue_saturation = ei["scam_cue_saturation"].as<double>(cfg.scam_cue_saturation);
        }

        if (root["burnout"])
        {
            const auto &bo = root["burnout"];
            auto &cfg = new_data.burnout;

            cfg.window_seconds = bo["window_seconds"].as<double>(cfg.window_seconds);
            cfg.max_windows = bo["max_windows"].as<int>(cfg.max_windows);
            cfg.min_valid_windows = bo["min_valid_windows"].as<int>(cfg.min_valid_windows);
            if (bo["aggregation"])
                cfg.aggregation = bo["aggregation"].as<std::string>(cfg.aggregation);

            cfg.min_voice_activity_ratio = bo["min_voice_activity_ratio"].as<double>(cfg.min_voice_activity_ratio);
            cfg.duration_confidence_threshold_s = bo["duration_confidence_threshold_s"].as<double>(cfg.duration_confidence_threshold_s);

            cfg.base_pitch_variation = bo["base_pitch_variation"].as<double>(cfg.base_pitch_variation);
            cfg.base_pitch_range = bo["base_pitch_range"].as<double>(cfg.base_pitch_range);
            cfg.base_intensity_variation = bo["base_intensity_variation"].as<double>(cfg.base_intensity_variation);
            cfg.base_pause_ratio = bo["base_pause_ratio"].as<double>(cfg.base_pause_ratio);
            cfg.base_pause_mean_duration = bo["base_pause_mean_duration"].as<double>(cfg.base_pause_mean_duration);
            cfg.base_pause_max_duration = bo["base_pause_max_duration"].as<double>(cfg.base_pause_max_duration);
            cfg.base_speech_rate = bo["base_speech_rate"].as<double>(cfg.base_speech_rate);

            cfg.base_neutral = bo["base_neutral"].as<double>(cfg.base_neutral);
            cfg.base_happy = bo["base_happy"].as<double>(cfg.base_happy);
            cfg.base_sad = bo["base_sad"].as<double>(cfg.base_sad);
            cfg.base_angry = bo["base_angry"].as<double>(cfg.base_angry);
            cfg.base_fear = bo["base_fear"].as<double>(cfg.base_fear);
            cfg.base_disgust = bo["base_disgust"].as<double>(cfg.base_disgust);
        }

        if (root["analytics"])
        {
            const auto &analytics = root["analytics"];
            new_data.analytics.enabled = analytics["enabled"].as<bool>(new_data.analytics.enabled);
            new_data.analytics.path = analytics["path"].as<std::string>(new_data.analytics.path);
        }

        if (root["security"])
        {
            const auto &security = root["security"];
            new_data.security.api_token = security["api_token"].as<std::string>(new_data.security.api_token);
            new_data.security.rate_limit_enabled = security["rate_limit_enabled"].as<bool>(new_data.security.rate_limit_enabled);
            new_data.security.rate_limit_per_minute = security["rate_limit_per_minute"].as<int>(new_data.security.rate_limit_per_minute);
            new_data.security.rate_limit_burst = security["rate_limit_burst"].as<int>(new_data.security.rate_limit_burst);
            new_data.security.rate_limit_max_keys = security["rate_limit_max_keys"].as<int>(new_data.security.rate_limit_max_keys);
            new_data.security.trust_proxy_headers = security["trust_proxy_headers"].as<bool>(new_data.security.trust_proxy_headers);
            if (security["trusted_proxies"])
                new_data.security.trusted_proxies = security["trusted_proxies"].as<std::vector<std::string>>(new_data.security.trusted_proxies);
            new_data.security.device_auth_enabled = security["device_auth_enabled"].as<bool>(new_data.security.device_auth_enabled);
            new_data.security.device_token_ttl_seconds = security["device_token_ttl_seconds"].as<int>(new_data.security.device_token_ttl_seconds);
            new_data.security.device_issue_per_minute = security["device_issue_per_minute"].as<int>(new_data.security.device_issue_per_minute);
            new_data.security.device_issue_burst = security["device_issue_burst"].as<int>(new_data.security.device_issue_burst);
            new_data.security.device_issue_daily_limit = security["device_issue_daily_limit"].as<int>(new_data.security.device_issue_daily_limit);
            if (security["exempt_paths"])
                new_data.security.exempt_paths = security["exempt_paths"].as<std::vector<std::string>>(new_data.security.exempt_paths);
        }

        data_ = std::move(new_data);
        loaded_.store(true);

        spdlog::info("Configuration loaded successfully from: {}", config_path);

        spdlog::info("Server configuration:");
        spdlog::info("  Host: {}", data_.server.host);
        spdlog::info("  Port: {}", data_.server.port);

        spdlog::info("Paths configuration:");
        spdlog::info("  Upload: {}", data_.paths.uploads);
        spdlog::info("  Results: {}", data_.paths.results);
        spdlog::info("  Logs: {}", data_.paths.logs);
        spdlog::info("  Frontend: {}", data_.paths.frontend);

        spdlog::info("Logging configuration:");
        spdlog::info("  Level: {}", data_.logging.level);
        spdlog::info("  Max File Size: {} bytes", data_.logging.max_file_size);
        spdlog::info("  Max Files: {}", data_.logging.max_files);
        spdlog::info("  Console Enabled: {}", data_.logging.console_enabled);
        spdlog::info("  File Enabled: {}", data_.logging.file_enabled);
        spdlog::info("  Flush On Level: {}", data_.logging.flush_on_level);

        spdlog::info("Redis configuration:");
        spdlog::info("  Host: {}", data_.redis.host);
        spdlog::info("  Port: {}", data_.redis.port);
        spdlog::info("  DB: {}", data_.redis.db);
        spdlog::info("  Password: {}", data_.redis.password.empty() ? "<empty>" : "***");

        spdlog::info("DragonflyDB configuration:");
        spdlog::info("  Host: {}", data_.dragonfly.host);
        spdlog::info("  Port: {}", data_.dragonfly.port);
        spdlog::info("  DB: {}", data_.dragonfly.db);
        spdlog::info("  Password: {}", data_.dragonfly.password.empty() ? "<empty>" : "***");

        spdlog::info("Model configuration:");
        spdlog::info("  Backend: {}", data_.model.backend);
        spdlog::info("  Emotion Model: {}", data_.model.emotion_model_path);
        spdlog::info("  Face Detection Models: {}", data_.model.face_detection_models_path);

        spdlog::info("Cluster configuration:");
        spdlog::info("  Enabled: {}", data_.cluster.enabled);
        spdlog::info("  Name: {}", data_.cluster.name);
        spdlog::info("  Instance ID: {}", data_.cluster.instance_id);
        spdlog::info("  Heartbeat Interval: {}s", data_.cluster.heartbeat_interval);
        spdlog::info("  Instance Timeout: {}s", data_.cluster.instance_timeout);
        spdlog::info("  Leader Election Interval: {}s", data_.cluster.leader_election_interval);
        spdlog::info("  Auto Cleanup: {}", data_.cluster.auto_cleanup);

        spdlog::info("Storage configuration:");
        spdlog::info("  Type: {}", data_.storage.type);
        spdlog::info("  Base Path: {}", data_.storage.base_path);
        if (data_.storage.type == "s3")
        {
            spdlog::info("  S3 Endpoint: {}", data_.storage.s3_endpoint);
            spdlog::info("  S3 Bucket: {}", data_.storage.s3_bucket);
            spdlog::info("  S3 Region: {}", data_.storage.s3_region);
            spdlog::info("  S3 Use SSL: {}", data_.storage.s3_use_ssl);
        }

        spdlog::info("AI configuration:");
        spdlog::info("  Mode: {}", data_.ai.modeName());
        if (data_.ai.isAi())
        {
            spdlog::info("  Base URL: {}", data_.ai.base_url);
            spdlog::info("  Model: {}", data_.ai.model);
        }
        spdlog::info("  Focus breakdown: {}", data_.ai.focusEnabled());
        spdlog::info("  Image/video interpretation: {}",
                     data_.ai.interpretationEnabled());

        spdlog::info("Analytics configuration:");
        spdlog::info("  Enabled: {}", data_.analytics.enabled);
        spdlog::info("  Event log: {}",
                     data_.analytics.path.empty()
                         ? (fs::path(data_.paths.logs) / "analytics.jsonl").string()
                         : data_.analytics.path);

        spdlog::info("Security configuration:");
        spdlog::info("  API token: {}", data_.security.api_token.empty() ? "disabled" : "configured");
        if (data_.security.rate_limit_enabled)
        {
            spdlog::info("  Rate limit: {} req/min, burst {}",
                         data_.security.rate_limit_per_minute, data_.security.rate_limit_burst);
        }
        else
        {
            spdlog::info("  Rate limit: disabled");
        }
        spdlog::info("  Trust proxy headers: {}", data_.security.trust_proxy_headers);
        if (data_.security.trust_proxy_headers)
            spdlog::info("  Trusted proxies: {} rule(s)", data_.security.trusted_proxies.size());
        spdlog::info("  Device auth: {}", data_.security.device_auth_enabled ? "enabled" : "disabled");
        if (data_.security.device_auth_enabled)
            spdlog::info("  Device token TTL: {}s", data_.security.device_token_ttl_seconds);
        spdlog::info("  Device minting: {} req/min, burst {}, daily cap {}",
                     data_.security.device_issue_per_minute,
                     data_.security.device_issue_burst,
                     data_.security.device_issue_daily_limit);
        spdlog::info("  Resumable upload chunk: {} bytes", data_.app.upload_chunk_size);

        return true;
    }
    catch (const YAML::Exception &e)
    {
        spdlog::error("Failed to parse configuration file {}: {}", config_path, e.what());
        loaded_.store(false);
        return false;
    }
    catch (const std::exception &e)
    {
        spdlog::error("Failed to load configuration file {}: {}", config_path, e.what());
        loaded_.store(false);
        return false;
    }
}

bool Config::reload()
{
    return loadFromFile(config_file_path_);
}

bool Config::setupApplicationEnvironment()
{
    try
    {
        // Create necessary directories
        fs::create_directories(data_.paths.uploads);
        fs::create_directories(data_.paths.results);
        fs::create_directories(data_.paths.logs);
        fs::create_directories(data_.paths.frontend);

        spdlog::info("Application environment setup completed");
        spdlog::info("Upload folder: {}", data_.paths.uploads);
        spdlog::info("Results folder: {}", data_.paths.results);
        spdlog::info("Log folder: {}", data_.paths.logs);
        spdlog::info("Frontend folder: {}", data_.paths.frontend);

        return true;
    }
    catch (const std::exception &e)
    {
        spdlog::error("Failed to setup application environment: {}", e.what());
        return false;
    }
}

spdlog::level::level_enum Config::getSpdLogLevel() const
{
    static const std::unordered_map<std::string, spdlog::level::level_enum> level_map = {
        {"trace", spdlog::level::trace},
        {"debug", spdlog::level::debug},
        {"info", spdlog::level::info},
        {"warn", spdlog::level::warn},
        {"error", spdlog::level::err},
        {"critical", spdlog::level::critical},
        {"off", spdlog::level::off}};

    auto it = level_map.find(data_.logging.level);
    return it != level_map.end() ? it->second : spdlog::level::info;
}

spdlog::level::level_enum Config::getSpdLogFlushLevel() const
{
    static const std::unordered_map<std::string, spdlog::level::level_enum> level_map = {
        {"trace", spdlog::level::trace},
        {"debug", spdlog::level::debug},
        {"info", spdlog::level::info},
        {"warn", spdlog::level::warn},
        {"error", spdlog::level::err},
        {"critical", spdlog::level::critical},
        {"off", spdlog::level::off}};

    auto it = level_map.find(data_.logging.flush_on_level);
    return it != level_map.end() ? it->second : spdlog::level::info;
}

bool Config::validate() const
{
    if (!loaded_.load())
    {
        spdlog::error("Configuration not loaded");
        return false;
    }

    // Validate required paths
    if (data_.model.emotion_model_path.empty())
    {
        spdlog::error("Emotion model path is required");
        return false;
    }

    if (data_.model.face_detection_models_path.empty())
    {
        spdlog::error("Face detection models path is required");
        return false;
    }

    // Validate server configuration
    if (data_.server.port <= 0 || data_.server.port > 65535)
    {
        spdlog::error("Invalid server port: {}", data_.server.port);
        return false;
    }

    // Validate Redis configuration
    if (data_.redis.port <= 0 || data_.redis.port > 65535)
    {
        spdlog::error("Invalid Redis port: {}", data_.redis.port);
        return false;
    }

    // Validate logging configuration
    static const std::vector<std::string> valid_levels = {"trace", "debug", "info", "warn", "error", "critical", "off"};
    if (std::find(valid_levels.begin(), valid_levels.end(), data_.logging.level) == valid_levels.end())
    {
        spdlog::error("Invalid log level: {}", data_.logging.level);
        return false;
    }

    if (std::find(valid_levels.begin(), valid_levels.end(), data_.logging.flush_on_level) == valid_levels.end())
    {
        spdlog::error("Invalid flush on level: {}", data_.logging.flush_on_level);
        return false;
    }

    if (data_.logging.max_file_size <= 0)
    {
        spdlog::error("Invalid max file size: {}", data_.logging.max_file_size);
        return false;
    }

    if (data_.logging.max_files <= 0)
    {
        spdlog::error("Invalid max files: {}", data_.logging.max_files);
        return false;
    }

    // Validate cluster configuration
    if (data_.cluster.heartbeat_interval <= 0)
    {
        spdlog::error("Invalid heartbeat interval: {}", data_.cluster.heartbeat_interval);
        return false;
    }

    if (data_.cluster.instance_timeout <= data_.cluster.heartbeat_interval)
    {
        spdlog::error("Instance timeout must be greater than heartbeat interval");
        return false;
    }

    // Validate storage configuration
    if (data_.storage.type == "s3")
    {
        if (data_.storage.s3_endpoint.empty() ||
            data_.storage.s3_access_key.empty() ||
            data_.storage.s3_secret_key.empty() ||
            data_.storage.s3_bucket.empty())
        {
            spdlog::error("S3 storage configuration incomplete");
            return false;
        }
    }
    else if (data_.storage.type == "nfs")
    {
        if (data_.storage.base_path.empty())
        {
            spdlog::error("NFS mount point required");
            return false;
        }
    }
    else if (data_.storage.type == "local")
    {
        if (data_.storage.base_path.empty())
        {
            spdlog::error("Local storage base path required");
            return false;
        }
    }
    else
    {
        spdlog::error("Invalid storage type: {}", data_.storage.type);
        return false;
    }

    // Validate upload chunking and security settings.
    if (data_.app.upload_chunk_size <= 0)
    {
        spdlog::error("Invalid upload_chunk_size: {}", data_.app.upload_chunk_size);
        return false;
    }

    if (data_.security.rate_limit_enabled)
    {
        if (data_.security.rate_limit_per_minute <= 0)
        {
            spdlog::error("Invalid rate_limit_per_minute: {}", data_.security.rate_limit_per_minute);
            return false;
        }
        if (data_.security.rate_limit_burst <= 0)
        {
            spdlog::error("Invalid rate_limit_burst: {}", data_.security.rate_limit_burst);
            return false;
        }
        if (data_.security.rate_limit_max_keys <= 0)
        {
            spdlog::error("Invalid rate_limit_max_keys: {}", data_.security.rate_limit_max_keys);
            return false;
        }
    }

    if (data_.security.device_auth_enabled && data_.security.device_token_ttl_seconds <= 0)
    {
        spdlog::error("Invalid device_token_ttl_seconds: {}", data_.security.device_token_ttl_seconds);
        return false;
    }

    if (data_.security.device_auth_enabled)
    {
        if (data_.security.device_issue_per_minute <= 0)
        {
            spdlog::error("Invalid device_issue_per_minute: {}", data_.security.device_issue_per_minute);
            return false;
        }
        if (data_.security.device_issue_burst <= 0)
        {
            spdlog::error("Invalid device_issue_burst: {}", data_.security.device_issue_burst);
            return false;
        }
        if (data_.security.device_issue_daily_limit < 0)
        {
            spdlog::error("Invalid device_issue_daily_limit: {}", data_.security.device_issue_daily_limit);
            return false;
        }
    }

    spdlog::info("Configuration validation passed");
    return true;
}