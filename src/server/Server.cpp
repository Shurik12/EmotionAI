#include <filesystem>
#include <fstream>
#include <vector>
#include <set>
#include <thread>
#include <sstream>
#include <algorithm>
#include <cctype>
#include <cstring>
#include <cstdint>
#include <ctime>
#include <cmath>
#include <sys/resource.h>

#include <spdlog/spdlog.h>
#include <fmt/format.h>
#include <nlohmann/json.hpp>

#include <config/Config.h>
#include <logging/Logger.h>
#include <common/uuid.h>
#include <db/TaskManager.h>
#include <emotionai/FileProcessor.h>
#include <emotionai/ReviewScorer.h>
#include <ai/AIClient.h>
#include <focus/FocusSessionManager.h>
#include <metrics/MetricsCollector.h>
#include <analytics/AnalyticsLogger.h>

#include <storage/FileStorageFactory.h>
#include <audio/BurnoutModels.h>
#include "Server.h"



namespace fs = std::filesystem;
using json = nlohmann::json;

// Constants
namespace
{
    constexpr int MAX_EVENTS = 64;
    constexpr size_t CHUNK_SIZE = 8192;
    constexpr size_t MAX_SEND_ATTEMPTS = 1000;
    constexpr int EPOLL_TIMEOUT_MS = 100;

    const std::vector<std::string> STATIC_EXTENSIONS = {
        ".js", ".css", ".png", ".jpg", ".jpeg", ".gif", ".svg", ".ico",
        ".woff", ".woff2", ".ttf", ".eot", ".map", ".json", ".txt"};

    // First value of a header (keys are stored lower-case).
    std::string headerValue(const std::map<std::string, std::string> &headers,
                            const std::string &key)
    {
        auto it = headers.find(key);
        return it == headers.end() ? std::string() : it->second;
    }

    // Human-facing call type for the analytics "tool call" metric. Derived from
    // the normalized endpoint so a route rename cannot silently change it.
    std::string callTypeForEndpoint(const std::string &endpoint)
    {
        if (endpoint == "/api/upload")
            return "image_upload";
        if (endpoint == "/api/upload_burnout")
            return "audio_burnout";
        if (endpoint == "/api/upload_external_influence")
            return "external_influence";
        if (endpoint == "/api/burnout/analyze")
            return "burnout_analyze";
        if (endpoint == "/api/external-influence/analyze")
            return "external_influence_analyze";
        if (endpoint == "/api/focus/session")
            return "focus_session_create";
        if (endpoint == "/api/focus/session/:id/frame")
            return "focus_frame";
        if (endpoint == "/api/focus/session/:id/close")
            return "focus_session_close";
        if (endpoint == "/api/focus/session/:id")
            return "focus_session_get";
        if (endpoint == "/api/focus/breakdown")
            return "focus_breakdown";
        if (endpoint == "/api/text/analyze")
            return "text_analyze";
        if (endpoint == "/api/progress/:id" || endpoint == "/api/progress")
            return "task_progress";
        if (endpoint == "/api/burnout/baseline/:id")
            return "baseline_get";
        if (endpoint == "/api/burnout/baseline")
            return "baseline_put";
        if (endpoint == "/api/metrics")
            return "metrics_scrape";
        if (endpoint == "/api/health")
            return "health_check";
        if (endpoint == "/api/analytics/event")
            return "product_event";
        if (endpoint.rfind("/static", 0) == 0)
            return "static";
        if (endpoint.rfind("/api/", 0) == 0)
            return "api_other";
        return "page";
    }

    // The Focus session id embedded in the path, or "" for other routes.
    std::string focusSessionIdFromPath(const std::string &path)
    {
        const std::string prefix = "/api/focus/session/";
        if (path.rfind(prefix, 0) != 0)
            return "";
        const std::string rest = path.substr(prefix.size());
        const size_t slash = rest.find('/');
        return slash == std::string::npos ? rest : rest.substr(0, slash);
    }

    bool isAllowedProductEvent(const std::string &name)
    {
        static const std::set<std::string> allowed = {
            "first_open", "app_open", "entry_selected",
            "recording_started", "recording_confirmed", "recording_cancelled",
            "permission_denied", "analysis_status", "goal_selected",
            "card_shown", "practice_started", "practice_interrupted",
            "practice_completed", "result_answered", "result_skipped",
            "practice_saved", "practice_repeated", "note_saved",
            "note_deleted", "history_cleared"};
        return allowed.count(name) > 0;
    }

    bool isSafeCodeToken(const std::string &value, size_t max_len)
    {
        if (value.empty() || value.size() > max_len)
            return false;
        for (unsigned char c : value)
        {
            if (!(std::isalnum(c) || c == '-' || c == '_'))
                return false;
        }
        return true;
    }

    bool isAllowedPropValue(const std::string &value,
                            std::initializer_list<const char *> allowed)
    {
        for (const char *item : allowed)
        {
            if (value == item)
                return true;
        }
        return false;
    }

    // Product analytics carries codes, numbers and booleans only — never the
    // user's story, media, transcript or free-form note. Unknown keys are
    // dropped rather than rejected so a new client field cannot break logging.
    nlohmann::json sanitizeProductProps(const nlohmann::json &props)
    {
        nlohmann::json out = nlohmann::json::object();
        if (!props.is_object())
            return out;

        auto copyEnum = [&](const char *key, std::initializer_list<const char *> allowed)
        {
            auto it = props.find(key);
            if (it != props.end() && it->is_string())
            {
                const std::string value = it->get<std::string>();
                if (isAllowedPropValue(value, allowed))
                    out[key] = value;
            }
        };

        copyEnum("entry", {"pick", "record", "history"});
        copyEnum("format", {"voice", "video"});
        copyEnum("goal", {"calm", "focus", "switch"});
        copyEnum("answer", {"yes", "somewhat", "no"});
        copyEnum("source", {"quick", "repeat", "history", "favorite"});
        copyEnum("status", {"ok", "error", "timeout", "unavailable"});

        auto practice_id = props.find("practice_id");
        if (practice_id != props.end() && practice_id->is_string())
        {
            const std::string value = practice_id->get<std::string>();
            if (isSafeCodeToken(value, 64))
                out["practice_id"] = value;
        }

        for (const char *key : {"duration_sec", "elapsed_sec", "minutes"})
        {
            auto it = props.find(key);
            if (it != props.end() && it->is_number())
            {
                const double value = it->get<double>();
                if (std::isfinite(value) && value >= 0.0 && value <= 86400.0)
                    out[key] = value;
            }
        }

        auto sound = props.find("sound");
        if (sound != props.end() && sound->is_boolean())
            out["sound"] = sound->get<bool>();

        return out;
    }

    bool isSafeTimestamp(const std::string &value)
    {
        if (value.empty() || value.size() > 40)
            return false;
        for (unsigned char c : value)
        {
            if (!(std::isdigit(c) || c == '-' || c == ':' || c == 'T' ||
                  c == 'Z' || c == '.' || c == '+'))
                return false;
        }
        return true;
    }
}

Server::Server() = default;

Server::~Server()
{
    try
    {
        stop();
        cleanupResources();
    }
    catch (...)
    {
        LOG_ERROR("Exception during server shutdown");
    }
}

void Server::cleanupResources()
{
    // Drop any in-flight resumable upload parts.
    cleanupUploadSessions();

    if (epoll_fd_ != -1)
    {
        close(epoll_fd_);
        epoll_fd_ = -1;
    }
    if (server_fd_ != -1)
    {
        close(server_fd_);
        server_fd_ = -1;
    }
}

void Server::loadConfiguration()
{
    auto &config = Config::instance();
    log_folder_ = config.paths().logs;
    static_files_root_ = config.paths().frontend;
    upload_folder_ = config.paths().uploads;
    results_folder_ = config.paths().results;
}

void Server::ensureDirectoriesExist()
{
    try
    {
        fs::create_directories(upload_folder_);
        fs::create_directories(results_folder_);
        fs::create_directories(static_files_root_);
        LOG_INFO("Directories ensured: upload={}, results={}, static={}",
                 upload_folder_.string(), results_folder_.string(), static_files_root_.string());
    }
    catch (const std::exception &e)
    {
        LOG_ERROR("Failed to create directories: {}", e.what());
        throw;
    }
}

void Server::initializeComponents()
{
    LOG_INFO("Initializing components...");
    try
    {
        // Generate instance ID
        instance_id_ = generateInstanceId();
        LOG_INFO("Instance ID: {}", instance_id_);

        // Create thread pool
        unsigned int num_threads = std::max(2u, std::thread::hardware_concurrency());
        thread_pool_ = std::make_unique<ThreadPool>(num_threads);
        LOG_INFO("ThreadPool initialized with {} threads", num_threads);

        // Create DragonflyManager
        dragonfly_manager_ = std::make_shared<DragonflyManager>();
        dragonfly_manager_->initialize();
        LOG_INFO("DragonflyManager initialized successfully");

        // Initialize storage first
        initializeStorage();

        // Initialize TaskManager
        auto &task_manager = TaskManager::instance();
        task_manager.set_dragonfly_manager(dragonfly_manager_);
        LOG_INFO("TaskManager initialized successfully");

        // Create FileProcessor with storage
        file_processor_ = std::make_unique<FileProcessor>(dragonfly_manager_, file_storage_);
        LOG_INFO("FileProcessor initialized successfully with {} storage", file_storage_->getStorageType());

        // AI client (OpenAI-compatible) for the Focus task breakdown. Only the
        // task text and block duration are sent — never camera frames.
        auto &config = Config::instance();
        if (config.ai().isAi() && !config.ai().api_key.empty())
        {
            LOG_INFO("Initializing AI client...");

            emotionai::ai::AIConfig aiConfig;
            aiConfig.enabled = true;
            aiConfig.baseUrl = config.ai().base_url;
            aiConfig.model = config.ai().model;
            aiConfig.apiKey = config.ai().api_key;
            aiConfig.verifySsl = config.ai().verify_ssl;
            aiConfig.timeoutSeconds = config.ai().timeout_seconds;
            aiConfig.connectTimeoutSeconds = config.ai().connect_timeout_seconds;
            aiConfig.mediaTimeoutSeconds = config.ai().media_timeout_seconds;

            ai_client_ = std::make_unique<emotionai::ai::AIClient>(aiConfig);

            LOG_INFO("AI client initialized: model={}", aiConfig.model);
        }
        else
        {
            LOG_INFO("AI client not started (ai.mode={}, api_key={})",
                     config.ai().modeName(), config.ai().api_key.empty() ? "missing" : "set");
        }

        // Second stage for image/video analysis. `ai.mode` decides how it is
        // produced and is independent of the client above:
        //   "local" -> built-in deterministic scorer (DepressionScorer); needs
        //              no client, no key and no network.
        //   "ai"    -> attach the (non-owning) LLM client so FileProcessor can
        //              call AIClient::assessDepression.
        //   "false" -> no interpretation at all.
        if (config.ai().isOff())
        {
            LOG_INFO("Image/video interpretation disabled (ai.mode=false)");
        }
        else if (config.ai().isLocal())
        {
            LOG_INFO("Local (no-AI) image/video interpretation enabled (ai.mode=local)");
        }
        else if (ai_client_)
        {
            file_processor_->setAIClient(ai_client_.get());
            LOG_INFO("AI image/video interpretation enabled");
        }
        else
        {
            LOG_WARN("Image/video interpretation unavailable: ai.mode=ai needs an enabled AI client");
        }
    }
    catch (const std::exception &e)
    {
        LOG_ERROR("Failed to initialize components: {}", e.what());
        throw;
    }
}

void Server::initializeStorage()
{
    try
    {
        auto &config = Config::instance();
        auto storage_config = config.storage();

        LOG_INFO("Initializing storage system: type={}", storage_config.type);

        file_storage_ = FileStorageFactory::createStorageFromConfig();

        LOG_INFO("Storage system initialized: {}", file_storage_->getStorageType());
        auto storage_info = file_storage_->getStorageInfo();
        LOG_INFO("Storage info: {}", storage_info.dump());
    }
    catch (const std::exception &e)
    {
        LOG_ERROR("Failed to initialize storage system: {}", e.what());
        throw;
    }
}



void Server::initialize()
{
    LOG_INFO("Initializing server");
    loadConfiguration();
    ensureDirectoriesExist();
    initializeComponents();

    // Structured analytics event log (contest requirement 5.1). Enabled by
    // default; `analytics.enabled: false` in config.yaml turns it off.
    AnalyticsLogger::instance().initialize(Config::instance().analytics().path,
                                           Config::instance().analytics().enabled);

    // Security: per-client rate limiter.
    const auto &security = Config::instance().security();
    if (security.rate_limit_enabled)
    {
        rate_limiter_ = std::make_unique<RateLimiter>(
            security.rate_limit_per_minute, security.rate_limit_burst,
            static_cast<std::size_t>(security.rate_limit_max_keys));
        LOG_INFO("Rate limiting enabled: {} req/min, burst {} req",
                 security.rate_limit_per_minute, security.rate_limit_burst);
    }
    else
    {
        LOG_WARN("Rate limiting is disabled (security.rate_limit_enabled=false)");
    }

    if (security.api_token.empty())
        LOG_WARN("API token auth is disabled (security.api_token is empty)");
    else
        LOG_INFO("API token auth enabled for /api/ requests");

    // Device-scoped identity (token -> user_id). Created after components so
    // Dragonfly is initialised.
    device_auth_ = std::make_unique<DeviceAuth>(dragonfly_manager_.get());
    device_issue_limiter_ = std::make_unique<RateLimiter>(
        security.device_issue_per_minute, security.device_issue_burst, 10000);
    if (security.device_auth_enabled)
    {
        LOG_INFO("Device auth enabled (token TTL {}s); /api/burnout/baseline requires a device token",
                 security.device_token_ttl_seconds);
    }
    else
    {
        LOG_WARN("Device auth disabled: /api/burnout/baseline trusts client-supplied user_id");
    }

    // Resumable uploads assemble chunks in a per-instance directory so a
    // restart (or another instance sharing storage) cannot delete someone
    // else's in-flight parts.
    const fs::path chunks_root = upload_folder_ / ".chunks";
    upload_temp_dir_ = chunks_root / instance_id_;
    fs::create_directories(upload_temp_dir_);

    // Best-effort: drop instance directories abandoned for more than a day.
    std::error_code prune_ec;
    const auto stale_before = fs::file_time_type::clock::now() - std::chrono::hours(24);
    for (const auto &entry : fs::directory_iterator(chunks_root, prune_ec))
    {
        if (!entry.is_directory() || entry.path() == upload_temp_dir_)
            continue;
        std::error_code time_ec;
        const auto modified = fs::last_write_time(entry.path(), time_ec);
        if (!time_ec && modified < stale_before)
        {
            std::error_code rm_ec;
            fs::remove_all(entry.path(), rm_ec);
        }
    }

    cleanupUploadSessions(); // remove leftover parts in our own directory

    setupRoutes();
    createSocket();
    setupEpoll();
}

void Server::start()
{
    auto &config = Config::instance();
    LOG_INFO("Starting server on {}:{}", config.server().host, config.server().port);

    running_ = true;
    handleEvents();
}

void Server::stop() noexcept
{
    running_ = false;
}

void Server::setupRoutes()
{
    // POST routes
    post_routes_ = {
        {"/api/upload", [this](auto &&ctx, auto &&body)
         { handleUpload(ctx, body); }},
        {"/api/upload_burnout", [this](auto &&ctx, auto &&body)
         { handleUploadBurnout(ctx, body); }},
        {"/api/submit_application", [this](auto &&ctx, auto &&body)
         { handleSubmitApplication(ctx, body); }},
        {"/api/batch_progress", [this](auto &&ctx, auto &&body)
         { handleBatchProgress(ctx, body); }},
        {"/api/burnout/analyze", [this](auto &&ctx, auto &&body)
         { handleBurnoutAnalyze(ctx, body); }},
        {"/api/burnout/baseline", [this](auto &&ctx, auto &&body)
         { handleBurnoutBaseline(ctx, body); }},
        {"/api/upload_external_influence", [this](auto &&ctx, auto &&body)
         { handleUploadExternalInfluence(ctx, body); }},
        {"/api/external-influence/analyze", [this](auto &&ctx, auto &&body)
         { handleExternalInfluenceAnalyze(ctx, body); }},
        {"/api/focus/session", [this](auto &&ctx, auto &&body)
         { handleFocusSessionCreate(ctx, body); }},
        {"/api/focus/breakdown", [this](auto &&ctx, auto &&body)
         { handleFocusBreakdown(ctx, body); }},
        {"/api/text/analyze", [this](auto &&ctx, auto &&body)
         { handleTextAnalyze(ctx, body); }},
        {"/api/review", [this](auto &&ctx, auto &&body)
         { handleReview(ctx, body); }},
        // Resumable upload (mobile-friendly): init -> chunk* -> complete.
        {"/api/upload/init", [this](auto &&ctx, auto &&body)
         { handleUploadInit(ctx, body); }},
        {"/api/upload/chunk", [this](auto &&ctx, auto &&body)
         { handleUploadChunk(ctx, body); }},
        {"/api/upload/complete", [this](auto &&ctx, auto &&body)
         { handleUploadComplete(ctx, body); }},
        {"/api/upload/abort", [this](auto &&ctx, auto &&body)
         { handleUploadAbort(ctx, body); }},
        // Device-scoped identity.
        {"/api/auth/device", [this](auto &&ctx, auto &&body)
         { handleDeviceAuthCreate(ctx, body); }},
        {"/api/auth/revoke", [this](auto &&ctx, auto &&body)
         { handleDeviceAuthRevoke(ctx, body); }},
        // Client-side product analytics (practices pilot).
        {"/api/analytics/event", [this](auto &&ctx, auto &&body)
         { handleAnalyticsEvent(ctx, body); }}
    };

    // GET routes
    get_routes_ = {
        {"/api/metrics", [this](auto &&ctx)
         { handleMetrics(ctx); }},
        {"/api/progress", [this](auto &&ctx)
         { handleProgress(ctx); }},
        {"/api/results", [this](auto &&ctx)
         { handleServeResult(ctx); }},
        {"/api/storage/info", [this](auto &&ctx)
         { handleStorageInfo(ctx); }},
        {"/api/health", [this](auto &&ctx)
         { handleHealthCheck(ctx); }},
        {"/static", [this](auto &&ctx)
         { handleServeStatic(ctx); }},
        {"/api/burnout/baseline", [this](auto &&ctx)
         { handleBurnoutBaselineGet(ctx); }}
    };

    // OPTIONS routes
    for (const auto &route : {"/api/upload", "/api/upload_burnout",
                              "/api/submit_application", "/api/progress", "/api/results", 
                              "/api/health", "/api/burnout/analyze", "/api/burnout/baseline", "/static",
                              "/api/upload_external_influence", "/api/external-influence/analyze",
                              "/api/focus/session", "/api/focus/breakdown", "/api/review",
                              "/api/text/analyze",
                              "/api/upload/init", "/api/upload/chunk", "/api/upload/complete", "/api/upload/abort",
                              "/api/auth/device", "/api/auth/revoke", "/api/analytics/event"})
    {
        options_routes_[route] = [this](auto &&ctx)
        { handleOptions(ctx); };
    }
}

void Server::createSocket()
{
    server_fd_ = socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK, 0);
    if (server_fd_ == -1)
    {
        throw std::runtime_error("Failed to create socket");
    }

    int opt = 1;
    if (setsockopt(server_fd_, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt)) < 0)
    {
        throw std::runtime_error("Failed to set socket options");
    }

    auto &config = Config::instance();
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_addr.s_addr = inet_addr(config.server().host.c_str());
    address.sin_port = htons(config.server().port);

    if (bind(server_fd_, reinterpret_cast<sockaddr *>(&address), sizeof(address)) < 0)
    {
        throw std::runtime_error("Failed to bind socket");
    }

    if (listen(server_fd_, SOMAXCONN) < 0)
    {
        throw std::runtime_error("Failed to listen on socket");
    }
}

void Server::setupEpoll()
{
    epoll_fd_ = epoll_create1(0);
    if (epoll_fd_ == -1)
    {
        throw std::runtime_error("Failed to create epoll instance");
    }

    epoll_event event{};
    event.events = EPOLLIN;
    event.data.fd = server_fd_;

    if (epoll_ctl(epoll_fd_, EPOLL_CTL_ADD, server_fd_, &event) == -1)
    {
        throw std::runtime_error("Failed to add server socket to epoll");
    }
}

void Server::handleEvents()
{
    epoll_event events[MAX_EVENTS];

    while (running_)
    {
        int num_events = epoll_wait(epoll_fd_, events, MAX_EVENTS, EPOLL_TIMEOUT_MS);

        if (num_events == -1)
        {
            if (errno == EINTR)
                continue;
            LOG_ERROR("epoll_wait error: {}", strerror(errno));
            break;
        }

        for (int i = 0; i < num_events; ++i)
        {
            (events[i].data.fd == server_fd_) ? acceptNewConnection() : handleClientData(events[i].data.fd);
        }
    }
}

void Server::acceptNewConnection()
{
    sockaddr_in client_addr{};
    socklen_t client_len = sizeof(client_addr);

    int client_fd = accept4(server_fd_, reinterpret_cast<sockaddr *>(&client_addr), &client_len, SOCK_NONBLOCK);
    if (client_fd == -1)
    {
        LOG_ERROR("Failed to accept connection: {}", strerror(errno));
        return;
    }

    auto context = std::make_shared<ClientContext>(client_fd);
    char ip_buf[INET_ADDRSTRLEN] = {0};
    if (client_addr.sin_family == AF_INET &&
        inet_ntop(AF_INET, &client_addr.sin_addr, ip_buf, sizeof(ip_buf)))
    {
        context->client_ip = ip_buf;
    }
    clients_[client_fd] = context;

    // Metrics: increment active connections
    MetricsCollector::instance().incrementActiveConnections();

    epoll_event event{};
    event.events = EPOLLIN;
    event.data.fd = client_fd;

    if (epoll_ctl(epoll_fd_, EPOLL_CTL_ADD, client_fd, &event) == -1)
    {
        LOG_ERROR("Failed to add client to epoll: {}", strerror(errno));
        closeClient(client_fd);
    }
    else
    {
        LOG_DEBUG("New client connected: fd={}", client_fd);
    }
}

void Server::handleClientData(int client_fd)
{
    auto it = clients_.find(client_fd);
    if (it == clients_.end())
        return;

    auto context = it->second;
    char buffer[4096];

    while (true)
    {
        ssize_t bytes_read = recv(client_fd, buffer, sizeof(buffer) - 1, 0);

        if (bytes_read == -1)
        {
            if (errno == EAGAIN || errno == EWOULDBLOCK)
                break;
            LOG_ERROR("Error reading from client {}: {}", client_fd, strerror(errno));
            closeClient(client_fd);
            return;
        }
        else if (bytes_read == 0)
        {
            closeClient(client_fd);
            return;
        }
        else
        {
            buffer[bytes_read] = '\0';
            context->buffer.append(buffer, bytes_read);

            if (!context->headers_complete)
            {
                parseHttpRequest(context);
            }

            if (context->headers_complete &&
                (context->content_length == 0 || context->buffer.length() >= context->content_length))
            {
                if (context->body_too_large)
                {
                    sendErrorResponse(context->fd, 413, "Request body too large");
                }
                else
                {
                    processRequest(context);
                }
                return;
            }
        }
    }
}

void Server::parseHttpRequest(const std::shared_ptr<ClientContext> &context)
{
    size_t header_end = context->buffer.find("\r\n\r\n");
    if (header_end == std::string::npos)
        return;

    std::string headers_str = context->buffer.substr(0, header_end);
    std::istringstream headers_stream(headers_str);
    std::string line;

    // Parse request line
    if (std::getline(headers_stream, line))
    {
        std::istringstream request_line(line);
        request_line >> context->method >> context->path;
        std::transform(context->method.begin(), context->method.end(), context->method.begin(), ::toupper);
    }

    // Parse headers
    while (std::getline(headers_stream, line))
    {
        if (line.back() == '\r')
            line.pop_back();
        if (line.empty())
            continue;

        size_t colon_pos = line.find(':');
        if (colon_pos != std::string::npos)
        {
            std::string key = line.substr(0, colon_pos);
            std::string value = line.substr(colon_pos + 1);

            // Trim and convert to lowercase
            key.erase(0, key.find_first_not_of(" \t"));
            key.erase(key.find_last_not_of(" \t") + 1);
            value.erase(0, value.find_first_not_of(" \t"));
            value.erase(value.find_last_not_of(" \t") + 1);

            std::string lower_key = key;
            std::transform(lower_key.begin(), lower_key.end(), lower_key.begin(), ::tolower);
            context->headers[lower_key] = value;
        }
    }

    // Parse content length
    auto content_length_it = context->headers.find("content-length");
    if (content_length_it != context->headers.end())
    {
        try
        {
            context->content_length = std::stoul(content_length_it->second);
        }
        catch (const std::exception &)
        {
            LOG_WARN("Invalid Content-Length: {}", content_length_it->second);
        }
    }

    // Parse query parameters
    size_t query_pos = context->path.find('?');
    if (query_pos != std::string::npos)
    {
        std::string query_str = context->path.substr(query_pos + 1);
        context->path = context->path.substr(0, query_pos);

        std::istringstream query_stream(query_str);
        std::string param;
        while (std::getline(query_stream, param, '&'))
        {
            size_t equal_pos = param.find('=');
            if (equal_pos != std::string::npos)
            {
                context->params[param.substr(0, equal_pos)] = param.substr(equal_pos + 1);
            }
        }
    }

    context->headers_complete = true;
    context->buffer = context->buffer.substr(header_end + 4);

    // Enforce the configured body-size cap. Without this, a client can
    // declare an arbitrarily large Content-Length and the server will
    // buffer the entire body into memory.
    const auto max_content_length = Config::instance().app().max_content_length;
    if (context->content_length > static_cast<unsigned long>(max_content_length))
    {
        LOG_WARN("Rejecting {} {} — Content-Length {} exceeds max_content_length {}",
                 context->method, context->path, context->content_length, max_content_length);
        context->body_too_large = true;
    }

    LOG_DEBUG("Request parsed: {} {} (content-length: {})",
              context->method, context->path, context->content_length);
}

void Server::processRequest(const std::shared_ptr<ClientContext> &context)
{
    LOG_DEBUG("Processing: {} {}", context->method, context->path);
    auto start_time = std::chrono::steady_clock::now();

    try
    {
        // Security gate. OPTIONS preflights stay open (browsers never attach
        // credentials to them, and a blocked preflight shows up as an opaque
        // CORS error). Only /api/ is gated: pages and static assets are cheap
        // and a page load would otherwise burn a client's token budget.
        if (context->method != "OPTIONS" && context->path.rfind("/api/", 0) == 0)
        {
            if (rate_limiter_)
            {
                const std::string key = clientKey(context);
                const double retry_after = rate_limiter_->allow(key);
                if (retry_after > 0.0)
                {
                    const int seconds = std::max(1, static_cast<int>(std::ceil(retry_after)));
                    LOG_WARN("Rate limit exceeded for {} on {} {}", key, context->method, context->path);
                    sendHttpResponse(context->fd, 429, "application/json",
                                     fmt::format(R"({{"error":"Too many requests","retry_after":{}}})", seconds),
                                     fmt::format("Retry-After: {}\r\n", seconds));
                    finalizeRequest(context, start_time);
                    return;
                }
            }

            if (!isAuthorized(context))
            {
                LOG_WARN("Unauthorized {} {} from {}", context->method, context->path,
                         clientKey(context));
                sendHttpResponse(context->fd, 401, "application/json",
                                 R"({"error":"Unauthorized"})",
                                 "WWW-Authenticate: Bearer\r\n");
                finalizeRequest(context, start_time);
                return;
            }

            // Device-scoped identity. A presented token must be valid; an
            // unknown/expired one is a hard 401 so the client can re-bootstrap
            // instead of silently falling back to an anonymous id. The
            // bootstrap endpoint itself is exempt.
            const auto &security = Config::instance().security();
            if (security.device_auth_enabled && device_auth_ &&
                context->path != "/api/auth/device")
            {
                const std::string token = bearerToken(context);
                // A legacy client may put the shared app token in Authorization
                // (before X-API-Key existed). Do not treat that as a device
                // token: only a value that is not the app token is an identity.
                if (!token.empty() && !tokenEquals(token, security.api_token))
                {
                    std::string user_id;
                    if (device_auth_->authenticate(token, user_id))
                    {
                        context->device_user_id = user_id;
                    }
                    else
                    {
                        LOG_WARN("Invalid device token on {} {} from {}",
                                 context->method, context->path, clientKey(context));
                        sendHttpResponse(context->fd, 401, "application/json",
                                         R"({"error":"invalid_device_token"})",
                                         "WWW-Authenticate: Bearer realm=\"device\"\r\n");
                        finalizeRequest(context, start_time);
                        return;
                    }
                }
            }
        }

        if (context->method == "OPTIONS")
        {
            auto it = options_routes_.find(context->path);
            (it != options_routes_.end()) ? it->second(context) : handleOptions(context);
        }
        else if (context->method == "POST")
        {
            std::string body = context->buffer.substr(0, context->content_length);
            auto it = post_routes_.find(context->path);
            if (it != post_routes_.end())
            {
                it->second(context, body);
            }
            else if (context->path.find("/api/focus/session/") == 0)
            {
                // POST /api/focus/session/<id>/frame  -> add a frame
                // POST /api/focus/session/<id>/close  -> close the session
                const std::string prefix = "/api/focus/session/";
                std::string suffix = context->path.substr(prefix.size());
                const std::string frame_suffix = "/frame";
                const std::string close_suffix = "/close";

                if (suffix.size() > frame_suffix.size() &&
                    suffix.compare(suffix.size() - frame_suffix.size(), frame_suffix.size(), frame_suffix) == 0)
                {
                    handleFocusFrame(context, body, suffix.substr(0, suffix.size() - frame_suffix.size()));
                }
                else if (suffix.size() > close_suffix.size() &&
                         suffix.compare(suffix.size() - close_suffix.size(), close_suffix.size(), close_suffix) == 0)
                {
                    handleFocusSessionClose(context, suffix.substr(0, suffix.size() - close_suffix.size()));
                }
                else
                {
                    sendErrorResponse(context->fd, 404, "Not found");
                }
            }
            else
            {
                sendErrorResponse(context->fd, 404, "Not found");
            }
        }
        else if (context->method == "GET")
        {
            // Exact API route matches
            auto exact_it = get_routes_.find(context->path);
            if (exact_it != get_routes_.end())
            {
                exact_it->second(context);
                // The exact-match branch returns before the common tail, so
                // record here too (otherwise GET routes never reach metrics).
                finalizeRequest(context, start_time);
                return;
            }

            // Parameterized API routes
            if (context->path.find("/api/progress/") == 0)
            {
                context->params["task_id"] = context->path.substr(14);
                handleProgress(context);
            }
            else if (context->path.find("/api/results/") == 0)
            {
                context->params["filename"] = context->path.substr(13);
                handleServeResult(context);
            }
            else if (context->path.find("/api/burnout/baseline/") == 0)
            {
                context->params["user_id"] = context->path.substr(22);
                handleBurnoutBaselineGet(context);
            }
            else if (context->path.find("/api/focus/session/") == 0)
            {
                const std::string prefix = "/api/focus/session/";
                handleFocusSessionGet(context, context->path.substr(prefix.size()));
            }
            else if (context->path.find("/api/health") == 0)
            {
                handleHealthCheck(context);
            }
            // Static files
            else if (context->path.find("/static/") == 0)
            {
                handleServeStatic(context);
            }
            // Other static assets
            else if (isStaticAsset(context->path))
            {
                fs::path file_path = static_files_root_ / context->path.substr(1);
                (fs::exists(file_path) && fs::is_regular_file(file_path))
                    ? sendFileResponse(context->fd, file_path)
                    : sendErrorResponse(context->fd, 404, "File not found");
            }
            // Compass SPA (built into frontend/compass). History routing requests
            // /compass/<screen> and /compass/assets/*, so serve any existing
            // file under the prefix and fall back to its own index.html.
            else if (context->path == "/compass" ||
                     context->path == "/compass/" ||
                     context->path.rfind("/compass/", 0) == 0)
            {
                handleServeCompass(context);
            }
            // React routes
            else
            {
                handleServeReactFile(context);
            }
        }
        else
        {
            sendErrorResponse(context->fd, 405, "Method not allowed");
        }

        // Record metrics and the analytics event with the actual status code
        // sent to the client.
        finalizeRequest(context, start_time);
    }
    catch (const std::exception &e)
    {
        // Set the 500 first so finalizeRequest records the real code even if
        // the error response itself fails to send.
        context->last_status_code = 500;
        finalizeRequest(context, start_time);

        LOG_ERROR("Error processing request: {}", e.what());
        sendErrorResponse(context->fd, 500, "Internal server error");
    }
}

void Server::finalizeRequest(const std::shared_ptr<ClientContext> &context,
                             std::chrono::steady_clock::time_point start_time)
{
    const auto end_time = std::chrono::steady_clock::now();
    const double duration_seconds =
        std::chrono::duration<double>(end_time - start_time).count();
    const int status = context->last_status_code > 0 ? context->last_status_code : 200;
    const std::string endpoint = MetricsCollector::normalizePath(context->path);

    // Aggregate Prometheus counters.
    MetricsCollector::instance().recordRequest(context->method, endpoint, status,
                                               duration_seconds);

    auto &analytics = AnalyticsLogger::instance();
    if (!analytics.enabled())
        return;

    const std::string user_agent = headerValue(context->headers, "user-agent");
    const std::string client_id = headerValue(context->headers, "x-client-id");
    const std::string referer = [&]
    {
        const std::string explicit_referer = headerValue(context->headers, "x-referrer");
        return explicit_referer.empty() ? headerValue(context->headers, "referer")
                                        : explicit_referer;
    }();
    const std::string traffic_header = headerValue(context->headers, "x-traffic-source");

    // Path first; fall back to an id a handler stashed (the session id for a
    // create, which only exists after the handler runs).
    std::string session_id = focusSessionIdFromPath(context->path);
    if (session_id.empty())
    {
        auto it = context->params.find("session_id");
        if (it != context->params.end())
            session_id = it->second;
    }

    analytics.logRequest(
        AnalyticsLogger::anonymousUserId(client_id, context->client_ip, user_agent),
        session_id,
        context->client_ip,
        user_agent,
        referer,
        AnalyticsLogger::parseTrafficSource(traffic_header, referer),
        context->method,
        context->path,
        endpoint,
        callTypeForEndpoint(endpoint),
        status,
        duration_seconds * 1000.0);
}

void Server::sendHttpResponse(int client_fd, int status_code, const std::string &content_type, const std::string &body, const std::string &extra_headers)
{
    // Record the actual status code so processRequest can report the real
    // code to the metrics collector instead of a hardcoded 200.
    if (auto it = clients_.find(client_fd); it != clients_.end())
        it->second->last_status_code = status_code;

    static const std::map<int, std::string> STATUS_TEXTS = {
        {200, "OK"}, {201, "Created"}, {202, "Accepted"}, {301, "Moved Permanently"}, {400, "Bad Request"}, {401, "Unauthorized"}, {403, "Forbidden"}, {404, "Not Found"}, {405, "Method Not Allowed"}, {409, "Conflict"}, {413, "Payload Too Large"}, {429, "Too Many Requests"}, {500, "Internal Server Error"}, {502, "Bad Gateway"}, {503, "Service Unavailable"}};

    std::string status_text = STATUS_TEXTS.count(status_code) ? STATUS_TEXTS.at(status_code) : "Unknown";

    std::string response = fmt::format(
        "HTTP/1.1 {} {}\r\n"
        "Content-Type: {}\r\n"
        "{}"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Methods: GET, POST, PUT, DELETE, OPTIONS\r\n"
        // X-Client-Id / X-Traffic-Source / X-Referrer are sent by the SPA's
        // analyticsHeaders(). They are same-origin on the web, but the mobile
        // app (Capacitor) is cross-origin — its WebView origin is
        // https://localhost (Android) or capacitor://localhost (iOS) — so
        // without them here the browser fails the preflight and the request
        // never reaches a handler.
        "Access-Control-Allow-Headers: Content-Type, Authorization, X-API-Key, X-Client-Id, X-Traffic-Source, X-Referrer, X-Upload-Id, X-Chunk-Offset\r\n"
        "Access-Control-Expose-Headers: Retry-After\r\n"
        "Access-Control-Max-Age: 600\r\n"
        "Content-Length: {}\r\n"
        "Connection: close\r\n"
        "\r\n"
        "{}",
        status_code, status_text, content_type, extra_headers, body.length(), body);

    // Send with retry logic for partial sends
    const char *data = response.c_str();
    size_t remaining = response.length();
    size_t attempts = 0;

    while (remaining > 0 && attempts < MAX_SEND_ATTEMPTS)
    {
        ssize_t bytes_sent = send(client_fd, data, remaining, MSG_NOSIGNAL);

        if (bytes_sent == -1)
        {
            if (errno == EAGAIN || errno == EWOULDBLOCK)
            {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
                attempts++;
                continue;
            }
            LOG_ERROR("Failed to send response to client {}: {}", client_fd, strerror(errno));
            break;
        }

        data += bytes_sent;
        remaining -= bytes_sent;
        attempts = 0;
    }

    if (remaining == 0)
    {
        LOG_DEBUG("Sent {} bytes to client {}", response.length(), client_fd);
    }

    closeClient(client_fd);
}

void Server::sendFileResponse(int client_fd, const fs::path &file_path)
{
    LOG_DEBUG("Sending file: {} to client {}", file_path.string(), client_fd);

    std::ifstream file(file_path, std::ios::binary | std::ios::ate);
    if (!file)
    {
        sendErrorResponse(client_fd, 404, "File not found");
        return;
    }

    std::streamsize file_size = file.tellg();
    file.seekg(0, std::ios::beg);

    std::string mime_type = getMimeType(file_path.string());
    std::string headers = fmt::format(
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: {}\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Content-Length: {}\r\n"
        "Connection: close\r\n"
        "\r\n",
        mime_type, file_size);

    // Send headers
    if (send(client_fd, headers.c_str(), headers.length(), MSG_NOSIGNAL) == -1)
    {
        LOG_ERROR("Failed to send headers to client {}: {}", client_fd, strerror(errno));
        closeClient(client_fd);
        return;
    }

    // Send file in chunks
    std::vector<char> buffer(CHUNK_SIZE);
    size_t total_sent = 0;
    size_t attempts = 0;

    while (total_sent < static_cast<size_t>(file_size) && attempts < MAX_SEND_ATTEMPTS)
    {
        size_t remaining = static_cast<size_t>(file_size) - total_sent;
        size_t chunk_size = std::min(CHUNK_SIZE, remaining);

        file.read(buffer.data(), chunk_size);
        std::streamsize bytes_read = file.gcount();

        if (bytes_read <= 0)
            break;

        ssize_t bytes_sent = send(client_fd, buffer.data(), bytes_read, MSG_NOSIGNAL);

        if (bytes_sent == -1)
        {
            if (errno == EAGAIN || errno == EWOULDBLOCK)
            {
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
                attempts++;
                continue;
            }
            LOG_ERROR("Failed to send file chunk: {}", strerror(errno));
            break;
        }

        total_sent += bytes_sent;
        attempts = 0;
    }

    LOG_DEBUG("File transfer {}: {}/{} bytes",
              (total_sent == static_cast<size_t>(file_size)) ? "complete" : "incomplete",
              total_sent, file_size);

    closeClient(client_fd);
}

void Server::closeClient(int client_fd)
{
    if (auto it = clients_.find(client_fd); it != clients_.end())
    {
        MetricsCollector::instance().decrementActiveConnections();

        epoll_ctl(epoll_fd_, EPOLL_CTL_DEL, client_fd, nullptr);
        close(client_fd);

        // Clear the buffer to free memory
        it->second->buffer.clear();
        it->second->buffer.shrink_to_fit();

        clients_.erase(it);
        LOG_DEBUG("Client disconnected: fd={}", client_fd);
    }
}

// Helper methods
bool Server::isStaticAsset(const std::string &path) const
{
    return std::any_of(STATIC_EXTENSIONS.begin(), STATIC_EXTENSIONS.end(),
                       [&path](const std::string &ext)
                       {
                           return path.length() >= ext.length() &&
                                  path.compare(path.length() - ext.length(), ext.length(), ext) == 0;
                       });
}

bool Server::isApiEndpoint(const std::string &path) const
{
    return path.find("/api/") == 0;
}

void Server::sendErrorResponse(int client_fd, int status_code, const std::string &message)
{
    sendHttpResponse(client_fd, status_code, "application/json",
                     fmt::format(R"({{"error": "{}"}})", message));
}

// Route handlers
void Server::handleUpload(const std::shared_ptr<ClientContext> &context, const std::string &body)
{
    try
    {
        LOG_DEBUG("Handling upload request");

        auto content_type_it = context->headers.find("content-type");
        if (content_type_it == context->headers.end() ||
            content_type_it->second.find("multipart/form-data") == std::string::npos)
        {
            sendErrorResponse(context->fd, 400, "Expected multipart form data");
            return;
        }

        std::string boundary = extractBoundary(content_type_it->second);
        if (boundary.empty())
        {
            sendErrorResponse(context->fd, 400, "Invalid multipart data");
            return;
        }

        auto form_data = parseMultipartFormData(body, boundary);
        auto file_it = form_data.find("file");
        if (file_it == form_data.end() || file_it->second.empty())
        {
            sendErrorResponse(context->fd, 400, "No file provided");
            return;
        }

        std::string filename = form_data.contains("filename") ? form_data["filename"] : "uploaded_file";
        if (filename.empty())
        {
            filename = "uploaded_file";
        }

        if (!file_processor_ || !file_processor_->allowed_file(filename))
        {
            sendErrorResponse(context->fd, 400, "Invalid file type");
            return;
        }

        std::string task_id = handleUploadCommon(file_it->second, filename);
        LOG_INFO("Upload accepted from client {}, task_id: {}", context->fd, task_id);

        sendHttpResponse(context->fd, 202, "application/json",
                         fmt::format(R"({{"task_id": "{}"}})", task_id));
    }
    catch (const std::exception &e)
    {
        LOG_ERROR("Exception in handleUpload from client {}: {}", context->fd, e.what());
        sendErrorResponse(context->fd, 500, "Internal server error");
    }
}

void Server::handleReview(const std::shared_ptr<ClientContext> &context, const std::string &body)
{
    try
    {
        LOG_DEBUG("Handling review request");

        auto content_type_it = context->headers.find("content-type");
        if (content_type_it == context->headers.end() ||
            content_type_it->second.find("multipart/form-data") == std::string::npos)
        {
            sendErrorResponse(context->fd, 400, "Expected multipart form data");
            return;
        }

        std::string boundary = extractBoundary(content_type_it->second);
        if (boundary.empty())
        {
            sendErrorResponse(context->fd, 400, "Invalid multipart data");
            return;
        }

        auto form_data = parseMultipartFormData(body, boundary);

        auto file_it = form_data.find("file");
        if (file_it == form_data.end() || file_it->second.empty())
        {
            sendErrorResponse(context->fd, 400, "No file provided");
            return;
        }

        // self_score is required for this route (1-10 scale).
        double self_score = -1.0;
        auto score_it = form_data.find("self_score");
        if (score_it == form_data.end() || score_it->second.empty())
        {
            sendErrorResponse(context->fd, 400, "self_score is required");
            return;
        }
        {
            try
            {
                const std::string& raw = score_it->second;
                std::size_t consumed = 0;
                self_score = std::stod(raw, &consumed);
                // Reject NaN/inf and trailing garbage ("7abc", "nan", "1e999").
                if (consumed != raw.size() || !emotionai::ReviewScorer::isValidSelfScore(self_score))
                {
                    sendErrorResponse(context->fd, 400, "self_score must be a number between 1 and 10");
                    return;
                }
            }
            catch (...)
            {
                sendErrorResponse(context->fd, 400, "Invalid self_score value");
                return;
            }
        }

        std::string filename = form_data.contains("filename") ? form_data["filename"] : "uploaded_file";
        if (filename.empty())
            filename = "uploaded_file";

        // Review needs facial emotion output, so audio is not accepted here
        // (it never yields average_emotions and could never be scored).
        if (!file_processor_ || !file_processor_->allowed_visual_file(filename))
        {
            sendErrorResponse(context->fd, 400, "Review supports image and video files only");
            return;
        }

        std::string task_id = handleUploadCommon(file_it->second, filename, self_score);
        LOG_INFO("Review accepted from client {}, task_id: {}, self_score: {:.1f}",
                 context->fd, task_id, self_score);

        sendHttpResponse(context->fd, 202, "application/json",
                         fmt::format(R"({{"task_id": "{}"}})", task_id));
    }
    catch (const std::exception &e)
    {
        LOG_ERROR("Exception in handleReview from client {}: {}", context->fd, e.what());
        sendErrorResponse(context->fd, 500, "Internal server error");
    }
}

void Server::handleMetrics(const std::shared_ptr<ClientContext> &context)
{
    try
    {
        auto metrics = collectMetrics();
        sendHttpResponse(context->fd, 200, "text/plain; version=0.0.4", metrics);
    }
    catch (const std::exception &e)
    {
        LOG_ERROR("Metrics error: {}", e.what());
        sendErrorResponse(context->fd, 500, "Internal server error");
    }
}

void Server::handleProgress(const std::shared_ptr<ClientContext> &context)
{
    try
    {
        std::string task_id = context->params["task_id"];
        if (task_id.empty())
        {
            sendErrorResponse(context->fd, 400, "Task ID required");
            return;
        }

        auto &task_manager = TaskManager::instance();
        if (auto status = task_manager.get_task_status(task_id))
        {
            sendHttpResponse(context->fd, 200, "application/json", status->dump());
        }
        else
        {
            sendErrorResponse(context->fd, 404, "Task not found");
        }
    }
    catch (const std::exception &e)
    {
        LOG_ERROR("Exception in handleProgress: {}", e.what());
        sendErrorResponse(context->fd, 500, "Internal server error");
    }
}

void Server::handleBatchProgress(const std::shared_ptr<ClientContext> &context, const std::string &body)
{
    try
    {
        auto task_ids_json = nlohmann::json::parse(body);
        if (!task_ids_json.is_array())
        {
            sendErrorResponse(context->fd, 400, "Expected array of task IDs");
            return;
        }

        std::vector<std::string> task_ids;
        for (const auto &id : task_ids_json)
        {
            if (id.is_string())
            {
                task_ids.push_back(id.get<std::string>());
            }
        }

        if (task_ids.empty())
        {
            sendErrorResponse(context->fd, 400, "No task IDs provided");
            return;
        }

        auto &task_manager = TaskManager::instance();
        auto results = task_manager.batch_get_status(task_ids);

        nlohmann::json response;
        for (const auto &[task_id, status] : results)
        {
            response[task_id] = status;
        }

        sendHttpResponse(context->fd, 200, "application/json", response.dump());
    }
    catch (const nlohmann::json::parse_error &e)
    {
        LOG_ERROR("JSON parse error in batch progress: {}", e.what());
        sendErrorResponse(context->fd, 400, "Invalid JSON");
    }
    catch (const std::exception &e)
    {
        LOG_ERROR("Exception in handleBatchProgress: {}", e.what());
        sendErrorResponse(context->fd, 500, "Internal server error");
    }
}

void Server::handleSubmitApplication(const std::shared_ptr<ClientContext> &context, const std::string &body)
{
    try
    {
        std::string application_id = handleSubmitApplicationCommon(body);
        sendHttpResponse(context->fd, 201, "application/json",
                         fmt::format(R"({{"application_id": "{}"}})", application_id));
    }
    catch (const json::parse_error &e)
    {
        sendErrorResponse(context->fd, 400, "Invalid JSON");
    }
    catch (const std::exception &e)
    {
        LOG_ERROR("Error submitting application: {}", e.what());
        sendErrorResponse(context->fd, 500, "Internal server error");
    }
}

void Server::handleServeResult(const std::shared_ptr<ClientContext> &context)
{
    try
    {
        auto filename_it = context->params.find("filename");
        if (filename_it == context->params.end())
        {
            sendErrorResponse(context->fd, 400, "Filename required");
            return;
        }

        // Try to serve from shared storage first
        std::string storage_path = "results/" + filename_it->second;
        if (file_storage_->fileExists(storage_path))
        {
            // Serve from storage
            std::vector<uint8_t> file_content = file_storage_->readFileBinary(storage_path);
            if (!file_content.empty())
            {
                std::string content_str(file_content.begin(), file_content.end());
                std::string mime_type = getMimeType(filename_it->second);
                sendHttpResponse(context->fd, 200, mime_type, content_str);
                return;
            }
        }

        // Fallback to local filesystem for backward compatibility
        fs::path file_path = results_folder_ / filename_it->second;
        if (fs::exists(file_path) && fs::is_regular_file(file_path))
        {
            sendFileResponse(context->fd, file_path);
        }
        else
        {
            sendErrorResponse(context->fd, 404, "File not found");
        }
    }
    catch (const std::exception &e)
    {
        LOG_ERROR("Exception serving result file: {}", e.what());
        sendErrorResponse(context->fd, 500, "Internal server error");
    }
}

void Server::handleStorageInfo(const std::shared_ptr<ClientContext> &context)
{
    try
    {
        auto storage_info = file_storage_->getStorageInfo();
        sendHttpResponse(context->fd, 200, "application/json", storage_info.dump());
    }
    catch (const std::exception &e)
    {
        LOG_ERROR("Error getting storage info: {}", e.what());
        sendErrorResponse(context->fd, 500, "Internal server error");
    }
}

void Server::handleAnalyticsEvent(const std::shared_ptr<ClientContext> &context,
                                  const std::string &body)
{
    try
    {
        if (body.size() > 4096)
        {
            sendErrorResponse(context->fd, 413, "Event too large");
            return;
        }

        nlohmann::json payload;
        try
        {
            payload = nlohmann::json::parse(body);
        }
        catch (...)
        {
            sendErrorResponse(context->fd, 400, "Invalid JSON");
            return;
        }

        if (!payload.is_object())
        {
            sendErrorResponse(context->fd, 400, "Expected JSON object");
            return;
        }

        auto stringField = [&payload](const char *key) -> std::string
        {
            auto it = payload.find(key);
            return (it != payload.end() && it->is_string())
                       ? it->get<std::string>()
                       : std::string();
        };

        const std::string event_name = stringField("event");
        const std::string event_id = stringField("event_id");

        if (!isAllowedProductEvent(event_name))
        {
            sendErrorResponse(context->fd, 400, "Unknown event");
            return;
        }
        if (!isSafeCodeToken(event_id, 80))
        {
            sendErrorResponse(context->fd, 400, "Invalid event_id");
            return;
        }

        nlohmann::json raw_props = nlohmann::json::object();
        if (payload.contains("props"))
        {
            if (!payload["props"].is_object())
            {
                sendErrorResponse(context->fd, 400, "props must be an object");
                return;
            }
            raw_props = payload["props"];
        }
        const nlohmann::json props = sanitizeProductProps(raw_props);

        const std::string session_candidate = stringField("session_id");
        const std::string session_id =
            isSafeCodeToken(session_candidate, 64) ? session_candidate : std::string();
        const std::string ts_candidate = stringField("ts");
        const std::string client_ts =
            isSafeTimestamp(ts_candidate) ? ts_candidate : std::string();

        auto &analytics = AnalyticsLogger::instance();
        if (!analytics.enabled())
        {
            sendHttpResponse(context->fd, 200, "application/json", R"({"status":"disabled"})");
            return;
        }

        // Delivery retries reuse event_id; log each event once per week.
        if (dragonfly_manager_)
        {
            const long long first = dragonfly_manager_->incr_with_ttl(
                "analytics:event:" + event_id, 7 * 24 * 60 * 60);
            if (first < 0)
            {
                sendErrorResponse(context->fd, 503, "Analytics unavailable");
                return;
            }
            if (first > 1)
            {
                sendHttpResponse(context->fd, 200, "application/json",
                                 R"({"status":"duplicate"})");
                return;
            }
        }

        const std::string user_agent = headerValue(context->headers, "user-agent");
        const std::string client_id = headerValue(context->headers, "x-client-id");
        const std::string user_id =
            AnalyticsLogger::anonymousUserId(client_id, context->client_ip, user_agent);

        if (!analytics.logProductEvent(user_id, session_id, event_id, event_name, props, client_ts))
        {
            // The dedupe key was claimed above; release it so a retry can log
            // the event once the sink is writable again.
            if (dragonfly_manager_)
                dragonfly_manager_->del_raw("analytics:event:" + event_id);
            sendErrorResponse(context->fd, 503, "Analytics unavailable");
            return;
        }
        sendHttpResponse(context->fd, 200, "application/json", R"({"status":"ok"})");
    }
    catch (const std::exception &e)
    {
        LOG_ERROR("Exception in handleAnalyticsEvent: {}", e.what());
        sendErrorResponse(context->fd, 500, "Internal server error");
    }
}

void Server::handleHealthCheck(const std::shared_ptr<ClientContext> &context)
{
    sendHttpResponse(context->fd, 200, "application/json", R"({"status": "healthy"})");
}

void Server::handleServeStatic(const std::shared_ptr<ClientContext> &context)
{
    try
    {
        std::string filename = context->path.substr(8); // Remove "/static/"
        fs::path static_path = static_files_root_ / "static" / filename;

        if (fs::exists(static_path) && fs::is_regular_file(static_path))
        {
            sendFileResponse(context->fd, static_path);
        }
        else
        {
            sendErrorResponse(context->fd, 404, "File not found");
        }
    }
    catch (const std::exception &e)
    {
        LOG_ERROR("Exception serving static file: {}", e.what());
        sendErrorResponse(context->fd, 500, "Internal server error");
    }
}

void Server::handleServeCompass(const std::shared_ptr<ClientContext> &context)
{
    try
    {
        // Keep relative asset URLs (./assets/...) under /compass/.
        if (context->path == "/compass")
        {
            sendHttpResponse(context->fd, 301, "text/plain; charset=utf-8", "",
                             "Location: /compass/\r\n");
            return;
        }

        if (context->path.find("..") != std::string::npos)
        {
            sendErrorResponse(context->fd, 404, "Page not found");
            return;
        }

        // Serve an explicitly requested file (e.g. /compass/index.html) first;
        // everything else falls back to the Compass SPA entry point.
        fs::path requested = static_files_root_ / context->path.substr(1);
        if (fs::exists(requested) && fs::is_regular_file(requested))
        {
            sendFileResponse(context->fd, requested);
            return;
        }

        fs::path index_path = static_files_root_ / "compass" / "index.html";
        if (fs::exists(index_path))
        {
            sendFileResponse(context->fd, index_path);
        }
        else
        {
            sendErrorResponse(context->fd, 404, "Page not found");
        }
    }
    catch (const std::exception &e)
    {
        LOG_ERROR("Exception serving Compass file: {}", e.what());
        sendErrorResponse(context->fd, 500, "Internal server error");
    }
}

void Server::handleServeReactFile(const std::shared_ptr<ClientContext> &context)
{
    fs::path index_path = static_files_root_ / "index.html";
    if (fs::exists(index_path))
    {
        sendFileResponse(context->fd, index_path);
    }
    else
    {
        sendErrorResponse(context->fd, 404, "Page not found");
    }
}

void Server::handleRoot(const std::shared_ptr<ClientContext> &context)
{
    handleServeReactFile(context);
}

void Server::handleOptions(const std::shared_ptr<ClientContext> &context)
{
    sendHttpResponse(context->fd, 200, "application/json", R"({"status": "ok"})");
}

void Server::handleUploadBurnout(
    const std::shared_ptr<ClientContext> &context,
    const std::string &body)
{
    try {
        LOG_DEBUG("Handling burnout upload request");

        auto content_type_it = context->headers.find("content-type");
        if (content_type_it == context->headers.end() ||
            content_type_it->second.find("multipart/form-data") == std::string::npos) {
            sendErrorResponse(context->fd, 400, "Expected multipart form data");
            return;
        }

        std::string boundary = extractBoundary(content_type_it->second);
        if (boundary.empty()) {
            sendErrorResponse(context->fd, 400, "Invalid multipart data");
            return;
        }

        auto form_data = parseMultipartFormData(body, boundary);
        auto file_it = form_data.find("file");
        if (file_it == form_data.end() || file_it->second.empty()) {
            sendErrorResponse(context->fd, 400, "No file provided");
            return;
        }

        std::string filename = form_data.contains("filename") ? form_data["filename"] : "uploaded_file";
        if (filename.empty()) {
            filename = "uploaded_file";
        }

        if (!file_processor_ || !file_processor_->allowed_file(filename)) {
            sendErrorResponse(context->fd, 400, "Invalid file type");
            return;
        }

        // Use the burnout upload handler
        std::string task_id = handleUploadBurnoutCommon(file_it->second, filename);
        LOG_INFO("Burnout upload accepted from client {}, task_id: {}", context->fd, task_id);

        sendHttpResponse(context->fd, 202, "application/json",
                         fmt::format(R"({{"task_id": "{}", "mode": "burnout"}})", task_id));
    } catch (const std::exception &e) {
        LOG_ERROR("Exception in burnout upload from client {}: {}", context->fd, e.what());
        sendErrorResponse(context->fd, 500, "Internal server error");
    }
}

void Server::handleUploadExternalInfluence(
    const std::shared_ptr<ClientContext> &context,
    const std::string &body)
{
    try {
        LOG_DEBUG("Handling external influence upload request");

        auto content_type_it = context->headers.find("content-type");
        if (content_type_it == context->headers.end() ||
            content_type_it->second.find("multipart/form-data") == std::string::npos) {
            sendErrorResponse(context->fd, 400, "Expected multipart form data");
            return;
        }

        std::string boundary = extractBoundary(content_type_it->second);
        if (boundary.empty()) {
            sendErrorResponse(context->fd, 400, "Invalid multipart data");
            return;
        }

        auto form_data = parseMultipartFormData(body, boundary);
        auto file_it = form_data.find("file");
        if (file_it == form_data.end() || file_it->second.empty()) {
            sendErrorResponse(context->fd, 400, "No file provided");
            return;
        }

        std::string filename = form_data.contains("filename") ? form_data["filename"] : "uploaded_file";
        if (filename.empty()) {
            filename = "uploaded_file";
        }

        if (!file_processor_ || !file_processor_->allowed_file(filename)) {
            sendErrorResponse(context->fd, 400, "Invalid file type");
            return;
        }

        // Use the external influence upload handler
        std::string task_id = handleUploadExternalInfluenceCommon(file_it->second, filename);
        LOG_INFO("External influence upload accepted from client {}, task_id: {}", context->fd, task_id);

        sendHttpResponse(context->fd, 202, "application/json",
                         fmt::format(R"({{"task_id": "{}", "mode": "external_influence"}})", task_id));
    } catch (const std::exception &e) {
        LOG_ERROR("Exception in external influence upload from client {}: {}", context->fd, e.what());
        sendErrorResponse(context->fd, 500, "Internal server error");
    }
}

void Server::handleBurnoutAnalyze(
    const std::shared_ptr<ClientContext> &context,
    const std::string &body)
{
    try {
        LOG_DEBUG("Handling burnout analysis request");
        
        auto json_body = nlohmann::json::parse(body);
        
        std::string task_id = json_body.value("task_id", "");
        if (task_id.empty()) {
            sendErrorResponse(context->fd, 400, "task_id required");
            return;
        }
        
        // Get emotion result
        auto &task_manager = TaskManager::instance();
        auto emotion_result = task_manager.get_task_status(task_id);
        
        if (!emotion_result) {
            sendErrorResponse(context->fd, 404, "Task not found");
            return;
        }
        
        // Get baseline if user_id provided
        nlohmann::json baseline;
        if (json_body.contains("user_id")) {
            std::string user_id = json_body["user_id"];
            baseline = file_processor_->get_user_baseline(user_id);
        }
        
        // Run burnout analysis
        auto burnout_result = file_processor_->analyze_burnout_from_result(*emotion_result, baseline);
        
        sendHttpResponse(context->fd, 200, "application/json", burnout_result.toJson().dump());
        
    } catch (const nlohmann::json::parse_error &e) {
        LOG_ERROR("JSON parse error in burnout analyze: {}", e.what());
        sendErrorResponse(context->fd, 400, "Invalid JSON");
    } catch (const std::exception &e) {
        LOG_ERROR("Exception in burnout analyze: {}", e.what());
        sendErrorResponse(context->fd, 500, fmt::format("Internal server error: {}", e.what()));
    }
}

void Server::handleExternalInfluenceAnalyze(
    const std::shared_ptr<ClientContext> &context,
    const std::string &body)
{
    try {
        LOG_DEBUG("Handling external influence analysis request");
        
        auto json_body = nlohmann::json::parse(body);
        
        std::string task_id = json_body.value("task_id", "");
        if (task_id.empty()) {
            sendErrorResponse(context->fd, 400, "task_id required");
            return;
        }
        
        // Get the stored analysis envelope (fragment records etc.)
        auto &task_manager = TaskManager::instance();
        auto task_status = task_manager.get_task_status(task_id);
        
        if (!task_status || !task_status->contains("result") ||
            !(*task_status)["result"].is_object()) {
            sendErrorResponse(context->fd, 404, "Task not found");
            return;
        }
        
        const auto &envelope = (*task_status)["result"];
        if (envelope.value("type", "") != "audio_external_influence") {
            sendErrorResponse(context->fd, 400, "Task is not an external influence analysis");
            return;
        }
        if (!envelope.contains("fragments") || !envelope["fragments"].is_array()) {
            sendErrorResponse(context->fd, 400, "Task has no fragment records");
            return;
        }
        
        // Get baseline if user_id provided
        nlohmann::json baseline;
        if (json_body.contains("user_id") && json_body["user_id"].is_string()) {
            std::string user_id = json_body["user_id"];
            baseline = file_processor_->get_user_baseline(user_id);
        }
        
        // Optional context flags; unknown flags are ignored (analyzer warns)
        std::vector<std::string> context_flags;
        if (json_body.contains("context_flags") && json_body["context_flags"].is_array()) {
            for (const auto &flag : json_body["context_flags"]) {
                if (flag.is_string()) {
                    context_flags.push_back(flag.get<std::string>());
                }
            }
        }
        
        // Re-run the status logic on the stored fragments (no model re-run)
        auto response = file_processor_->analyze_external_influence(envelope, baseline, context_flags);
        
        sendHttpResponse(context->fd, 200, "application/json", response.dump());
        
    } catch (const nlohmann::json::parse_error &e) {
        LOG_ERROR("JSON parse error in external influence analyze: {}", e.what());
        sendErrorResponse(context->fd, 400, "Invalid JSON");
    } catch (const std::exception &e) {
        LOG_ERROR("Exception in external influence analyze: {}", e.what());
        sendErrorResponse(context->fd, 500, fmt::format("Internal server error: {}", e.what()));
    }
}

void Server::handleBurnoutBaseline(
    const std::shared_ptr<ClientContext> &context,
    const std::string &body)
{
    try {
        LOG_DEBUG("Handling burnout baseline save request");
        
        auto json_body = nlohmann::json::parse(body);

        // With device auth on, the identity comes from the Bearer token and any
        // client-supplied user_id is ignored. This is what stops one device
        // from overwriting another device's baseline.
        const auto &security = Config::instance().security();
        std::string user_id;
        if (security.device_auth_enabled) {
            if (context->device_user_id.empty()) {
                sendHttpResponse(context->fd, 401, "application/json",
                                 R"({"error":"device_token_required"})",
                                 "WWW-Authenticate: Bearer realm=\"device\"\r\n");
                return;
            }
            user_id = context->device_user_id;
            const std::string supplied = json_body.value("user_id", "");
            if (!supplied.empty() && supplied != user_id)
                LOG_WARN("Ignoring client-supplied user_id on baseline write");
        } else {
            user_id = json_body.value("user_id", "");
            if (user_id.empty()) {
                sendErrorResponse(context->fd, 400, "user_id required");
                return;
            }
        }
        
        if (!json_body.contains("baseline") || !json_body["baseline"].is_object()) {
            sendErrorResponse(context->fd, 400, "baseline object required");
            return;
        }
        
        // Save baseline
        if (!file_processor_ || !file_processor_->save_user_baseline(user_id, json_body["baseline"])) {
            sendErrorResponse(context->fd, 503, "Baseline storage unavailable");
            return;
        }
        
        sendHttpResponse(context->fd, 200, "application/json", 
                         R"({"status": "baseline_saved", "message": "Baseline saved successfully"})");
        
    } catch (const nlohmann::json::parse_error &e) {
        LOG_ERROR("JSON parse error in burnout baseline: {}", e.what());
        sendErrorResponse(context->fd, 400, "Invalid JSON");
    } catch (const std::exception &e) {
        LOG_ERROR("Exception in burnout baseline: {}", e.what());
        sendErrorResponse(context->fd, 500, fmt::format("Internal server error: {}", e.what()));
    }
}

void Server::handleBurnoutBaselineGet(
    const std::shared_ptr<ClientContext> &context)
{
    try {
        LOG_DEBUG("Handling burnout baseline get request");
        
        // With device auth on, the identity comes from the Bearer token; the
        // ?user_id query parameter is ignored (it stays supported for installs
        // with device_auth_enabled: false).
        const auto &security = Config::instance().security();
        std::string user_id;
        if (security.device_auth_enabled) {
            if (context->device_user_id.empty()) {
                sendHttpResponse(context->fd, 401, "application/json",
                                 R"({"error":"device_token_required"})",
                                 "WWW-Authenticate: Bearer realm=\"device\"\r\n");
                return;
            }
            user_id = context->device_user_id;
            if (auto it = context->params.find("user_id");
                it != context->params.end() && !it->second.empty() && it->second != user_id)
                LOG_WARN("Ignoring client-supplied user_id on baseline read");
        } else {
            auto user_id_it = context->params.find("user_id");
            if (user_id_it == context->params.end() || user_id_it->second.empty()) {
                sendErrorResponse(context->fd, 400, "user_id query parameter required");
                return;
            }
            user_id = user_id_it->second;
        }

        auto baseline = file_processor_->get_user_baseline(user_id);
        
        if (baseline.empty()) {
            sendErrorResponse(context->fd, 404, "Baseline not found for user");
            return;
        }
        
        nlohmann::json response = {
            {"user_id", user_id},
            {"baseline", baseline}
        };
        
        sendHttpResponse(context->fd, 200, "application/json", response.dump());
        
    } catch (const std::exception &e) {
        LOG_ERROR("Exception in burnout baseline get: {}", e.what());
        sendErrorResponse(context->fd, 500, fmt::format("Internal server error: {}", e.what()));
    }
}

// Focus camera session (EMO-17)
void Server::handleFocusSessionCreate(const std::shared_ptr<ClientContext> &context, const std::string &)
{
    try
    {
        const std::string session_id = FocusSessionManager::instance().createSession();
        // Expose the generated id to finalizeRequest so the analytics event for
        // this call carries the same session_id as the frame/close events.
        context->params["session_id"] = session_id;
        LOG_INFO("Focus session created: {}", session_id);
        sendHttpResponse(context->fd, 201, "application/json",
                         fmt::format(R"({{"session_id": "{}"}})", session_id));
    }
    catch (const std::exception &e)
    {
        LOG_ERROR("Failed to create focus session: {}", e.what());
        sendErrorResponse(context->fd, 500, "Internal server error");
    }
}

void Server::handleFocusFrame(const std::shared_ptr<ClientContext> &context, const std::string &body,
                              const std::string &session_id)
{
    try
    {
        if (!FocusSessionManager::instance().hasSession(session_id))
        {
            sendErrorResponse(context->fd, 404, "Focus session not found");
            return;
        }

        auto content_type_it = context->headers.find("content-type");
        if (content_type_it == context->headers.end() ||
            content_type_it->second.find("multipart/form-data") == std::string::npos)
        {
            sendErrorResponse(context->fd, 400, "Expected multipart form data");
            return;
        }

        const std::string boundary = extractBoundary(content_type_it->second);
        if (boundary.empty())
        {
            sendErrorResponse(context->fd, 400, "Invalid multipart data");
            return;
        }

        auto form_data = parseMultipartFormData(body, boundary);
        auto file_it = form_data.find("file");
        if (file_it == form_data.end() || file_it->second.empty())
        {
            sendErrorResponse(context->fd, 400, "No file provided");
            return;
        }

        std::vector<uint8_t> frame(file_it->second.begin(), file_it->second.end());
        auto *processor = file_processor_.get();

        // Score off the epoll thread and fold the result into the session.
        thread_pool_->enqueue([processor, session_id, frame = std::move(frame)]() mutable
                              {
            try
            {
                auto result = processor->process_image_frame(frame);
                FocusSessionManager::instance().addResult(session_id, result);
            }
            catch (const std::exception &e)
            {
                LOG_ERROR("Focus frame processing failed for session {}: {}", session_id, e.what());
            } });

        LOG_DEBUG("Focus frame queued for session {}", session_id);
        sendHttpResponse(context->fd, 202, "application/json",
                         fmt::format(R"({{"session_id": "{}", "queued": true}})", session_id));
    }
    catch (const std::exception &e)
    {
        LOG_ERROR("Exception in focus frame: {}", e.what());
        sendErrorResponse(context->fd, 500, "Internal server error");
    }
}

void Server::handleFocusSessionClose(const std::shared_ptr<ClientContext> &context, const std::string &session_id)
{
    FocusSessionManager::instance().closeSession(session_id);
    sendHttpResponse(context->fd, 200, "application/json", R"({"closed": true})");
}

void Server::handleFocusSessionGet(const std::shared_ptr<ClientContext> &context, const std::string &session_id)
{
    try
    {
        auto session = FocusSessionManager::instance().getSession(session_id);
        if (session.is_null())
        {
            sendErrorResponse(context->fd, 404, "Focus session not found");
            return;
        }
        sendHttpResponse(context->fd, 200, "application/json", session.dump());
    }
    catch (const std::exception &e)
    {
        LOG_ERROR("Exception in focus session get: {}", e.what());
        sendErrorResponse(context->fd, 500, "Internal server error");
    }
}

// Focus task breakdown (EMO-19). The AI receives only the task text and the
// block duration; camera frames never leave the Razuma core.
//
// Runs synchronously on the epoll thread. The curl call is bounded by
// ai.timeout_seconds (default 10 s) and ai.connect_timeout_seconds
// (default 5 s) so a hung model cannot stall the server for long. If the
// model is slow in practice, raise those limits in config.yaml.
void Server::handleFocusBreakdown(const std::shared_ptr<ClientContext> &context, const std::string &body)
{
    const auto start_time = std::chrono::steady_clock::now();

    // LLM-cost analytics: the model call is the only "tool" here, so it gets
    // its own event with token usage, attributed to the same anonymized user as
    // the surrounding HTTP request.
    const std::string user_agent = headerValue(context->headers, "user-agent");
    const std::string user_id = AnalyticsLogger::anonymousUserId(
        headerValue(context->headers, "x-client-id"), context->client_ip, user_agent);

    auto log_llm = [&](const std::string &session_id, const std::string &model,
                       int prompt_tokens, int completion_tokens, int total_tokens,
                       int status)
    {
        const double duration_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start_time).count();
        AnalyticsLogger::instance().logLlmCall(user_id, session_id, "focus_breakdown",
                                               model, prompt_tokens, completion_tokens,
                                               total_tokens, status, duration_ms);
    };

    try
    {
        const std::string model = Config::instance().ai().model;

        if (!Config::instance().ai().focusEnabled())
        {
            log_llm("", model, 0, 0, 0, 503);
            sendErrorResponse(context->fd, 503, "AI breakdown is disabled (ai.mode != ai)");
            return;
        }

        if (!ai_client_ || !ai_client_->isEnabled())
        {
            log_llm("", model, 0, 0, 0, 503);
            sendErrorResponse(context->fd, 503, "AI breakdown is not configured");
            return;
        }

        nlohmann::json request;
        try
        {
            request = nlohmann::json::parse(body);
        }
        catch (const nlohmann::json::exception &)
        {
            sendErrorResponse(context->fd, 400, "Invalid JSON");
            return;
        }

        const std::string text = request.value("text", "");
        const std::string duration = request.value("duration", "");
        const std::string lang = request.value("lang", "ru");
        const std::string session_id = request.value("session_id", "");

        if (text.empty())
        {
            sendErrorResponse(context->fd, 400, "text is required");
            return;
        }

        auto result = ai_client_->breakdownTask(text, duration, lang);
        if (result.is_null())
        {
            // The client falls back to its local templates on 502.
            log_llm(session_id, model, 0, 0, 0, 502);
            sendErrorResponse(context->fd, 502, "AI breakdown unavailable");
            return;
        }

        // Record token usage for cost tracking (aggregate + per-call event).
        int prompt_tokens = 0, completion_tokens = 0, total_tokens = 0;
        if (result.contains("usage"))
        {
            const auto &u = result["usage"];
            prompt_tokens = u.value("prompt_tokens", 0);
            completion_tokens = u.value("completion_tokens", 0);
            total_tokens = u.value("total_tokens", 0);
            MetricsCollector::instance().recordAiCall(prompt_tokens, completion_tokens,
                                                      total_tokens);
        }

        log_llm(session_id, model, prompt_tokens, completion_tokens, total_tokens, 200);
        sendHttpResponse(context->fd, 200, "application/json", result.dump());
    }
    catch (const std::exception &e)
    {
        LOG_ERROR("Exception in focus breakdown: {}", e.what());
        log_llm("", Config::instance().ai().model, 0, 0, 0, 500);
        sendErrorResponse(context->fd, 500, "Internal server error");
    }
}

// Local offline Russian text-emotion analysis. Runs synchronously on the epoll
// thread like the Focus breakdown; the text is never logged or forwarded to
// any external service.
void Server::handleTextAnalyze(const std::shared_ptr<ClientContext> &context, const std::string &body)
{
    try
    {
        if (!file_processor_ || !file_processor_->is_text_model_loaded())
        {
            sendErrorResponse(context->fd, 503, "Text emotion model not available");
            return;
        }

        nlohmann::json request;
        try
        {
            request = nlohmann::json::parse(body);
        }
        catch (const nlohmann::json::exception &)
        {
            sendErrorResponse(context->fd, 400, "Invalid JSON");
            return;
        }

        if (!request.is_object() || !request.contains("text") || !request["text"].is_string())
        {
            sendErrorResponse(context->fd, 400, "text is required");
            return;
        }

        const std::string text = request["text"].get<std::string>();
        if (text.find_first_not_of(" \t\r\n") == std::string::npos)
        {
            sendErrorResponse(context->fd, 400, "text is required");
            return;
        }

        const auto max_chars = static_cast<std::size_t>(
            std::max(1, Config::instance().text().max_input_chars));
        if (text.size() > max_chars * 4)
        {
            // Hard byte cap before any UTF-8/tokenization work. The analyzer
            // itself trims to max_input_chars characters and reports
            // `truncated: true`.
            sendErrorResponse(context->fd, 413, "Text is too long");
            return;
        }

        auto result = file_processor_->analyze_text(text);
        if (result.contains("error"))
        {
            const std::string error_type = result.value("error_type", "");
            const int status = error_type == "validation" ? 400 : 500;
            sendErrorResponse(context->fd, status, result.value("error", "Text analysis failed"));
            return;
        }

        sendHttpResponse(context->fd, 200, "application/json", result.dump());
    }
    catch (const std::exception &e)
    {
        LOG_ERROR("Exception in text analysis: {}", e.what());
        sendErrorResponse(context->fd, 500, "Internal server error");
    }
}

// ---------------------------------------------------------------------------
// Security helpers
// ---------------------------------------------------------------------------

bool Server::tokenEquals(const std::string &presented, const std::string &expected)
{
    // Constant-time comparison: never short-circuit on the first differing byte.
    if (presented.size() != expected.size())
        return false;
    unsigned char diff = 0;
    for (std::size_t i = 0; i < presented.size(); ++i)
        diff |= static_cast<unsigned char>(presented[i] ^ expected[i]);
    return diff == 0;
}

std::string Server::bearerToken(const std::shared_ptr<ClientContext> &context)
{
    const auto it = context->headers.find("authorization");
    if (it == context->headers.end())
        return "";
    static const std::string prefix = "Bearer ";
    if (it->second.rfind(prefix, 0) != 0)
        return "";
    return it->second.substr(prefix.size());
}

bool Server::isAuthorized(const std::shared_ptr<ClientContext> &context) const
{
    const auto &security = Config::instance().security();
    if (security.api_token.empty())
        return true; // auth disabled

    // Only the API is protected; pages and static assets stay public.
    if (context->path.rfind("/api/", 0) != 0)
        return true;

    for (const auto &exempt : security.exempt_paths)
    {
        if (exempt.empty())
            continue;
        // Exact match, or a path *below* it ("/api/results/<id>"). A bare
        // prefix match would also exempt an unrelated "/api/healthz".
        if (context->path == exempt ||
            (context->path.size() > exempt.size() &&
             context->path.compare(0, exempt.size(), exempt) == 0 &&
             context->path[exempt.size()] == '/'))
            return true;
    }

    // The app token travels in X-API-Key; Authorization is reserved for the
    // per-device token. Fall back to Authorization only when X-API-Key is
    // absent, for older clients that put the shared token there.
    std::string presented;
    if (auto it = context->headers.find("x-api-key"); it != context->headers.end())
    {
        presented = it->second;
    }
    if (presented.empty())
    {
        if (auto it = context->headers.find("authorization"); it != context->headers.end())
        {
            static const std::string bearer = "Bearer ";
            presented = it->second.rfind(bearer, 0) == 0 ? it->second.substr(bearer.size())
                                                         : it->second;
        }
    }

    return tokenEquals(presented, security.api_token);
}

namespace
{
    // Exact match, or IPv4 CIDR ("10.0.0.0/8"). IPv6 entries such as "::1" are
    // matched exactly; the listener is IPv4, so CIDR support for IPv6 is not
    // needed.
    bool ipMatchesRule(const std::string &ip, const std::string &rule)
    {
        if (ip.empty() || rule.empty())
            return false;

        const auto slash = rule.find('/');
        if (slash == std::string::npos)
            return ip == rule;

        in_addr ip_addr{};
        in_addr net_addr{};
        if (inet_pton(AF_INET, ip.c_str(), &ip_addr) != 1)
            return false;
        if (inet_pton(AF_INET, rule.substr(0, slash).c_str(), &net_addr) != 1)
            return false;

        int prefix = -1;
        try
        {
            prefix = std::stoi(rule.substr(slash + 1));
        }
        catch (const std::exception &)
        {
            return false;
        }
        if (prefix < 0 || prefix > 32)
            return false;

        const uint32_t mask = prefix == 0 ? 0u : (0xFFFFFFFFu << (32 - prefix));
        return (ntohl(ip_addr.s_addr) & mask) == (ntohl(net_addr.s_addr) & mask);
    }

    bool peerIsTrustedProxy(const std::string &ip)
    {
        for (const auto &rule : Config::instance().security().trusted_proxies)
        {
            if (ipMatchesRule(ip, rule))
                return true;
        }
        return false;
    }

    // UTC day stamp (YYYYMMDD) for the daily device-identity counter.
    std::string utcDay()
    {
        const std::time_t now = std::time(nullptr);
        std::tm tm{};
        gmtime_r(&now, &tm);
        char buffer[16] = {0};
        std::strftime(buffer, sizeof(buffer), "%Y%m%d", &tm);
        return buffer;
    }
}

std::string Server::clientKey(const std::shared_ptr<ClientContext> &context) const
{
    const auto &security = Config::instance().security();
    // Honor a forwarding header only when the direct peer really is one of the
    // trusted proxies; otherwise a public client could rotate the header to
    // get a fresh bucket per request.
    if (security.trust_proxy_headers && peerIsTrustedProxy(context->client_ip))
    {
        auto trim = [](std::string value)
        {
            value.erase(0, value.find_first_not_of(" \t"));
            value.erase(value.find_last_not_of(" \t") + 1);
            return value;
        };
        if (auto it = context->headers.find("x-forwarded-for"); it != context->headers.end())
        {
            const auto comma = it->second.find(',');
            const std::string first = trim(it->second.substr(0, comma));
            if (!first.empty())
                return first;
        }
        if (auto it = context->headers.find("x-real-ip"); it != context->headers.end())
        {
            const std::string ip = trim(it->second);
            if (!ip.empty())
                return ip;
        }
    }
    return context->client_ip.empty() ? std::string("unknown") : context->client_ip;
}

// ---------------------------------------------------------------------------
// Resumable upload (init -> chunk* -> complete)
// ---------------------------------------------------------------------------

namespace
{
    long long currentMillis()
    {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
                   std::chrono::system_clock::now().time_since_epoch())
            .count();
    }
}

void Server::pruneUploadSessionsLocked(long long now_ms)
{
    constexpr long long kSessionTtlMs = 60LL * 60LL * 1000LL; // 1 hour
    for (auto it = upload_sessions_.begin(); it != upload_sessions_.end();)
    {
        if (now_ms - it->second.created_ms > kSessionTtlMs)
        {
            std::error_code ec;
            fs::remove(it->second.temp_path, ec);
            it = upload_sessions_.erase(it);
        }
        else
        {
            ++it;
        }
    }
}

void Server::cleanupUploadSessions()
{
    std::lock_guard<std::mutex> lock(upload_sessions_mutex_);
    for (auto &entry : upload_sessions_)
    {
        std::error_code ec;
        fs::remove(entry.second.temp_path, ec);
    }
    upload_sessions_.clear();

    // Remove orphaned parts left by an unclean shutdown.
    if (upload_temp_dir_.empty())
        return;
    std::error_code ec;
    if (!fs::exists(upload_temp_dir_, ec))
        return;
    for (const auto &entry : fs::directory_iterator(upload_temp_dir_, ec))
    {
        if (entry.is_regular_file())
        {
            std::error_code rm_ec;
            fs::remove(entry.path(), rm_ec);
        }
    }
}

void Server::handleUploadInit(const std::shared_ptr<ClientContext> &context, const std::string &body)
{
    try
    {
        json request;
        try
        {
            request = json::parse(body);
        }
        catch (const json::exception &)
        {
            sendErrorResponse(context->fd, 400, "Invalid JSON");
            return;
        }

        // Validate types before reading: `json::value` throws on a type
        // mismatch, which would surface as a 500 for a malformed client.
        if (!request.is_object())
        {
            sendErrorResponse(context->fd, 400, "Expected a JSON object");
            return;
        }
        if (!request.contains("filename") || !request["filename"].is_string() ||
            !request.contains("size") || !request["size"].is_number_integer())
        {
            sendErrorResponse(context->fd, 400, "filename and an integer size are required");
            return;
        }
        if (request.contains("mode") && !request["mode"].is_string())
        {
            sendErrorResponse(context->fd, 400, "mode must be a string");
            return;
        }
        if (request.contains("self_score") && !request["self_score"].is_number())
        {
            sendErrorResponse(context->fd, 400, "self_score must be a number");
            return;
        }

        const std::string filename = request["filename"].get<std::string>();
        const std::string mode = request.value("mode", std::string("standard"));
        const double self_score = request.value("self_score", -1.0);
        const long long declared_size = request["size"].get<long long>();

        if (filename.empty())
        {
            sendErrorResponse(context->fd, 400, "filename is required");
            return;
        }
        if (declared_size <= 0)
        {
            sendErrorResponse(context->fd, 400, "size is required");
            return;
        }

        auto &config = Config::instance();
        if (declared_size > static_cast<long long>(config.app().max_content_length))
        {
            sendErrorResponse(context->fd, 413, "File exceeds the configured size limit");
            return;
        }

        static const std::set<std::string> kModes = {"standard", "burnout", "external_influence", "review"};
        if (kModes.find(mode) == kModes.end())
        {
            sendErrorResponse(context->fd, 400, "Unknown upload mode");
            return;
        }

        if (!file_processor_)
        {
            sendErrorResponse(context->fd, 500, "Server not ready");
            return;
        }
        if (mode == "review")
        {
            if (!file_processor_->allowed_visual_file(filename))
            {
                sendErrorResponse(context->fd, 400, "Review supports image and video files only");
                return;
            }
            if (!emotionai::ReviewScorer::isValidSelfScore(self_score))
            {
                sendErrorResponse(context->fd, 400, "self_score must be a number between 1 and 10");
                return;
            }
        }
        else if (!file_processor_->allowed_file(filename))
        {
            sendErrorResponse(context->fd, 400, "Invalid file type");
            return;
        }

        const std::string upload_id = DragonflyManager::generate_uuid();
        const fs::path temp_path = upload_temp_dir_ / (upload_id + ".part");

        fs::create_directories(upload_temp_dir_);
        std::ofstream temp(temp_path, std::ios::binary | std::ios::trunc);
        if (!temp)
        {
            LOG_ERROR("Failed to create temp file for upload session: {}", temp_path.string());
            sendErrorResponse(context->fd, 500, "Failed to create upload session");
            return;
        }
        temp.close();

        const long long now_ms = currentMillis();
        {
            std::lock_guard<std::mutex> lock(upload_sessions_mutex_);
            pruneUploadSessionsLocked(now_ms);

            UploadSession session;
            session.mode = mode;
            session.filename = filename;
            session.expected_size = static_cast<std::size_t>(declared_size);
            session.received = 0;
            session.self_score = self_score;
            session.created_ms = now_ms;
            session.temp_path = temp_path;
            upload_sessions_[upload_id] = std::move(session);
        }

        const int chunk_size = std::max(1, std::min(config.app().upload_chunk_size,
                                                    config.app().max_content_length));
        LOG_INFO("Upload session {} created: {} ({} bytes, mode={})",
                 upload_id, filename, declared_size, mode);
        sendHttpResponse(context->fd, 201, "application/json",
                         fmt::format(R"({{"upload_id":"{}","chunk_size":{},"received":0,"size":{}}})",
                                     upload_id, chunk_size, declared_size));
    }
    catch (const std::exception &e)
    {
        LOG_ERROR("Exception in upload init: {}", e.what());
        sendErrorResponse(context->fd, 500, "Internal server error");
    }
}

void Server::handleUploadChunk(const std::shared_ptr<ClientContext> &context, const std::string &body)
{
    try
    {
        auto id_it = context->headers.find("x-upload-id");
        auto offset_it = context->headers.find("x-chunk-offset");
        if (id_it == context->headers.end() || id_it->second.empty())
        {
            sendErrorResponse(context->fd, 400, "X-Upload-Id header is required");
            return;
        }
        if (offset_it == context->headers.end())
        {
            sendErrorResponse(context->fd, 400, "X-Chunk-Offset header is required");
            return;
        }

        std::size_t offset = 0;
        try
        {
            offset = static_cast<std::size_t>(std::stoull(offset_it->second));
        }
        catch (const std::exception &)
        {
            sendErrorResponse(context->fd, 400, "Invalid X-Chunk-Offset");
            return;
        }

        const auto &config = Config::instance();
        const std::size_t max_chunk =
            static_cast<std::size_t>(std::max(config.app().upload_chunk_size, 1)) + 1024;
        if (body.empty())
        {
            sendErrorResponse(context->fd, 400, "Empty chunk");
            return;
        }
        if (body.size() > max_chunk)
        {
            sendErrorResponse(context->fd, 413, "Chunk too large");
            return;
        }

        std::lock_guard<std::mutex> lock(upload_sessions_mutex_);
        auto it = upload_sessions_.find(id_it->second);
        if (it == upload_sessions_.end())
        {
            sendErrorResponse(context->fd, 404, "Upload session not found");
            return;
        }

        UploadSession &session = it->second;
        if (offset != session.received)
        {
            // The client is out of sync (e.g. it retried a chunk the server
            // already stored). Tell it exactly where to resume.
            sendHttpResponse(context->fd, 409, "application/json",
                             fmt::format(R"({{"error":"Unexpected offset","received":{}}})",
                                         session.received));
            return;
        }
        if (session.received + body.size() > session.expected_size)
        {
            sendErrorResponse(context->fd, 413, "Chunk exceeds the declared file size");
            return;
        }

        std::ofstream out(session.temp_path, std::ios::binary | std::ios::app);
        if (!out)
        {
            LOG_ERROR("Failed to open temp file for upload {}: {}",
                      id_it->second, session.temp_path.string());
            sendErrorResponse(context->fd, 500, "Failed to store chunk");
            return;
        }
        out.write(body.data(), static_cast<std::streamsize>(body.size()));
        out.close();
        if (!out)
        {
            LOG_ERROR("Failed to write chunk for upload {}", id_it->second);
            sendErrorResponse(context->fd, 500, "Failed to store chunk");
            return;
        }

        session.received += body.size();
        sendHttpResponse(context->fd, 200, "application/json",
                         fmt::format(R"({{"upload_id":"{}","received":{},"size":{}}})",
                                     id_it->second, session.received, session.expected_size));
    }
    catch (const std::exception &e)
    {
        LOG_ERROR("Exception in upload chunk: {}", e.what());
        sendErrorResponse(context->fd, 500, "Internal server error");
    }
}

void Server::handleUploadComplete(const std::shared_ptr<ClientContext> &context, const std::string &body)
{
    try
    {
        json request;
        try
        {
            request = json::parse(body);
        }
        catch (const json::exception &)
        {
            sendErrorResponse(context->fd, 400, "Invalid JSON");
            return;
        }

        if (!request.is_object() || !request.contains("upload_id") ||
            !request["upload_id"].is_string() || request["upload_id"].get<std::string>().empty())
        {
            sendErrorResponse(context->fd, 400, "upload_id is required");
            return;
        }
        const std::string upload_id = request["upload_id"].get<std::string>();

        UploadSession session;
        {
            std::lock_guard<std::mutex> lock(upload_sessions_mutex_);
            auto it = upload_sessions_.find(upload_id);
            if (it == upload_sessions_.end())
            {
                sendErrorResponse(context->fd, 404, "Upload session not found");
                return;
            }
            session = it->second;
        }

        if (session.received != session.expected_size)
        {
            sendHttpResponse(context->fd, 409, "application/json",
                             fmt::format(R"({{"error":"Upload incomplete","received":{},"size":{}}})",
                                         session.received, session.expected_size));
            return;
        }

        std::string task_id;
        try
        {
            task_id = submitFileFromPath(session.temp_path, session.filename,
                                         session.mode, session.self_score);
        }
        catch (const std::exception &e)
        {
            LOG_ERROR("Failed to finalize upload {}: {}", upload_id, e.what());
            std::error_code rm_ec;
            fs::remove(session.temp_path, rm_ec);
            std::lock_guard<std::mutex> lock(upload_sessions_mutex_);
            upload_sessions_.erase(upload_id);
            sendErrorResponse(context->fd, 500, "Failed to finalize upload");
            return;
        }

        {
            std::lock_guard<std::mutex> lock(upload_sessions_mutex_);
            upload_sessions_.erase(upload_id);
        }
        // The temp part is handed to the enqueued finalization job, which
        // deletes it after the storage/local copies (see submitFileFromPath).

        LOG_INFO("Upload {} completed ({} bytes, mode={}), task_id: {}",
                 upload_id, session.expected_size, session.mode, task_id);
        sendHttpResponse(context->fd, 202, "application/json",
                         fmt::format(R"({{"task_id":"{}","mode":"{}"}})", task_id, session.mode));
    }
    catch (const std::exception &e)
    {
        LOG_ERROR("Exception in upload complete: {}", e.what());
        sendErrorResponse(context->fd, 500, "Internal server error");
    }
}

void Server::handleUploadAbort(const std::shared_ptr<ClientContext> &context, const std::string &body)
{
    try
    {
        json request;
        try
        {
            request = json::parse(body);
        }
        catch (const json::exception &)
        {
            sendErrorResponse(context->fd, 400, "Invalid JSON");
            return;
        }

        if (!request.is_object() || !request.contains("upload_id") ||
            !request["upload_id"].is_string() || request["upload_id"].get<std::string>().empty())
        {
            sendErrorResponse(context->fd, 400, "upload_id is required");
            return;
        }
        const std::string upload_id = request["upload_id"].get<std::string>();

        {
            std::lock_guard<std::mutex> lock(upload_sessions_mutex_);
            auto it = upload_sessions_.find(upload_id);
            if (it != upload_sessions_.end())
            {
                std::error_code ec;
                fs::remove(it->second.temp_path, ec);
                upload_sessions_.erase(it);
            }
        }

        sendHttpResponse(context->fd, 200, "application/json", R"({"aborted": true})");
    }
    catch (const std::exception &e)
    {
        LOG_ERROR("Exception in upload abort: {}", e.what());
        sendErrorResponse(context->fd, 500, "Internal server error");
    }
}

// Device identity: POST /api/auth/device issues an opaque token bound to a
// server-generated user id; the client stores it and sends it as a Bearer token.
// Only SHA-256(token) is stored, so the database never contains usable tokens.
void Server::handleDeviceAuthCreate(const std::shared_ptr<ClientContext> &context, const std::string &)
{
    try
    {
        const auto &security = Config::instance().security();
        if (!security.device_auth_enabled || !device_auth_)
        {
            sendErrorResponse(context->fd, 503, "Device auth is disabled");
            return;
        }

        // Token minting is cheap but unbounded; keep it well below the general
        // per-IP budget so a script cannot fill Dragonfly with identities.
        if (device_issue_limiter_)
        {
            const double retry_after =
                device_issue_limiter_->allow(clientKey(context) + ":device");
            if (retry_after > 0.0)
            {
                const int seconds = std::max(1, static_cast<int>(std::ceil(retry_after)));
                sendHttpResponse(context->fd, 429, "application/json",
                                 fmt::format(R"({{"error":"Too many requests","retry_after":{}}})", seconds),
                                 fmt::format("Retry-After: {}\r\n", seconds));
                return;
            }
        }

        // Global daily ceiling, independent of the per-IP bucket: bounds the
        // number of live identities even when `api_token` is empty and an
        // attacker rotates source addresses. The counter is date-scoped and
        // expires on its own.
        if (security.device_issue_daily_limit > 0)
        {
            const long long issued = dragonfly_manager_
                                         ? dragonfly_manager_->incr_with_ttl(
                                               "device:mint:" + utcDay(), 90000)
                                         : -1;
            if (issued < 0)
            {
                sendErrorResponse(context->fd, 503, "Device identity is unavailable");
                return;
            }
            if (issued > security.device_issue_daily_limit)
            {
                LOG_WARN("Daily device identity limit reached ({})",
                         security.device_issue_daily_limit);
                sendHttpResponse(context->fd, 429, "application/json",
                                 R"({"error":"device_identity_quota_exhausted"})",
                                 "Retry-After: 3600\r\n");
                return;
            }
        }

        std::string user_id;
        const std::string token = device_auth_->issue(user_id);
        if (token.empty() || user_id.empty())
        {
            sendErrorResponse(context->fd, 503, "Device identity is unavailable");
            return;
        }

        LOG_INFO("Issued device identity {} from {}", user_id, clientKey(context));
        sendHttpResponse(context->fd, 201, "application/json",
                         fmt::format(R"({{"device_token":"{}","user_id":"{}","expires_in":{}}})",
                                     token, user_id, security.device_token_ttl_seconds));
    }
    catch (const std::exception &e)
    {
        LOG_ERROR("Exception in device auth create: {}", e.what());
        sendErrorResponse(context->fd, 500, "Internal server error");
    }
}

void Server::handleDeviceAuthRevoke(const std::shared_ptr<ClientContext> &context, const std::string &)
{
    try
    {
        const auto &security = Config::instance().security();
        if (!security.device_auth_enabled || !device_auth_)
        {
            sendErrorResponse(context->fd, 503, "Device auth is disabled");
            return;
        }

        const std::string token = bearerToken(context);
        if (token.empty())
        {
            sendHttpResponse(context->fd, 401, "application/json",
                             R"({"error":"device_token_required"})",
                             "WWW-Authenticate: Bearer realm=\"device\"\r\n");
            return;
        }

        const std::string user_id = device_auth_->revoke(token);
        if (user_id.empty())
        {
            sendHttpResponse(context->fd, 401, "application/json",
                             R"({"error":"invalid_device_token"})",
                             "WWW-Authenticate: Bearer realm=\"device\"\r\n");
            return;
        }

        // Also drop the derived profile data: "revoke" is the app's data-delete.
        const bool baseline_deleted =
            file_processor_ && file_processor_->delete_user_baseline(user_id);

        LOG_INFO("Revoked device identity {} (baseline deleted: {})", user_id, baseline_deleted);
        sendHttpResponse(context->fd, 200, "application/json",
                         fmt::format(R"({{"revoked":true,"baseline_deleted":{}}})",
                                     baseline_deleted ? "true" : "false"));
    }
    catch (const std::exception &e)
    {
        LOG_ERROR("Exception in device auth revoke: {}", e.what());
        sendErrorResponse(context->fd, 500, "Internal server error");
    }
}

// Persist a locally assembled file and enqueue the same processing the
// one-shot upload path uses. Kept separate so the existing handlers stay
// untouched.
std::string Server::submitFileFromPath(const fs::path &local_source, const std::string &filename,
                                       const std::string &mode, double self_score)
{
    const std::string task_id = DragonflyManager::generate_uuid();

    std::string extension = ".bin";
    if (const size_t dot_pos = filename.find_last_of('.'); dot_pos != std::string::npos)
        extension = filename.substr(dot_pos);

    const std::string safe_filename = task_id + extension;
    const std::string storage_path = "uploads/" + safe_filename;
    const fs::path local_path = upload_folder_ / safe_filename;

    // Give /api/progress something to return immediately (the client polls right
    // after the 202). This one status write is far cheaper than blocking the
    // epoll loop on the file copies below.
    auto timestamp = []()
    {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
                   std::chrono::system_clock::now().time_since_epoch())
            .count();
    };
    TaskManager::instance().set_task_status(task_id, {
        {"task_id", task_id}, {"progress", 0}, {"message", "Preparing uploaded file"},
        {"error", nullptr}, {"complete", false}, {"mode", mode},
        {"instance_id", instance_id_}, {"storage_path", storage_path},
        {"timestamp", timestamp()}});

    // Capture the storage shared_ptr and paths by value: the job must not touch
    // `this`, which may be destroyed while the pool drains.
    auto storage = file_storage_;
    auto *file_processor = file_processor_.get();
    const std::string instance_id = instance_id_;

    thread_pool_->enqueue([storage, file_processor, task_id, local_source, filename,
                           local_path, safe_filename, storage_path, mode, self_score,
                           instance_id]()
                          {
        auto &task_manager = TaskManager::instance();
        auto now = []()
        {
            return std::chrono::duration_cast<std::chrono::milliseconds>(
                       std::chrono::system_clock::now().time_since_epoch())
                .count();
        };

        auto mark_failed = [&](const std::string &message)
        {
            try
            {
                task_manager.set_task_status(task_id, {
                    {"task_id", task_id}, {"progress", 0}, {"message", "Processing failed"},
                    {"error", message}, {"complete", true}, {"mode", mode},
                    {"instance_id", instance_id}, {"storage_path", storage_path},
                    {"timestamp", now()}});
            }
            catch (const std::exception &db_error)
            {
                LOG_ERROR("Failed to update error status for task {}: {}", task_id, db_error.what());
            }
        };

        // Heavy I/O runs here, not on the event loop. A 300 MB upload used to
        // block every connection for the duration of two full copies.
        try
        {
            LOG_INFO("Saving resumable upload to storage: {} (original: {})",
                     storage_path, filename);
            if (!storage->saveFileFromPath(local_source.string(), storage_path))
                throw std::runtime_error("Failed to save uploaded file to storage");
            if (!storage->fileExists(storage_path))
                throw std::runtime_error("Failed to verify uploaded file in storage");

            std::error_code copy_ec;
            fs::create_directories(local_path.parent_path());
            fs::copy_file(local_source, local_path, fs::copy_options::overwrite_existing, copy_ec);
            if (copy_ec)
                throw std::runtime_error("Failed to prepare file for processing: " + copy_ec.message());
        }
        catch (const std::exception &e)
        {
            LOG_ERROR("Failed to prepare upload for task {}: {}", task_id, e.what());
            // Do not leave a half-written object behind.
            try
            {
                storage->deleteFile(storage_path);
            }
            catch (...)
            {
            }
            mark_failed(e.what());
            std::error_code rm_ec;
            fs::remove(local_source, rm_ec);
            return;
        }

        try
        {
            if (mode == "burnout" || mode == "external_influence")
            {
                task_manager.set_task_status(task_id, {
                    {"task_id", task_id}, {"progress", 10},
                    {"message", mode == "burnout" ? "Processing audio for burnout analysis"
                                                  : "Processing audio for external influence analysis"},
                    {"error", nullptr}, {"complete", false}, {"mode", mode},
                    {"instance_id", instance_id}, {"storage_path", storage_path},
                    {"timestamp", now()}});

                if (mode == "burnout")
                {
                    auto result = file_processor->process_audio_with_burnout(
                        task_id, local_path.string(), safe_filename);
                    task_manager.set_task_status(task_id, {
                        {"task_id", task_id}, {"progress", 100},
                        {"message", "Burnout analysis complete"},
                        {"error", nullptr}, {"complete", true}, {"mode", "burnout"},
                        {"instance_id", instance_id}, {"storage_path", storage_path},
                        {"type", "audio_burnout"}, {"result", result},
                        {"duration", result.value("duration", 0.0)},
                        {"sample_rate", result.value("sample_rate", 0)},
                        {"timestamp", now()}});
                }
                else
                {
                    auto result = file_processor->process_external_influence(
                        task_id, local_path.string(), safe_filename);
                    task_manager.set_task_status(task_id, {
                        {"task_id", task_id}, {"progress", 100},
                        {"message", "External influence analysis complete"},
                        {"error", nullptr}, {"complete", true}, {"mode", "external_influence"},
                        {"instance_id", instance_id}, {"storage_path", storage_path},
                        {"type", "audio_external_influence"}, {"result", result},
                        {"duration", result.value("duration", 0.0)},
                        {"sample_rate", result.value("sample_rate", 0)},
                        {"timestamp", now()}});
                }
            }
            else
            {
                // standard / review
                nlohmann::json init_status = {
                    {"task_id", task_id}, {"progress", 0},
                    {"message", "Starting file processing"},
                    {"error", nullptr}, {"complete", false}, {"mode", "batch"},
                    {"instance_id", instance_id}, {"storage_path", storage_path},
                    {"timestamp", now()}};
                if (emotionai::ReviewScorer::isValidSelfScore(self_score))
                    init_status["self_score"] = self_score;

                task_manager.set_task_status(task_id, init_status);
                file_processor->process_file(task_id, local_path.string(), safe_filename, self_score);
            }

            LOG_INFO("Processing completed for task: {}", task_id);
        }
        catch (const std::exception &e)
        {
            LOG_ERROR("Processing failed for task {}: {}", task_id, e.what());
            mark_failed(e.what());
        }

        // The temp part is owned by this job; the handler must not delete it.
        std::error_code rm_ec;
        fs::remove(local_source, rm_ec);
    });

    return task_id;
}

// Common handlers
std::string Server::handleUploadCommon(const std::string &file_content, 
                                          const std::string &filename,
                                          double self_score)
{
    auto &config = Config::instance();
    std::string task_id = DragonflyManager::generate_uuid();
    
    // Get extension
    std::string extension;
    size_t dot_pos = filename.find_last_of('.');
    if (dot_pos != std::string::npos) {
        extension = filename.substr(dot_pos);
    } else {
        extension = ".bin";
    }
    
    std::string safe_filename = task_id + extension;
    std::string storage_path = "uploads/" + safe_filename;
    
    LOG_INFO("Saving file to storage: {} (original: {})", storage_path, filename);
    LOG_INFO("Storage base path: ./uploads, full path will be: /emotionai/./uploads/{}", storage_path);
    
    if (!file_storage_->saveFile(file_content, storage_path))
    {
        throw std::runtime_error("Failed to save uploaded file to storage");
    }
    
    // Verify file was saved
    if (!file_storage_->fileExists(storage_path))
    {
        throw std::runtime_error("Failed to verify uploaded file in storage");
    }
    
    LOG_INFO("File saved successfully to storage: {}, size: {} bytes", 
             storage_path, file_content.size());
    
    // For file processor, we still need a local path in the uploads folder
    fs::path local_path = upload_folder_ / safe_filename;
    
    // Copy from storage to local uploads folder for processing
    try {
        std::string file_content_from_storage = file_storage_->readFile(storage_path);
        fs::create_directories(local_path.parent_path());
        std::ofstream local_file(local_path, std::ios::binary);
        local_file.write(file_content_from_storage.data(), file_content_from_storage.size());
        local_file.close();
        LOG_INFO("Copied file to local path for processing: {}", local_path.string());
    } catch (const std::exception& e) {
        LOG_ERROR("Failed to copy file to local path: {}", e.what());
        throw std::runtime_error("Failed to prepare file for processing");
    }
    
    // Fallback to local processing
    auto *file_processor = file_processor_.get();

    thread_pool_->enqueue([this, file_processor, task_id, local_path, safe_filename, storage_path, self_score]()
                          {
        try
        {
            LOG_INFO("Starting background processing for task: {}", task_id);
            
            auto& task_manager = TaskManager::instance();
            
            nlohmann::json init_status = {
                {"task_id", task_id},
                {"progress", 0},
                {"message", "Starting file processing"},
                {"error", nullptr},
                {"complete", false},
                {"mode", "batch"},
                {"instance_id", instance_id_},
                {"storage_path", storage_path},
                {"timestamp", std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::system_clock::now().time_since_epoch()).count()}
            };
            if (emotionai::ReviewScorer::isValidSelfScore(self_score))
                init_status["self_score"] = self_score;
            task_manager.set_task_status(task_id, init_status);
            
            file_processor->process_file(task_id, local_path.string(), safe_filename, self_score);
            
            LOG_INFO("Processing completed for task: {}", task_id);
        }
        catch (const std::exception &e)
        {
            LOG_ERROR("Processing failed for task {}: {}", task_id, e.what());
            
            try {
                auto& task_manager = TaskManager::instance();
                task_manager.set_task_status(task_id, {
                    {"task_id", task_id},
                    {"progress", 0},
                    {"message", "Processing failed"},
                    {"error", e.what()},
                    {"complete", true},
                    {"mode", "batch"},
                    {"instance_id", instance_id_},
                    {"storage_path", storage_path},
                    {"timestamp", std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::system_clock::now().time_since_epoch()).count()}
                });
            } catch (const std::exception& db_error) {
                LOG_ERROR("Failed to update error status for task {}: {}", task_id, db_error.what());
            }
        } });

    return task_id;
}

std::string Server::handleUploadBurnoutCommon(const std::string &file_content, const std::string &filename)
{
    auto &config = Config::instance();
    std::string task_id = DragonflyManager::generate_uuid();
    
    // Get extension
    std::string extension;
    size_t dot_pos = filename.find_last_of('.');
    if (dot_pos != std::string::npos) {
        extension = filename.substr(dot_pos);
    } else {
        extension = ".bin";
    }
    
    std::string safe_filename = task_id + extension;
    std::string storage_path = "uploads/" + safe_filename;
    
    LOG_INFO("Saving file to storage for burnout analysis: {} (original: {})", storage_path, filename);
    
    if (!file_storage_->saveFile(file_content, storage_path)) {
        throw std::runtime_error("Failed to save uploaded file to storage");
    }
    
    // Verify file was saved
    if (!file_storage_->fileExists(storage_path)) {
        throw std::runtime_error("Failed to verify uploaded file in storage");
    }
    
    LOG_INFO("File saved successfully to storage: {}, size: {} bytes", 
             storage_path, file_content.size());
    
    // For file processor, we still need a local path in the uploads folder
    fs::path local_path = upload_folder_ / safe_filename;
    
    // Copy from storage to local uploads folder for processing
    try {
        std::string file_content_from_storage = file_storage_->readFile(storage_path);
        fs::create_directories(local_path.parent_path());
        std::ofstream local_file(local_path, std::ios::binary);
        local_file.write(file_content_from_storage.data(), file_content_from_storage.size());
        local_file.close();
        LOG_INFO("Copied file to local path for burnout processing: {}", local_path.string());
    } catch (const std::exception& e) {
        LOG_ERROR("Failed to copy file to local path: {}", e.what());
        throw std::runtime_error("Failed to prepare file for processing");
    }
    
    // Process with burnout analysis
    auto *file_processor = file_processor_.get();
    
    thread_pool_->enqueue([this, file_processor, task_id, local_path, safe_filename, storage_path]() {
        try {
            LOG_INFO("Starting burnout analysis for task: {}", task_id);
            
            auto& task_manager = TaskManager::instance();
            
            // Initial status
            task_manager.set_task_status(task_id, {
                {"task_id", task_id},
                {"progress", 10},
                {"message", "Processing audio for burnout analysis"},
                {"error", nullptr},
                {"complete", false},
                {"mode", "burnout"},
                {"instance_id", instance_id_},
                {"storage_path", storage_path},
                {"timestamp", std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::system_clock::now().time_since_epoch()).count()}
            });
            
            // Process with burnout - this calls Audio::process_audio_with_burnout
            auto result = file_processor->process_audio_with_burnout(task_id, local_path.string(), safe_filename);
            
            // ============ CRITICAL FIX: Mark as COMPLETE ============
            task_manager.set_task_status(task_id, {
                {"task_id", task_id},
                {"progress", 100},
                {"message", "Burnout analysis complete"},
                {"error", nullptr},
                {"complete", true},  // ← THIS IS WHAT THE FRONTEND WAITS FOR
                {"mode", "burnout"},
                {"instance_id", instance_id_},
                {"storage_path", storage_path},
                {"type", "audio_burnout"},
                {"result", result},
                {"duration", result.value("duration", 0.0)},
                {"sample_rate", result.value("sample_rate", 0)},
                {"timestamp", std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::system_clock::now().time_since_epoch()).count()}
            });
            // ========================================================
            
            LOG_INFO("Burnout analysis completed for task: {}", task_id);
            
        } catch (const std::exception &e) {
            LOG_ERROR("Burnout analysis failed for task {}: {}", task_id, e.what());
            
            try {
                auto& task_manager = TaskManager::instance();
                task_manager.set_task_status(task_id, {
                    {"task_id", task_id},
                    {"progress", 0},
                    {"message", "Burnout analysis failed"},
                    {"error", e.what()},
                    {"complete", true},
                    {"mode", "burnout"},
                    {"instance_id", instance_id_},
                    {"storage_path", storage_path},
                    {"timestamp", std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::system_clock::now().time_since_epoch()).count()}
                });
            } catch (const std::exception& db_error) {
                LOG_ERROR("Failed to update error status for task {}: {}", task_id, db_error.what());
            }
        }
    });

    return task_id;
}

std::string Server::handleUploadExternalInfluenceCommon(
    const std::string &file_content, const std::string &filename)
{
    std::string task_id = DragonflyManager::generate_uuid();
    
    // Get extension
    std::string extension;
    size_t dot_pos = filename.find_last_of('.');
    if (dot_pos != std::string::npos) {
        extension = filename.substr(dot_pos);
    } else {
        extension = ".bin";
    }
    
    std::string safe_filename = task_id + extension;
    std::string storage_path = "uploads/" + safe_filename;
    
    LOG_INFO("Saving file to storage for external influence analysis: {} (original: {})", storage_path, filename);
    
    if (!file_storage_->saveFile(file_content, storage_path)) {
        throw std::runtime_error("Failed to save uploaded file to storage");
    }
    
    // Verify file was saved
    if (!file_storage_->fileExists(storage_path)) {
        throw std::runtime_error("Failed to verify uploaded file in storage");
    }
    
    LOG_INFO("File saved successfully to storage: {}, size: {} bytes", 
             storage_path, file_content.size());
    
    // For file processor, we still need a local path in the uploads folder
    fs::path local_path = upload_folder_ / safe_filename;
    
    // Copy from storage to local uploads folder for processing
    try {
        std::string file_content_from_storage = file_storage_->readFile(storage_path);
        fs::create_directories(local_path.parent_path());
        std::ofstream local_file(local_path, std::ios::binary);
        local_file.write(file_content_from_storage.data(), file_content_from_storage.size());
        local_file.close();
        LOG_INFO("Copied file to local path for external influence processing: {}", local_path.string());
    } catch (const std::exception& e) {
        LOG_ERROR("Failed to copy file to local path: {}", e.what());
        throw std::runtime_error("Failed to prepare file for processing");
    }
    
    // Process with external influence analysis
    auto *file_processor = file_processor_.get();
    
    thread_pool_->enqueue([this, file_processor, task_id, local_path, safe_filename, storage_path]() {
        try {
            LOG_INFO("Starting external influence analysis for task: {}", task_id);
            
            auto& task_manager = TaskManager::instance();
            
            // Initial status
            task_manager.set_task_status(task_id, {
                {"task_id", task_id},
                {"progress", 10},
                {"message", "Processing audio for external influence analysis"},
                {"error", nullptr},
                {"complete", false},
                {"mode", "external_influence"},
                {"instance_id", instance_id_},
                {"storage_path", storage_path},
                {"timestamp", std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::system_clock::now().time_since_epoch()).count()}
            });
            
            // Process - fragments the call into windows, runs per-window inference
            auto result = file_processor->process_external_influence(task_id, local_path.string(), safe_filename);

            task_manager.set_task_status(task_id, {
                {"task_id", task_id},
                {"progress", 100},
                {"message", "External influence analysis complete"},
                {"error", nullptr},
                {"complete", true},
                {"mode", "external_influence"},
                {"instance_id", instance_id_},
                {"storage_path", storage_path},
                {"type", "audio_external_influence"},
                {"result", result},
                {"duration", result.value("duration", 0.0)},
                {"sample_rate", result.value("sample_rate", 0)},
                {"timestamp", std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::system_clock::now().time_since_epoch()).count()}
            });

            LOG_INFO("External influence analysis completed for task: {}", task_id);
            
        } catch (const std::exception &e) {
            LOG_ERROR("External influence analysis failed for task {}: {}", task_id, e.what());
            
            try {
                auto& task_manager = TaskManager::instance();
                task_manager.set_task_status(task_id, {
                    {"task_id", task_id},
                    {"progress", 0},
                    {"message", "External influence analysis failed"},
                    {"error", e.what()},
                    {"complete", true},
                    {"mode", "external_influence"},
                    {"instance_id", instance_id_},
                    {"storage_path", storage_path},
                    {"timestamp", std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::system_clock::now().time_since_epoch()).count()}
                });
            } catch (const std::exception& db_error) {
                LOG_ERROR("Failed to update error status for task {}: {}", task_id, db_error.what());
            }
        }
    });

    return task_id;
}

std::string Server::handleSubmitApplicationCommon(const std::string &body)
{
    if (!dragonfly_manager_)
    {
        throw std::runtime_error("Server not properly initialized");
    }

    json application_data = json::parse(body);
    validateJsonDocument(application_data);

    std::string application_id = dragonfly_manager_->save_application(application_data.dump());
    return application_id; // Return the application_id
}

void Server::validateJsonDocument(const nlohmann::json &json)
{
    if (!json.is_object())
    {
        throw std::runtime_error("Expected JSON object");
    }
    if (json.empty())
    {
        throw std::runtime_error("Empty JSON object");
    }
}

std::string Server::getMimeType(const std::string &filename) const
{
    size_t dot_pos = filename.rfind('.');
    if (dot_pos == std::string::npos)
        return "application/octet-stream";

    std::string ext = filename.substr(dot_pos + 1);
    std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);

    static std::map<std::string, std::string> mime_types = {
        {"html", "text/html"},
        {"css", "text/css"},
        {"js", "application/javascript"},
        {"json", "application/json"},
        {"png", "image/png"},
        {"jpg", "image/jpeg"},
        {"jpeg", "image/jpeg"},
        {"gif", "image/gif"},
        {"svg", "image/svg+xml"},
        {"pdf", "application/pdf"},
        {"txt", "text/plain"}};

    auto it = mime_types.find(ext);
    return it != mime_types.end() ? it->second : "application/octet-stream";
}

// Multipart form data parsing implementation
std::map<std::string, std::string> Server::parseMultipartFormData(const std::string &body, const std::string &boundary)
{
    std::map<std::string, std::string> result;

    if (body.empty() || boundary.empty())
    {
        LOG_ERROR("Empty body or boundary in multipart data");
        return result;
    }

    LOG_DEBUG("Parsing multipart data, body size: {}, boundary: '{}'", body.size(), boundary);

    size_t pos = 0;

    // Find first boundary
    size_t boundary_pos = body.find(boundary);
    if (boundary_pos == std::string::npos)
    {
        LOG_ERROR("First boundary not found");
        return result;
    }

    pos = boundary_pos + boundary.length();

    while (pos < body.length())
    {
        // Skip CRLF after boundary
        if (pos + 2 <= body.length() && body.substr(pos, 2) == "\r\n")
        {
            pos += 2;
        }
        else if (pos + 2 <= body.length() && body.substr(pos, 2) == "--")
        {
            // End of multipart data
            break;
        }

        // Parse headers
        size_t headers_end = body.find("\r\n\r\n", pos);
        if (headers_end == std::string::npos)
        {
            LOG_ERROR("Headers end not found");
            break;
        }

        std::string headers_str = body.substr(pos, headers_end - pos);
        pos = headers_end + 4; // Skip \r\n\r\n

        // Parse headers to get field name and filename
        std::string field_name;
        std::string filename;

        std::istringstream headers_stream(headers_str);
        std::string header_line;
        while (std::getline(headers_stream, header_line))
        {
            if (header_line.back() == '\r')
                header_line.pop_back();

            if (header_line.find("Content-Disposition:") == 0)
            {
                // Parse Content-Disposition header
                size_t name_pos = header_line.find("name=\"");
                if (name_pos != std::string::npos)
                {
                    name_pos += 6;
                    size_t name_end = header_line.find("\"", name_pos);
                    if (name_end != std::string::npos)
                    {
                        field_name = header_line.substr(name_pos, name_end - name_pos);
                    }
                }

                size_t filename_pos = header_line.find("filename=\"");
                if (filename_pos != std::string::npos)
                {
                    filename_pos += 10;
                    size_t filename_end = header_line.find("\"", filename_pos);
                    if (filename_end != std::string::npos)
                    {
                        filename = header_line.substr(filename_pos, filename_end - filename_pos);
                    }
                }
            }
        }

        // Find next boundary
        size_t next_boundary = body.find(boundary, pos);
        if (next_boundary == std::string::npos)
        {
            // Last part - read until end (but remove trailing -- if present)
            size_t data_end = body.length();
            if (data_end >= 2 && body.substr(data_end - 2) == "--")
            {
                data_end -= 2;
            }
            // Also remove trailing CRLF if present
            if (data_end >= 2 && body.substr(data_end - 2, 2) == "\r\n")
            {
                data_end -= 2;
            }

            if (!field_name.empty() && data_end > pos)
            {
                std::string field_data = body.substr(pos, data_end - pos);
                result[field_name] = field_data;
                if (!filename.empty())
                {
                    result["filename"] = filename;
                }
                LOG_DEBUG("Found field '{}' with data size: {}", field_name, field_data.size());
            }
            break;
        }

        // Extract data between current position and next boundary
        // Remove trailing CRLF before the boundary
        size_t data_end = next_boundary;
        if (data_end >= 2 && body.substr(data_end - 2, 2) == "\r\n")
        {
            data_end -= 2;
        }

        if (!field_name.empty() && data_end > pos)
        {
            std::string field_data = body.substr(pos, data_end - pos);
            result[field_name] = field_data;
            if (!filename.empty())
            {
                result["filename"] = filename;
            }
            LOG_DEBUG("Found field '{}' with data size: {}", field_name, field_data.size());
        }

        pos = next_boundary + boundary.length();

        // Check for final boundary
        if (pos + 2 <= body.length() && body.substr(pos, 2) == "--")
        {
            break;
        }
    }

    LOG_INFO("Parsed {} multipart fields", result.size());
    for (const auto &[key, value] : result)
    {
        LOG_INFO("  Field: '{}', data size: {}", key, value.size());
    }

    return result;
}

std::string Server::extractBoundary(const std::string &content_type)
{
    size_t boundary_pos = content_type.find("boundary=");
    if (boundary_pos == std::string::npos)
    {
        LOG_ERROR("No boundary found in Content-Type: {}", content_type);
        return "";
    }

    boundary_pos += 9; // Length of "boundary="

    // Extract the boundary value
    std::string boundary;
    if (boundary_pos < content_type.length())
    {
        if (content_type[boundary_pos] == '"')
        {
            // Quoted boundary
            boundary_pos++;
            size_t end_quote = content_type.find('"', boundary_pos);
            if (end_quote != std::string::npos)
            {
                boundary = content_type.substr(boundary_pos, end_quote - boundary_pos);
            }
        }
        else
        {
            // Unquoted boundary
            size_t end_pos = content_type.find(';', boundary_pos);
            if (end_pos == std::string::npos)
            {
                boundary = content_type.substr(boundary_pos);
            }
            else
            {
                boundary = content_type.substr(boundary_pos, end_pos - boundary_pos);
            }
        }
    }

    // Trim whitespace
    boundary.erase(0, boundary.find_first_not_of(" \t"));
    boundary.erase(boundary.find_last_not_of(" \t") + 1);

    LOG_DEBUG("Extracted boundary: '{}'", boundary);
    return "--" + boundary;
}

std::string Server::collectMetrics()
{
    return MetricsCollector::instance().collectMetrics();
}



std::string Server::generateInstanceId()
{
    auto &config = Config::instance();

    if (config.cluster().instance_id != "auto")
    {
        return config.cluster().instance_id;
    }

    // Generate UUID for this instance
    return DragonflyManager::generate_uuid();
}

