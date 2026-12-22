#pragma once

#include <sys/epoll.h>
#include <unistd.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <map>
#include <set>
#include <string>
#include <chrono>
#include <filesystem>
#include <functional>
#include <memory>
#include <thread>
#include <mutex>
#include <atomic>

#include <nlohmann/json.hpp>
#include <common/httplib.h>
#include <db/DragonflyManager.h>
#include <emotionai/FileProcessor.h>
#include <server/ThreadPool.h>
#include <server/RateLimiter.h>
#include <server/DeviceAuth.h>
#include <storage/FileStorage.h>
#include <storage/FileStorageFactory.h>

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace emotionai
{
    namespace ai
    {
        class AIClient;
    }
}

class Server
{
public:
    explicit Server();
    ~Server();

    void initialize();
    void start();
    void stop() noexcept;

    // Non-copyable, non-movable
    Server(const Server &) = delete;
    Server &operator=(const Server &) = delete;
    Server(Server &&) = delete;
    Server &operator=(Server &&) = delete;

private:
    struct ClientContext
    {
        int fd;
        std::string buffer;
        std::string method;
        std::string path;
        std::map<std::string, std::string> headers;
        std::map<std::string, std::string> params;
        bool headers_complete;
        bool body_too_large{false};
        int last_status_code{0};
        size_t content_length;
        std::string client_ip;
        // Identity resolved from the device token, or empty for anonymous
        // requests. Identity-dependent handlers use this instead of a
        // client-supplied user_id.
        std::string device_user_id;

        ClientContext(int socket_fd) : fd(socket_fd), headers_complete(false), content_length(0) {}
    };

    int server_fd_{-1};
    int epoll_fd_{-1};
    bool running_{false};
    std::map<int, std::shared_ptr<ClientContext>> clients_;

    // Route handlers
    std::map<std::string, std::function<void(const std::shared_ptr<ClientContext> &, const std::string &)>> post_routes_;
    std::map<std::string, std::function<void(const std::shared_ptr<ClientContext> &)>> get_routes_;
    std::map<std::string, std::function<void(const std::shared_ptr<ClientContext> &)>> options_routes_;

    // Common components.
    // Declaration order matters: members are destroyed in reverse, and
    // FileProcessor holds a non-owning pointer to the AI client, so the
    // thread pool (which runs FileProcessor tasks) and the processor must be
    // destroyed before ai_client_.
    std::shared_ptr<DragonflyManager> dragonfly_manager_;
    std::unique_ptr<emotionai::ai::AIClient> ai_client_;
    std::unique_ptr<FileProcessor> file_processor_;
    std::unique_ptr<ThreadPool> thread_pool_;

    // Cluster components
    std::string instance_id_;

    // Storage components
    std::shared_ptr<FileStorage> file_storage_;

    // Security: per-client rate limiting. Created in initialize() from the
    // `security:` config section; null means disabled.
    std::unique_ptr<RateLimiter> rate_limiter_;
    // Stricter bucket for token minting (POST /api/auth/device).
    std::unique_ptr<RateLimiter> device_issue_limiter_;
    // Device-scoped identity (token -> user_id).
    std::unique_ptr<DeviceAuth> device_auth_;

    // Resumable uploads (designed for mobile, where a single large POST over
    // cellular fails). The temp file is assembled under upload_temp_dir_ and
    // handed to the same processing pipeline as the one-shot upload.
    struct UploadSession
    {
        std::string mode;
        std::string filename;
        std::size_t expected_size{0};
        std::size_t received{0};
        double self_score{-1.0};
        long long created_ms{0};
        fs::path temp_path;
    };
    std::map<std::string, UploadSession> upload_sessions_;
    std::mutex upload_sessions_mutex_;
    fs::path upload_temp_dir_;

    // Common paths
    fs::path static_files_root_;
    fs::path upload_folder_;
    fs::path results_folder_;
    fs::path log_folder_;

    // Core server methods
    void setupRoutes();
    void createSocket();
    void setupEpoll();
    void handleEvents();
    void acceptNewConnection();
    void handleClientData(int client_fd);
    void closeClient(int client_fd);

    // HTTP processing
    void processRequest(const std::shared_ptr<ClientContext> &context);
    void parseHttpRequest(const std::shared_ptr<ClientContext> &context);
    // Record metrics and the structured analytics event exactly once per
    // request (called from every exit path of processRequest).
    void finalizeRequest(const std::shared_ptr<ClientContext> &context,
                         std::chrono::steady_clock::time_point start_time);
    void sendHttpResponse(int client_fd, int status_code, const std::string &content_type,
                          const std::string &body, const std::string &extra_headers = "");
    void sendFileResponse(int client_fd, const fs::path &file_path);

    // Route handlers
    void handleUpload(const std::shared_ptr<ClientContext> &context, const std::string &body);
    void handleUploadBurnout(const std::shared_ptr<ClientContext> &context, const std::string &body);
    void handleMetrics(const std::shared_ptr<ClientContext> &context);
    void handleProgress(const std::shared_ptr<ClientContext> &context);
    void handleBatchProgress(const std::shared_ptr<ClientContext> &context, const std::string &body);
    void handleSubmitApplication(const std::shared_ptr<ClientContext> &context, const std::string &body);
    void handleServeResult(const std::shared_ptr<ClientContext> &context);
    void handleStorageInfo(const std::shared_ptr<ClientContext> &context);
    void handleHealthCheck(const std::shared_ptr<ClientContext> &context);

    // Client-side product analytics event (practices pilot): POST /api/analytics/event.
    // Accepts only allowlisted event codes and sanitized code/number props; no
    // free text, media or transcripts. Deduped by event_id in Dragonfly.
    void handleAnalyticsEvent(const std::shared_ptr<ClientContext> &context, const std::string &body);
    void handleServeStatic(const std::shared_ptr<ClientContext> &context);
    void handleServeCompass(const std::shared_ptr<ClientContext> &context);
    void handleServeReactFile(const std::shared_ptr<ClientContext> &context);
    void handleRoot(const std::shared_ptr<ClientContext> &context);
    void handleOptions(const std::shared_ptr<ClientContext> &context);

    // Resumable upload API: POST /api/upload/{init,chunk,complete,abort}
    void handleUploadInit(const std::shared_ptr<ClientContext> &context, const std::string &body);
    void handleUploadChunk(const std::shared_ptr<ClientContext> &context, const std::string &body);
    void handleUploadComplete(const std::shared_ptr<ClientContext> &context, const std::string &body);
    void handleUploadAbort(const std::shared_ptr<ClientContext> &context, const std::string &body);

    // Device identity: POST /api/auth/device and /api/auth/revoke.
    void handleDeviceAuthCreate(const std::shared_ptr<ClientContext> &context, const std::string &body);
    void handleDeviceAuthRevoke(const std::shared_ptr<ClientContext> &context, const std::string &body);

    // Burnout Route Handlers
    void handleBurnoutAnalyze(const std::shared_ptr<ClientContext> &context, const std::string &body);
    void handleBurnoutBaseline(const std::shared_ptr<ClientContext> &context, const std::string &body);
    void handleBurnoutBaselineGet(const std::shared_ptr<ClientContext> &context);

    // External influence Route Handlers
    void handleUploadExternalInfluence(const std::shared_ptr<ClientContext> &context, const std::string &body);
    void handleExternalInfluenceAnalyze(const std::shared_ptr<ClientContext> &context, const std::string &body);

    // Focus camera session Route Handlers (EMO-17)
    void handleFocusSessionCreate(const std::shared_ptr<ClientContext> &context, const std::string &body);
    void handleFocusFrame(const std::shared_ptr<ClientContext> &context, const std::string &body,
                          const std::string &session_id);
    void handleFocusSessionClose(const std::shared_ptr<ClientContext> &context, const std::string &session_id);
    void handleFocusSessionGet(const std::shared_ptr<ClientContext> &context, const std::string &session_id);

    // Focus task breakdown (EMO-19): AI splits the task text into steps.
    // Only the task text and block duration are ever sent to the model.
    void handleFocusBreakdown(const std::shared_ptr<ClientContext> &context, const std::string &body);

    // Local offline text-emotion analysis (POST /api/text/analyze).
    void handleTextAnalyze(const std::shared_ptr<ClientContext> &context, const std::string &body);

    // Review (EMO-26): video review with self-assessment and emotion-based scoring
    void handleReview(const std::shared_ptr<ClientContext> &context, const std::string &body);

    // Common handlers
    std::string handleUploadCommon(const std::string &file_content, const std::string &filename,
                                   double self_score = -1.0);
    std::string handleUploadBurnoutCommon(const std::string &file_content, const std::string &filename);
    std::string handleUploadExternalInfluenceCommon(const std::string &file_content, const std::string &filename);
    // Persist an already-local file and enqueue processing for `mode`
    // (standard|review|burnout|external_influence). Used by the resumable
    // upload completion path.
    std::string submitFileFromPath(const fs::path &local_source, const std::string &filename,
                                   const std::string &mode, double self_score);
    std::string handleSubmitApplicationCommon(const std::string &body);
    void validateJsonDocument(const nlohmann::json &json);

    // Security helpers
    bool isAuthorized(const std::shared_ptr<ClientContext> &context) const;
    std::string clientKey(const std::shared_ptr<ClientContext> &context) const;
    static bool tokenEquals(const std::string &presented, const std::string &expected);
    // Bearer token from Authorization, or "" if absent/malformed.
    static std::string bearerToken(const std::shared_ptr<ClientContext> &context);

    // Resumable upload helpers
    void pruneUploadSessionsLocked(long long now_ms);
    void cleanupUploadSessions();

    // Common file serving
    std::string getMimeType(const std::string &filename) const;
    bool isApiEndpoint(const std::string &path) const;
    bool isStaticAsset(const std::string &path) const;

    // Multipart form data parsing
    std::map<std::string, std::string> parseMultipartFormData(const std::string &body,
                                                              const std::string &boundary);
    std::string extractBoundary(const std::string &content_type);

    // Initialization methods
    void loadConfiguration();
    void ensureDirectoriesExist();
    void initializeComponents();
    void initializeStorage();

    // Helper methods
    std::string generateInstanceId();
    void sendErrorResponse(int client_fd, int status_code, const std::string &message);
    void cleanupResources();

    // Metrics
    std::string collectMetrics();
};