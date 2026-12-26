# AGENTS.md — EmotionAI agent briefing

Operational context for AI agents and new contributors. Read this first; it captures what is
expensive or impossible to rediscover by reading code. Human-facing docs live in [README.md](README.md).

## What this is

Multimodal emotion recognition service: facial emotion in image/video, emotion from speech, and
burnout risk scored against a per-user baseline. **Single C++23 binary** with a hand-written
non-blocking `epoll` HTTP server — no web framework, and **no Python at runtime**. Python exists
only for training and for exporting model weights to C++.

Repo: `git@github.com:Shurik12/EmotionAI.git`, branch `main`. No CI is configured.

## Commands that actually work

```bash
make help             # self-documenting target list, generated from the Makefile
make install          # apt deps + submodules + libtorch/onnxruntime into contrib/ + emotiefflib patch
make python_env       # .venv + pyproject.toml (uv sync)
make models           # export C++ model headers from contrib/emotiefflib/models
make build            # configure (CMake+Ninja) + build_backend + build_frontend (landing + Compass)
make test             # build + run the unit suite (needs libgtest-dev/libgmock-dev)
make test_integration # also build/run integration+e2e (needs DragonflyDB + models)
make benchmark        # build the offline burnout benchmark (tests/benchmark)
make up               # docker compose: dragonfly + server
./build/emotionai     # run binary directly (from repo root only)
```

### Broken — do not trust these

| Command | Why it fails |
|---|---|
| `make run` | **No such target.** Use `make up` or run `./build/emotionai` from the repo root. |
| `install_deps.sh` | Installs all required apt packages (including `libfftw3-dev`, FFmpeg dev, `libgtest-dev`/`libgmock-dev`, `libbenchmark-dev`). Its "Verifying installations" output claims to check PostgreSQL client, httplib and redis-plus-plus, none of which it installs. |

Install the missing deps manually:

```bash
sudo apt-get install -y libeigen3-dev libfftw3-dev libgtest-dev libgmock-dev \
  ffmpeg libavcodec-dev libavformat-dev libavutil-dev libswresample-dev
```

### Shell permissions (agent command hygiene)

Bash `allow` rules are prefix-anchored and checked against **every top-level segment** of a
command (split on `&&`, `;`, `|`); a chain is auto-approved only if each segment matches a rule.
One unmatched segment — typically `cd` or an `echo` separator — forces a permission prompt even
when the rest is allow-listed, and one denied segment blocks the whole chain.

- Run one command per call; pass the working directory via the tool parameter, not `cd`.
- Don't use `echo`/`printf` as separators (deliberate: `Bash(echo:*)` would also allow
  `echo x > file`, bypassing file-edit rules).
- `Bash(cd:*)` is allow-listed as a fallback for the occasional chain that does contain `cd`.

## Non-obvious facts

**A fresh clone cannot build.** `contrib/libtorch/`, `contrib/onnxruntime/`, `contrib/emotiefflib/`
and `models/` are all gitignored, as is `config.yaml`. Run `make install` first, then
`cp config_template.yaml config.yaml`.

**Config loading is hardcoded.** `main.cpp:32` calls `loadFromFile("config.yaml")` — a relative
path resolved against the **current working directory**, not the binary location. There is no CLI
argument parsing. `docker-compose.yml` sets `CONFIG_FILE=/emotionai/config.yaml` but **no code ever
reads that variable**; Docker works only because the container cwd happens to be `/emotionai`.

**Inference backend is chosen twice.** Compile time: `HAVE_TORCH` / `HAVE_ONNX` are defined based on
whether `contrib/libtorch` / `contrib/onnxruntime` exist (`CMakeLists.txt:114-123`). Runtime:
`model.backend` in `config.yaml`. Both must agree.

**FFmpeg is optional, FFTW3 is not.** Without FFmpeg the build succeeds with a CMake warning and
audio is silently limited to WAV — MP3/MP4 uploads will fail at runtime, not build time.

**Emotion label count depends on the model filename.** `Image.cpp:216-219`: if the configured model
is `enet_b2_7.pt` you get 7 classes; otherwise 8 (including `contempt`). Changing the model path
changes the response schema.

**Burnout results are translation keys, not text.** `BurnoutAnalyzer` returns keys like
`burnout.level.high` which the frontend resolves via `frontend/src/utils/translations.js` (RU/EN).
Never emit human-readable strings from the C++ side.

**Audio burnout is multi-window and empirically calibrated, not a single fabricated snapshot.**
`Audio::process_audio_with_burnout` splits a recording into up to `max_windows` windows of
`window_seconds`, **evenly spaced across the whole file** (the old path scored only the first 10 s),
runs WavLM + features per window, rejects windows below `min_voice_activity_ratio`, and aggregates
per-field with `aggregation` (median/mean) before scoring. `Audio::add_burnout_analysis` then scores
against `audio::BurnoutConfig` (defaults in `BurnoutModels.h`, overridable via the optional
`burnout:` YAML section). The old fabricated baseline (`happy=0.30`, `pause_ratio=0.10`, ...) never
matched real WavLM output, so `positive_affect_loss` and `pause_tempo` saturated on every recording
and the score was near-constant (~0.5). Defaults are medians measured on `benchmark/control`. This
applies to the burnout path only — `audio::getDefaultBaseline()` (used by external influence) is
unchanged. Measure changes with `make benchmark` and `tests/benchmark/BurnoutBenchmark.cpp`; there
are no labelled burnout positives, so only false-positive rate on the control sets is measurable.

**C++ test tiers.** `tests/CMakeLists.txt` builds one binary, `emotionai_tests`. Unit tests
(`tests/unit/*`) build by default and need no services. Integration/e2e tests start a real `Server`
and need DragonflyDB + model weights, so they are behind `-DEMOTIONAI_BUILD_INTEGRATION_TESTS=ON`
(`make test_integration`). The integration tier covers device identity, resumable uploads and rate
limiting (`tests/integration/server/{DeviceAuthTest,ResumableUploadTest,RateLimitTest}.cpp`, with
configs on ports 8084/8085 and Dragonfly DBs 3/4). GTest is optional: if it is missing, the tests
directory warns and is skipped instead of failing the configure. `GTest::gmock` is linked only
when present (the unused mock header was its only consumer). The `ServerFactory`/`IServer` architecture older test docs
refer to no longer exists — tests construct `Server` directly.

**`src/common/httplib.h` is vendored but is not the request path.** Routing happens in the epoll
loop in `src/server/Server.cpp`. Don't add handlers to httplib expecting them to be reachable.

### Adding an API route requires up to three edits

1. Register in `post_routes_` or `get_routes_` — `Server.cpp:316-349`
2. Add to the `options_routes_` list for CORS preflight — `Server.cpp:352-358`
3. If parameterized (`/api/foo/<id>`), add prefix matching in the GET dispatcher — `Server.cpp:626-649`.
   Exact-match maps are checked first; prefix routes are hardcoded `if/else` on `path.find(...)`.
   POST has no generic prefix mechanism: exact-match map only, except the hardcoded
   `/api/focus/session/<id>/frame|close` branch in the POST dispatcher (`Server.cpp`).

Missing step 2 or 3 fails silently as a 404 or a CORS error in the browser.

**Security is enforced in `processRequest`, not per route.** Two checks run before the
method dispatch (OPTIONS is exempt so preflights never need credentials):

- **Auth** — `security.api_token`, when non-empty, requires
  `Authorization: Bearer <token>` or `X-API-Key` on every `/api/` path except
  `security.exempt_paths` (default `/api/health`, `/api/results` and `/api/metrics`; results are
  loaded by `<img>`, which cannot send headers, so their random task UUID is the capability;
  metrics are operational counters). Exempt matching is exact or a path *below* the entry, not a
  bare prefix. Static files and pages stay public. Comparison is constant-time. The token is also
  embedded in the SPA/mobile bundle when `VITE_API_TOKEN` is set, so it is an access gate, not
  user identity.
- **Device identity** — `POST /api/auth/device` issues an opaque token (two UUIDs, ~244
  bits) bound to a server-generated `user_id`; the client stores it and sends
  `Authorization: Bearer <token>`. Only `SHA-256(token)` -> `{user_id}` is kept in
  Dragonfly (`src/server/DeviceAuth`), so a dump yields no usable tokens; TTL is
  `security.device_token_ttl_seconds` (180 days). The server **ignores any
  client-supplied `user_id`** for `/api/burnout/baseline` when device auth is on, so one
  device cannot read or overwrite another's baseline. An unknown token is a hard 401
  (`invalid_device_token`) that the client answers by re-bootstrapping. Token minting has its
  own bucket (`device_issue_per_minute` / `device_issue_burst`, default 10/3) plus a global
  `device_issue_daily_limit` (default 1000, 0 = unlimited) enforced with a date-scoped Dragonfly
  counter, so rotating source IPs cannot grow storage without bound. Auth lookups are cached in
  memory for 30 s (`DeviceAuth`), which removes a Redis GET from every request. `POST
  /api/auth/revoke` deletes the token *and* the baseline — it backs the app's "Delete profile and
  identity" action (Privacy tab).
  `security.device_auth_enabled: false` restores the legacy client-supplied `user_id`.
- **Rate limiting** — `src/server/RateLimiter` is a per-client token bucket
  (`rate_limit_per_minute` / `rate_limit_burst`), keyed by `client_ip`, or by
  `X-Real-IP` / `X-Forwarded-For` when `security.trust_proxy_headers` is true **and** the
  socket peer matches `security.trusted_proxies` (default: loopback + RFC1918, which covers
  nginx on the same host and the Docker bridge). A public client reaching the binary
  directly cannot spoof the header. Rejections are `429` with `Retry-After`, and
  `Access-Control-Expose-Headers: Retry-After` lets the SPA read it. Test configs set
  `rate_limit_enabled: false` so bursts aren't throttled.

**Resumable uploads** (`init → chunk* → complete`) exist for large mobile files:
`POST /api/upload/init {filename,size,mode[,self_score]}` returns
`{upload_id, chunk_size}`; `POST /api/upload/chunk` takes a raw
`application/octet-stream` body with `X-Upload-Id` / `X-Chunk-Offset` and replies
`{received,size}` (a `409` reports the real offset to resume from);
`POST /api/upload/complete {upload_id}` runs the same pipeline as the one-shot upload;
`POST /api/upload/abort` drops the part. Parts live in
`<uploads>/.chunks/<instance_id>/<id>.part` (per instance, so a restart or a second replica
cannot delete another instance's in-flight parts; abandoned instance dirs are pruned after 24 h)
and expire after an hour. Chunk size is `app.upload_chunk_size` (default 4 MB).
`FileStorage::saveFileFromPath` avoids re-reading the finished file into a `std::string` for
local/NFS storage. Finalization (storage + local copy) runs on the worker thread, not the epoll
loop.

The Focus camera uses an in-memory session (`src/focus/FocusSessionManager`) instead of one
async task per frame: `POST /api/focus/session` creates it, `POST /api/focus/session/<id>/frame`
scores a frame on the thread pool (no disk, no AI), `GET /api/focus/session/<id>` returns
the accumulated observations, and `POST /api/focus/session/<id>/close` drops it.
The stream is owned by `FocusCamera`, which the Focus page keeps mounted while another Focus
tab is shown (the session panel is parked with CSS `visibility:hidden`, **not** unmounted), and
it no longer stops on `visibilitychange`. Switching Focus or browser tabs therefore keeps the
camera and the collected baseline alive — but background browser tabs throttle timers to ~1/s
(and ~1/min after a few minutes), so sampling slows while hidden; the policy still gates offers
on `visible: !document.hidden`.

**Focus task breakdown is AI-backed (EMO-19).** `POST /api/focus/breakdown` takes
`{text, duration, lang}` and returns `{steps: [...]}` from an OpenAI-compatible model
(`src/ai/AIClient`, config section `ai:` — `mode`, `base_url`, `model`, `api_key`, `verify_ssl`,
`timeout_seconds`; default provider Multitool, model `deepseek-v4-flash`). It requires
`ai.mode: ai` and a non-empty `api_key`. The call is
synchronous (inline in the epoll handler). **Privacy invariant:** only the task text and the
block duration are sent to the model — never camera frames, emotions or personal data; a
disabled/unavailable model returns 502/503 and the frontend falls back to the deterministic
local templates in `frontend/src/utils/taskBreakdown.js`. The old GigaChat emotion analysis
was removed with EMO-19.

**Image/video has a second, LLM-backed stage (recovered).** After the emotion model scores an
image (or a video's averaged emotions), `FileProcessor::addAIAnalysis` sends the per-emotion
probabilities to the same `ai:` provider via `AIClient::assessDepression`, which returns a
depression-risk verdict `{verdict: low|monitor|high, probability, reasoning, scores}` stored as
`result.ai_analysis` (image: inside `result.result`; video: next to `average_emotions`). The
frontend renders it in `DetectorResults.jsx` (`AIAnalysis`) using `getVerdictInfo`. The stage is
**best-effort**: a failed/absent model call only logs a warning and never fails the emotion
analysis, and it runs once per upload (per image, per video — **not** per frame). It is controlled
by the single `ai.mode` switch (`ai` = LLM, `local` = built-in deterministic scorer, `false` =
off); `local` also disables the Focus breakdown, whose SPA falls back to its local templates. Only
emotion probabilities are sent — never pixels, frames or files. It uses its **own timeout**
`ai.media_timeout_seconds` (default 120 s) rather than the
Focus `ai.timeout_seconds` (30 s): the provider is a reasoning model (~700–1100 reasoning
tokens → 13 s from the host but ~26 s from inside the container), and 60 s still timed out
under provider load, so every call silently dropped the verdict. It runs on a worker thread, so the longer bound does not stall the
epoll loop (unlike the Focus path). `FileProcessor` holds a **non-owning** `AIClient*` (owned by `Server`), which is why the
`Server` member order places `ai_client_` before `file_processor_`/`thread_pool_` so it outlives
them at shutdown. The deleted GigaChat implementation lived in `src/gigachat/` (see `a166c35^`).

**Contest analytics is a JSONL event log, not just Prometheus.** `src/analytics/AnalyticsLogger`
appends one JSON object per line to `logs/analytics.jsonl` (config section `analytics:`
— `enabled`, `path`; `enabled: false` disables it). It is written from the single choke
point `Server::finalizeRequest`, called on **every** exit path of `processRequest` (the
GET exact-match branch used to skip metrics entirely). Each record carries a UTC `ts`, an
**anonymized** `user_id` (FNV-1a of `X-Client-Id`, else of ip+user-agent — the raw id is
never written), `session_id`, `client_ip`, `traffic_source` (referer + `utm_*` from the
`X-Traffic-Source`/`Referer` header), `user_agent`, `method`/`path`/`endpoint`,
`call_type` (the frequency metric), `status_code`/`result`/`error_code` and `duration_ms`.
LLM calls emit a second `event: "llm_call"` record with `model` and
`prompt/completion/total_tokens` (the LLM-cost metric) from `handleFocusBreakdown`; the
Prometheus counters are still updated in parallel. The SPA sends `X-Client-Id`
(random, `localStorage`) / `X-Traffic-Source` / `X-Referrer` via
`frontend/src/utils/clientId.js`. `MetricsCollector::normalizePath` was fixed to stop
emitting `//api/...` labels and to stop treating `upload_burnout` as an id. Contest
evidence is generated by `scripts/` (see `scripts/README.md`): `logs/` is root-owned
(the container runs as root), so the emulator writes synthetic events to a host-writable
file and `analytics_report.py` merges them into `analytics_merged.jsonl`; synthetic
records are marked `"source": "emulated"`, real ones `"source": "server"`.

**Anti-fraud (`external_influence`) is multimodal.** `process_external_influence`
transcribes the call (when `external_influence.use_transcript` and STT are available),
runs RuBERT text emotion on the transcript, and feeds audio WavLM fragments + speech
behavior + text emotion + Russian scam-cue lexicon (`src/audio/ScamCueLexicon`) +
context flags into `ExternalInfluenceAnalyzer::analyze(..., text_data)`.
`ExternalInfluenceResult` keeps the legacy keys and adds `fraudProbability`,
`fraudVerdict` (`fraud`/`not_fraud`/`insufficient_data`), `isFraud`,
`fraudPrediction` (modalities/signals/availability) and diagnostics
(`audioScore`, `audioEmotionMean`, `scamCueCategories`, sub-risks). `score` now equals
the fraud probability; `audioSignalScore` preserves the old audio-only index. Missing
transcript does not block audio-only verdicts, and a usable transcript can yield a
text-only verdict even when audio gates fail. Transcription latency is bounded:
`external_influence.max_transcript_seconds` (default 180) caps the audio sent to
whisper and `stt.timeout_seconds` (default 120, wall clock) aborts via whisper's
`abort_callback`, returning any completed segments as a partial transcript
(`text_analysis.timed_out`/`duration_limited`); progress is logged and pushed to
`/api/progress`. Lexicon categories are Russian stems
with a small gap matcher (see `ScamCueLexicon.cpp`); weights are noisy-OR max
contributions in `ExternalInfluenceConfig` and can be tuned in `external_influence:`.
Unit tests: `tests/unit/audio/ExternalInfluenceAnalyzerTest.cpp`.

**Text emotion analysis is local/offline (RuBERT CEDR-M7).** `POST /api/text/analyze`
(`{text}` -> `main_prediction` + `additional_probs`) runs `TextEmotionAnalyzer`
(`src/emotionai/TextEmotionAnalyzer`) with a TorchScript model exported by
`training/export_text_emotion.py` (`make text_models` downloads the whisper model
and exports `models/text_emotion_model.pt` + `models/text_emotion_vocab.txt`,
both gitignored). The C++ WordPiece tokenizer is `src/emotionai/BertTokenizer`.
All modalities share the canonical 9-label scale in `src/emotionai/EmotionScale.h`
(`anger, contempt, disgust, enthusiasm, fear, happiness, neutral, sadness,
surprise`); the exported graph applies softmax and reorders to it. Long text is
chunked and averaged. The `/api/upload` audio/video pipelines also run a
best-effort transcript + text-emotion pass: `src/emotionai/Transcriber` wraps
whisper.cpp (RU, `stt:` config, model `models/ggml-large-v3-turbo-q5_0.bin`,
cloned into `contrib/whisper.cpp` by `install_deps` and statically linked with
`HAVE_WHISPER`). whisper/ggml is built as Release even when the project build
type is Debug — unoptimized ggml is ~100x slower. The media result is saved to
`internal/media_text_<task_id>.json` (not `results/`, so `/api/results` cannot
serve it) and is intentionally NOT returned by the upload API yet. Config lives
in the optional `text:` and `stt:` sections (defaults in `Config.h`). Also:
`burnout` is deliberately untouched by the text feature.

**The emotion decision mirrors the supplied v6 spec** (`Razuma_Focus_Developer_v6_Emotion_Rules_*`,
profile `emotion-pilot-v1`). The backend is only an adapter: `FocusSessionManager::classify` maps
the core output to one normalized frame — `valid`, `valence` [-1,1], `arousal` rescaled to [0,1],
`intensity` and category scores [0,1], with `happiness`→`joy`. A frame is `valid` only with a face
AND both va_mtl heads, so the 7-class model never triggers an offer (a missing channel is not
filled with 0). The decision itself lives in the frontend
(`frontend/src/utils/emotionPolicy.js`, a faithful port of `lib/emotion-policy.ts`): a
user-confirmed baseline (≥10 s, ≥8 frames, ≥80% coverage), robust per-channel z-scores
(`1.4826·MAD`, floor 0.05), a 15 s window with ≥80% persistence and ≥8 answers, and three patterns
(`fear-high` / `friction-high` / `sadness-low`). Offers are opt-in (default off), one per step,
≥5 min apart, ≤2 per session, and vanish after 20 s. Every threshold is a pilot hypothesis, not a
validated attention classifier — keep the port in sync with `INTERVENTION_RULES_RU.md` if the
spec is re-issued.

## Frontend (SPA)

- **The same binary serves the built SPA.** `make build_frontend` runs `npm install && npm run build`
  (Vite, `outDir: dist`, `assetsDir: static`); the server returns `frontend/dist/index.html` for any
  non-`/api` path, so client-side routes need no server config. `frontend/dist` is gitignored —
  source edits reach the running site only after a rebuild.
- **Routing is hand-rolled; `react-router-dom` is dead weight.** `src/context/NavigationContext.jsx`
  keeps `currentPage` and pushes history entries; `App.jsx` switches on it (`home`, `features`,
  `detector`, `privacy`, `contact`; unknown paths render `home`). react-router sits in
  `package.json` and the forced `react-vendor` chunk but is never imported in `src/`.
- **Two navigation helpers with different targets.** `navigateTo(page)` switches the top-level page
  (demo buttons → `detector`, every "Обсудить пилот" / header CTA → the `contact` page).
  `navigateToSection(id)` scrolls to an element of the landing page (double rAF + `scrollIntoView`);
  targets need both the `id` and CSS `scroll-margin-top: 92px` for the sticky header.
- **Landing anchor ids are the menu contract** (a rename fails silently — the menu just stops
  scrolling). In `Home.jsx`: `technology` (hero), `solutions` (analysis cards), `industries`,
  `cases` (benefit cards + decision banner), `demo` (CTA band), `contact` (CTA contact column);
  `about` is on the `<footer>` element in `Footer.jsx`.
- **Nothing sends email.** All "Обсудить пилот" buttons call `navigateTo('contact')`; `mailto:` 
  links exist only as information on the contact page. A real email flow would need a new
  backend route — the binary has no SMTP code.
- **Assets:** `frontend/public/static/` referenced as `/static/<file>` (Vite copies `public/` into
  `dist/`). Branding is `razuma.svg` + `skolkovo.webp`; photos are `.webp`. The landing hero
  background lives in `landing.css` (`url('/static/hero.webp')`), not in JSX — swap the file there
  too when changing the image.
- **Translations:** `src/utils/translations.js` holds RU and EN; `t('a.b.c')` returns the key on a
  miss (a missing translation shows a raw key in the UI). Landing card lists are per-language arrays
  of objects paired with the `ANALYSIS_ICONS` / `BENEFIT_ICONS` arrays **by index** — reorder one,
  reorder the other.
- **Tooling:** the frontend uses **only Vite** (`npm run dev` / `npm run build` / `make build_frontend`).
  The former Vitest/Testing Library/jsdom and ESLint/Prettier stack was removed — its newer versions
  required Node ≥ 22 while the project targets Node 20, and it produced `npm warn EBADENGINE` noise.

## Compass SPA (`compass/frontend`)

A second, independent SPA — the "Клинический компас" clinical UX prototype (68 demo screens,
doctor/patient roles, media recorder). React 18 + Vite 5 + TypeScript on Node 20, deliberately
aligned with `frontend/`; it has its own `node_modules` and shares no code with the landing.

- **No Next.js, no server.** The delivered archive was a Next 16 App Router app; it was re-exported
  as a pure SPA. There are no route handlers and no Node in production — the only artifact is static.
  The prototype's 128 KB state machine and HTML templates in `src/prototype/engine.js` are kept
  as-is (typed by `engine.d.ts`); `Compass.tsx` renders its HTML with `html-react-parser`. Replacing
  the 68 screens with TSX components is a per-screen task for later — don't "clean up" engine.js.
- **History routing on purpose.** `/compass/P03`, `/compass/capture`, hand-rolled in `App.tsx` (no
  `react-router`). Because these are real URLs, the host must answer them with `compass/index.html`.
  The C++ server does (`handleServeCompass`); production is bare-metal nginx serving static files,
  where `location / { try_files $uri $uri/ /index.html; }` would answer with the **landing** and the
  landing would render its home page — that was the "Записать видео opens the main page" bug. The
  vhost therefore needs, before `location /`:
  `location ^~ /compass/ { try_files $uri $uri/ /compass/index.html; }` plus
  `location = /compass { return 301 /compass/; }` (`config/nginx` has both).
- **The build lands inside the landing's dist.** `make build_compass` writes
  `frontend/dist/compass/` (`base: '/compass/'`, so assets resolve under `/compass/`). Deployment needs no
  new step: `update_vm` and CI already copy all of `frontend/dist/*` to the VM, so the app shows up at
  `https://razuma.tech/compass/` — C++ and the deploy scripts are untouched, but the nginx fallback
  above is a one-time vhost requirement, not part of the artifact copy.
- **Build order matters.** The landing's Vite build empties `frontend/dist`, which would delete
  `compass/`; `make build_frontend` therefore builds the landing first and then calls
  `make build_compass`. `make build` (hence `update_vm`/CI) inherits the order.
- **The C++ binary serves it locally too.** `Server::handleServeCompass` maps `/compass` (301 to
  `/compass/`), `/compass/` and other `/compass/...` paths to `frontend/compass/`; `/compass/assets/*`
  still goes through the normal static-asset branch. Before this, `/compass/` matched the landing
  React fallback. `cd frontend/dist && python3 -m http.server 8080` checks static assets only —
  plain `http.server` has no SPA fallback, so deep links 404 there.
- **Checks:** `cd compass/frontend && npm run typecheck && npm run build && node tools/check-engine.mjs`
  (`check-engine.mjs` is framework-free and covers all 68 screens, roles, the demo OTP and HTML
  escaping). `tools/browser-smoke.cjs` needs Playwright plus a Chromium download; `tools/migrate.mjs`
  was dropped with the Next adapter.

## Mobile apps (Android + iOS, `mobile/`)

A [Capacitor](https://capacitorjs.com) 7 shell packages the SPA as native apps. It is **not**
part of `make build` — it needs Node and, for store artifacts, the Android/iOS SDKs.

```bash
make build_mobile    # frontend/dist-mobile (a second Vite build)
make mobile_sync     # build + cap sync into mobile/android and mobile/ios
cd mobile && npx cap open android    # or `cap open ios` (macOS)
```

- **Two Vite builds, one source tree.** `frontend/vite.mobile.config.js` overrides `root` to
  `frontend/mobile-app/` so Vite emits an `index.html` (Capacitor's local server resolves `/`
  to `index.html`; an entry named `mobile.html` would 404) and writes `frontend/dist-mobile/`
  with `base: './'`. The app renders `frontend/src/mobile/MobileApp.jsx` — Detector, Focus and
  Privacy tabs over the shared components, **no marketing landing and no Compass**.
- **`VITE_API_URL` must be absolute and HTTPS** (`frontend/.env.mobile`, default
  `https://alpha.razuma.pro/api`). Inside the WebView the origin is `https://localhost`
  (Android) or `capacitor://localhost` (iOS), so the web default of a relative `/api` can never
  reach the backend. Android also blocks cleartext HTTP.
- **Camera works through `getUserMedia`, not a plugin.** Android declares `CAMERA` /
  `RECORD_AUDIO` / `MODIFY_AUDIO_SETTINGS`; Capacitor's `BridgeWebChromeClient` then requests the
  runtime grant when the page asks. iOS needs the `NS*UsageDescription` keys and **iOS 14.3+**
  (WKWebView `getUserMedia`); Capacitor already sets `allowsInlineMediaPlayback`. Verify on a
  physical device — simulator camera support is misleading.
- **Tab state reuses `NavigationContext`**, so the consent link's `navigateTo('privacy')` still
  works; `main.jsx` seeds the path to `/detector` because Capacitor always opens `/index.html`.
  `key={page}` remounts the screen, so leaving Focus stops the camera.
- **The app is cross-origin.** Its WebView origin (`https://localhost` / `capacitor://localhost`)
  differs from the API host, so the CORS allow-list in `Server::sendHttpResponse` must include
  the analytics headers (`X-Client-Id`, `X-Traffic-Source`, `X-Referrer`) — it does now. Without
  that, every preflighted request is blocked before reaching a handler.
- **Capacitor 7 (not 8) is deliberate:** v8 requires Node ≥22, while the repo targets Node 20.
- **JDK 21 is required for Gradle.** The dev box defaults to JDK 25, which Gradle 8.11.1
  rejects; `mobile/android/local.properties` (gitignored) pins
  `org.gradle.java.home=/usr/lib/jvm/java-21-openjdk-amd64`, and `make mobile_android`
  exports `JAVA_HOME_ANDROID`. The installed SDK at `/usr/lib/android-sdk` currently has
  only `platform-tools`; a full SDK is needed for an APK.
- **Icons/splash are generated, not hand-edited.** `mobile/assets/{icon-only,icon-foreground,
  icon-background,splash,splash-dark}.png` are the source of truth; `npm run assets`
  (`@capacitor/assets`) rewrites every Android mipmap/splash and the iOS catalog. They were
  rendered from `frontend/public/static/razuma.svg`.
- **Store metadata lives in `mobile/STORE_LISTING.md`** — RU/EN copy, the wellness
  positioning (never diagnosis), Apple review notes and the Play data-safety answers. The
  Privacy tab shows the matching in-app disclaimer (`mobile.wellnessNote`).

### Practices pilot (`frontend/src/practices/`)

The B2C "практики" module is a fourth mobile tab (`practices`), deliberately isolated from
the landing, Compass and Detector/Focus screens. It is local-first for the pilot:

- **Storage:** `practiceStore.js` writes `razuma_practices_v1` (attempts, favorites, recording
  notes) and `razuma_practice_active_v1` (resumable in-flight attempt) to `localStorage`. The
  active record has `phase: 'player' | 'result'`, so a tab switch on the rating screen restores
  the result instead of losing it. On load, any `in_progress` attempt without a live active
  record is closed as interrupted. Practice/recording data is device-local; no backend route
  or account is involved. The global "delete profile" action clears practice data, the
  analytics queue/session/first-open marker and the anonymous client id.
- **Catalog:** `catalog.v1.json` ships in the bundle (11 demo practices, RU/EN, versions,
  `published`, steps whose durations must sum to `durationSec`). `utils/catalog.js` validates
  this in dev; attempts store a title/version snapshot so unpublished practices stay readable
  in history while `published: false` excludes them from new recommendations.
- **Flow:** home → goal/time/sound picker → card → player → result → history/weekly review.
  `PlayerScreen` pauses on `visibilitychange`, requests a screen wake lock for long practices,
  saves every 5 s and on unmount, and restores a paused attempt after a tab switch or WebView
  restart. The player records `elapsedSec`; the result is saved even when the rating is
  skipped. The history screen groups the week by practice, filters attempts by a selected
  practice, and allows editing an answer. Android hardware Back is handled through
  `useHardwareBack` / `@capacitor/app` (in `frontend` and `mobile` dependencies).
- **Recording (F02):** `RecordFlow` owns intro → capture → note. `useRecorder` wraps
  `getUserMedia` + `MediaRecorder` (max 90 s, voice or video circle), previews the blob, and
  stops all tracks on stop/cancel/unmount. The original blob is **not persisted**; `addNote`
  stores only `{format, durationSec, text, analysis, correctedState}`. History has a
  «Записи» section with delete. Android declares `RECORD_AUDIO` and
  `android.hardware.microphone`; iOS already had camera/microphone usage strings. Permission
  denial offers "try voice" and quick-pick. Switching mobile tabs during capture/preview/note
  prompts before discarding; the player records real wall-clock duration. F09 analysis is still
  a null placeholder.
- **Analytics (ТЗ §7):** `utils/analytics.js` queues allowlisted code/number/boolean events in
  `localStorage` and flushes them with a stable `event_id`; `MobileApp` injects the API transport
  and calls `trackAppOpen()` once per launch (`first_open` / `app_open`). The C++ route
  `POST /api/analytics/event` validates the event allowlist, strips every non-allowlisted prop
  (no story text/media/transcript), dedupes `event_id` in Dragonfly for 7 days and writes a
  `source:"client"` record via `AnalyticsLogger::logProductEvent`. Transient failures
  (network/5xx/429/401/404/408) stay queued and retry with backoff; other 4xx responses are
  dropped. A failed JSONL write releases the dedupe key and returns 503. The endpoint must be
  deployed before events reach the live API.
- **Theme:** all styles are scoped to `.practices-root`; the fixed shell chrome is only
  recoloured while the tab is active (`.mobile-shell--practices`). Keep new screens inside
  `practices/` rather than adding landing CSS.
- **Tests:** `cd frontend && npm run test:practices` runs the pure logic and store tests with
  `node --test` (no extra dependency).
- **Not implemented yet:** recording analysis (F09), server-side history and remote catalog
  publishing. `scripts/analytics_report.py` still targets the contest/Focus metrics, not yet
  the ТЗ §7 product report.

## Code conventions

The codebase is **inconsistent** — match the file you are editing rather than imposing one style.

- **Header guards:** `#pragma once` dominant (25 of 35 headers); a few use `#ifndef` guards.
- **Member naming:** mixed. Trailing underscore (`epoll_fd_`, `post_routes_`, `host_`) in `server/`,
  `config/`, `db/`; `m_` prefix (`m_config`, `m_accessToken`) in `ai/`, `emotionai/`, `client/`.
- **Namespaces:** `audio`, `emotionai`, `db` are used; `server/` and `config/` classes are largely
  in the global namespace. `namespace fs = std::filesystem` is the standard alias.
- **Logging:** use the `LOG_INFO` / `LOG_ERROR` / `LOG_WARN` / `LOG_DEBUG` macros (415 uses).
  `Logger::instance()` direct calls appear only 11 times, mostly in `main.cpp` before init.
- **JSON:** `nlohmann/json`. **Config:** yaml-cpp behind the typed accessors in `src/config/Config.h`.
- **Singletons:** `Config::instance()`, `Logger::instance()`.
- **Tests:** GoogleTest + gmock. `tests/mocks/MockEmotiEffLib.h` allows tests to run without model
  weights. Test configs live in `tests/configs/` on ports 8081–8083 and Redis DBs 1–3 so they never
  collide with a dev server.
- **Solution notes:** implemented features, architectural decisions and significant fixes get a
  Markdown note in `docs/solutions/` (see `docs/solutions/README.md` for the required sections and
  index). This is how we keep the rationale, algorithm, verification/evidence, limitations and
  conclusion discoverable later. **Commit these notes to git with the corresponding change** (same
  commit or a `docs:` commit in the same branch/PR) and update the existing note when behaviour
  changes.
- **Frontend:** components are named exports in `src/components/`, one stylesheet per area in
  `src/styles/components/` (`landing.css` for the home page), tokens in `src/styles/global.css`
  (`--layout-padding-x`, `--color-*`). UI text goes through `t()` — add keys to both RU and EN
  halves of `translations.js`.

## Layout map

| Path | Contents |
|---|---|
| `src/server/` | epoll HTTP server, routing, `ThreadPool` |
| `src/emotionai/` | `Image`, `Audio`, `FileProcessor` — inference orchestration |
| `src/focus/` | `FocusSessionManager` — in-memory Focus camera session (emotional dynamics); nothing persisted |
| `src/ai/` | `AIClient` — OpenAI-compatible model client for the Focus task breakdown and the image/video LLM second stage |
| `src/mtcnn/` | face detection (pnet/rnet/onet) |
| `src/audio/` | `LibrosaFeatureExtractor` (FFTW3-based), `BurnoutAnalyzer` |
| `src/analytics/` | `AnalyticsLogger` — append-only JSONL event log for contest analytics (see below) |
| `src/db/` | `RedisManager`, `DragonflyManager`, `TaskManager` |
| `src/cluster/` | `ClusterManager`, `DistributedTaskManager` |
| `src/storage/` | `FileStorage` interface + Local / NFS / S3 (MinIO) |
| `src/metrics/` | Prometheus collector and middleware |
| `frontend/src/` | React 18 + Vite 5 SPA; landing = `components/Home.jsx` + `styles/components/landing.css`; i18n = `utils/translations.js` |
| `compass/frontend/` | second SPA: clinical "Клинический компас" prototype (React 18 + Vite 5 + TS, history routing), builds into `frontend/dist/compass/` |
| `config/` | YAML profiles, `nginx` vhost template, `service` systemd unit |
| `docker/` | five compose variants, one per deployment topology |
| `training/` | PyTorch training and dataset prep |
| `scripts/` | contest analytics: `emulate_focus_users.py` + `analytics_report.py` (see `scripts/README.md`) |
| `tests/` | unit / integration / end_to_end / benchmark |
| `docs/solutions/` | committed solution notes: rationale, algorithm, verification, limitations (index in `docs/solutions/README.md`) |

## YouGile MCP (task management)

The YouGile MCP server (`yougile_*` tools) is configured at the **project level** in
`.opencode/opencode.jsonc`. It runs via a launcher script at
`.opencode/mcp/yougile-launcher.mjs` that:

1. Reads the repo-root `.env` file
2. Maps `YOUGILE_API_TOKEN` → `YOUGILE_API_KEY`
3. Passes `YOUGILE_COMPANY_ID` from `.env`
4. Spawns `@nebelov/yougile-mcp` with the correct environment

This means the server is only available when working inside the EmotionAI project.
Both variables must be present in `.env` (see `.env.example`). The `.mcp.json` file
previously at the repo root has been removed — OpenCode does not read that format.

## Guardrails

- **Never commit** `config.yaml`, `models/`, `.venv/`, `build/`, `uploads/`, `results/`, `logs/`,
  `data/`, `frontend/dist/` — all gitignored, and `config.yaml` holds credentials
  (`dragonfly.password`, `ai.api_key`).
- **`contrib/emotiefflib` submodule is always dirty after `make install` — this is expected, not a
  problem.** The two modified files (`emotieffcpplib/CMakeLists.txt`,
  `models/prepare_models_for_emotieffcpplib.py`) are exactly the content of the tracked
  `emotiefflib.patch`, applied by `install_deps.sh:64`. The changes live in the parent repo as the
  patch file, so they are reproducible for anyone running `make install`. **Never commit inside the
  submodule or bump the parent's submodule pointer** — a local fork commit is unreachable for other
  clones and breaks their `git submodule update`, and `git apply` would then fail on re-install.
  The long-term fix is a PR upstream to `sb-ai-lab/EmotiEffLib`; after it merges, bump the pointer
  and delete the patch file plus the `git apply` line in `install_deps.sh`.
- `requirements.txt` is for **training/export only**. Adding a package there does not make it
  available to the running server.
- The systemd unit `config/service` will not start as written: `ExecStart` points at
  `build/EmotionAI` (actual binary is `build/emotionai`) and passes `--config`, which the binary
  does not parse.
- Default bind is `0.0.0.0:80`, which needs root or a `cap_net_bind_service` capability.
- A stray empty directory named `mkdir/` sits in the repo root — an artifact, not a real module.
