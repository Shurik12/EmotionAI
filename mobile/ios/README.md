# iOS builds without a Mac

The iOS app is built by [`.github/workflows/ios.yml`](../../.github/workflows/ios.yml) on a
GitHub-hosted **macOS runner**. You drive everything from Ubuntu with `git`/`gh`; Apple's
toolchain runs in GitHub's VM.

Two modes:

| Mode | Needs an Apple account? | What it produces |
|---|---|---|
| **Unsigned simulator build** (always runs) | no | a compile check of the Xcode project + Pods; catches Swift/pod/plugin breakage |
| **Signed IPA** (runs when the signing secrets exist) | yes | an installable `.ipa` (artifact) and optional TestFlight upload |

## 1. Unsigned check (no Apple account)

```bash
gh workflow run ios.yml
gh run list --workflow ios.yml --limit 1
gh run watch <run-id>
```

This is enough to verify the iOS project builds after a Capacitor/plugin update. It cannot be
installed on a device — it targets the simulator and has no signature.

## 2. Signed IPA (Apple Developer Program required)

A free Apple ID can only create short-lived development assets through Xcode, not reliably on
CI. Use the paid Developer Program for anything you want to install/share.

### 2.1 App ID

In [Apple Developer → Identifiers](https://developer.apple.com/account/resources/identifiers)
create an **App ID** (explicit) for `tech.razuma.emotionai`. This must match
`mobile/ios/App/App.xcodeproj` and `capacitor.config.ts`.

### 2.2 Create a signing certificate from Ubuntu

Generate the key + CSR locally (no Mac, no Keychain):

```bash
openssl req -new -newkey rsa:2048 -nodes \
  -keyout ios-dist.key -out ios-dist.csr \
  -subj "/CN=Razuma Distribution/C=RU"
```

Upload `ios-dist.csr` in **Certificates → + → Apple Distribution** (for App Store/Ad Hoc) or
**Apple Development** (for the `development` method), then download the `.cer`.

Convert it to a `.p12` entirely on Ubuntu:

```bash
openssl x509 -inform DER -in distribution.cer -out distribution.pem
openssl pkcs12 -export -inkey ios-dist.key -in distribution.pem \
  -out distribution.p12 -name "Razuma Distribution"
# remember the export password — it goes into IOS_CERT_PASSWORD
```

Keep `ios-dist.key` safe; it is the private half of the certificate.

### 2.3 Provisioning profile

**Profiles → +** → pick the type, then the App ID, then the certificate:

| `export_method` | Profile type | Certificate |
|---|---|---|
| `development` | iOS App Development | Apple Development |
| `ad-hoc` | Ad Hoc | Apple Distribution |
| `app-store-connect` | App Store | Apple Distribution |

Download the `.mobileprovision`. The workflow reads its **Name** and **Team ID** directly, so
you do not need separate secrets for those.

### 2.4 GitHub secrets

From Ubuntu, in the repo checkout:

```bash
gh secret set IOS_CERT_P12_BASE64           < <(base64 -w0 distribution.p12)
gh secret set IOS_PROVISION_PROFILE_BASE64  < <(base64 -w0 Razuma_AppStore.mobileprovision)
gh secret set IOS_CERT_PASSWORD             # paste the p12 export password
```

Optional:

```bash
# App token, only if security.api_token is enabled on the backend
gh secret set VITE_API_TOKEN

# TestFlight upload (App Store Connect → Users and Access → Integrations)
gh secret set APPSTORE_API_KEY_ID
gh secret set APPSTORE_API_ISSUER_ID
gh secret set APPSTORE_API_PRIVATE_KEY_BASE64 < <(base64 -w0 AuthKey_XXXXXXXXXX.p8)
```

The API host defaults to `https://razuma.tech/api` (it overrides the committed
`frontend/.env.mobile`). To change it without a commit:

```bash
gh variable set VITE_API_URL --body "https://your-host/api"
```

### 2.5 Build

> The workflow must exist on the ref you dispatch. If the branch is not merged to `main` yet,
> either push a tag (`git tag ios-v0.1.0 && git push origin ios-v0.1.0`) or dispatch with
> `--ref <branch>`; the Actions UI only lists workflows from the default branch.

```bash
gh workflow run ios.yml \
  -f export_method=app-store-connect \
  -f upload_to_testflight=true

gh run list --workflow ios.yml --limit 1
gh run watch <run-id>
gh run download <run-id> -n razuma-ios-<run-number>
```

The `.ipa` lands in `build/ipa/` inside the workflow and as the `razuma-ios-*` artifact. With
`upload_to_testflight=true` it is also pushed to TestFlight (after App Store Connect processes
it, usually a few minutes).

## Installing without a Mac

- **TestFlight** is the practical path: App Store Connect → TestFlight → add the build to an
  internal/external group; install via the TestFlight app on the iPhone.
- **Ad Hoc** IPAs need the device UDID registered in the profile; install them with a service
  like Diawi/InstallOnAir, or `xcrun devicectl device install app` on a Mac.
- There is no `adb`-equivalent on Linux for iOS.

## What the workflow does

1. `npm ci` in `frontend/` + `mobile/`, then `npm run build:mobile` (writes
   `frontend/.env.mobile.local` from `VITE_API_URL`/`VITE_API_TOKEN`).
2. `npx cap sync ios` + `pod install`.
3. Unsigned simulator build (`CODE_SIGNING_ALLOWED=NO`) — always.
4. Imports the certificate/profile into a temporary keychain, archives with manual signing, and
   exports the IPA with an `ExportOptions.plist` generated from the profile.
5. Optionally uploads to TestFlight, then stores the IPA as an artifact. Build logs are uploaded
   on failure.

## Notes and troubleshooting

- **A shared scheme is committed** at
  `mobile/ios/App/App.xcodeproj/xcshareddata/xcschemes/App.xcscheme`. `xcodebuild` on CI only
  finds schemes that are shared; do not delete it.
- **`No profiles for 'tech.razuma.emotionai' were found`** → the App ID or profile type does not
  match the certificate, or the profile was not installed (check the secret is valid base64).
- **`No signing certificate "iOS Distribution" found`** → wrong `.p12`/password, or you picked a
  Development certificate with an App Store profile.
- **The app cannot reach the backend** → set the `VITE_API_URL` variable; the committed
  `frontend/.env.mobile` may point at a different deployment.
- **Camera/Focus** can only be validated on a physical iPhone (iOS 14.3+ for `getUserMedia`);
  the simulator has no real camera.
- macOS runner minutes are billed (10× on private repos). The workflow is manual/tag-only to keep
  cost down.
