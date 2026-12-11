# Provider login

Studio can connect a model provider with either an API key or a direct sign-in.
The sign-in option exists for people whose provider plan is sold as a monthly
subscription and who cannot create an API key: it reuses the same public OAuth
flow as the provider's own CLI.

## Supported sign-ins

| Provider | Flow | What it authorises | API transport |
| --- | --- | --- | --- |
| Claude (Anthropic) | OAuth code, paste the code from the browser | Claude Pro or Max account | Anthropic Messages API with a bearer OAuth token |
| Kimi (Moonshot) | Device code, approve on the verification page | Kimi Code plan | OpenAI-compatible `https://api.kimi.com/coding/v1` |
| Google Gemini | OAuth code, paste the code from the browser | Gemini CLI / Google account | Code Assist (`cloudcode-pa.googleapis.com`) |

Every other preset keeps working exactly as before with an API key.

## Use it

1. Open **Models** and choose **Add endpoint** (the same dialog is available
   from the globe menu in Chat, Agents and the IDE).
2. Pick the provider. When it supports sign-in, the dialog shows **Use … plan
   instead of an API key**.
3. Select it and press **Sign in**. Claude and Gemini open a browser page; paste
   the authorization code back into the dialog. Kimi shows a short device code
   and a verification link; the dialog polls until you approve it.
4. Studio fetches the provider's current model list as soon as the sign-in
   completes (and **Fetch models** re-fetches on demand). Choose a model from
   the live picker or type an id, then **Save provider**. The model now appears
   in every picker.

The dialog can also sign out or start again with a different account. Signing
out affects every endpoint that uses the same provider account.

## What is stored where

- `agent-workspace/provider-auth.json` (mode 0600, git-ignored) holds access and
  refresh tokens, the account label and the Gemini project id.
- Endpoints store only `auth: "oauth"` and the provider id. No token is copied
  into `endpoints.json`.
- The API returns `signed_in`, `account`, `expires_at` and the sign-in method.
  Access and refresh tokens are never returned, logged or shown in errors.
- Access tokens refresh shortly before expiry. A rejected refresh token removes
  the stored credential and the endpoint reports **Not signed in** until you
  sign in again. The sign-in survives Studio restarts: restarting does not ask
  for another login, and only **Sign out** removes it.

## Gemini notes

Gemini subscription quota is served by the Code Assist API, not by the public
OpenAI-compatible Gemini endpoint. The first request looks up the managed
project for the account and caches it. Accounts that Google requires to bring
their own project can set `GOOGLE_CLOUD_PROJECT` (a string project id, not a
project number) before starting Studio. If Google refuses the account, the
error message names the reason and the variable to set.

Studio does not bundle Google OAuth client credentials, because a shared client
secret cannot be committed to a public repository. Create an OAuth client of
type **Desktop app** in the Google Cloud Console, then start Studio with its
values in the environment:

```bash
export MARIANA_GEMINI_CLIENT_ID="…apps.googleusercontent.com"
export MARIANA_GEMINI_CLIENT_SECRET="…"
```

The sign-in redirect URI must be `https://codeassist.google.com/authcode`. The
two values are read when a sign-in or refresh starts and are never written to
`provider-auth.json` or returned by the API. Without them, the Gemini sign-in
reports that it is not configured; a Gemini API-key endpoint still works.

## Adding another provider

Provider definitions live in `mariana/studio/models/auth.py`:

- `flow: "oauth_code"` needs an authorize URL, token URL, client id, redirect
  URI, scopes and the token encoding (`json` or `form`). PKCE and state are
  generated automatically.
- `flow: "device_code"` needs a device-authorization URL, token URL and client
  id. `poll()` implements RFC 8628 pending, slow-down and expiry handling.

The gateway uses the returned access token through the endpoint's
`auth_provider`. A provider whose API is not OpenAI-compatible or Anthropic
Messages needs a backend in `mariana/studio/models/backends/` and an entry in
`BACKENDS`; Gemini is the worked example.

## Verification

```bash
python -m pytest tests/test_studio_models_auth.py tests/test_studio_api_models.py -q
python -m pytest tests/test_studio_models.py tests/test_studio_models_backends.py -q
node --check mariana/studio/web/js/providers.js
```

Unit tests mock the provider endpoints on loopback. A live sign-in needs a real
account and is not part of the CPU-only suite.
