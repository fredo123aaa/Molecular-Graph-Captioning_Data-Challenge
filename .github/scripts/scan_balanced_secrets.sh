#!/usr/bin/env bash
set -euo pipefail
# Public official release, pinned version and archive checksum. No repository secret required.
version=8.30.1
archive="${RUNNER_TEMP}/gitleaks_${version}_linux_x64.tar.gz"
curl --fail --silent --show-error --location --retry 3 \
  "https://github.com/gitleaks/gitleaks/releases/download/v${version}/gitleaks_${version}_linux_x64.tar.gz" -o "$archive"
printf '%s  %s\n' '551f6fc83ea457d62a0d98237cbad105af8d557003051f41f3e7ca7b3f2470eb' "$archive" | sha256sum --check --status
tar -xzf "$archive" -C "$RUNNER_TEMP" gitleaks
scanner="${RUNNER_TEMP}/gitleaks"
config='.github/balanced-gitleaks.toml'
# Prefer the protected base branch's rules after the first installation.
if [[ -n "${BASE_SHA:-}" && ! "$BASE_SHA" =~ ^0+$ ]] && git cat-file -e "${BASE_SHA}:${config}" 2>/dev/null; then
  git show "${BASE_SHA}:${config}" > "${RUNNER_TEMP}/balanced-gitleaks.toml"
  config="${RUNNER_TEMP}/balanced-gitleaks.toml"
fi
if [[ -n "${BASE_SHA:-}" && ! "$BASE_SHA" =~ ^0+$ ]]; then
  "$scanner" git --config "$config" --redact=100 --no-banner --ignore-gitleaks-allow \
    --gitleaks-ignore-path /dev/null --log-opts="${BASE_SHA}..${HEAD_SHA}" .
else
  # Manual runs audit the current source tree rather than accepting an empty scan.
  "$scanner" dir --config "$config" --redact=100 --no-banner --ignore-gitleaks-allow \
    --gitleaks-ignore-path /dev/null .
fi
