# Balanced workflow

AI may inspect, edit, test and commit locally for the authorized task. It must present the concrete changes and wait for the owner's approval before pushing any ref or equivalent remote code write. Pushing does not authorize merging, releases or deployment. Each requires its own explicit approval. New PRs remain drafts.

## Checks

`Balanced quality` parses changed Python files, version-4 notebook code cells (including IPython transformations) and JSON files without executing project modules. Existing unchanged legacy defects are outside this introduction-of-regressions gate. It runs the repository's CPU pytest tests when both `requirements-checks.txt` and `tests/test_*.py` are present. Repositories without that test contract receive syntax/structure checks, not a claim that model behavior has been tested. Full GPU runs, external services and protected datasets are never required by this lightweight workflow.

`Balanced secrets` uses Gitleaks with default provider/generic rules plus an escaped-notebook W&B assignment rule. PR/push runs scan new commits relative to the base; manual runs scan the current source tree. Redaction is enabled, source values are not printed by the syntax check, and inline scanner-suppression comments are ignored. Historical exposure still requires credential revocation and investigation. A passing check does not prove that no secret exists.

The workflow has read-only repository permissions, does not persist checkout credentials, uses commit-pinned official actions and a checksum-verified scanner release, and has no deployment or automatic merge step. It uses `pull_request`, not privileged `pull_request_target`. Treat public PR code as untrusted and never give these jobs production secrets. Updates to actions/scanner pins should be reviewed.

## GitHub enforcement and limits

On supported repositories, the default branch requires PRs, resolved review conversations, and blocks deletion and force pushes. No bypass actor is added. Required `Balanced quality` and `Balanced secrets` checks are enabled only after their workflows have been uploaded and confirmed to report successfully. No second-person approval is required: the owner cannot approve PRs authored under the same personal account. CODEOWNERS routes sensitive files for review; it does not enforce an independent human identity here.

Private-repository rulesets and server-side secret protection depend on the GitHub plan/license. If unavailable, the workflow and working agreement remain useful but do not create server enforcement. A local AI using the owner's credentials is not technically separated from the owner. Personal credentials outside an isolated agent environment and a separate restricted agent identity are needed for stronger separation.

Local Codex command rules are additional best-effort prompts. They do not cover every alternate CLI/API/browser path and must not be represented as a complete security boundary. Managed policy may override local settings. Review user approval explicitly even when another agent automatically approves a technical command.
