# GitHub workflow

Work proceeds after DocuMind's verified checkpoint. Start from clean `main` or an isolated task branch, consult the backlog, and keep related tests and documentation with the feature. Update ticket status through review and testing; record evidence for the accepted epic.

Before committing, verify GitHub authentication, repo origin, existing policies and hooks, and the configured author email against the authorized account. Review the staged diff and verify there are no datasets, runtime secrets, checkpoints or cache files. Do not rewrite published history or override repository requirements. Inspect author, committer, message, and changed files before pushing to the verified project origin. Compare the remote branch SHA after the push.

| Phase | Checkpoint |
|---|---|
| Planning | Architecture, contracts, backlog, and gates reviewed |
| Each epic | Regression results, code review, acceptance evidence, and updated trackers |
| Release preparation | Reproduced deployment smoke test and published documentation |

The CI workflow installs the locked dependencies, runs the tests in a clean Linux image, and exercises production Compose readiness and prediction with a synthetic baseline fixture. Training and corpus-based evaluation run independently from CI.

The described functionality is planned. Runtime verification is pending.
