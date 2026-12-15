# Repository checks

- **Balanced quality** checks changed Python, notebook and JSON syntax. It also runs CPU tests when `requirements-checks.txt` and `tests/test_*.py` are present.
- **Balanced secrets** scans new commits for credentials with Gitleaks. Manual runs scan the current source tree.

Other workflows run project tests and style checks where configured. Syntax and secret checks do not replace those tests.
