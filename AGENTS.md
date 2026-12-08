# VeriStream contributor guide

## Changes and verification

- Keep changes focused and follow the conventions in the files you edit.
- Run the relevant checks for the code you change and report what you ran.
- Update the README when you introduce or change setup, run, or test commands.
- Distinguish cryptographic provenance verification from probabilistic manipulation detection in code and documentation.

## Credentials and private media

- Keep secrets in local environment variables or an approved secret manager. Use placeholders in tracked example configuration.
- Keep private media, generated results, and local datasets in ignored directories. Commit only synthetic or explicitly approved fixtures.
- Review staged files and diffs for credentials, API keys, and private data before committing.
