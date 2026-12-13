# Repository Guidelines

## Project Structure & Module Organization

This repository is currently a blank project scaffold. Keep the root focused on configuration and documentation as implementation is added. Place application code in `src/`, automated tests in `tests/`, reusable media or fixtures in `assets/`, and developer utilities in `scripts/`. Mirror source paths in the test tree; for example, test `src/story/generator.py` with `tests/story/test_generator.py`. Avoid committing generated videos, build output, caches, or local environments; add those paths to `.gitignore` when the relevant tooling is introduced.

## Build, Test, and Development Commands

No build system or dependency manifest has been committed yet. When selecting tooling, expose a small, documented command set through a `Makefile` or package scripts. Prefer predictable entry points such as:

- `make setup` — install development dependencies.
- `make run` — start the application locally.
- `make test` — run the complete automated test suite.
- `make lint` — run formatting and static-analysis checks.

Update this section when real commands become available; contributors should not need to infer them from CI configuration.

## Coding Style & Naming Conventions

Use the formatter and linter standard for the chosen language, and commit their configuration with the first source files. Use spaces rather than tabs unless the formatter requires otherwise. Choose descriptive names: `snake_case` for Python modules and functions, `camelCase` for JavaScript or TypeScript variables, and `PascalCase` for classes and components. Keep modules focused, make side effects explicit, and document non-obvious video-processing assumptions.

## Testing Guidelines

Every behavior change should include a test. Keep tests deterministic: use small checked-in fixtures and mock network calls, model APIs, and expensive rendering jobs. Name tests after observable behavior, such as `test_rejects_empty_story`. Add regression tests for bug fixes. Once a test framework is selected, document coverage expectations and the exact invocation here.

## Commit & Pull Request Guidelines

There is no Git history from which to derive an existing convention. Use short, imperative commit subjects, optionally with a Conventional Commit prefix, such as `feat: add scene parser` or `fix: preserve clip order`. Pull requests should explain the purpose, summarize implementation and validation, link related issues, and call out configuration changes. Include screenshots or short sample renders for visible video-output changes, while keeping large binaries outside Git.

## Security & Configuration

Never commit API keys, credentials, or private media. Store local values in ignored `.env` files and provide a sanitized `.env.example` whenever configuration variables are added.
