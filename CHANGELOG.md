# Changelog

## 0.1.1

- Prepared release metadata for GitHub/Zenodo archiving.
- Added a reproducibility guide and release checklist.
- Removed internal-development wording from public diagnostics without changing numerical analysis.
- Added Python 3.13 to continuous-integration coverage.
- Disambiguated labels when comparing result directories with identical basenames.
- Added regression coverage for comparison labels.
- Fixed YAML output format lists such as `[svg, png]`.
- `example run` now copies examples to a writable working directory instead of writing inside site-packages.
- Added direct execution support for the A2A WT quick example after external data installation.
- Added regression coverage for output-format normalization.
- The external WT quick tutorial uses one worker to avoid platform-specific multiprocessing cleanup issues.

## 0.1.0 - 2026-08-04

- Initial installable release.
- Three friction estimators and common MFPT integration.
- YAML-configured CLI with validation, batch and comparison commands.
- Synthetic installation test and A2A-ZM241385 WT quick-example configuration.
- External dataset installation for large trajectory arrays.
