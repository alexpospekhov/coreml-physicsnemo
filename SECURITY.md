# Security Policy

## Weight Supply Chain

- Converted Apple Silicon model releases distribute zero pickle files (`.pt`, `.pth`, `.ckpt`, `.pkl`).
- Every upstream checkpoint hash and converted `.aimodel` artifact hash is tracked in `Docs/Compatibility/` and verified offline via `verify.py` / `shasum -a 256`.
- `AppleSiliconPhysics` enforces strict SHA-256 digest checks and symlink/path-traversal rejection (`verifiedAsset`, `resolvedAsset`) before loading any model manifest or weight file.

## Reporting a Vulnerability

If you discover a weight integrity mismatch, path validation issue, or security concern in any Swift package or conversion script in this repository, please open a private security advisory via GitHub Security Advisories on `alexpospekhov/coreml-physicsnemo`.
