# Security Policy

## Architecture & Attack Surface

`skyborn-plot` (`skybornplot`) executes plotting geometry, streamline integration, Line Integral Convolution (LIC), projected raster lookup, and force-directed label repulsion inside a pure-Rust PyO3 extension (`skybornplot-core` and `skybornplot-py`) without linking C or Fortran runtime libraries. Rust dependencies are checked continuously against RustSec advisories and license rules in [`deny.toml`](deny.toml).

## Supported Versions

Security fixes are provided for the current minor release series on `main`:

| Version | Supported |
| --- | --- |
| `0.4.x` | Yes |
| `< 0.4.0` | No |

## Reporting a Vulnerability

Please **do not** report security vulnerabilities through public GitHub issues, discussions, or pull requests.

Report vulnerabilities privately through [GitHub Security Advisories](https://github.com/skyborn-org/skyborn-plot/security/advisories/new) for `skyborn-org/skyborn-plot` so maintainers can investigate and prepare a coordinated fix prior to public disclosure.

When submitting a report, please include:

- Affected `skyborn-plot` version (`python3 -B -c "import skybornplot; print(skybornplot.__version__)"`) and installation method (PyPI wheel or source build)
- Operating system, architecture, Python version, and Matplotlib/NumPy versions
- Minimal reproduction steps triggering the issue (for example, malformed grid arrays causing out-of-bounds indexing, panic across FFI, or unbounded allocation)
- Expected vs. actual behavior and potential security impact

## Disclosure Process

1. Maintainers acknowledge receipt and assess severity and affected versions.
2. A fix is developed and verified in private alongside a regression test.
3. A patched release is published under the BSD 3-Clause License and an advisory is disclosed with reporter credit if requested.

## Verifying Release Artifacts

Official release wheels and `SHA256SUMS.txt` published by [`.github/workflows/build-wheels.yml`](.github/workflows/build-wheels.yml) include SLSA build provenance attestations. You can verify any downloaded wheel or checksum file using the [GitHub CLI](https://cli.github.com/):

```bash
gh attestation verify <wheel-file>.whl --repo skyborn-org/skyborn-plot
gh attestation verify SHA256SUMS.txt --repo skyborn-org/skyborn-plot
```

To also verify local checksums against the attested `SHA256SUMS.txt`:

```bash
sha256sum -c SHA256SUMS.txt --ignore-missing
```
