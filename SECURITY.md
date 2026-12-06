# Security

Please report vulnerabilities privately through GitHub's **Report a vulnerability** button on the Security tab of this repository. Do not open a public issue.

We aim to acknowledge reports within 3 working days.

## Design notes

- The tool reads files (or stdin) and prints. It does not contact a cluster, apply anything, or make network requests.
- Manifests can contain secrets (env values, tokens in args). The tool prints flag values only when it reports on them; review output before sharing it in issues.
- `make models` (maintainers only) reads public model metadata from the Hugging Face Hub without a token.
- No telemetry.
