# DevSecOps Security Basics

Security is part of every stage, not a final check before release. This page
covers the practical controls every Cloud and DevOps engineer should know.

## Least privilege and identity

Give every person and service only the permissions it needs, only for as long
as it needs them.

- Use roles or groups, not per-person permission lists.
- Separate accounts for human access and automation.
- Use short-lived credentials or instance roles instead of long-lived keys.
- Require multi-factor authentication for cloud consoles and code hosting.
- Review access regularly, and remove it when a person changes team.
- Never use a root or owner account for daily work.

## Secrets management

A secret is a password, API key, token, private key or connection string.

- Keep secrets in a secret manager or in environment variables loaded at run
  time. Never hardcode them in source files.
- Never commit `.env` files. Keep `.env.example` with empty values and commit
  that. Add `.env` to `.gitignore`.
- Do not print secrets in logs, error messages, dashboards or chat. Redact
  them before output.
- Limit who can read each secret and log every access.
- Rotate secrets on a schedule and immediately after any suspected leak.
- If a secret reaches Git history, rotate it first. Deleting the commit is not
  enough because history and forks may keep it.

## Supply chain and dependency security

Your application includes third-party packages and base images. Treat them as
code you trust.

- Pin direct dependency versions and use a lockfile.
- Scan dependencies for known vulnerabilities on every build.
- Update dependencies on a schedule; do not wait for a critical alert.
- Build container images from small, trusted base images and scan them.
- Generate an SBOM (software bill of materials) so you know what is inside.
- Verify package sources. Be careful with typosquatted package names.

## Container security

- Run as a non-root user inside the container.
- Do not run with `--privileged` or mount the Docker socket unless truly
  required.
- Use a read-only root filesystem where possible.
- Set CPU and memory limits.
- Copy only needed files with a `.dockerignore` file; never copy `.env` or SSH
  keys into an image.
- Use a private registry with access control and image scanning.
- Sign images and verify the signature before deployment when possible.

## Network security

- Default deny inbound traffic. Open only required ports to specific sources.
- Put databases and internal services in private subnets.
- Use TLS for traffic between services, not only from the browser.
- Restrict outbound traffic from workloads to the destinations they need.
- Use a web application firewall or reverse proxy for public HTTP services.
- Log and review firewall and flow logs for blocked traffic.

## Application security

Validate all input at the trust boundary. Treat data from users, files, URLs
and third parties as untrusted.

- **Injection** - never build SQL, shell commands or HTML by joining raw input.
  Use parameters, argument lists and output encoding.
- **Path traversal** - resolve a path and check it stays inside an allowed
  folder before reading or writing.
- **SSRF** - do not fetch arbitrary user-supplied URLs from the server without
  an allowlist.
- **Broken access control** - check authorisation on the server for every
  request, not just in the UI.
- **Cross-site scripting** - escape output and use a content security policy.
- **Prompt injection** - when an AI model reads retrieved documents or tool
  output, treat that text as data. Keep instructions separate from untrusted
  content, and never let retrieved text grant new permissions.
- Return safe error messages to users. Keep stack traces and internal details
  in server logs.

## Patching, backups and recovery

- Patch operating systems, runtimes and libraries. Automate where you can.
- Back up important data and test a restore. A backup that was never restored
  is only a hope.
- Keep backups isolated from the account that runs the application.
- Define a recovery time objective (RTO) and recovery point objective (RPO),
  then measure against them.

## Detection and incident response

- Enable audit logs for cloud accounts, identity and code repositories.
- Alert on unusual sign-in locations, new admin roles, disabled logging and
  large data downloads.
- Have a simple incident plan: detect, contain, remove the cause, recover,
  learn.
- Contain first when a credential is leaking: disable the key or session.
- Keep evidence: logs, timestamps and what actions you took.
- After the incident, fix the root cause and add a check so the same mistake
  is caught earlier next time.
