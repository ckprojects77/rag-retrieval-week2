# CI/CD Basics

CI (Continuous Integration) means every change is built and tested
automatically. CD (Continuous Delivery or Continuous Deployment) means a
tested change can reach an environment automatically. Together they reduce
manual steps and make releases smaller and safer.

## Pipeline stages

A typical pipeline runs these stages in order:

1. **Checkout** - get the exact commit from the repository.
2. **Install** - restore a lockfile and install dependencies.
3. **Lint and format check** - catch style and obvious errors early.
4. **Unit tests** - fast tests with no external dependencies.
5. **Build** - create a wheel, binary or container image.
6. **Security scan** - scan dependencies, code and the image.
7. **Publish** - push the image or package to a registry.
8. **Deploy** - apply the new version to staging, then production.
9. **Verify** - run a smoke test or health check after deploy.
10. **Rollback** - return to the previous known-good version if verify fails.

Fail fast: put cheap checks first. A failing test should stop the pipeline
before it builds and pushes an image.

## Pipeline rules

- One pipeline file is kept in version control with the code.
- The same pipeline runs on every branch and pull request.
- A change needs a passing pipeline before merge.
- Secrets come from the pipeline secret store, never from the repository.
- Deploy to production only from the main branch and only after tests pass.
- Build once, promote the same artifact. Rebuilding for each environment lets
  a different artifact reach production.
- Pin base images and tool versions. A floating `latest` tag changes without a
  commit.

## Example: GitHub Actions

```yaml
name: ci

on:
  push:
    branches: [main]
  pull_request:

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
          cache: pip
      - run: python -m pip install -r requirements.txt
      - run: python -m pytest -q

  build:
    needs: test
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - run: docker build -t my-app:${{ github.sha }} .
```

Use repository secrets or an OIDC role instead of long-lived cloud keys. The
example uses a SHA tag, so every image is traceable to one commit.

## Example: Jenkinsfile stages

```groovy
pipeline {
  agent any
  stages {
    stage('Install') {
      steps { sh 'python -m pip install -r requirements.txt' }
    }
    stage('Test') {
      steps { sh 'python -m pytest -q' }
    }
    stage('Build') {
      steps { sh 'docker build -t my-app:${GIT_COMMIT} .' }
    }
    stage('Deploy staging') {
      when { branch 'main' }
      steps { sh './scripts/deploy.sh staging' }
    }
  }
}
```

Jenkins needs plugins for credentials and pipeline steps. Keep the Jenkins
controller free of build work: run jobs on agents.

## Secrets in pipelines

- Store secrets in the platform secret store.
- Mask secrets in logs.
- Give each pipeline its own identity with limited permissions.
- Rotate a secret if it was ever printed or committed.
- Never echo a secret, even for debugging. Print whether it is set instead.

## Database changes

Schema migrations must run as a pipeline step, separate from the application
start. A migration should be backward compatible during a rolling deploy:
add the new column first, deploy code that writes both, then remove old code.
Have a tested rollback plan for every migration.

## Deployment strategies

- **Recreate** - stop old, start new. Simple, with downtime.
- **Rolling** - replace instances in small batches. No full downtime, but two
  versions run at once for a short time.
- **Blue-green** - run the new version beside the old version, then switch
  traffic. Rollback is a quick switch back.
- **Canary** - send a small percentage of traffic to the new version and
  watch error rates before ramping up.

Rolling and canary need backward-compatible APIs and database changes.

## Good pipeline habits

- Keep pipeline time short. Cache dependencies and split slow tests.
- Make tests deterministic. A flaky test that fails randomly destroys trust.
- Show the commit SHA, test results and artifact version in the run summary.
- Send failure alerts to the people who own the service.
- Record who deployed what, and when.
- Test rollback, not only deployment. A rollback path that was never run is
  not known to work.
