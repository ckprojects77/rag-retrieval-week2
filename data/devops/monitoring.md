# Monitoring and Observability

Monitoring tells you whether a system is healthy. Observability helps you
answer why it is not healthy. The three main signals are metrics, logs and
traces.

## Metrics, logs and traces

- **Metric** - a number recorded over time, such as request count, error rate,
  CPU usage or latency. Cheap to store and good for graphs and alerts.
- **Log** - a timestamped text record of one event. Good for details and
  debugging, expensive at high volume.
- **Trace** - the path of one request through several services, split into
  spans. Shows where time is spent and which call failed.
- **Event / audit log** - a record of a change, such as a deployment or a
  permission change.

Use metrics to detect a problem, traces to locate the slow service and logs
to see the exact error.

## Golden signals

Watch these four things for every service:

1. **Latency** - how long requests take. Separate success from failure;
   fast errors are not healthy.
2. **Traffic** - requests per second or jobs per minute.
3. **Errors** - failed requests, exceptions and wrong responses.
4. **Saturation** - how full the resources are: CPU, memory, disk, queue
   length and connection pool.

Also track availability and, for batch jobs, how old the last successful run
is.

## SLI, SLO and error budget

- **SLI (Service Level Indicator)** - a measured number, for example the
  percentage of successful requests or the 95th percentile latency.
- **SLO (Service Level Objective)** - the target for that number, for example
  99.9% of requests succeed over 30 days.
- **Error budget** - the allowed failures: 0.1% of requests in that example.
- **SLA** - an agreement with a customer, usually with a penalty. Keep the SLO
  stricter than the SLA.

When the error budget is spent, slow down risky changes and fix reliability.
This turns reliability into a shared decision, not an argument.

## Alerts that people trust

An alert must be actionable. If nobody can do anything when it fires, it is
noise. Noise teaches people to ignore alerts.

- Alert on symptoms users feel: high error rate, high latency, service down.
- Use causes such as high CPU only when they reliably lead to a symptom.
- Use a short `for` duration, for example "error rate above 5% for 5 minutes",
  to avoid a single spike waking someone.
- Every alert names an owner and links to a runbook.
- Use warning and critical levels. Page only for critical, urgent problems.
- Review alerts after an incident. Delete or tune alerts that never help.

## Prometheus and Grafana

Prometheus collects numeric time series by scraping an HTTP endpoint on each
service. It stores samples with labels such as `service`, `method` and
`status`.

- **Counter** - only increases, such as `http_requests_total`.
- **Gauge** - goes up and down, such as memory in use.
- **Histogram** - counts observations in buckets, used to calculate
  percentiles such as p95 latency.
- **Label** - a dimension. Do not use high-cardinality values such as user ID
  or raw URL as a label; it explodes storage.

```promql
# Request rate per service over 5 minutes
sum(rate(http_requests_total[5m])) by (service)

# 5xx error ratio
sum(rate(http_requests_total{status=~"5.."}[5m]))
  / sum(rate(http_requests_total[5m]))

# 95th percentile latency
histogram_quantile(0.95, sum(rate(http_request_duration_seconds_bucket[5m])) by (le))
```

Grafana reads Prometheus and other data sources and shows dashboards. A good
dashboard starts with the golden signals, then shows resources and
dependencies. Avoid dashboards with fifty panels that nobody reads.

## Logging good messages

- Use a structured format such as JSON with a timestamp, level, service,
  message and request ID.
- Log at the right level: DEBUG for development detail, INFO for normal
  events, WARNING for a recoverable problem, ERROR for a failed operation.
- Never log passwords, tokens, API keys, full card numbers or private
  personal data. Mask or remove them before the log line is written.
- Include a correlation or trace ID so logs can be joined to one request.
- Do not log in a tight loop. Sample or count repeated errors.

## Health checks and smoke tests

- **Liveness check** - is the process alive? Restart it if not.
- **Readiness check** - can the service handle traffic now? Remove it from
  the load balancer if not.
- **Smoke test** - after deploy, call a few real endpoints and check the
  response.

Deep checks that call the database or a downstream service belong in
readiness or monitoring, not in liveness. A slow database must not cause a
restart loop.

## Runbooks and incidents

A runbook is a short guide for one alert:

1. What the alert means and how urgent it is.
2. First checks: dashboard, logs, recent deployments.
3. Common causes and how to confirm each one.
4. Safe mitigation steps, including rollback.
5. Who to contact if the first steps do not help.

After an incident, write a blameless review: what happened, what helped, what
was slow and which concrete changes will prevent it next time. Track those
changes until they are done.
