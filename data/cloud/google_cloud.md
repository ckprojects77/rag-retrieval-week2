# Google Cloud Basics

Google Cloud (GCP) organises resources in a project inside an organisation and
a billing account. Most services are enabled per project. Check the billing
account and budget alerts before you create resources.

## Projects and hierarchy

- **Organisation** - the top-level group for a company.
- **Folder** - groups projects, for example by team or environment.
- **Project** - the main boundary for resources, APIs and billing.
- **Billing account** - pays for the projects linked to it.
- **Quota** - limits on how much of a service one project may use.

Choose a clear project ID such as `shop-prod-1234`. Resource names are inside
the project; the project ID is globally unique.

## Compute Engine

Compute Engine gives virtual machines called instances.

- **Machine type** - CPU and memory, for example `e2-micro` or `e2-standard-2`.
- **Image** - the starting operating system, such as Debian or Ubuntu.
- **Persistent disk** - network storage attached to the instance.
- **Instance group** - a group of identical instances, managed or unmanaged.
- **Managed instance group** - autoscales and recreates failed instances.
- **Metadata server** - a local service that lets code read instance
  information and short-lived service account tokens.

```bash
# Set the active project
gcloud config set project shop-demo-1234

# Create a small VM (creates billable resources)
gcloud compute instances create vm-demo \
  --zone=europe-west1-b \
  --machine-type=e2-micro \
  --image-family=debian-12 \
  --image-project=debian-cloud

# List instances (read-only)
gcloud compute instances list

# Stop an instance so compute billing stops
gcloud compute instances stop vm-demo --zone=europe-west1-b
```

Never open a firewall rule from `0.0.0.0/0` to SSH or a database port. Use
Identity-Aware Proxy or a bastion host for administrative access.

## Cloud Storage

Cloud Storage stores objects in buckets. Bucket names are globally unique.

- **Bucket** - the top-level container.
- **Object** - the file and its metadata.
- **Storage class** - Standard, Nearline, Coldline or Archive.
- **Lifecycle rule** - moves or deletes objects after a time or version count.
- **Uniform bucket-level access** - permissions are set on the bucket, not on
  each object. It is simpler and safer.
- **Signed URL** - a time-limited URL that grants access to one object.

```bash
# Create a bucket in a region (creates billable storage)
gcloud storage buckets create gs://my-demo-bucket-1234 \
  --location=europe-west1 \
  --uniform-bucket-level-access

# Copy a file into the bucket
gcloud storage cp notes.txt gs://my-demo-bucket-1234/notes.txt

# List objects
gcloud storage ls gs://my-demo-bucket-1234/
```

Use uniform bucket-level access and public access prevention on every bucket
that holds private data.

## IAM and service accounts

IAM controls who can do what on a resource.

- **Member** - a user, group, service account or domain.
- **Role** - a set of permissions. Basic roles (Owner, Editor, Viewer) are wide;
  prefer predefined or custom roles.
- **Service account** - an identity for an application or workload, not a
  person.
- **Service account key** - a downloaded credential file. Avoid keys; attach the
  service account to the resource instead.
- **Workload Identity** - lets Kubernetes and other workloads act as a service
  account without a stored key.

Grant a role on the narrowest resource possible. Audit service accounts that
have Owner or Editor.

## VPC networking

A VPC network connects your resources.

- **Subnet** - a regional IP range for your resources.
- **Firewall rule** - allows or denies traffic. Rules use network tags or
  service accounts.
- **Cloud NAT** - lets private instances reach the internet for updates
  without an external IP address.
- **Cloud Load Balancing** - global or regional load balancing.
- **VPC peering** - private connection between two VPC networks.
- **Cloud VPN / Interconnect** - private link to an on-premises network.

Use VPC firewall rules with specific source ranges and tags. Do not rely on an
instance having a public IP to control access; the firewall rule is the real
control.

## Cloud Monitoring and Logging

- **Metrics** - numeric time series such as CPU usage or request latency.
- **Logs** - text records, collected per project in Cloud Logging.
- **Log sink** - exports logs to Cloud Storage or BigQuery.
- **Alerting policy** - triggers when a metric or log condition is true.
- **Uptime check** - probes a public URL from several locations.

```bash
# Show recent compute instance metrics (read-only)
gcloud monitoring metrics list --filter='metric.type="compute.googleapis.com/instance/cpu/utilization"'

# Read recent log entries for one instance (read-only)
gcloud logging read 'resource.type="gce_instance"' --limit=20
```

Enable budget alerts and create a few useful alerting policies first: high
CPU, low disk space, failed health check and a spike in 5xx responses.
