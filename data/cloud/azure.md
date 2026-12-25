# Core Azure Services

Microsoft Azure is a cloud platform with compute, storage, identity and
networking services. New accounts start with a subscription and a spending
limit. Check the limit before you create billable resources.

## Accounts and organisation

- **Tenant** - the Azure Active Directory (Microsoft Entra ID) directory for
  one organisation.
- **Subscription** - the billing and access boundary. Resources are billed to
  one subscription.
- **Resource group** - a logical folder for related resources. Delete the
  group to delete every resource inside it.
- **Region** - a geographic location such as `eastus` or `westeurope`.
- **Resource Manager** - the control layer that creates and manages resources.

Use one resource group per application and environment, for example
`rg-shop-prod` and `rg-shop-dev`. This makes cleanup and access control simple.

## Virtual Machines

Azure Virtual Machines are virtual servers with a chosen size and operating
system image.

- **VM size** - CPU, memory and local disk, for example `Standard_B1s`.
- **Image** - the starting operating system, such as Ubuntu or Windows Server.
- **Managed disk** - storage attached to the VM, managed by Azure.
- **Availability set / zone** - spreads VMs so one failure does not stop all.
- **Network interface (NIC)** - connects the VM to a virtual network.

```bash
# List resource groups (read-only)
az group list --output table

# Create a small Linux VM (creates billable resources)
az vm create \
  --resource-group rg-demo \
  --name vm-demo \
  --image Ubuntu2404 \
  --size Standard_B1s \
  --admin-username azureuser \
  --generate-ssh-keys

# Stop and deallocate a VM so compute billing stops
az vm deallocate --resource-group rg-demo --name vm-demo

# Delete the whole resource group
az group delete --name rg-demo --yes
```

A stopped VM that is not deallocated can still cost money for its reserved
compute. `az vm deallocate` releases the compute.

## Azure Blob Storage

Blob Storage stores objects in containers. A storage account holds the
containers and their settings.

- **Storage account** - a globally unique name and the top-level resource.
- **Container** - a group of blobs, similar to a bucket.
- **Blob** - the stored file or object.
- **Access tier** - Hot, Cool, Cold or Archive.
- **SAS token** - a signed URL that grants limited access for a set time.
- **Lifecycle rule** - moves or deletes blobs after a number of days.

Keep the storage account firewall closed to the public and use private
endpoints or a restricted network rule. Never put a storage account key or
connection string in source code.

```bash
# Create a container (billable storage account must exist)
az storage container create --name demo --account-name mystorageaccount

# Upload a file with a short-lived SAS token
az storage blob upload \
  --account-name mystorageaccount \
  --container-name demo \
  --name notes.txt \
  --file notes.txt
```

## Microsoft Entra ID and RBAC

Microsoft Entra ID handles users, groups and applications. Role-based access
control (RBAC) gives permissions at a scope: management group, subscription,
resource group or single resource.

- **Role definition** - a list of allowed actions, for example Reader or
  Contributor.
- **Role assignment** - binds a role to a user, group or service principal at
  a scope.
- **Managed identity** - an identity for a resource, so the code does not need
  a stored password or key.
- **Service principal** - an application identity used by automation.

Give the smallest role at the smallest scope. A Contributor role on the whole
subscription is much more access than most people need.

## Virtual Network (VNet)

A VNet is a private network in Azure.

- **Address space** - the CIDR range, for example `10.10.0.0/16`.
- **Subnet** - a smaller range used by one part of the application.
- **Network security group (NSG)** - allow/deny rules for traffic on a subnet
  or NIC.
- **Azure Load Balancer** - distributes traffic between VMs or scale sets.
- **Application Gateway** - a layer 7 load balancer with TLS and a web
  application firewall.
- **VPN Gateway / ExpressRoute** - private connection to an on-premises
  network.

A common beginner design uses a public subnet for the load balancer and
private subnets for the application and database. Allow only the ports the
application needs.

## Azure Monitor

Azure Monitor collects metrics, logs and alerts.

- **Metrics** - numeric values such as CPU percentage over time.
- **Log Analytics workspace** - stores queryable logs.
- **Alert rule** - runs a query or metric check and triggers an action.
- **Action group** - the email, SMS or webhook used by an alert.

```bash
# Show recent activity in one resource group (read-only)
az monitor activity-log list --resource-group rg-demo --output table

# Show CPU metric for a VM (read-only)
az monitor metrics list \
  --resource /subscriptions/<sub-id>/resourceGroups/rg-demo/providers/Microsoft.Compute/virtualMachines/vm-demo \
  --metric PercentageCPU
```

Start with alerts for high CPU, low free disk, failed health probes and a
sudden drop in requests. Keep alert thresholds specific, so people do not
learn to ignore them.
