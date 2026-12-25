# Networking Basics for Cloud and DevOps

Most application problems that look like code bugs are network problems: a
wrong port, a blocked firewall rule, a bad DNS record or a missing route.
This page covers the ideas and commands you need first.

## IP addresses and CIDR

An IPv4 address has 32 bits, written as four numbers, for example
`10.0.1.15`. IPv6 has 128 bits and is written with colons.

CIDR notation adds a prefix length that says how many leading bits are fixed:

- `10.0.0.0/16` - 65,536 addresses, prefix 16.
- `10.0.1.0/24` - 256 addresses, prefix 24.
- `192.168.1.10/32` - exactly one address.

Smaller prefix length means a larger network. Useful ranges:

- `10.0.0.0/8`, `172.16.0.0/12`, `192.168.0.0/16` are private.
- `127.0.0.0/8` is the local loopback address.
- `169.254.0.0/16` is link-local, often used when DHCP fails.

Plan address ranges before you create VPCs. Overlapping ranges make peering
and VPN connections hard or impossible.

## Ports and protocols

- **TCP** - reliable, ordered connections. Used by HTTP(S), SSH, databases and
  most APIs.
- **UDP** - no connection or delivery guarantee. Used by DNS queries, VoIP and
  many monitoring systems.
- **Port** - a number that selects a service on a host.

| Port | Service |
| --- | --- |
| 22 | SSH |
| 53 | DNS (TCP and UDP) |
| 80 | HTTP |
| 443 | HTTPS |
| 3000 | Common development web app |
| 5432 | PostgreSQL |
| 6379 | Redis |
| 8080 | Common proxy or alternate HTTP port |

A service binds to an address and a port. Binding to `127.0.0.1` accepts only
local connections; binding to `0.0.0.0` accepts connections on every network
interface. In containers, the application must often bind to `0.0.0.0` to
receive forwarded traffic.

## DNS

DNS turns a name such as `api.example.com` into an IP address.

- **A record** - name to IPv4 address.
- **AAAA record** - name to IPv6 address.
- **CNAME record** - alias from one name to another name.
- **MX record** - mail server.
- **TXT record** - free text, often used for verification.
- **TTL** - how long resolvers may cache a record, in seconds.

Lower TTL values make changes faster but increase query load. Keep TTL normal
for stable records and lower it before a planned migration.

Troubleshooting commands:

```bash
# Look up an address
nslookup api.example.com
dig api.example.com +short

# Show the path to a host (ICMP may be blocked)
traceroute api.example.com
```

## Firewalls, security groups and network ACLs

Cloud firewalls and security groups control which traffic is allowed. A rule
usually has:

- direction: inbound or outbound;
- protocol and port range;
- source or destination address range;
- priority or order;
- an allow or deny action;
- a target such as a subnet, network tag or security group.

Default-deny inbound is a good starting point. Open only the ports the
application needs, and restrict administrative ports to a known address or a
bastion. Do not open SSH (22) or RDP (3389) or databases to the whole
internet. A stateful firewall remembers allowed connections, so the reply
traffic does not need a separate rule.

## Load balancers, NAT and reverse proxies

- **Layer 4 load balancer** - balances TCP or UDP connections by address and
  port. It does not read HTTP paths.
- **Layer 7 load balancer** - balances HTTP requests by path, header or host.
- **Health check** - the load balancer sends a request to each backend and
  removes unhealthy ones.
- **NAT gateway** - lets private instances start outbound connections while
  blocking unsolicited inbound connections.
- **Reverse proxy** - accepts client requests and forwards them to backend
  services, often with TLS termination and caching. Nginx is a common example.
- **Forward proxy** - sits between clients and the internet for outgoing
  traffic.

Set health checks to a cheap endpoint such as `/healthz` that returns 200 only
when the service can do its job. A health check that always returns 200 hides
real failures.

## TLS and certificates

TLS encrypts traffic between a client and a server. HTTPS is HTTP inside TLS.
The server presents a certificate signed by a certificate authority (CA).

- Keep certificates valid and renew them before they expire. Let's Encrypt
  certificates last 90 days; automation avoids surprises.
- Terminate TLS at the load balancer or reverse proxy, or inside the app.
- Use TLS 1.2 or newer.
- The certificate must match the host name the client requests.
- A self-signed certificate causes client errors unless the client trusts it.

```bash
# Show certificate details for a host
openssl s_client -connect api.example.com:443 -servername api.example.com </dev/null

# Check certificate expiry
echo | openssl s_client -connect api.example.com:443 2>/dev/null | openssl x509 -noout -dates
```

## Troubleshooting checklist

Test from the inside out. Do not guess.

1. Does DNS resolve? `nslookup name` or `dig name`.
2. Is the service listening? `ss -tulpn` on Linux.
3. Can the host reach the port? `curl -v http://host:port/healthz` or
   `nc -vz host port`.
4. Is a firewall or security group blocking the traffic? Check flow logs or
   firewall logs.
5. Does the route exist? Check route tables and NAT.
6. Is the load balancer target healthy? Check the target group or backend
   state.
7. Is the application logging connection errors? Read the logs.

```bash
# Show listening TCP sockets and processes
ss -tulpn

# Check whether a port is reachable
nc -vz 10.0.1.15 5432

# Show HTTP response headers only
curl -I https://api.example.com/healthz

# Trace a request with timing details
curl -v --max-time 5 https://api.example.com/healthz
```

When you ask for help, share the exact command, error text and the direction
(client to server or server to client). That short information removes most
guessing.
