# Copy the knowledge base from Compose's Qdrant into the cluster's Qdrant, instead of
# indexing everything again (~26 min of GPU work for the library alone).
#
# How: Qdrant makes a snapshot (one file with the whole collection) and the cluster's Qdrant
# restores it by downloading it straight from Compose's Qdrant. The same snapshot file is
# what a backup to S3 would be (AWS step).
#
# Needs: docker compose up -d qdrant   and   k8s\up.ps1 done.
$ErrorActionPreference = "Stop"
$collection = "knowledge"

$snap = Invoke-RestMethod -Method Post "http://127.0.0.1:6333/collections/$collection/snapshots?wait=true"
$name = $snap.result.name
Write-Host "Snapshot in Compose's Qdrant: $name ($([math]::Round($snap.result.size / 1MB, 1)) MB)"

# Runs inside the agent pod: it can reach both Qdrants (the cluster one as "qdrant",
# Compose's as "compose-qdrant", see host-services.yaml). The snapshot never lands on your disk.
$script = @"
import httpx
url = 'http://compose-qdrant:6333/collections/$collection/snapshots/$name'
r = httpx.put('http://qdrant:6333/collections/$collection/snapshots/recover?wait=true',
              json={'location': url, 'priority': 'snapshot'}, timeout=600)
print('recover:', r.status_code, r.text[:200])
info = httpx.get('http://qdrant:6333/collections/$collection').json()['result']
print('points in the cluster:', info['points_count'])
"@
$script | kubectl -n local-ai-agent exec -i deploy/agent -- python -

# The snapshot file is not needed in Compose's Qdrant any more.
Invoke-RestMethod -Method Delete "http://127.0.0.1:6333/collections/$collection/snapshots/$name" | Out-Null
