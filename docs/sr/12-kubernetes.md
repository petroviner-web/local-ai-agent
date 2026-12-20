# 12 — Kubernetes: agent i Qdrant u klasteru

## Šta smo uradili, u jednoj rečenici

Agent i Qdrant sada mogu da rade u Kubernetes klasteru Docker Desktopa: Kubernetes ih sam
podiže kad padnu i ne šalje im saobraćaj dok nisu spremni. Ollama i Whisper ostaju u Docker
Compose-u sa GPU-om.

## Zašto Kubernetes, kad Compose radi?

Na jednom računaru Compose je jednostavniji i troši manje RAM-a. Kubernetes ovde učimo zbog
onoga što radi na serverima:

| | Compose | Kubernetes |
|---|---|---|
| način rada | „pokreni ove kontejnere“ | „ovo je **željeno stanje**“, a klaster ga stalno održava |
| proces se zaglavi | ništa | `livenessProbe` padne, pa restart |
| zavisnost (Ollama) ne radi | prima pitanja i vraća greške | `readinessProbe`: bez saobraćaja dok se ne oporavi |
| nova verzija | kratak prekid | rollout, a `kubectl rollout undo` vraća staru |
| više servera | ne može | isti manifesti |
| tajne | `.env` | `Secret`, odvojen od koda |

Isti manifesti su i osnova za cloud (sledeći korak, AWS).

## Arhitektura

```
 Windows (tvoj računar)
 ├─ Docker Compose ─ ollama (GPU) :11434 · whisper (GPU) :9000 · qdrant :6333 (original)
 └─ Kubernetes (Docker Desktop, kubeadm, 1 čvor), namespace local-ai-agent
     ├─ Deployment agent ── Service agent :8000 ← kubectl port-forward → localhost:8001
     ├─ StatefulSet qdrant ─ Service qdrant :6333, PVC 2 Gi (kopija baze znanja)
     └─ Service ollama / whisper / compose-qdrant ── EndpointSlice → 192.168.65.254 (Compose)
```

## Fajlovi (`k8s/`)

| fajl | šta je i zašto |
|---|---|
| `namespace.yaml` | sve na jednom mestu; `kubectl delete namespace local-ai-agent` briše sve |
| `configmap.yaml` | podešavanja van image-a (adrese, modeli) |
| `host-services.yaml` | **Service bez selektora + EndpointSlice**: imena `ollama`, `whisper` vode van klastera, u Compose |
| `qdrant.yaml` | **StatefulSet** + Service + `volumeClaimTemplates` (sopstveni disk) |
| `agent.yaml` | **Deployment** + Service, probe, `securityContext`, `resources`, `hostPath` za `data/` |
| `kustomization.yaml` | `kubectl apply -k k8s` primenjuje sve zajedno |
| `up.ps1` | build image-a, Secret sa API ključem, apply, čekanje dok sve ne bude spremno |
| `copy-qdrant.ps1` | kopira bazu znanja iz Compose-a u klaster preko snapshota |
| `local-paths.yaml` | pravi ga `up.ps1`, sa putanjama tvog računara; nije u git-u |

## Pojmovi koje treba znati objasniti

**Pod, Deployment, StatefulSet.** Pod je jedan ili više kontejnera koji rade zajedno.
Deployment drži zadati broj *zamenljivih* podova, koji dobijaju nova imena (`agent-bfd597467-…`).
StatefulSet je za baze: pod ima stalno ime (`qdrant-0`) i **svoj disk** (PVC), koji ga prati
kroz restarte.

**Service.** Stalna adresa i DNS ime (`http://qdrant:6333`) ispred podova, koji se menjaju.
Obično podove nalazi po labeli (`selector: app: qdrant`). Naši `ollama`/`whisper` Service-i nemaju
selektor, nego EndpointSlice koji ručno pokazuje na Docker Desktop host. Ako Ollama jednog dana
pređe u klaster, menja se samo taj fajl, a podešavanja agenta ostaju ista.

**Tri probe.** Agent ima dva nova endpointa:
- `startupProbe` (`/livez`): do 60 s za pokretanje, pre nego što ostale probe počnu da važe.
- `livenessProbe` (`/livez`): „da li proces živi?“. Ako ne, restart. Namerno ne proverava
  Ollamu, jer spora Ollama ne sme da izazove restart agenta.
- `readinessProbe` (`/readyz`): „mogu li da odgovaram?“ (Ollama i Qdrant dostupni). Ako ne,
  pod ostaje, ali ne dobija saobraćaj.

**requests / limits.** `requests` je ono što raspoređivač rezerviše za pod. `limits` je
plafon: preko memorijskog limita kontejner se ubija (`OOMKilled`).

**ConfigMap i Secret.** Isti image, različita podešavanja po okruženju. API ključ je u
Secret-u, koji pravi `up.ps1` (iz `.env` ili nasumično) i koji nikad nije u git-u.
Napomena: Secret je samo base64, a ne šifra. Prava zaštita je kontrola pristupa (RBAC) i
šifrovanje etcd-a u produkciji.

**Bezbednost poda.** `runAsNonRoot`, korisnik 1000, `allowPrivilegeEscalation: false` i
odbačene sve Linux „capabilities“.

**Zašto `replicas: 1` i `strategy: Recreate`.** Katalog indeksiranih fajlova
(`data/state/sources.json`) i poslovi indeksiranja žive u jednom procesu. Dve kopije bi pisale
isti fajl. Za skaliranje bi katalog prvo morao da pređe u bazu. To je dobar primer da se
aplikacija mora *pripremiti* za skaliranje, jer Kubernetes ne može sam da je skalira.

## Problemi na koje smo naišli (i šta oni uče)

1. **kind vs kubeadm.** Docker Desktop je prvo napravio *kind* klaster. On ima svoj containerd,
   pa nije video naš lokalni image (`ErrImageNeverPull`) ni folder `data` (`hostPath … is not a
   directory`). Kubeadm koristi Docker runtime, pa deli image-e i foldere. U cloudu bi image
   išao u registry (ECR na AWS-u).
2. **`host.docker.internal` ne postoji u klasteru.** To ime postoji samo za Compose kontejnere.
   Probom smo našli adresu hosta (`192.168.65.254`) i umotali je u Service + EndpointSlice.
3. **`:latest` znači „uvek preuzmi“.** Zato `imagePullPolicy: IfNotPresent` (Qdrant) i `Never`
   (naš agent, postoji samo lokalno).
4. **Novi image pod istim tagom** Kubernetes ne primećuje. Zato `up.ps1` radi
   `rollout restart`. U produkciji svaka verzija dobija svoj tag (npr. git hash).

## Baza znanja: kopija, ne novo indeksiranje

`copy-qdrant.ps1` pravi snapshot u Compose Qdrant-u (55,7 MB). Qdrant u klasteru ga sam
preuzme (`snapshots/recover`) preko Service-a `compose-qdrant`, za 7,6 s. Rezultat: 5040 delova
(biblioteka 4088, kviz 506, moje 446), umesto oko 30 minuta GPU posla. Isti snapshot fajl je i
rezervna kopija, koju u AWS koraku šaljemo u S3.

## Provera (urađena)

| test | rezultat |
|---|---|
| `up.ps1` | qdrant-0 i agent 1/1 Running |
| `/readyz` | `{"ready":true,"ollama":true,"qdrant":true}` |
| `/api/models` bez ključa | 401 (u klasteru je ključ obavezan) |
| `/api/sources` | 194 izvora; biblioteka 4088, kviz 506, moje 446 |
| `/v1/chat/completions`, `local-agent`, „Ko kupuje imanje u Višnjiku?“ | „Lopahin … [1]“ sa izvorima |
| obrisan pod agenta | novi pod za 2 s, spreman za 14 s |
| ugašena Ollama | agent 0/1 (not ready), **0 restarta** |
| Ollama ponovo upaljena | agent sam 1/1 |

## Komande

```powershell
docker compose up -d ollama qdrant                    # GPU servisi (i original baze)
powershell -ExecutionPolicy Bypass -File k8s\up.ps1   # deploy / update
powershell -ExecutionPolicy Bypass -File k8s\copy-qdrant.ps1   # samo prvi put
kubectl -n local-ai-agent port-forward svc/agent 8001:8000      # http://localhost:8001
kubectl -n local-ai-agent get pods                    # stanje
kubectl -n local-ai-agent logs deploy/agent -f        # logovi
kubectl -n local-ai-agent rollout undo deployment/agent   # vrati prethodnu verziju
kubectl delete namespace local-ai-agent               # ukloni sve (i kopiju baze u klasteru)
```

API ključ (za stranicu na :8001):
`kubectl -n local-ai-agent get secret agent-secrets -o jsonpath='{.data.API_KEY}'`, pa base64
dekodiranje.

Kad ne vežbaš Kubernetes, isključi ga u Docker Desktopu, jer sam klaster troši 1–2 GB RAM-a.

## Pitanja koja ti mogu postaviti

**Zašto Ollama nije u klasteru?** GPU u Kubernetesu traži NVIDIA device plugin. Na
Windows/WSL-u je to krhko, a kartica od 4 GB se ionako ne može deliti između više podova. Na
pravom serveru bi Ollama bila Deployment sa `nvidia.com/gpu: 1` u `limits`.

**Zašto port-forward, a ne LoadBalancer ili NodePort?** Port-forward sluša samo na
`127.0.0.1`, isto kao Compose portovi. NodePort i LoadBalancer bi agenta mogli otvoriti mreži.
U cloudu bi ispred stajao Ingress sa HTTPS-om.

**Šta bi se promenilo za produkciju?** Image u registry sa tagom verzije, a ne `Never`.
Katalog u bazi, pa više replika. Ingress + TLS. NetworkPolicy (samo agent sme na Qdrant).
Rezervne kopije snapshota. Praćenje (Prometheus) umesto ručnog `get pods`.
