# 05 — GPU pretraga vektora: CUDA → HIP (ROCm)

## Šta smo uradili, u jednoj rečenici

> Ručno smo napisali GPU kernel koji radi isto što Qdrant radi u našem RAG-u (pronalazi
> najsličnije vektore), prvo u CUDA-i, pa ga alatom hipify i ručnim ispravkama prebacili u
> HIP, pokrenuli HIP verziju na NVIDIA kartici i izmerili sve tri varijante: CPU, CUDA i HIP.

Ovaj modul je za učenje i za ROCm sertifikat. Agent ga ne koristi, jer Qdrant i dalje radi
pretragu u aplikaciji.

## Šta su CUDA, HIP i ROCm

| Pojam | Šta je |
|---|---|
| **CUDA** | NVIDIA-in jezik i platforma za programiranje grafičkih kartica (samo NVIDIA) |
| **ROCm** | AMD-ova otvorena platforma za GPU računanje, AMD-ov pandan CUDA-i |
| **HIP** | Jezik iz ROCm-a koji izgleda skoro isto kao CUDA. Isti HIP kod se prevodi **i za AMD i za NVIDIA** |
| **hipify** | Alat koji automatski prevodi CUDA kod u HIP (`cudaMalloc` → `hipMalloc` …) |
| **hipcc** | HIP kompajler. Na NVIDIA-i iznutra poziva `nvcc`, a na AMD-u `clang` |

Zato HIP radi i na tvojoj GTX 1650: na NVIDIA platformi su HIP funkcije tanki omotači oko
CUDA funkcija (`hipMalloc` samo pozove `cudaMalloc`).

## Problem koji rešavamo

Jedno pitanje (vektor od 1024 broja) poredimo sa N dokumenata:

```
score[i] = Σ docs[i][k] · q[k]      (vektori su normalizovani, pa je ovo kosinusna sličnost)
```

pa uzmemo 5 najboljih (top-5). To je srce RAG pretrage. Qdrant to radi za nas, a ovde
to radimo ručno na GPU-u.

## Dva kernela: šta je bitno na GPU-u

**1. Naivni kernel: jedna nit po dokumentu**
```
nit 0 čita red 0: docs[0][0], docs[0][1], ...
nit 1 čita red 1: docs[1][0], ...      ← 4 KB dalje u memoriji!
```
Susedne niti čitaju adrese koje su 4 KB daleko jedna od druge, pa jedan pristup memoriji
služi samo jednoj niti. To se zove **nekoalescirani pristup** i sporo je.

**2. Warp kernel: jedan warp (32 niti) po dokumentu**
```
nit 0 čita docs[i][0], nit 1 čita docs[i][1], ..., nit 31 čita docs[i][31]   ← susedne adrese
```
- 32 susedne niti čitaju 32 susedna broja odjednom, u **jednoj širokoj transakciji**
  (**koalescirani pristup**).
- Upit se jednom kopira u **shared memory**, brzu memoriju na samom čipu.
- Svaka nit ima delimičnu sumu, a `__shfl_down_sync` ih sabira **registar-u-registar**
  u 5 koraka (16, 8, 4, 2, 1), bez pristupa memoriji.

## Portovanje: automatski deo i ručni deo

**Korak 1 — automatski (`make hipify`):** `hipify-perl` je od `similarity.cu` napravio
`similarity.hipified.cpp`:
- `#include <cuda_runtime.h>` → `#include <hip/hip_runtime.h>`
- `cudaMalloc`, `cudaMemcpy`, `cudaFree` → `hipMalloc`, `hipMemcpy`, `hipFree`
- `cudaEvent_t`, `cudaDeviceProp`, `cudaError_t` → `hipEvent_t`, `hipDeviceProp_t`, `hipError_t`
- kerneli i `<<<grid, block>>>` pozivi ostaju **isti**, jer HIP prihvata istu sintaksu.

**Korak 2 — ručno (`similarity.hip.cpp`, oznake `[PORT]`):** ono što alat ne može da zna:

> CUDA kod pretpostavlja `WARP = 32`. NVIDIA kartice izvršavaju niti u grupama od 32 (warp),
> ali **AMD kartice u grupama od 64** (wavefront; CDNA, npr. Instinct MI300) ili 32/64 (RDNA,
> Radeon). Kod sa „32“ bi se na AMD-u **preveo bez greške i tiho računao pogrešno**.

Ispravke:
- veličina warp-a se čita u toku rada: `warpSize` u kernelu, `prop.warpSize` na hostu;
- maska za `__shfl_down_sync` mora da pokrije sve niti: 32 bita na NVIDIA-i, 64 bita na AMD-u
  (`#if defined(__HIP_PLATFORM_AMD__)`).

⚠️ Iskreno: AMD verziju nismo mogli da testiramo, jer u ovom računaru nema AMD kartice.
Kod je napisan da radi na obe platforme, a proveren je samo na NVIDIA-i.

## Lekcije iz podešavanja okruženja

**1. Zvanični paket povlači previše.** `apt-get install hip-runtime-nvidia hip-dev` (po
dokumentaciji) bi povukao ceo **CUDA 13.5 toolkit (~4,5 GB)**, noviji od tvog drajvera, plus
AMD runtime i kompajler. To smo otkrili simulacijom (`apt-get install -s`) **pre**
instaliranja. HIP na NVIDIA-i je zapravo samo zaglavlja + `hipcc`, pa smo raspakovali samo
4 mala paketa (`apt-get download` + `dpkg -x`, ~24 MB).

**2. Verzija HIP-a mora da odgovara verziji CUDA-e.** HIP 7.2 nije hteo da se prevede:
```
error: identifier "cudaMemcpyBatchAsync" is undefined
```
HIP 7.2 omotava CUDA funkcije koje postoje tek od CUDA 12.8, a mi imamo 12.6. Rešenje je bio
**HIP iz ROCm 6.4**, umesto preuzimanja nove CUDA slike od 11 GB.

**3. Verzije se „zakucavaju“.** Najnovija HIP dokumentacija više ne opisuje NVIDIA platformu.
Zato je verzija fiksirana u `gpu/Dockerfile` (`ROCM_VERSION=6.4`), da bi projekat radio i za
godinu dana.

## Rezultati (GTX 1650, kontejner, 1024 dimenzije, top-5)

**Pravi podaci: 387 delova iz tvoje baze znanja, 4 prava pitanja (bge-m3)**

| Metod | Računanje | Ceo upit* |
|---|---|---|
| CPU (1 jezgro) | 0,337 ms | 0,337 ms |
| GPU naivni | 0,215 ms | 0,373 ms |
| GPU warp (CUDA) | **0,020 ms** | 0,165 ms |
| GPU warp (HIP) | **0,020 ms** | 0,301 ms |

\* ceo upit = slanje pitanja na GPU + kernel + vraćanje skorova + top-5 na CPU-u

Top-5 za „Zašto su portovi vezani za 127.0.0.1?“ je **isti kao u Qdrant-u / RAG-u**
(Portovi 0,648, Privacy 0,644, …). Naš kernel daje iste rezultate kao prava vektorska baza.

**100.000 vektora (410 MB, veštački)**

| Metod | Računanje | Ceo upit | Ubrzanje |
|---|---|---|---|
| CPU (1 jezgro) | 89,9 ms | 89,9 ms | 1× |
| GPU naivni | 13,3 ms | 14,0 ms | 6,4× |
| GPU warp (CUDA) | **3,51 ms** | 4,44 ms | **25,7×** |
| GPU warp (HIP) | **3,50 ms** | 4,42 ms | **26,7×** |

U svim merenjima GPU top-5 je **identičan** CPU top-5, a najveća razlika u skoru je ~6·10⁻⁷
(zaokruživanje u float-u).

## Šta rezultati znače

1. **HIP na NVIDIA-i nema cenu.** CUDA i HIP kernel rade identično (3,51 ms naspram 3,50 ms),
   jer su HIP pozivi samo tanki omotači. Prenosivost nije plaćena brzinom.
2. **Pristup memoriji je presudan.** Isti broj množenja, a warp kernel je ~4× brži od naivnog,
   samo zato što čita memoriju koalescirano.
3. **Kernel je ograničen memorijom (memory-bound), ne računanjem.** Warp kernel pročita 410 MB
   za 3,5 ms, oko **117 GB/s**, što je blizu maksimuma memorije GTX 1650 (~128 GB/s za GDDR5
   verziju). Naivni kernel stiže do samo ~31 GB/s. Brže od ovoga ne može bez manje podataka
   (npr. vektori u 16 bita).
4. **GPU se isplati tek kad ima dovoljno posla.** Na 387 vektora kernel je 16× brži, ali
   je ceo upit samo ~2× brži, jer slanje podataka i pokretanje kernela traju duže od samog
   računanja. Na 100.000 vektora ubrzanje celog upita je 20×.
5. **Zašto onda Qdrant?** Mi radimo tačnu pretragu „grubom silom“ (sve sa svima). Qdrant
   koristi indeks (HNSW) koji pregleda samo mali deo vektora. Za milione vektora pobeđuje
   pametan indeks, a za hiljade je gruba sila na GPU-u odlična i tačna.

## Kako pokrenuti

```powershell
docker compose --profile gpu build gpu
docker compose --profile gpu run --rm gpu make                     # prevede CUDA i HIP verziju
docker compose --profile gpu run --rm gpu make hipify              # ponovo pokrene hipify-perl
docker compose --profile gpu run --rm gpu python3 scripts/export_vectors.py /data
docker compose --profile gpu run --rm gpu ./build/similarity_hip --data /data/vectors.f32 --queries /data/queries.f32 --labels /data/labels.txt
docker compose --profile gpu run --rm gpu ./build/similarity_cuda --synthetic 100000
```

`--profile gpu` znači da se ovaj kontejner **ne** pokreće sa `docker compose up`, nego samo
kad ga eksplicitno pozoveš.

## Kako da objasniš za jedan minut

> „Za ROCm kurs sam napisao GPU kernel za ono što radi vektorska baza u mom RAG sistemu:
> kosinusnu sličnost pitanja sa svim dokumentima i top-5. Prvo u CUDA-i, u dve verzije:
> naivnoj (nit po dokumentu) i optimizovanoj (warp po dokumentu, koalescirani pristup, shared
> memory, shuffle redukcija), koja je 4× brža. Zatim sam je hipify-em prebacio u HIP i ručno
> ispravio ono što alat ne vidi: pretpostavku da warp ima 32 niti, dok AMD koristi wavefront
> od 64. HIP verzija radi na NVIDIA kartici jednako brzo kao CUDA, 26× brže od procesora na
> 100.000 vektora, sa identičnim rezultatima, i koristi ~90% propusne moći memorije. Usput sam
> rešio i probleme kompatibilnosti: HIP 7.2 traži CUDA 12.8, pa sam uzeo HIP 6.4, koji
> odgovara mojoj CUDA 12.6.“

## Pitanja koja ti mogu postaviti

**Zašto HIP, ako imaš NVIDIA karticu?**
Jedan kod za obe platforme. Isti `similarity.hip.cpp` se na AMD Instinct/Radeon kartici prevodi
sa `hipcc --offload-arch=...`, bez CUDA-e.

**Šta hipify ne može?**
Ono što zavisi od hardvera, a ne od imena funkcija: veličinu warp-a, maske, pretpostavke o
memoriji i specifične optimizacije. Zato posle hipify-a uvek sledi ručni pregled.

**Šta je warp / wavefront?**
Grupa niti koje GPU izvršava zajedno, istom instrukcijom (SIMT). NVIDIA: 32. AMD: 64 (CDNA)
ili 32/64 (RDNA).

**Šta je koalescirani pristup?**
Kad susedne niti čitaju susedne adrese, GPU ih spaja u jednu široku transakciju. Kad čitaju
razbacane adrese, svaka nit troši posebnu transakciju.

**Kako bi ovo bilo još brže?**
(1) Više pitanja odjednom, kao množenje matrica preko hipBLAS/cuBLAS. (2) Vektori u FP16 za
dvostruko manje čitanja. (3) Top-k na GPU-u, da se ne vraća ceo niz skorova.
