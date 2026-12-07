# 02 — Modeli, grafička kartica i prvi razgovor

## Šta smo uradili

1. Preuzeli Docker slike i podigli sva tri kontejnera (`docker compose up -d --build`).
2. Proverili da Ollama u kontejneru vidi grafičku karticu.
3. Preuzeli modele: `qwen3:4b`, `qwen3:4b-instruct` i `bge-m3`.
4. Izmerili brzinu i testirali embeddinge.
5. Dodali u aplikaciju **izbor modela** i **chat** (još bez dokumenata, to je faza 3).

## GPU u kontejneru

U logu Ollame (`docker compose logs ollama`) piše:

```
inference compute ... library=CUDA compute=7.5 description="NVIDIA GeForce GTX 1650" total="4.0 GiB" available="3.2 GiB"
```

- **CUDA** je NVIDIA-in sistem za računanje na grafičkoj kartici. Kontejner ga koristi preko
  drajvera na Windows-u. Docker Desktop to omogućava kroz WSL2 i `nvidia` runtime.
- **compute=7.5** je generacija čipa (Turing).
- **available 3.2 GiB**: od 4 GB, deo drži Windows za ekran.
- U istom logu Ollama proverava i `HIP_VISIBLE_DEVICES` / `ROCR_VISIBLE_DEVICES`. To su
  promenljive iz **ROCm-a**, AMD-ovog pandana CUDA-i. Isti program radi na obe platforme.

Gde model radi, vidi se komandom:

```powershell
docker compose exec ollama ollama ps
```

```
NAME        SIZE      PROCESSOR          CONTEXT
qwen3:4b    2.9 GB    18%/82% CPU/GPU    4096
```

Model zauzima 2,9 GB: težine modela plus **KV cache**, tj. memorija za kontekst od 4096 tokena.
Pošto je dostupno 3,2 GB, a treba i nešto rezerve, **82% slojeva** ide na GPU, a ostatak na procesor.
Zato je brzina oko **14 tokena/s**. Kad bi ceo model stao u GPU, bilo bi brže.

## Lekcija: isti naziv, različit model

`qwen3:4b` u Ollama registru danas označava **„thinking“ verziju**. Ona pre svakog odgovora
piše dugačko unutrašnje razmišljanje. Na pitanje „objasni u dve rečenice šta je kontejner“
napisala je preko 1.400 tokena, što je oko 100 sekundi.

Kako smo to otkrili:

```powershell
docker compose exec ollama ollama show qwen3:4b
```

```
context length   262144
Capabilities     completion, tools, thinking (default true)
```

**Zaključak:** pre izbora modela uvek pogledaj `ollama show`. Za chat je bolja
**instruct** verzija (`qwen3:4b-instruct`), koja odgovara odmah. Thinking verzija ima smisla za
teža pitanja (logika, računanje), kad možeš da sačekaš.

### Instruct naspram thinking: izmereno

| Pitanje | `qwen3:4b-instruct` | `qwen3:4b` (thinking) |
|---|---|---|
| „Objasni u dve rečenice šta je Docker kontejner.“ | 97 tokena, **7 s** | 1.400+ tokena, ~100 s |
| „Koliko je 17 puta 23?“ | **401 ❌** (0,2 s) | **391 ✅** (20 s, uz 730 znakova razmišljanja) |

Dobar primer kad razmišljanje vredi: kod računanja je instruct verzija brzo pogodila
*pogrešan* broj, a thinking verzija je izračunala korak po korak i dobila tačan rezultat.
Za obična pitanja i RAG (gde je odgovor u dokumentu) instruct je dovoljan i mnogo brži.

Napomena: Ollama i za `qwen3:4b-instruct` prijavljuje sposobnost „thinking“, jer to piše u
šablonu modela. Zato je kućica „thinking“ uključena i za njega, ali on je praktično ignoriše.

Prva poruka posle promene modela kasni 10–20 sekundi, dok se novi model učita u GPU memoriju.
Ollama drži u memoriji samo jedan model ove veličine, jer dva ne staju u 4 GB.

## Izbor modela u aplikaciji

Na vrhu stranice je padajući meni sa svim preuzetim modelima koji mogu da pišu odgovore.
Embedding model `bge-m3` se ne prikazuje, jer ne piše tekst.

Kako aplikacija to zna (`agent/app/ollama_client.py`):
- `GET /api/tags`: Ollama vraća listu preuzetih modela.
- `POST /api/show`: za svaki model vraća **capabilities**. Prikazujemo samo one sa `completion`,
  a kućicu „thinking“ omogućavamo samo modelima sa `thinking`.

Novi model dodaješ ovako, i odmah se pojavljuje u meniju:

```powershell
docker compose exec ollama ollama pull <ime-modela>
```

Podrazumevani model se menja u `.env` (`CHAT_MODEL=...`), a stranica pamti tvoj poslednji izbor.

## Kako radi chat

```
pregledač ──POST /api/chat──► agent ──POST /api/chat (stream)──► Ollama
          ◄── red po red (NDJSON) ──  ◄──── token po token ─────
```

- **Model nema memoriju.** Svaki put mu šaljemo *ceo* razgovor: sistemsku poruku, sva pitanja
  i sve odgovore. „Pamćenje“ razgovora je zapravo lista `history` u pregledaču.
- **Sistemska poruka** (`system_prompt` u `config.py`) daje modelu pravila ponašanja: odgovaraj
  na jeziku pitanja, na srpskom latinicom i srpskim rečima. Mali modeli inače lako skliznu
  u hrvatski.
- **Streaming:** Ollama šalje odgovor deo po deo. Agent svaki deo prosleđuje kao jedan red
  JSON-a (NDJSON), a stranica ga odmah ispisuje. Zato tekst „kuca“ pred tobom, umesto da
  čekaš ceo odgovor.
- Ispod svakog odgovora piše koliko je tokena generisano i kojom brzinom.

## Embeddinzi: test srpski ↔ engleski

`bge-m3` pretvara rečenicu u vektor od **1024 broja**. Sličnost dva vektora (kosinusna
sličnost) kaže koliko su rečenice bliske po značenju:

| Poređenje | Sličnost |
|---|---|
| „Kako da pokrenem kontejner?“ ↔ „How do I start a container?“ | **0,72** |
| „Kako da pokrenem kontejner?“ ↔ „Recept za palačinke sa džemom“ | 0,40 |

Isto pitanje na dva jezika je mnogo bliže nego nevezana rečenica na istom jeziku.
Na ovome počiva pretraga u fazi 2 i 3: pitaš na srpskom, a nalazi se i engleski dokument.

## Pitanja koja ti mogu postaviti

**Zašto je odgovor spor / brz?**
Brzina zavisi od toga koliko modela staje u GPU memoriju. Kod nas je to 82%, oko 14 tokena/s.
Manji kontekst ili manji model bi stali ceo i bili brži.

**Šta je kvantizacija Q4_K_M?**
Težine modela su sačuvane sa oko 4 bita umesto 16. Model je zato oko 4 puta manji (2,5 GB
umesto ~8 GB), uz mali gubitak kvaliteta. Bez toga 4B model ne bi stao u 4 GB.

**Zašto aplikacija ne pamti razgovor posle osvežavanja stranice?**
Istorija je samo u pregledaču. Trajno čuvanje razgovora je posebna funkcija, za kasnije.
