# 01 — Kostur projekta i Docker

## Šta smo uradili

Napravili smo osnovu na koju se sve ostalo dograđuje: tri servisa u Docker Compose-u
i malu Python aplikaciju koja za sada samo proverava da li su ostali servisi živi.

```
local_ai_agent/
├── docker-compose.yml      ← opis sva tri kontejnera i kako su povezani
├── .env.example            ← koji modeli se koriste (kopiraš u .env)
├── .gitignore              ← šta NE ide na GitHub (tvoji podaci, .env)
├── data/inbox/             ← ovde ćeš ubacivati dokumente (faza 2)
├── agent/
│   ├── Dockerfile          ← recept za sliku naše aplikacije
│   ├── requirements.txt    ← Python biblioteke
│   └── app/
│       ├── config.py       ← podešavanja iz promenljivih okruženja
│       ├── main.py         ← FastAPI aplikacija: /health i početna strana
│       └── static/index.html ← web stranica (kasnije chat)
└── docs/sr/                ← ova objašnjenja
```

## docker-compose.yml, deo po deo

### Servis `ollama`
- **`image: ollama/ollama`**: gotova zvanična slika; ne pravimo je sami.
- **`volumes: ollama_models:/root/.ollama`**: modeli imaju po nekoliko GB. Bez volumena bi se
  brisali svaki put kad se kontejner obriše i morali bismo ih ponovo preuzimati.
- **`deploy.resources...driver: nvidia`**: kontejner dobija pristup grafičkoj kartici. Bez ovoga
  model radi na procesoru, oko 5–10 puta sporije.
- **`healthcheck`**: Docker periodično pokreće `ollama list`. Kad uspe, servis je „healthy“,
  a tek tada se pokreće `agent` (vidi `depends_on`).
- **`OLLAMA_KEEP_ALIVE=10m`**: model ostaje u memoriji GPU-a 10 minuta posle poslednjeg pitanja,
  pa sledeći odgovor ne čeka učitavanje.

### Servis `qdrant`
- Vektorska baza. Port 6333 služi i za API i za **dashboard** (http://localhost:6333/dashboard),
  gde se vidi šta je upisano. To je zgodno za prezentaciju.

### Servis `agent`
- **`build: ./agent`**: ovu sliku pravimo sami, po receptu iz `agent/Dockerfile`.
- **`OLLAMA_URL=http://ollama:11434`**: unutar Compose mreže kontejneri se nalaze **po imenu
  servisa**. Docker ima svoj interni DNS, pa `ollama` znači „onaj kontejner“.
- **`./data:/data`**: *bind mount*. Folder sa tvog diska se vidi unutar kontejnera. Dokumenti
  ostaju kod tebe i ne ugrađuju se u sliku.

### Portovi: zašto `127.0.0.1:8000:8000`
Format je `adresa_na_tvom_računaru:port_na_tvom_računaru:port_u_kontejneru`. Sa `127.0.0.1`
servis je dostupan **samo sa tvog računara**. Da piše samo `8000:8000`, svako na istoj Wi-Fi
mreži bi mogao da otvori tvog agenta i čita tvoje dokumente.

## Dockerfile, deo po deo

- **`FROM python:3.12-slim`**: krećemo od male slike koja već ima Python.
- **Prvo `requirements.txt`, pa kod**: Docker kešira svaki korak (sloj). Biblioteke se menjaju
  retko, a kod često. Ovim redosledom izmena koda ne pokreće ponovnu instalaciju svih biblioteka,
  pa je rebuild brz.
- **`useradd ... USER agent`**: aplikacija ne radi kao root. Ako bi neko iskoristio grešku u
  aplikaciji, imao bi manja prava.

## Aplikacija

- **`config.py`**: podešavanja čita iz promenljivih okruženja (koje postavlja Compose).
  Isti kod tako radi i u Docker-u i direktno na računaru; menja se samo okruženje.
- **`main.py` → `/health`**: pita Ollamu koje modele ima (`/api/tags`) i Qdrant da li je
  spreman (`/readyz`). Vraća 200 ako je sve u redu, a 503 ako nešto ne radi.
  Ovo se zove **health check**: prvo što praviš u servisu, da odmah znaš šta ne radi.
- **`index.html`**: za sada prikazuje tabelu statusa servisa; u fazi 3 postaje chat.

## Kako pokrenuti (kad je Docker Desktop instaliran)

U folderu projekta:

```powershell
docker compose up -d --build
```
- `up` podiže sve servise, `-d` ih pušta u pozadini, a `--build` pravi sliku `agent`.

Preuzimanje modela (prvi put, nekoliko GB):

```powershell
docker compose exec ollama ollama pull qwen3:4b-instruct
docker compose exec ollama ollama pull bge-m3
```
- `exec` pokreće komandu *unutar* već pokrenutog kontejnera.

Provera: otvori http://localhost:8000. Sve treba da bude „up“, a oba modela „downloaded“.

Korisne komande:

```powershell
docker compose ps                # koji kontejneri rade i da li su healthy
docker compose logs -f agent     # logovi naše aplikacije uživo
docker compose down              # gasi sve; volumeni (modeli, vektori) ostaju
```

## Ako Docker Desktop ne startuje: virtuelizacija

**Kako Docker radi na Windows-u:** kontejneri su Linux procesi, a Windows nije Linux. Zato
Docker Desktop pokreće malu Linux virtuelnu mašinu preko WSL2 i u njoj kontejnere. Virtuelna
mašina zahteva da procesor ima uključenu **hardversku virtuelizaciju**: kod AMD procesora to je
AMD-V, u BIOS-u se zove **SVM Mode**, a kod Intel-a VT-x.

**Simptom:** Docker Desktop se otvori, ali `docker info` visi, u logu piše
„no virtualization available“, a `wsl -l -v` kaže da nema distribucija.

**Provera** (PowerShell):

```powershell
(Get-CimInstance Win32_Processor).VirtualizationFirmwareEnabled
```
`False` (a Hyper-V nije aktivan) znači da je virtuelizacija isključena u BIOS-u.

**Rešenje:**
1. BIOS: restart, tokom paljenja drži **F2** (ASUS), pa **F7** (Advanced Mode) →
   *Advanced* → **SVM Mode = Enabled** → **F10** (sačuvaj i izađi).
2. Windows funkcija „Virtual Machine Platform“, u PowerShell-u pokrenutom kao administrator:
   `wsl --install --no-distribution`, pa restart.
3. Pokreni Docker Desktop; `docker info` sada treba da odgovori.

## Pitanja koja ti mogu postaviti

**Zašto Docker?**
Ponovljivost: isto okruženje na svakom računaru, pokretanje jednom komandom i izolacija
(ništa se ne instalira „po sistemu“).

**Zašto bez LangChain-a?**
Da bi svaki korak bio vidljiv i razumljiv. Ceo RAG je nekoliko HTTP poziva; framework bi to
sakrio iza apstrakcija. Kad razumeš osnovu, lako je preći na framework.

**Zašto Qdrant, a ne npr. Chroma?**
Radi kao poseban servis (realna arhitektura), ima web dashboard i dobro filtriranje po
metapodacima (npr. „traži samo u PDF-ovima“). Chroma je jednostavnija za skriptove, ali je
za ovakvu arhitekturu Qdrant prirodniji izbor.

**Zašto model od 4B, a ne veći?**
GTX 1650 ima 4 GB VRAM-a. Kvantizovan model od 4B staje ceo u GPU i radi brzo. Veći model bi
delom radio na procesoru i bio višestruko sporiji. Uz RAG, manji model je dovoljan, jer
činjenice dobija iz dokumenata i ne mora da ih „zna“ sam.
