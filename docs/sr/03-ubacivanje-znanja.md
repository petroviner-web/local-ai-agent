# 03 — Ubacivanje znanja (faza 2)

## Šta smo uradili, u jednoj rečenici

> Napravili smo „ulaz“ za znanje: agent čita PDF, Word, Markdown, kod i web stranice, deli ih
> na male delove, pretvara svaki deo u vektor značenja i čuva ga u Qdrant bazi, zajedno sa
> informacijom odakle je.

Model još ne odgovara iz dokumenata. To je faza 3. Ali **pretraga već radi**, a pretraga je
srce RAG-a.

## Put jednog dokumenta

```
fajl / web stranica
   │ 1. ČITANJE     loaders.py     tekst iz PDF-a (po stranama), Word-a, Markdown-a, koda, weba
   ▼
   │ 2. DELJENJE    chunking.py    delovi od ~1000 znakova, sa preklapanjem od 150
   ▼
   │ 3. EMBEDDING   bge-m3         svaki deo → vektor od 1024 broja
   ▼
   │ 4. ČUVANJE     Qdrant         vektor + tekst + lokacija (strana / odeljak / linije)
   ▼
katalog izvora: data/state/sources.json  (šta je ubačeno, koliko delova, otisak sadržaja)
```

Ceo tok je u `agent/app/ingest.py`.

## Zašto delimo na delove (chunking)

- **Embedding celog dokumenta je „zamućen“.** Vektor 50 strana bio bi prosek svih tema u njima.
  Vektor jednog pasusa ima jasno značenje, pa pitanje pronađe baš taj pasus.
- **Model ima ograničen kontekst.** U fazi 3 modelu šaljemo samo nekoliko najboljih delova, a
  ne cele dokumente.
- **Veličina je kompromis.** Previše mali deo nema dovoljno konteksta („22 dana“, ali čega?).
  Previše veliki ponovo postaje zamućen. Oko 1000 znakova (200–300 tokena) je uobičajen početak.

**Preklapanje (overlap):** poslednjih ~150 znakova jednog dela ponavlja se na početku sledećeg.
Tako se rečenica na granici ne izgubi.

**Deljenje prati strukturu dokumenta:**

| Vrsta | Kako se deli | Šta se pamti kao lokacija |
|---|---|---|
| PDF | po stranama, pa po pasusima | `page` (strana) |
| Word, Markdown | po naslovima; svaki deo nosi svoj naslov | `section` (naslov) |
| Kod | prozori od ~60 linija, seče na praznoj liniji (između funkcija) | `start_line`–`end_line` |
| Web | glavni tekst bez menija i reklama (trafilatura) | URL |
| Tekst | po pasusima i rečenicama | — |

Naslov se dodaje u tekst dela da bi embedding „znao“ kontekst. Deo „Svaki zaposleni ima pravo
na 22 dana…“ zato nosi i naslov „Godišnji odmor“.

## Qdrant: kako izgleda jedan zapis (point)

```json
{
  "id": "uuid izveden iz izvora i rednog broja dela",
  "vector": [0.012, -0.031, ...],         // 1024 broja
  "payload": {
    "source": "inbox/pravilnik.docx",
    "title": "Interni pravilnik za godišnji odmor",
    "kind": "docx",
    "section": "Godišnji odmor",
    "text": "Godišnji odmor\n\nSvaki zaposleni ima pravo na 22 radna dana..."
  }
}
```

- **Kolekcija** je kao tabela. Naša se zove `knowledge` i ima vektore dužine 1024 i meru
  **Cosine**: dva teksta su slična kad njihovi vektori „gledaju u istom smeru“.
- **Payload** je obična JSON informacija koja se vraća uz rezultat pretrage. Zato znamo
  odakle je deo teksta.
- Sve se vidi u Qdrant dashboard-u: http://localhost:6333/dashboard

## Ništa dvaput, ništa zastarelo

- Za svaki fajl računamo **SHA-256 otisak sadržaja**. Ako je isti kao prošli put, fajl se
  preskače. Drugo pokretanje istog foldera trajalo je **0,5 s** umesto 107 s.
- Kad se fajl promeni, prvo brišemo **sve njegove stare delove** (filter po `source_id`),
  pa ubacujemo nove. U bazi tako nikad ne ostane stara verzija.

## Bezbednost

- Fajlovi koji liče na tajne **nikad se ne indeksiraju**: `.env`, `*.key`, `*.pem`, `id_rsa`,
  `credentials`, `secret`…
- Preskaču se folderi sa zavisnostima i build-om: `node_modules`, `.git`, `.venv`, `build`,
  `.godot`…
- Folder sa projektima je u kontejneru **samo za čitanje** (`:ro` u `docker-compose.yml`), pa
  agent ne može da izmeni tvoj kod.
- Putanje se proveravaju, pa zahtev tipa `../../Windows` ne može da izađe iz dozvoljenog foldera.
- Biblioteke su sa slobodnim licencama (BSD/MIT/Apache). PyMuPDF smo svesno izbegli zbog
  AGPL licence, koja bi obavezala ceo projekat.

## Dugi poslovi u pozadini

Indeksiranje velikog foldera traje minutima. HTTP zahtev ne može da čeka toliko, pa:
1. `POST /api/ingest/folder` samo **pokrene posao** (asyncio task) i odmah se vrati.
2. Stranica svake sekunde pita `GET /api/ingest/status` i crta traku napretka.
3. Greška u jednom fajlu se zapiše, ali **ne zaustavlja** ostale.

## Izmereno

| Šta | Rezultat |
|---|---|
| Ovaj projekat (17 fajlova) | 16 ubačeno, 1 preskočen (prazan), **69 delova za 107 s** (prvi put; uključuje učitavanje modela) |
| Ponovno pokretanje | 16 nepromenjenih, **0,5 s** |
| Word + PDF (probni) | 4 dela, 0,9 s |
| Wikipedia stranica o RAG-u | 25 delova, 10 s |
| Brzina embeddinga | ~2 dela u sekundi; bge-m3 radi 100% na GPU |

Embedding i chat model ne staju zajedno u 4 GB. Ollama zato izbaci jedan da bi učitala drugi,
pa prvi poziv posle promene čeka par sekundi.

## Probna pretraga: dokaz da radi

| Pitanje | Najbolji pogodak | Skor |
|---|---|---|
| „Koliko dana godišnjeg odmora imam?“ | pravilnik.docx · § Godišnji odmor | 0,73 |
| „Kada se pravi bekap servera?“ (srpski) | maintenance.pdf (engleski) · strana 1 | 0,52 |
| „šta se desi kad je disk skoro pun“ | maintenance.pdf · **strana 2** | 0,68 |
| „Zašto su portovi vezani za 127.0.0.1?“ | 01-kostur-i-docker.md · § Portovi | 0,61 |
| „gde se tekst deli na delove sa preklapanjem“ | chunking.py · linije 47–103 | 0,64 |
| „Ko je smislio RAG i kada?“ | Wikipedia: Retrieval-augmented generation | 0,56 |

Šta se ovde vidi:
- **Pitanje na srpskom pronalazi engleski PDF**, jer bge-m3 smešta jezike u isti prostor značenja.
- **Pronalazi tačnu stranu i tačne linije koda**, a ne samo fajl.
- **Skor nije procenat tačnosti**, nego mera sličnosti. Bitan je *redosled*. Primer: na pitanje
  „Koliko je brz model na GTX 1650?“ najbolji deo je bio treći po redu. Zato u fazi 3 modelu
  šaljemo nekoliko najboljih delova, a ne samo prvi.

## API

| Zahtev | Šta radi |
|---|---|
| `GET /api/folders` | folderi koje možeš indeksirati (inbox, projects) |
| `POST /api/ingest/folder` | indeksira folder ili fajl, npr. `{"root": "projects", "path": "neon_rain"}` |
| `POST /api/ingest/upload` | upload fajlova u `data/inbox/uploads` + indeksiranje |
| `POST /api/ingest/url` | indeksira web stranicu |
| `GET /api/ingest/status` | napredak posla |
| `GET /api/sources`, `DELETE /api/sources/{id}` | spisak i uklanjanje izvora |
| `GET /api/search?q=...` | probna pretraga: najbliži delovi i skorovi |

## Kako da objasniš za jedan minut

> „U drugoj fazi sam napravio ulaz za znanje. Agent čita PDF-ove, Word, Markdown, kod i web
> stranice, deli ih na delove od oko hiljadu znakova, prateći strane, naslove i funkcije, sa
> malim preklapanjem. Svaki deo pretvara u vektor od 1024 broja višejezičnim modelom bge-m3 i
> čuva ga u Qdrant vektorskoj bazi, uz tekst i lokaciju. Fajlovi se prate po hash-u, pa se
> nepromenjeni preskaču, a promenjenima se brišu stari delovi. Tajne i build folderi se nikad
> ne indeksiraju, a projekti su montirani samo za čitanje. Pretraga već radi i preko jezika:
> pitanje na srpskom nalazi tačnu stranu engleskog PDF-a.“

## Pitanja koja ti mogu postaviti

**Zašto ne ubaciš ceo dokument u model?**
Ne staje u kontekst malog modela, a i kad bi stao, model se „gubi“ u dugom tekstu. Bolje je
dati mu 3–5 najrelevantnijih delova.

**Kako biraš veličinu dela?**
Kompromis između preciznosti i konteksta. 1000 znakova je razuman početak. U fazi 5 merimo
kvalitet i možemo da podesimo `chunk_size` u `config.py`.

**Šta je hash i zašto ga koristiš?**
Kratak „otisak prsta“ sadržaja. Ista sadržina daje isti hash, pa odmah znamo da se fajl nije
promenio i ne trošimo vreme na ponovni embedding.

**Zašto katalog u JSON fajlu, a ne u bazi?**
Jednostavno je, čitljivo i dovoljno za jednog korisnika. Qdrant čuva vektore, a katalog samo
spisak izvora. Za više korisnika bi se koristila prava baza (npr. SQLite ili PostgreSQL).
