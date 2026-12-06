# 00 — Pregled projekta

## Šta pravimo (objašnjenje u 30 sekundi)

> „Napravio sam lokalnog AI asistenta koji radi potpuno na mom računaru, bez ChatGPT-a ili Claude-a.
> Ubacim mu dokumente, kod, beleške i web stranice, a on odgovara na pitanja o njima, na srpskom
> ili engleskom, i navodi odakle je odgovor. Koristi RAG pristup: model se ne trenira ponovo, nego
> pre svakog odgovora pronađe relevantne delove mojih podataka. Sve se pokreće jednom komandom
> preko Docker-a, u tri kontejnera: jezički model (Ollama), vektorska baza (Qdrant) i moja Python aplikacija.“

## Zašto RAG, a ne „treniranje“ modela

Postoje dva načina da AI „zna“ tvoje podatke:

| | RAG | Fine-tuning |
|---|---|---|
| Šta se menja | Ništa u modelu: menja se *ono što mu daš da pročita* | Težine (parametri) samog modela |
| Novi dokument | Ubaciš ga i odmah je dostupan | Treba ponovo trenirati |
| Izvori | Može da navede tačno odakle je odgovor | Ne može |
| Izmišljanje | Manje, jer odgovara iz datog teksta | Više |
| Hardver | Radi na laptopu | Treba jak GPU |

Dobra analogija: **RAG je ispit „sa otvorenom knjigom“**. Model ne mora sve da pamti, već zna
da pronađe pravu stranu. **Fine-tuning je učenje napamet**: dobro za stil i način izražavanja,
loše za činjenice koje se menjaju.

Zato je RAG osnova projekta, a fine-tuning je opcionalna faza 6.

## Rečnik

| Pojam | Šta znači |
|---|---|
| **LLM** (veliki jezički model) | Program koji je na ogromnoj količini teksta naučio da predviđa sledeću reč. Tako „piše“ odgovore. |
| **Parametri (npr. 4B)** | Brojevi koje je model naučio; 4B = 4 milijarde. Više parametara obično znači pametniji, ali veći i sporiji model. |
| **Kvantizacija (Q4)** | Smanjivanje preciznosti tih brojeva (npr. 4 bita umesto 16) da bi model stao u manje memorije, uz mali gubitak kvaliteta. |
| **Token** | Komadić teksta (deo reči) koji model obrađuje. Brzina se meri u tokenima u sekundi. |
| **Kontekst** | Koliko teksta model „vidi“ odjednom: pitanje + pronađeni delovi + istorija razgovora. |
| **Embedding** | Lista brojeva (vektor) koja predstavlja *značenje* teksta. Slični tekstovi imaju bliske vektore, čak i na različitim jezicima. |
| **Vektorska baza** | Baza koja brzo pronalazi vektore najbliže zadatom vektoru, tj. tekstove najsličnije pitanju. |
| **Chunk** | Deo dokumenta (npr. pasus ili funkcija u kodu) koji se posebno čuva i pretražuje. |
| **RAG** | Pronađi relevantne chunk-ove → ubaci ih u pitanje → model odgovori na osnovu njih. |
| **Agent** | Model koji ne samo odgovara, nego sam odlučuje da *uradi nešto* (pozove alat: pretraga, kalkulator…) pa nastavi sa rezultatom. |
| **Docker slika (image)** | „Recept“ i spakovan program sa svim zavisnostima. |
| **Kontejner** | Pokrenuta slika: izolovan proces sa svojim fajl-sistemom. |
| **Volumen** | Trajni prostor za podatke van kontejnera; preživljava brisanje kontejnera. |
| **Docker Compose** | Fajl (`docker-compose.yml`) koji opisuje više kontejnera i njihove veze; sve se diže jednom komandom. |

## Arhitektura

```
 Pregledač (web chat)  ◄──►  agent (FastAPI, naš Python kod)
                                  │                 │
                     embeddinzi i │                 │ čuvanje i pretraga
                     odgovori     ▼                 ▼ vektora
                              Ollama (GPU)      Qdrant
                                  ▲
                         ./data (tvoji fajlovi) ──► agent ih čita
```

## Faze

| # | Faza | Šta učiš |
|---|------|----------|
| 0 | Docker Desktop | Kontejneri, WSL2, GPU u Docker-u |
| 1 | Kostur + Ollama | Compose, servisi, LLM, kvantizacija |
| 2 | Ubacivanje znanja | Parsiranje, chunking, embeddinzi, vektorska baza |
| 3 | RAG chat | Pretraga, prompt, streaming, navođenje izvora |
| 4 | Agent | Tool calling, agent petlja |
| 5 | Povratna informacija i merenje | Evaluacija, kako znaš da je bolje |
| 6 | Fine-tuning (opciono) | LoRA, trening na cloud GPU-u |

Svaka faza ima svoj fajl u ovom folderu.
