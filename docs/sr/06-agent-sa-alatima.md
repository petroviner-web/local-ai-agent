# 06 — Agent sa alatima (faza 4)

## Šta smo uradili, u jednoj rečenici

> Model sada ne samo da odgovara, nego **sam odlučuje šta da uradi**: pretraži tvoje
> dokumente, izračuna nešto kalkulatorom, pogleda koji je dan ili izlista bazu znanja, pa
> na osnovu rezultata odgovori.

Na stranici, u meniju režima, sada postoje tri načina rada:

| Režim | Šta radi | Faza |
|---|---|---|
| **Chat** | samo model, bez ičega | 1 |
| **Documents (RAG)** | *uvek* jednom pretraži dokumente, pa odgovori sa izvorima | 3 |
| **Agent (tools)** | model *bira* alate, u više koraka | 4 |

## Chatbot naspram agenta

- **Chatbot** prima pitanje i vraća tekst. Sve što zna je ono što je naučio pri treniranju
  plus ono što mu pošalješ.
- **Agent** prima pitanje i **zadatak**. Može da kaže „treba mi kalkulator“, dobije rezultat
  i nastavi. Ponavlja to dok ne bude spreman da odgovori.

## Kako radi „tool calling“

Model **nikad ništa sam ne pokreće**. Tok izgleda ovako:

```
1. Mi modelu šaljemo pitanje + OPIS alata (ime, šta radi, koji parametri, u JSON Schema obliku)
2. Model odgovori: "pozovi calculator sa expression='37*48+1250'"   ← samo tekst, strukturiran
3. NAŠ kod pokrene funkciju calculator(...) → "37*48+1250 = 3026"
4. Rezultat šaljemo nazad kao poruku sa ulogom "tool"
5. Model ponovo dobije ceo razgovor (sa rezultatom) i odluči: još jedan alat, ili odgovor
```

Opis jednog alata (`agent/app/tools.py`):
```json
{
  "type": "function",
  "function": {
    "name": "calculator",
    "description": "Evaluate an arithmetic expression exactly. Always use it instead of calculating yourself.",
    "parameters": {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]}
  }
}
```

Petlja je u `agent/app/agent.py`. Ima najviše 5 koraka, a u poslednjem koraku se alati ne
nude, pa model **mora** da odgovori i ne može da se vrti u krug.

## Alati i zašto baš oni

Svaki alat pokriva jednu poznatu slabost malog modela:

| Alat | Slabost koju pokriva | Primer iz testa |
|---|---|---|
| `search_documents` | ne zna tvoje dokumente | „Zašto smo u HIP verziji promenili warp?“ → 4 dela iz `05-hip-gpu-pretraga.md` |
| `calculator` | nagađa račun | faza 1: model je rekao 17 × 23 = **401** ❌ → kalkulator: **391** ✅ |
| `current_datetime` | ne zna današnji datum | bez datuma je mislio da je 2025. |
| `list_sources` | ne zna šta je u bazi | „Šta sve imaš u bazi?“ → spisak 56 izvora |

**Kalkulator je bezbedan:** ne koristi Python-ov `eval()`. Da ga koristi, model (ili tekst
iz nekog dokumenta koji je pročitao) mogao bi da pokrene bilo kakav kod na serveru. Izraz se
parsira u stablo (`ast`) i dozvoljeni su samo brojevi, operatori i nekoliko funkcija.
Test: `__import__('os')` → odbijeno, a `9**9**9` → „number too large“ (inače bi zamrzlo server).

## Najvažnija lekcija: mali model loše bira alate

Ovo je pravi inženjerski deo faze, sa merenjima. Svaki problem smo otkrili testom i rešili
promenom u kodu:

| # | Problem (izmereno) | Rešenje |
|---|---|---|
| 1 | „Koliko tokena radi **moj** model na GTX 1650?“ → odgovorio je „nema informacija“ **bez ijedne pretrage** | Pravila sa **primerima** (few-shot): „moj/naš/my → prvo search_documents“ |
| 2 | Pitanje o warp-u i dalje bez pretrage, iako je dobio i spisak fajlova | **Automatska prva pretraga**, ubačena u razgovor kao da ju je model sam tražio |
| 3 | Posle automatske pretrage model **prestaje da koristi druge alate**: datum nije pogledao, a računao je u glavi | Automatska pretraga se ubacuje **samo ako je relevantna** (najbolji skor ≥ 0,50). Pitanja o tvojim stvarima: 0,57–0,75. Računi i datumi: ~0,45 |
| 4 | „Koliko dana do Nove godine?“ → pretpostavio je 2025. i rekao 365 dana | Današnji datum ide **direktno u sistemske instrukcije** (tako rade i veliki asistenti) → tačno 25 dana |
| 5 | Thinking model (`qwen3:4b`) kao agent | Na ovoj kartici preko 10 minuta za jedno pitanje (učitavanje + dugo razmišljanje). Nepraktično |

**Šta je ostalo nesavršeno (iskreno):**
- Ponekad napiše `[n]` ili `[1]` iako nije pretraživao (npr. „Canberra [n]“).
- Jednom je napisao `calculator("14 * 3600")` **kao tekst**, umesto da stvarno pozove alat.
  Rezultat je bio tačan, ali ga je izračunao sam.
- Odgovori u ovom režimu traju 15–70 s, jer je prompt duži (pravila + pregled baze + rezultati),
  a model piše ~4–8 tokena/s.

To su poznata ograničenja modela od 4 milijarde parametara. Veći model (14B+) bira alate
mnogo pouzdanije, ali ne staje u 4 GB. Zato **merimo** koliko često greši, u fazi 5.

## Kako izgleda na stranici

Iznad odgovora je siva traka sa koracima:

```
🔧 search_documents(query="Koliko je 37 puta 48, pa plus 1250?")  [automatic]  → best match 0.45 < 0.5: not relevant, left out
🔧 calculator(expression="37*48+1250")  → 37*48+1250 = 3026
```
37 puta 48 plus 1250 je 3026.

Tako se vidi **kako je agent došao do odgovora**, a ne samo odgovor. To je važno za poverenje
i za otkrivanje grešaka.

## Podešavanja (`config.py`)

| Podešavanje | Vrednost | Zašto |
|---|---|---|
| `agent_max_steps` | 5 | najviše 5 krugova alata, pa mora da odgovori |
| `agent_search_k` | 4 | delova po pretrazi |
| `agent_excerpt_chars` | 700 | delovi se skraćuju da više pretraga stane u kontekst od 4096 tokena |
| `agent_auto_search` | true | automatska prva pretraga |
| `agent_auto_search_min_score` | 0,50 | …samo ako je relevantna |
| `timezone` | Europe/Belgrade | za `current_datetime` |

## Kako da objasniš za jedan minut

> „U četvrtoj fazi sam od chatbota napravio agenta. Model dobija opis četiri alata (pretraga
> dokumenata, kalkulator, sat i spisak izvora) i sam odlučuje koje će pozvati. Ništa ne
> pokreće sam: vraća strukturiran zahtev, moj kod pokrene funkciju i vrati rezultat, i tako u
> petlji od najviše 5 koraka. Najzanimljiviji deo je bio što mali model od 4B loše bira alate:
> pitanja o mojim podacima nije pretraživao, a datum je nagađao. To sam merenjem otkrio i
> rešio: automatskom prvom pretragom koja se ubacuje samo kad je relevantna, primerima u
> pravilima i datumom u sistemskim instrukcijama. Kalkulator je napisan bez eval-a, da model ne
> bi mogao da pokrene proizvoljan kod.“

## Pitanja koja ti mogu postaviti

**Da li model sam pokreće kod?**
Ne. Model samo vrati JSON sa imenom alata i parametrima. Kod odlučuje da li će i kako to
pokrenuti. Zato alat mora biti bezbedan, jer ulaz dolazi od modela, a model može biti
„nagovoren“ tekstom iz dokumenta.

**Zašto ne `eval()` za kalkulator?**
`eval` izvršava bilo kakav Python. Model bi mogao (sam ili jer je to pročitao u nekom
dokumentu) da pošalje `__import__('os').system(...)`. Parsiranje u stablo propušta samo matematiku.

**Šta je razlika između RAG režima i agenta?**
RAG uvek pretraži jednom, pa odgovori. Agent može da pretraži više puta, kombinuje pretragu i
računanje, ili da ne pretražuje uopšte. Fleksibilniji je, ali sporiji i manje predvidljiv.

**Zašto automatska prva pretraga, ako agent treba sam da odlučuje?**
Zato što smo izmerili da model od 4B ne odlučuje pouzdano. To je inženjerski kompromis:
sigurnu stvar (relevantnu pretragu) uradimo uvek, a ostalo prepustimo modelu.
