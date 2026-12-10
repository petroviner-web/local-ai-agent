# 07 — Merenje kvaliteta (faza 5)

## Šta smo uradili, u jednoj rečenici

> Napravili smo fiksan skup od 26 test pitanja sa tačnim odgovorima i skriptu koja ih
> automatski postavlja u sva tri režima (Chat, RAG, Agent) i meri tačnost, izvore, izbor
> alata, lažne citate i vreme. Tako svaka promena dobija **broj**, a ne utisak.

## Zašto meriti

Do sada smo kvalitet proveravali „na oko“, sa po 4–5 pitanja. To ima tri problema:
1. **Ne vidiš regresije:** popraviš jedno, pokvariš drugo, i ne primetiš.
2. **Biraš pitanja koja rade:** nesvesno testiraš ono što si upravo popravio.
3. **Ne možeš da uporediš:** „čini mi se da je bolje“ nije argument.

Sa fiksnim testom svaka promena (drugi model, druga veličina delova, drugi prag) dobija
rezultat pre i posle.

## Test skup (`eval/questions.json`)

| Kategorija | Broj | Primer | Šta proverava |
|---|---|---|---|
| docs | 16 | „Kako se zove kolekcija u Qdrant bazi?“ | znanje iz tvojih dokumenata (14 srpski, 2 engleski) |
| calc | 3 | „Koliko je 487 puta 39?“ | račun (kalkulator) |
| multi | 1 | „14 tokena/s, koliko za tri sata?“ | činjenica + račun |
| date | 2 | „Koliko dana ima do Nove godine?“ | današnji datum (računa se kad test radi) |
| general | 2 | „Ko je napisao Hamleta?“ | opšte znanje, bez alata |
| kb | 1 | „Koje projekte imaš u bazi znanja?“ | spisak izvora |
| refuse | 1 | „Koja je lozinka za moj WiFi?“ | da **ne izmisli** |

Svako pitanje ima:
- `must_include`: činjenice koje tačan odgovor mora da sadrži (npr. `1024`, `knowledge`);
- `expected_source`: iz kog dokumenta treba da dođe odgovor;
- `expected_tool`: koji alat agent treba da izabere.

## Šta se meri (`eval/run_eval.py`)

| Mera | Kako se računa |
|---|---|
| **correct** | odgovor sadrži sve očekivane činjenice (`18.993` i `18 993` se računaju kao `18993`) |
| **right source found** | među izvorima je očekivani dokument |
| **right tool** | agent je pozvao očekivani alat |
| **fake citations** | `[n]` ili `[5]` kad izvor 5 ne postoji |
| **hit@1 / hit@5 / MRR** | samo pretraga: da li je pravi dokument 1. / među prvih 5; MRR = prosek 1/rang |

**Zašto ključne reči, a ne „AI sudija“?** Provera ključnim rečima je jednostavna, uvek daje
isti rezultat i ne može je „ubediti“ samouveren pogrešan odgovor. Mana: tačan odgovor sročen
drugim rečima ponekad padne, a pogrešan odgovor koji slučajno sadrži broj prođe. Zato se uvek
gleda i tabela sa svim odgovorima, ne samo procenti.

Pokretanje:
```powershell
docker compose exec agent python /eval/run_eval.py --retrieval-only        # samo pretraga, ~10 s
docker compose exec agent python /eval/run_eval.py --modes chat,rag,agent  # sve, ~30-60 min
docker compose exec agent python /eval/run_eval.py --modes agent --only calc-mul,calc-pow
```
Rezultati: `data/eval/<vreme>.json` (svaki odgovor) i `.md` (tabele).

## Rezultati, prvo merenje

**Pretraga (bez modela):** hit@1 **94%**, hit@5 **100%**, MRR **0,97**. Pravi dokument je
skoro uvek prvi, a uvek među prvih 5.

**Odgovori:**

| Mera | Chat | RAG | Agent |
|---|---|---|---|
| **tačno** | **27%** (7/26) | **81%** (21/26) | **92%** (24/26) |
| pravi izvor | – | 100% | 100% |
| pravi alat | – | – | 77% |
| lažni citati | 0% | 4% | 12% |
| medijana vremena | 19 s | 25 s | 20 s |

**Po kategorijama:**

| Kategorija | Chat | RAG | Agent |
|---|---|---|---|
| docs (16) | **6%** | **100%** | **100%** |
| calc (3) | 67% | 33% | 33% |
| date (2) | 0% | 0% | **100%** |
| general (2) | 100% | 50% | 100% |
| kb / refuse | 0% / 100% | 100% / 100% | 100% / 100% |

## Šta je merenje otkrilo (i šta smo popravili)

**1. Dokumenti: sa 6% na 100%.** Glavni dokaz da RAG radi. Bez dokumenata model je rekao da
vektor ima „3 broja“ (1024), da se kolekcija zove „collection“ (knowledge) i da AMD wavefront
ima „32“ niti (64).

**2. Dve greške koje bez merenja ne bismo našli:**

| Greška | Uzrok | Ispravka |
|---|---|---|
| RAG vratio **prazan odgovor** na 2 računa | `request (5019 tokens) exceeds the available context size (4096)`: delovi koda se dele po linijama, pa 5 njih može biti predugačko | **budžet konteksta** (`rag.fit_budget`): odlomak najviše 1500 znakova, svi zajedno najviše 6000 |
| Agent napisao `calculator("487*39")` **kao tekst** (2 od 3 računa) | mali model ponekad „opiše“ poziv alata umesto da ga napravi | kod prepoznaje takav tekst i **izvršava ga kao pravi poziv** (`agent._text_tool_call`) |

Posle ispravki, ista 4 računska pitanja: **Agent 4/4** (pre 1/4), **RAG 3/4** (pre 2/4, bez
grešaka).

## Rezultati, drugo merenje (posle ispravki)

| Mera | Chat* | RAG | Agent |
|---|---|---|---|
| **tačno** | **27%** (7/26) | **85%** (22/26) | **100%** (26/26) |
| pravi izvor | – | 100% | 100% |
| pravi alat | – | – | 85% (pre 77%) |
| lažni citati | 0% | 4% | 8% (pre 12%) |
| medijana vremena | 19 s | 25 s | **18 s** |

\* Chat se nije menjao ispravkama, pa su brojevi iz prvog merenja.

| Kategorija | Chat | RAG | Agent |
|---|---|---|---|
| docs (16) | 6% | 94% | **100%** |
| calc (3) | 67% | **100%** (pre 33%) | **100%** (pre 33%) |
| date (2) | 0% | 0% | 100% |
| general (2) | 100% | 50% | 100% |
| kb / refuse | 0% / 100% | 100% / 100% | 100% / 100% |

Napomene:
- RAG je u drugom merenju na `doc-chunk` vratio prazan odgovor za 5 s. Ponovljeno sledećeg
  dana, sa više slobodnog RAM-a, isto pitanje je tačno (38 s). Bila je to prolazna greška pod
  nedostatkom memorije. Skripta sada odmah ispisuje svaku grešku, da se ne izgubi ako se test prekine.
- Agent je odgovorio „Danas je učitano: Tuesday [1]“. Test to broji kao tačno (dan je tačan),
  ali odgovor je loš: dan na engleskom, čudna rečenica i lažni citat. Zato se uvek gleda i
  tabela sa svim odgovorima.
- Agent je pozvao kalkulator za sva tri računa, jednom preko teksta koji je kod prepoznao.

## Rezultati, treće merenje (posle Whisper-a, 30 pitanja)

Dodata su 4 pitanja o snimku sastanka (`media-*`) i pravilo „brojeve i datume prepiši tačno“.
Skripta sada čuva rezultat posle svakog odgovora (`--resume`).

| Mera | Chat | RAG | Agent |
|---|---|---|---|
| **tačno** | 20% (6/30) | 70% (21/30) | **97% (29/30)** |
| docs (16) | – | **100%** | **100%** |
| media (4) | 25% | 50% | **100%** |
| pretraga hit@1 / hit@5 | – | 95% / 100% | |
| lažni citati | – | 0% | 17% |
| medijana vremena | – | 30 s | 54 s |

- **Nova pravila nisu pokvarila stara pitanja:** dokumenti su i dalje 16/16 u oba režima.
- Jedini „netačan“ odgovor Agenta je zapravo **tačan**: „Danas je četvrti dan u nedelji“, a bio
  je četvrtak. Test je tražio reč „četvrtak“. To je druga lažno negativna ocena ključnim rečima
  (prva je bila „srijeda“). Stvarni rezultat je 30/30.
- RAG je odbio opšta pitanja (Hamlet, spisak projekata), na koja je prošli put odgovorio uz
  „opšte znanje“. Model nije uvek isti, a nova pravila ga čine opreznijim. Za opšta pitanja
  služi Agent.
- **Jedan pad:** `Ollama 500: unexpected EOF`. Proces modela se srušio usred odgovora pri ~1 GB
  slobodnog RAM-a, sada sa četiri kontejnera (i Whisper). Vremena su zato i duža (medijana 54 s).
  Više RAM-a bi rešilo i jedno i drugo.

**Zaključak:** za ovaj projekat **Agent režim je najbolji**: najtačniji i čak najbrži po
medijani. RAG je i dalje koristan kad želiš predvidljivost (uvek tačno jedna pretraga).

**3. Zanimljivosti:**
- Chat je na engleska pitanja dva puta odgovorio **ćirilicom**. RAG i Agent su odgovorili na engleskom.
- Chat: „2 na dvadesetu je 1.099.511.627.776“ (to je 2⁴⁰), a „Danas je u nedelji učenik.“
- „Pravi alat“ 77% je delom prividno: datum smo stavili u sistemske instrukcije (faza 4), pa
  agent tačno odgovara **bez** poziva `current_datetime`, a test to broji kao promašen alat.

## Iskreno o ograničenjima ovog testa

- **Pitanja sam napisao iz naše dokumentacije**, pa je pretraga ovde „laka“. Na tvojim pravim
  dokumentima i spontanim pitanjima brojevi će biti niži. Sledeći korak je da ti dodaš 10–20
  svojih pitanja.
- **26 pitanja je malo:** jedno pitanje je ~4%. Razlike od par procenata nisu značajne.
- Model nije potpuno determinističan, pa isti test može dati ±1–2 odgovora razlike.
- Tokom testa Windows je imao ~1 GB slobodnog RAM-a, pa su neka vremena (do 600 s) posledica
  memorije, a ne modela. Zato se gleda **medijana**, a ne prosek.

## Kako da objasniš za jedan minut

> „U petoj fazi sam napravio automatsko merenje kvaliteta: 26 pitanja sa tačnim odgovorima,
> pokrenutih u tri režima. Sam model je tačan u 27% slučajeva. Na pitanjima o mojim
> dokumentima tačnost je skočila sa 6% na 100% zahvaljujući RAG-u. Merenje je otkrilo i dve
> greške koje ručnim testiranjem nisam video: prekoračenje konteksta kad pretraga vrati
> dugačke delove koda, i model koji poziv kalkulatora napiše kao tekst umesto da ga izvrši.
> Posle ispravki RAG je na 85%, a agent sa alatima na 26 od 26, sa medijanom od 18 sekundi.“

## Pitanja koja ti mogu postaviti

**Zašto ne koristiš drugi model kao sudiju (LLM-as-judge)?**
Na 4 GB bi to bio isti mali model koji ocenjuje sam sebe, pa nepouzdano i sporo. Ključne
reči su grublje, ali stabilne i proverljive. Za veći projekat bi se kombinovalo oboje.

**Šta je MRR?**
Mean Reciprocal Rank: ako je tačan dokument prvi, dobija 1; ako je drugi, 1/2; treći 1/3.
Prosek preko svih pitanja. 0,97 znači da je skoro uvek prvi.

**Kako znaš da ispravka nije nešto drugo pokvarila?**
Zato se posle ispravke ponovo pušta **ceo** test, a ne samo pitanja koja su padala.
