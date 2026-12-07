# 04 — Odgovori iz tvojih dokumenata: RAG (faza 3)

## Šta smo uradili, u jednoj rečenici

> Kad postaviš pitanje, agent prvo pretraži tvoje dokumente, pet najrelevantnijih delova
> stavi pred model zajedno sa pitanjem, a model odgovori na osnovu njih i označi izvore
> brojevima [1], [2]… koje na stranici možeš da otvoriš.

## Šta znači R-A-G

| Slovo | Korak | Gde u kodu |
|---|---|---|
| **R**etrieval (pronalaženje) | pitanje → embedding → 5 najbližih delova iz Qdrant-a | `rag.retrieve` → `ingest.search` |
| **A**ugmented (dopunjeno) | ti delovi, numerisani, idu u prompt pored pitanja | `rag.build_messages` |
| **G**eneration (generisanje) | model piše odgovor i citira brojeve | `ollama_client.chat_stream` |

Analogija: **ispit sa otvorenom knjigom**. Model ne „uči“ tvoje dokumente. Pri svakom pitanju
dobija nekoliko relevantnih strana i odgovara iz njih.

## Kako izgleda prompt koji model stvarno dobija

```
[system]  Odgovaraj na jeziku pitanja ... (pravila iz config.py)
          You answer using excerpts from the user's own documents ...
          1. Za činjenice o tvojim dokumentima koristi samo odlomke.
          2. Citiraj odlomke brojem u zagradama, npr. [1].
          3. Ako odgovora nema u odlomcima, jasno reci da ga nisi našao.
          4. Ne izmišljaj imena fajlova, brojeve ni podešavanja.

[user]    (prethodna pitanja i odgovori iz razgovora, najviše 6)

[user]    Excerpts from my documents:

          [1] projects/local_ai_agent/docs/sr/02-modeli-i-chat.md - section "GPU u kontejneru"
          ... tekst dela ...

          [2] ...

          Question: Koliko tokena u sekundi radi model na mom GTX 1650?
```

Pravila su napisana na engleskom, jer ih mali modeli najpouzdanije prate, a odgovor stiže na
jeziku pitanja.

## Pre i posle: isto pitanje, isti model

**„Koliko tokena u sekundi radi model na mom GTX 1650?“**

| Bez dokumenata | Sa dokumentima |
|---|---|
| 475 tokena opšte priče, tvrdi „GTX 1650 ne radi tokene“ i nagađa **„1 do 10 tokena u sekundi“** | „Model na GTX 1650 radi brzinom od **14 tokena/s** [3].“ (tačan broj, iz naše dokumentacije, sa izvorom) |

Ovo je suština RAG-a: **bez dokumenata model izmišlja, sa dokumentima navodi tačnu činjenicu
i kaže odakle je.**

Još primera:

| Pitanje | Odgovor | Izvor |
|---|---|---|
| „Zašto su portovi vezani za 127.0.0.1?“ | „…dostupni samo sa tvog računara, a ne drugim uređajima na mreži“ | [1] 01-kostur-i-docker.md § Portovi, [2] README § Privacy |
| (nastavak) „A čemu služi port 6333?“ | „za API i za dashboard (localhost:6333/dashboard)“ | [1] 01-kostur-i-docker.md § Servis qdrant |
| „Zašto dokument delimo na delove sa preklapanjem?“ | „da rečenica na granici ne bude prekinuta…“ | [1] chunking.py, linije 1–56 |
| „Koji je glavni grad Australije?“ | „Nije nađeno u dokumentima.“ | nijedan deo nije prešao prag |

## Detalji koji čine razliku

**Prag sličnosti (`rag_min_score = 0.40`).** Delovi sa skorom ispod praga se ne šalju modelu.
Za pitanje o Australiji nijedan deo nije prošao, pa model nije dobio „lažne tragove“.
Ako želiš opšti razgovor, isključi kućicu **documents**.

**Nastavak razgovora.** „A čemu služi port 6333?“ samo po sebi ima malo smisla za pretragu.
Kad je pitanje kratko (manje od 6 reči), pretražujemo sa **prethodnim pitanjem + novim**
(`rag.search_query`). Tako je pronađen pravi deo o Qdrant-u.

**Istorija se skraćuje.** Modelu šaljemo najviše 6 prethodnih poruka i **ne šaljemo ponovo
stare odlomke**, samo pitanja i odgovore. Kontekst ima 4096 tokena, a 5 odlomaka zauzima ~1500.

**Izvori stižu pre odgovora.** Prvi red u strimu je `{"type": "sources", ...}`. Stranica odmah
prikazuje izvore, a odgovor se ispisuje ispod njih.

## Problem koji smo rešili: dva modela u 4 GB

RAG koristi **dva modela za svako pitanje**: bge-m3 za pretragu i chat model za odgovor. Na
početku Ollama nije mogla da ih drži oba u grafičkoj kartici, pa je za svako pitanje izbacivala
jedan i učitavala drugi. Zbog malo slobodnog RAM-a na Windows-u, svako učitavanje je trajalo
**od 20 do 200 sekundi**.

Kako smo to otkrili: u logu Ollame je pisalo
`model predicted to exceed available memory, evicting`, a `ollama ps` je posle svakog
pitanja pokazivao samo jedan model.

Šta smo probali:

| Pokušaj | Rezultat |
|---|---|
| Flash attention + KV cache u 8 bita | sporije na GTX 1650, vraćeno |
| bge-m3 na procesoru (`num_gpu: 0`) | Ollama je i dalje izbacivala modele |
| **Chat model: 22 sloja na GPU** + bge-m3 sa manjim batch-om (512) | ✅ oba stanu, ostaju učitana |

Rezultat posle podešavanja: pretraga **0,05 s** umesto 20+ s, a odgovor počinje odmah.
Cena: chat model sada ima deo slojeva na procesoru, pa piše ~6–12 tokena/s umesto ~14.
Kompromis koji se isplati: malo sporije pisanje, a bez čekanja od pola minuta pre svakog odgovora.

Podešavanja su u `config.py` (`chat_gpu_layers`, `embed_num_batch`) i mogu se menjati preko
`.env`. Važno je da su opcije **iste u svakom pozivu**, jer promena opcija tera Ollamu da ponovo
učita model.

## Kako da objasniš za jedan minut

> „U trećoj fazi sam povezao pretragu i model u RAG. Kad korisnik postavi pitanje, agent ga
> pretvori u vektor, pronađe pet najsličnijih delova dokumenata u Qdrant-u, odbaci one ispod
> praga sličnosti i ubaci ih numerisane u prompt, uz pravila da model odgovara samo iz njih,
> citira brojeve i prizna kad odgovora nema. Razlika je drastična: bez dokumenata model je na
> pitanje o mojoj grafičkoj kartici izmislio raspon, a sa dokumentima je dao tačan broj sa
> izvorom. Usput sam rešio i hardverski problem: dva modela nisu stala u 4 GB, pa sam
> rasporedio slojeve između GPU-a i procesora da bi oba ostala učitana. Pretraga je pala sa
> 20 sekundi na 0,05.“

## Pitanja koja ti mogu postaviti

**Da li model „uči“ iz mojih dokumenata?**
Ne. Model se ne menja. Svaki put dobija relevantne delove kao deo pitanja. Novi dokument je
odmah dostupan, bez treniranja.

**Može li i dalje da izmišlja?**
Može, ali mnogo ređe. Zato postoje citati: svaku tvrdnju možeš da proveriš klikom na izvor.
Mali model ume da pogreši i u citiranju. To merimo u fazi 5.

**Zašto 5 delova, a ne 1 ili 20?**
Najbolji deo nije uvek prvi po skoru. 5 delova daje dovoljno šanse da pravi bude među njima,
a staje u kontekst malog modela. Previše delova bi zbunilo model i usporilo odgovor.

**Šta ako pitanje nema veze sa dokumentima?**
Delovi ne prođu prag od 0,40 i model kaže da nije našao odgovor. Za opšta pitanja se isključi
„documents“.
