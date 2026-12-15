# 10 — Biblioteka i kviz: svetska književnost i opšte znanje

## Šta smo uradili, u jednoj rečenici

> U bazu znanja smo dodali dve nove **kolekcije**: *biblioteku* (Wikipedia članci o 16 pisaca
> i njihovim delima, na srpskom i engleskom) i *kviz* (500 pitanja opšteg znanja sa
> odgovorima), a pretraga sada može da se ograniči na jednu kolekciju.

## Izvori i licence

| Kolekcija | Izvor | Šta | Licenca |
|---|---|---|---|
| `biblioteka` | Wikipedia (en + sr) | 16 pisaca, ~50 dela: biografije, radnja, likovi, teme | CC BY-SA 4.0 |
| `kviz` | Open Trivia DB | 500 pitanja (opšte znanje, knjige, istorija, geografija, nauka, umetnost) | CC BY-SA 4.0 |
| `moje` | tvoji fajlovi | projekti, dokumenti, beleške, snimci | tvoje |

Pisci: Tolstoj, Dostojevski, Čehov, Gogolj, Puškin, Njegoš, Andrić, Selimović, Crnjanski,
Kiš, Šekspir, Dikens, Kafka, Kami, Hemingvej, Orvel.

**Šta svesno ne uzimamo:** sajtove sa prepričanim lektirama (zaštićen sadržaj) i srpske prevode
dela (prevodi su obično još pod autorskim pravom). Celi tekstovi (Project Gutenberg, Wikizvornik
za Gorski vijenac) su za kasnije, jer jedna knjiga kao *Rat i mir* traži ~30 minuta embeddinga.

Svaki fajl na vrhu ima izvor, URL i licencu (`Source: Wikipedia (en), https://..., CC BY-SA 4.0`),
a `data/inbox/library/SOURCES.md` je zbirna atribucija.

## Kako su podaci preuzeti (`scripts/fetch_library.py`)

```powershell
docker compose exec agent python /scripts/fetch_library.py          # sve
docker compose exec agent python /scripts/fetch_library.py --only quiz
docker compose exec agent python /scripts/fetch_library.py --quiz-markdown   # samo ponovo složi kviz iz quiz.json
```

- **Wikipedia API** (`action=query&prop=extracts`): čist tekst članka sa naslovima odeljaka, koji
  pretvaramo u Markdown naslove. Odeljci kao „References“ ili „Spoljašnje veze“ se izbacuju.
- **Srpski članak se nalazi preko jezičke veze engleskog** (`langlinks`), pa naslove ne pogađamo.
  Za dela koja nemaju engleski članak (*Prokleta avlija*, *Tvrđava*, *Roman o Londonu*,
  *Lažni car Šćepan Mali*) uzimamo srpski članak direktno.
- **Ćirilica → latinica:** srpska Wikipedia je uglavnom na ćirilici. Pretvaramo je u latinicu
  (`app/translit.py`), da ista reč ne bi postojala u dva pisma.
- **Open Trivia DB:** dozvoljava jedan zahtev na 5 s, pa skripta čeka 5,5 s između zahteva.
  „Token“ sesije sprečava da isto pitanje dođe dvaput.

### Lekcija: budi pristojan prema API-ju

Prvo pokretanje je posle dva pisca dobilo **`429 Too Many Requests`**. Wikipedia ograničava
automatske klijente. Ispravke:
- pauza od 1,5 s pre svakog zahteva i `maxlag=5` (Wikipedia odbije kad su joj serveri pod opterećenjem);
- na 429 čekamo koliko kaže zaglavlje **`Retry-After`** (ili 15 → 30 → 60 s);
- **nastavak posle prekida:** preuzeti naslovi se pamte u `.fetched.json`, pa drugo pokretanje
  ne ponavlja posao.

### Lekcija: kviz pitanja bez ponuđenih odgovora nemaju smisla

„*Of the following*, which Stephen King novel was published earliest?“ je bez ponuđenih
odgovora nerešivo. Svaki kviz deo zato sada izgleda ovako:
```
## Who was the author of the 1954 novel, "Lord of the Flies"?
Options: F. Scott Fitzgerald; Hunter Fox; Stephen King; William Golding.
Answer: William Golding. (Category: Books, difficulty: easy.)
```
Primećeno pre indeksiranja, pregledom par preuzetih pitanja. Uvek pogledaj podatke pre nego
što ih ubaciš.

## Kolekcije: filter po metapodacima

Svaki deo u Qdrant-u ima oznaku `collection`, koja se izvodi iz putanje (`config.collection_rules`):

| Putanja | Kolekcija |
|---|---|
| `inbox/library/...` | `biblioteka` |
| `inbox/quiz/...` | `kviz` |
| sve ostalo | `moje` |

Zašto: bez filtera bi pitanje o tvojoj grafičkoj kartici moglo da „pogodi“ odlomak iz *Rata i
mira*, a automatska pretraga agenta bi dobila nepotrebne tragove.

**Kako radi u Qdrant-u:** filter se primenjuje **tokom** vektorske pretrage, a ne posle nje,
pa i dalje dobiješ 5 rezultata, svih 5 iz izabrane kolekcije:
```json
{"query": [0.01, ...], "limit": 5,
 "filter": {"must": [{"key": "collection", "match": {"value": "biblioteka"}}]}}
```
Na polje `collection` postoji **payload indeks**, da filter bude brz. Brojanje po kolekciji
koristi Qdrant **facet** (grupisanje po polju).

**Stari podaci:** 446 delova indeksiranih pre ove promene nije imalo oznaku. Pri pokretanju
agent ih jednom označi kao `moje` (`set_payload` sa filterom `is_empty`), bez ponovnog embeddinga.

**Gde se bira kolekcija:**
- chat: meni „All knowledge / My files / Library / Quiz“ (važi za RAG i Agent režim);
- Knowledge → Test search: isti izbor;
- MCP: `search_knowledge(query, k, collection)`;
- API: `/api/search?q=...&collection=biblioteka`, a `/api/chat` prima `"collection"`.

## Merenje (eval, 11 novih pitanja)

U `eval/questions.json` je dodato 8 pitanja iz biblioteke (`lib-*`) i 3 iz kviza (`quiz-*`).
Model `qwen3:4b-instruct`, 15. 12. 2026.

**Pretraga:** hit@1 82%, hit@5 100%, MRR 0,89. Pravi dokument je uvek među prvih 5.
Dva puta nije bio prvi: Drina (4. mesto, prvi je bio članak o Andriću) i Erik Bler (2. mesto).

| režim | tačno | biblioteka | kviz | medijana |
|---|---|---|---|---|
| chat (bez znanja) | 2/11 | 2/8 | 0/3 | 10 s |
| RAG | 11/11 | 8/8 | 3/3 | 17 s |
| Agent | 11/11 | 8/8 | 3/3 | 16 s |

Lažnih citata nije bilo ni u jednom režimu.

**Šta ovo pokazuje:** bez dokumenata mali model izmišlja. Na primer, Raskoljnikov postaje
„Vukoman“, Gorski vijenac izlazi „1947.“, a Gimlijev otac je „Thorin“. Sa RAG-om odgovara tačno
i navodi izvor. To je ceo smisao projekta, izmeren na podacima koje nismo sami napisali.

**Iskreno o granicama:** ocena samo proverava da li se ključna reč pojavljuje. Na pitanje o
Velikom bratu chat i Agent pominju „Big Brother“, pa su označeni kao tačni. Ipak, oba odgovora
lutaju: chat zaključuje „Nema“, a Agent ubacuje O'Brajena. Stvarno je dakle 10/11 za Agent i
1/11 za chat, a RAG je čist. Za ozbiljnije merenje treba ručna provera ili sudija-model.

**Lekcija:** prvi pokušaj testa se zaglavio (Ollama je ostala u stanju „Stopping…“, a RAM je bio
skoro pun). Pošto se rezultati čuvaju posle svakog odgovora, nastavak sa `--resume` je preskočio
4 gotova odgovora i završio ostatak bez ponavljanja.

## Pitanja koja ti mogu postaviti

**Zašto jedna Qdrant kolekcija sa oznakom, a ne tri odvojene?**
Pretraga „po svemu“ je tada jedan upit, a ne tri spojena. Filter po indeksiranom polju je brz.
Odvojene kolekcije imaju smisla kad su podaci potpuno nezavisni ili imaju različite embedding modele.

**Zašto Wikipedia, a ne prepričane lektire?**
Licenca: CC BY-SA dozvoljava korišćenje i deljenje uz navođenje izvora. Sajtovi sa lektirama
su autorski zaštićeni, a projekat je javan na GitHub-u.

**Zašto srpski i engleski članci zajedno?**
Za naše pisce srpska Wikipedia ima više (Andrić, Selimović, Njegoš), a za svetske engleska.
bge-m3 je višejezičan, pa pitanje na srpskom nalazi i engleski članak.
