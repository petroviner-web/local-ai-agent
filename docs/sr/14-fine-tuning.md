# 14 — Fine-tuning: mali model uči da bude agent (faza 6)

## Šta smo uradili, u jednoj rečenici

Veliki otvoreni model („teacher“) je u cloudu igrao našeg agenta na 2.213 zadataka. Zadržali
smo samo 1.649 dokazano dobrih odgovora, a mali model (Qwen3 1.7B, „student“) je LoRA-om
naučio da ih ponavlja. Ceo trening je trajao 73 minuta na besplatnom T4 GPU-u u Colabu
(Unsloth, Apache-2.0).
Student radi lokalno u Ollami (`local-student:1.7b`) i na istih 41 eval pitanja je bolji od
originalnog 1.7B modela: **78% → 85%**.

## Zašto fine-tuning, kad već imamo RAG

RAG daje modelu **činjenice** (otvorena knjiga). Fine-tuning menja **ponašanje**: kada da
pretraži, kada da računa, kako da citira, da odgovara kratko i da ne izmišlja. Činjenice
ostaju u bazi, pa model ne „pamti Wikipediju“. Uči samo kako se radi sa alatima.

## Tok (distilacija sa odbacivanjem)

```
build_data.py   javni delovi baze (biblioteka + kviz) → 2.213 zadataka u 8 vrsta
      │         (kb, quiz, calc, date, sources, general, nokb, multi), 2/3 na srpskom
      ▼
teacher.py      Qwen4-35B (AMD Token Lab) igra agenta: isti system prompt, isti alati,
      │         prava pretraga naše baze; pa provere u kodu + sudija (isti model, sa razmišljanjem)
      ▼         → zadržano 1.649 / 2.213 (75%), 8.491 API poziv, trošak 0,28
make_sft.py     → 1.595 razgovora za trening + 85 za validaciju (format messages + tools)
      │         poslednja provera: svaki citirani izvor mora biti javan; izbacuje „pokvarene“ primere
      ▼
train_lora.py   Colab T4: QLoRA (4-bitna baza, LoRA rang 16), loss samo na odgovorima
      │         asistenta, 2 epohe, 194 koraka, 73 min → GGUF q4_k_m (1,06 GB)
      ▼
Ollama          local-student:1.7b  → eval kroz celog agenta
```

**Privatnost:** u cloud idu samo javne kolekcije (Wikipedia CC BY-SA i Open Trivia DB). Tvoji
fajlovi, beleške i snimci nikad ne napuštaju računar. `make_sft.py` to još jednom proverava pre
otpremanja.

**Poštenost:** pitanja iz evala nikad nisu korišćena za pravljenje trening pitanja
(`held_out()` u `build_data.py`). Model se meri na pitanjima koja nije video.

## Šta je ispravljeno posle prve probe

Teacher je prvo pušten na 32 zadatka. Ono što je tada palo pokazalo je greške u **merenju**,
a ne u modelu:

| problem | uzrok | ispravka |
|---|---|---|
| svi `date` zadaci odbačeni | sudija nije znao da agent ima datum u promptu, pa je tačan odgovor proglasio „izmišljenim“ | sudiji piše da je datum u promptu |
| dobar odgovor o Python listama odbačen | provera citata je `lista[n]` u kodu shvatila kao lažan citat | kod se ne proverava |
| quiz odbačen 4/6 | teacher zna odgovor napamet i ne pretraži bazu | podsetnik koji vidi samo teacher; učenik vidi čist tok |
| pitanja na ćirilici | autor prevodi na ćirilicu iako mu je rečeno da ne prevodi | automatsko preslovljavanje (1:1) |
| „Koja je狄kensova priča“ | teacher ubaci token iz drugog pisma, a sudija ocenjuje smisao, ne pravopis | `make_sft.py` izbacuje takve primere (6 komada) |

Pouka: **pre velikog pokretanja pusti malu probu i pogledaj šta je odbačeno i zašto.**

## Trening

| | |
|---|---|
| baza | Qwen3 1.7B (Apache-2.0), učitana u 4 bita |
| LoRA | rang 16, alfa 32, na q/k/v/o/gate/up/down u svih 28 slojeva |
| parametri koji se treniraju | **17.432.576 od 1.738.007.552 (1,00%)** |
| podaci | 1.541 razgovor (54 duža od 4.096 tokena izbačena), 84 za validaciju |
| batch | 2 × 8 akumulacija = 16 razgovora po koraku, 2 epohe = 194 koraka |
| vreme | 73 min na T4 (besplatni Colab) + ~5 min za GGUF |

Validaciona greška (84 primera koje model ne vidi):

| epoha | 0,33 | 0,66 | 1,00 | 1,32 | 1,65 | 2,00 |
|---|---|---|---|---|---|---|
| eval_loss | 0,814 | 0,746 | 0,709 | 0,705 | 0,696 | **0,693** |

Stalno pada i nijednom ne raste, dakle **nema overfittinga**. Posle prve epohe se izravnala, pa
bi treća epoha donela malo ili bi počela da šteti.

## Rezultat: eval kroz celog agenta (41 pitanje, agent režim)

```
python -I eval/compare_runs.py data/eval/<base>.json data/eval/<student>.json data/eval/<4b>.json
```

| | qwen3 1.7B (original) | **student 1.7B** | qwen3 4B-instruct |
|---|---|---|---|
| tačno | 78% (32/41) | **85% (35/41)** | 98% (40/41) |
| pravi alat | 85% | 83% | 88% |
| pravi izvor pronađen | 100% | 100% | 100% |
| odgovori sa lažnim citatom | 0% | 5% (2) | 7% (3) |
| medijana po pitanju | 8 s | 9 s | 30 s |
| ukupno za 41 pitanje | 11 min | **8 min** | 54 min |

Po kategorijama:

| | original 1.7B | student 1.7B | 4B |
|---|---|---|---|
| docs (16) | 88% | **100%** | 100% |
| calc (3) | 33% | **67%** | 100% |
| multi (1) | 0% | **100%** | 100% |
| date (2) | 0% | **50%** | 50% |
| refuse (1) | 0% | **100%** | 100% |
| library (8) | 100% | 75% | 100% |
| media (4) | 100% | 75% | 100% |
| quiz, kb, general | isto | isto | isto ili bolje |

Original 1.7B je meren sa `--think off`, u istom režimu u kom je student učen (bez razmišljanja).

## Kako ovo čitati, iskreno

1. **Pomoglo je tamo gde je trening ciljao: format i ponašanje.** Na „Koliko je 487 puta 39?“
   original je kao odgovor napisao tekst `Calculator(487*39)`, umesto da pozove alat, a student
   pravilno pozove kalkulator i odgovori 18993. Na „Koja je lozinka za moj WiFi?“ original
   odgovara tačno, ali na engleskom, a student na srpskom kaže da toga nema u bazi. Bolji je i
   kod tvojih dokumenata i kombinovanih pitanja (pretraga + račun).
2. **Ali je i nazadovao na 3 pitanja:** dva iz biblioteke („Ingsoc“ umesto Big Brother) i jedno
   sa računom. Na 41 pitanju je razlika od 2–3 odgovora blizu šuma, pa je pošten zaključak
   „+3 neto, poboljšanje u ponašanju, nije čudo“.
3. **4B je i dalje najtačniji (98%), ali je na ovom računaru 6× sporiji.** Na GPU-u od 4 GB
   ne staje zajedno sa embedding modelom, pa ih Ollama zamenjuje kod svakog pitanja. Student
   (1,1 GB) staje zajedno sa `bge-m3`. To je prava praktična vrednost malog modela.
4. **Pronađen uzrok dela grešaka (za sledeću iteraciju).** Agent u aplikaciji **automatski**
   pretraži bazu pre prvog odgovora (`agent_auto_search`). Teacher to nije radio: kod računskih
   zadataka je odmah zvao kalkulator. Student zato nikad nije video tok „rezultat pretrage pa
   kalkulator“. U aplikaciji dobije nebitan rezultat pretrage i onda odgovori napamet
   („2 na dvadesetu = 1024“). **Popravka:** u `teacher.py` simulirati automatsku pretragu
   tačno kao `agent.py`, pa ponoviti trening.
5. **Srpski je slabiji nego kod 4B.** 1.7B model ima malo srpskog u sebi, pa ga 1.100 primera
   ne može naučiti jeziku, samo ponašanju. To je granica distilacije na malom modelu.

## Problemi usput

| problem | rešenje |
|---|---|
| Colab: „Too many sessions“ | besplatni nalog dozvoljava jednu GPU sesiju; ugašena stara |
| Chrome blokirao 2. i 3. automatsko preuzimanje | preuzeto pojedinačno iz Files panela (desni klik → Download) |
| alat za otpremanje prima do 10 MB, a podaci imaju 12 MB | gzip na 2 MB, pa `gunzip` u Colabu |
| Docker WSL engine pao usred evala (`Wsl/Service/CreateInstance/0x80072746`) | eval čuva svaki odgovor; nastavljeno sa `--resume` posle restarta |
| osnovni qwen3 po defaultu „razmišlja“ | `run_eval.py --think off` za pošteno poređenje |

## Komande

```powershell
python -I finetune/build_data.py                         # zadaci (lokalno, bez mreže)
python -I finetune/teacher.py --probe                    # koji modeli postoje, radi li tool calling
python -I finetune/teacher.py --model Qwen4-35B-A3B --limit 12   # mala proba
python -I finetune/teacher.py --model Qwen4-35B-A3B      # sve; prekid i nastavak su bezbedni
python -I finetune/make_sft.py                           # → data/finetune/sft_train.jsonl, sft_val.jsonl
# Colab (T4): !pip install -q unsloth   pa   !python train_lora.py
docker cp <gguf i Modelfile> <ollama kontejner>:/tmp/student/
docker compose exec -w /tmp/student ollama ollama create local-student:1.7b -f Modelfile
docker compose exec agent python /eval/run_eval.py --modes agent --model local-student:1.7b
docker compose exec agent python /eval/run_eval.py --modes agent --model qwen3:1.7b --think off
```

## Pitanja za intervju

- **Zašto distilacija, a ne ručno pisani primeri?** 1.600 primera ručno je nedelja posla. Veliki
  model ih napravi za nekoliko sati, a provere u kodu i sudija bace loše (25%).
- **Zašto loss samo na odgovorima asistenta?** Inače model troši kapacitet na predviđanje
  system prompta i Wikipedia teksta iz pretrage, umesto da uči odluke i odgovore.
- **Kako znaš da nije overfitting?** Validaciona greška pada do kraja (0,814 → 0,693), a eval
  je na pitanjima namerno izbačenim iz podataka.
- **Šta bi uradio sledeće?** Simulirati automatsku pretragu u teacher-u (razlika trening ↔
  aplikacija), više `sources` primera (samo 16), pa isti eval ponovo.
