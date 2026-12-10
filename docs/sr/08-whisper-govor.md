# 08 — Govor: Whisper (audio/video u bazi znanja i 🎤 pitanja)

## Šta smo uradili, u jednoj rečenici

> Dodali smo poseban servis za prepoznavanje govora (Whisper). Agent sada može da ubaci
> audio i video u bazu znanja, sa vremenskim oznakama („sastanak.wav @ 0:32–0:55“), a u chatu
> možeš da postaviš pitanje glasom preko dugmeta 🎤.

## Šta je Whisper

Whisper (OpenAI, MIT licenca) je model koji **sluša zvuk i piše tekst**. Radi sa ~100 jezika,
uključujući srpski, i sam prepoznaje jezik. Koristimo **faster-whisper**: isti model, ali
pokretan preko CTranslate2, što je brže i troši manje memorije, sa težinama u `int8`.

Model **`large-v3-turbo`** je preuzet iz StefClip projekta (kopija sa diska, 0 MB sa interneta),
gde je već proveren na ovoj kartici.

Kako Whisper „sluša“: zvuk se seče na **prozore od 30 sekundi**. Svaki prozor prolazi kroz
*encoder* (pretvara zvuk u unutrašnju predstavu) i *decoder* (piše reči). Ovo objašnjava
vremena koja smo izmerili.

## Arhitektura

```
pregledač 🎤 ──webm──► agent /api/transcribe ──► whisper /transcribe/file ──► tekst u polje za pitanje
fajl.mp4 ──► agent (ingest) ──► whisper /transcribe/path ──► segmenti sa vremenima ──► delovi ──► bge-m3 ──► Qdrant
```

- **Poseban kontejner `whisper`** (`whisper/`): Whisper traži CUDA biblioteke (~1,3 GB), pa
  `agent` slika ostaje mala. Svaki servis radi jednu stvar.
- Whisper vidi iste fajlove kao agent (`/data`, `/projects`), ali **samo za čitanje**.
- Srpski često prepiše **ćirilicom**, pa servis automatski pretvara ćirilicu u latinicu
  (`to_latin` u `whisper/server.py`).

## Izmereno na GTX 1650

| Šta | Rezultat |
|---|---|
| Učitavanje modela | 30–60 s (1,5 GB sa diska; zavisi od slobodnog RAM-a) |
| Prepis 56 s snimka, **GPU** | **~8 s** (7× brže od realnog vremena) |
| Prepis 4 s pitanja, **GPU**, model učitan | **~3,5 s** |
| Prepis 4 s pitanja, **procesor** | **67 s**: neupotrebljivo za 🎤 |
| Grafička memorija | Whisper ~1,1 GB + Ollama ~2,9 GB = ~4,0 od 4,1 GB: tesno, ali staje |

**Zašto je procesor toliko spor i za kratko pitanje?** Whisper uvek obrađuje ceo prozor od 30 s.
Pitanje od 4 s plaća isto kao 30 s snimka, a turbo encoder (32 sloja) traje ~60 s po prozoru na
4 jezgra. Cena zavisi od **broja prozora**, ne od dužine govora.

## Memorija: kako tri modela dele 4 GB

1. Prvo smo mislili da Whisper ne staje pored Ollame, pa smo pre svakog prepisa **izbacivali
   Ollama modele**.
2. Izmerili smo: Whisper turbo staje (~1,1 GB slobodno). Izbacivanje je nepotrebno.
3. Konačno rešenje:
   - Whisper model **ostaje učitan 10 minuta** posle poslednje upotrebe (kao Ollamin
     `keep_alive`), pa se sam oslobodi;
   - ako ipak nema mesta (npr. izabran je veći chat model), Whisper prijavi „out of memory“, a
     agent **tek tada** zamoli Ollamu da oslobodi memoriju i pokuša ponovo (`whisper_client.py`).

Rezultat: prvo 🎤 pitanje čeka ~55 s (učitavanje), a svako sledeće ~3,5 s. Sva tri modela
(chat, bge-m3, Whisper) rade istovremeno.

## Prepisi u bazi znanja

Whisper vraća **segmente** (rečenicu ili dve) sa početkom i krajem. Agent ih spaja u delove:

```
sastanak.wav @ 0:32-0:55

Second topic, the new server. The approved budget is €1,200 euros. Marco will set up nightly backups...
```

- Svaki deo pamti `start_sec` i `end_sec`, pa izvor izgleda **„sastanak.wav @ 0:32–0:55“**.
- Podržani formati: `.mp3 .wav .m4a .ogg .flac .opus .mp4 .mkv .webm .mov .avi`.
- Upload se piše na disk u delovima od 1 MB (video do 2 GB se ne drži ceo u memoriji), a hash
  se računa čitanjem u delovima.

### Lekcija iz merenja: prepisi traže manje delove

Prvo je ceo sastanak od 56 s postao **jedan deo** (~700 znakova) sa 4 teme. Merenje:

| | 1 deo (~700 znakova) | 2 dela (~400, sa preklapanjem) |
|---|---|---|
| pretraga hit@1 | 75% | **100%** |
| RAG tačno | 1/4 | **3/4** |
| Agent tačno | 1/4 | **4/4** |

Pitanje o bekapu je imalo skor samo 0,445, ispod praga od 0,50, jer je vektor „zamućen“
sa još tri teme. Pitanje o testovima je izgubilo od `self_test.gd` iz igre. **Govor menja temu
brže od pisanog teksta**, pa prepisi imaju `media_chunk_chars = 400`.

### Lekcija: brojevi između jezika

Pitanje na srpskom o engleskom snimku: model je pročitao „Wednesday, December 16th“, a napisao
„sa petnaestog na trećeg decembra“. Na engleskom je odgovor bio tačan. Dodato je pravilo:
*„Datume, brojeve i imena prepiši tačno; prevodi reči oko njih, ne brojeve.“* Posle toga:
„pomeren na sredu, 16. decembar [1]“.

### Pun test posle Whisper-a (30 pitanja)

Agent **29/30** (stvarno 30/30, jer je jedan tačan odgovor sročen drugim rečima), RAG 21/30.
Pitanja o snimku: Agent 4/4, RAG 2/4 (jedan pad modela zbog memorije i jedno odbijanje
konverzije u dinare). Detalji su u `07-merenje-kvaliteta.md`.

## Problemi rešeni usput

| Problem | Uzrok | Rešenje |
|---|---|---|
| `open() got an unexpected keyword argument 'metadata_errors'` | PyAV 19 je izbacio parametar koji faster-whisper 1.2 još koristi | `av<19` u `whisper/requirements.txt` (StefClip radi na 18.1) |
| U bazu je ušao `data/gpu/labels.txt` | indeksiran je ceo folder projekta, uključujući privatni `data/` | fajl **`.noindex`**: folder sa njim se preskače |

## 🎤 Mikrofon u chatu

1. Klik na 🎤: pregledač traži dozvolu za mikrofon i snima (`MediaRecorder`, format webm/opus).
2. Klik na ■: snimak ide na `/api/transcribe` → Whisper → tekst se upisuje u polje za pitanje.
3. Proveriš ili ispraviš tekst, pa pošalješ. Namerno se ne šalje automatski, jer Whisper ume da pogreši.

Napomena: pregledač dozvoljava mikrofon samo na `https` ili na `localhost`. Zato radi na
`http://localhost:8000`, ali ne bi radio sa drugog računara preko obične `http` adrese.

## Probni snimak

`eval/make_test_audio.ps1` pravi `data/inbox/test_media/sastanak.wav` Windows-ovim
sintetizatorom govora: izmišljen sastanak od ~56 s sa činjenicama (rok, budžet, bekap, testovi).
Test pitanja `media-*` u `eval/questions.json` se odnose na njega.

## Kako da objasniš za jedan minut

> „Dodao sam prepoznavanje govora: poseban Docker servis sa faster-whisper modelom
> large-v3-turbo na GPU-u. Audio i video se prepisuju sa vremenskim oznakama i ulaze u istu
> bazu znanja, pa agent odgovara sa izvorom tipa ‚sastanak.wav @ 0:32–0:55‘. U chatu postoji
> i dugme za mikrofon. Najveći izazov je bila memorija: chat model, embedding model i Whisper
> moraju da dele 4 GB. Izmerio sam da Whisper staje pored ostalih, pa ostaje učitan 10 minuta,
> a samo ako ponestane memorije oslobađam Ollamu. Pitanje glasom se prepisuje za 3,5 sekunde.
> Merenje je pokazalo da prepisi traže manje delove nego tekst: sa jednim velikim delom agent
> je tačno odgovorio na 1 od 4 pitanja o snimku, a sa manjim delovima na 4 od 4.“

## Pitanja koja ti mogu postaviti

**Zašto Whisper ne radi na procesoru?**
Radi, ali sporo: ~60 s po prozoru od 30 s na 4 jezgra. Za dugačke snimke to je sporije od
realnog vremena, a za pitanje glasom neprihvatljivo.

**Zašto se ne koristi prepoznavanje govora iz pregledača (Web Speech API)?**
U Chrome-u ono šalje zvuk Google-ovim serverima. Ceo smisao projekta je da ništa ne izlazi
sa računara.

**Da li Whisper izmišlja?**
Ponekad, posebno u tišini ili pri muzici. Zato je uključen VAD filter (preskače tišinu) i
`condition_on_previous_text=False` (greška se ne prenosi u sledeći prozor).
