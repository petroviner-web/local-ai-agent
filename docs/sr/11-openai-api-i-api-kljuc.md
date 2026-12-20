# 11 — OpenAI-kompatibilan API i API ključ

## Šta smo uradili, u jednoj rečenici

Agent sada govori i „jezikom“ OpenAI API-ja (`/v1/chat/completions`), pa ga mnogi gotovi alati
mogu koristiti bez ijedne linije koda kod njih. Sva vrata (`/api`, `/v1`, `/mcp`) mogu da se
zaključaju jednim API ključem.

## Tri načina da se agent pozove

| način | ko ga koristi | zašto postoji |
|---|---|---|
| naš REST API `/api/chat` | naš web chat | šalje sve: izvore, korake alata, razmišljanje (NDJSON) |
| OpenAI API `/v1/...` | Open WebUI, Continue (VS Code), LangChain, n8n, `openai` paket | de facto standard: alati ga već znaju |
| MCP `/mcp` | AI aplikacije (Claude Code, VS Code) | **drugi model** sam odlučuje kad da pozove naš alat |

Razlika između API-ja i MCP-a: kod API-ja **programer** u kodu odlučuje kad poziva agenta.
Kod MCP-a to odlučuje **drugi AI model**, koji sam otkrije koje alate imamo (`tools/list`).

## OpenAI-kompatibilan API (`agent/app/openai_api.py`)

OpenAI klijent šalje samo `model` i `messages`. Zato **ime modela bira režim**:

| model | režim |
|---|---|
| `local-agent` | agent sa alatima (podrazumevani CHAT_MODEL) |
| `local-rag` | uvek prvo pretraga dokumenata |
| `local-chat` | čist model, bez dokumenata |
| `local-rag/qwen3:4b` | bilo koji režim sa bilo kojim preuzetim modelom |

Dodatna polja, kojih nema u OpenAI-ju: `collection` (`moje`/`biblioteka`/`kviz`) i `think`.
Paket `openai` ih šalje kroz `extra_body={...}`.

```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8000/v1", api_key="tvoj-ključ")
r = client.chat.completions.create(
    model="local-rag",
    messages=[{"role": "user", "content": "Ko je naredio gradnju mosta na Drini?"}],
    extra_body={"collection": "biblioteka"},
)
print(r.choices[0].message.content)
```

**Odluke koje vredi znati objasniti:**
- **Zajednički kod, dva „omota“.** Logika odgovora je izdvojena u `answer.py`, koji daje niz
  događaja. `/api/chat` ih šalje kao NDJSON, a `/v1` kao OpenAI format. Logika postoji samo
  jednom, pa nema rizika da se dve verzije razlikuju.
- **Streaming = Server-Sent Events.** Linije `data: {...}`, a na kraju `data: [DONE]`. Tako
  OpenAI šalje odgovor reč po reč.
- **Izvori na kraju teksta.** OpenAI format nema mesto za izvore, pa ih dodajemo kao
  „Sources: [1] …“. Odgovor bez streaminga ih ima i u dodatnom polju `sources`.
- **Sistemske poruke klijenta se ne prosleđuju.** Svaki režim ima svoja RAG i alatna pravila, a
  drugi sistemski prompt zbunjuje mali model.
- **Zadržavanje teksta u agent režimu.** Agent ponekad *napiše* `calculator("2+2")` kao tekst,
  pa ga mi izvršimo (lekcija iz faze 5). Web stranica tada obriše prikazani tekst
  (`content_reset`), ali tekst već poslat OpenAI klijentu ne može da se vrati. Zato zadržavamo
  početak odgovora sve dok je jasno da to nije poziv alata, pa tek onda šaljemo.

## API ključ (`agent/app/auth.py`)

- Jedan ključ u `.env`: `API_KEY=...`. Kad je prazan, provera je isključena, isto kao ranije.
  To je u redu dok su portovi vezani samo za `127.0.0.1`.
- Klijent ga šalje u zaglavlju `Authorization: Bearer <ključ>`, isto kao OpenAI i MCP klijenti.
- Otvoreni ostaju `/` (stranica, koja onda sama traži ključ i pamti ga u pregledaču) i
  `/health`, jer Docker i Kubernetes provere zdravlja ne mogu da pošalju ključ.
- `secrets.compare_digest`: poređenje traje isto bez obzira na to koliko slova se poklapa, pa
  napadač ne može da pogađa ključ slovo po slovo merenjem vremena (*timing attack*).
- Ovo je **čist ASGI middleware**, a ne FastAPI-jev `BaseHTTPMiddleware`. Tako streaming
  odgovori (NDJSON, SSE, MCP) prolaze netaknuti.
- Ključ se pravi ovako: `python -c "import secrets; print(secrets.token_urlsafe(32))"`.

**Zašto sada?** Sledeći korak je Kubernetes, a posle njega cloud. Servis dostupan izvan
`127.0.0.1` bez ključa bio bi otvoren svakome, i to za pretragu po tvojim privatnim dokumentima.

## Provera (urađena)

| test | rezultat |
|---|---|
| `/api/models` bez ključa / pogrešan ključ / ispravan ključ | 401 / 401 / 200 |
| `/mcp` bez ključa / sa ključem (`tools/list`) | 401 / 200, 4 alata |
| `/` i `/health` bez ključa | otvoreni |
| `/v1/models` | `local-agent`, `local-rag`, `local-chat` + kombinacije sa modelima |
| `local-rag` + `collection: biblioteka`, „Ko je naredio gradnju mosta…“ | „Mehmed paša Sokolović [1][2]“ + lista izvora, 35 s |
| `local-agent`, stream, „Koliko je 487*39?“ | `18993` (kalkulator), 13 s |
| bez `API_KEY` u `.env` | sve radi kao ranije, bez ključa |

## Pitanja koja ti mogu postaviti

**Zašto ne samo MCP, kad je to „novije“?**
To su različiti korisnici. MCP je za AI modele koji biraju alate. OpenAI API je za programe i
alate koji samo traže odgovor. Mnogo više softvera danas zna OpenAI format nego MCP.

**Da li je jedan zajednički ključ dovoljno bezbedan?**
Za jednog korisnika jeste. Za više korisnika treba poseban ključ po korisniku ili OAuth, i
obavezno HTTPS, jer se Bearer ključ bez HTTPS-a vidi u mreži. HTTPS je tema za cloud korak.
