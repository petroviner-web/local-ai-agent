"""Download the "library" and "quiz" knowledge collections.

  library  Wikipedia articles (English + Serbian) about 16 writers and their main works:
           biography, plot, characters, themes. Licence: CC BY-SA 4.0 (attribution in each file).
  quiz     ~500 questions with answers from Open Trivia DB. Licence: CC BY-SA 4.0.

Only selected articles are fetched through the public APIs, one request at a time (no bulk
scraping). Serbian articles are found through the English article's language link, so the
titles do not have to be guessed, and are converted from Cyrillic to Latin.

Run inside the agent container (it has httpx and network access):
  docker compose exec agent python /scripts/fetch_library.py            # both
  docker compose exec agent python /scripts/fetch_library.py --only quiz
Output: data/inbox/library/{en,sr}/<Author>/<Title>.md and data/inbox/quiz/*.md (+ quiz.json).
"""

import argparse
import html
import json
import re
import sys
import time
from pathlib import Path

import httpx

sys.path.insert(0, "/srv")
from app.translit import to_latin  # noqa: E402

OUT = Path("/data/inbox")
# A generic client name (no personal details), as Wikimedia asks automated clients to identify.
HEADERS = {"User-Agent": "local-ai-agent-library-fetcher/0.1 (educational RAG project; low volume)"}

# English Wikipedia titles. sr_only: works without an English article, fetched from sr.wikipedia.
WRITERS = {
    "Lav Tolstoj": ["Leo Tolstoy", "War and Peace", "Anna Karenina", "The Death of Ivan Ilyich", "Resurrection (Tolstoy novel)"],
    "Fjodor Dostojevski": ["Fyodor Dostoevsky", "Crime and Punishment", "The Brothers Karamazov", "The Idiot", "Demons (Dostoevsky novel)"],
    "Anton Čehov": ["Anton Chekhov", "The Seagull", "Uncle Vanya", "Three Sisters (play)", "The Cherry Orchard"],
    "Nikolaj Gogolj": ["Nikolai Gogol", "Dead Souls", "The Government Inspector", "The Overcoat"],
    "Aleksandar Puškin": ["Alexander Pushkin", "Eugene Onegin", "The Captain's Daughter", "Boris Godunov (play)"],
    "Petar II Petrović Njegoš": ["Petar II Petrović-Njegoš", "The Mountain Wreath", "The Ray of the Microcosm"],
    "Ivo Andrić": ["Ivo Andrić", "The Bridge on the Drina", "Bosnian Chronicle", "The Damned Yard"],
    "Meša Selimović": ["Meša Selimović", "Death and the Dervish", "The Fortress (novel)"],
    "Miloš Crnjanski": ["Miloš Crnjanski", "Migrations (novel)", "A Novel of London"],
    "Danilo Kiš": ["Danilo Kiš", "A Tomb for Boris Davidovich", "The Encyclopedia of the Dead", "Garden, Ashes", "Hourglass (novel)"],
    "Vilijam Šekspir": ["William Shakespeare", "Hamlet", "Macbeth", "Romeo and Juliet", "King Lear"],
    "Čarls Dikens": ["Charles Dickens", "Oliver Twist", "Great Expectations", "A Tale of Two Cities"],
    "Franc Kafka": ["Franz Kafka", "The Trial", "The Metamorphosis", "The Castle (novel)"],
    "Alber Kami": ["Albert Camus", "The Stranger (Camus novel)", "The Plague (novel)"],
    "Ernest Hemingvej": ["Ernest Hemingway", "The Old Man and the Sea", "A Farewell to Arms"],
    "Džordž Orvel": ["George Orwell", "Nineteen Eighty-Four", "Animal Farm"],
}
SR_ONLY = {
    "Petar II Petrović Njegoš": ["Лажни цар Шћепан Мали"],
    "Ivo Andrić": ["Проклета авлија"],
    "Meša Selimović": ["Тврђава (роман)"],
    "Miloš Crnjanski": ["Роман о Лондону"],
}

# Sections that are lists of links or sources, not content.
SKIP_SECTIONS = re.compile(
    r"^(references|external links|see also|notes|further reading|bibliography|sources|citations|footnotes|"
    r"literatura|spoljašnje veze|spoljne veze|reference|napomene|vidi još|vidi takođe|izvori|bibliografija)$",
    re.IGNORECASE,
)


def safe_name(text: str) -> str:
    return re.sub(r'[<>:"/\\|?*]', "_", text).strip()[:120]


def wiki_query(client: httpx.Client, lang: str, **params) -> dict:
    """One API request, politely: a pause before every request, and on 429 (Too Many Requests)
    wait as long as the server's Retry-After says (or back off: 15 s, 30 s, 60 s...)."""
    params |= {"action": "query", "format": "json", "formatversion": "2", "redirects": "1", "maxlag": "5"}
    for attempt in range(6):
        time.sleep(1.5)
        resp = client.get(f"https://{lang}.wikipedia.org/w/api.php", params=params)
        if resp.status_code == 200 and "error" not in resp.json():
            return resp.json()
        wait = int(resp.headers.get("Retry-After", 0) or 0) or 15 * 2 ** attempt
        print(f"    {lang}.wikipedia answered {resp.status_code}, waiting {wait} s", flush=True)
        time.sleep(min(wait, 300))
    resp.raise_for_status()
    return {}


def fetch_article(client: httpx.Client, lang: str, title: str) -> tuple[str, str, str | None] | None:
    """(final title, plain text with == headings ==, Serbian title from the language links)"""
    data = wiki_query(client, lang, titles=title, prop="extracts|langlinks", explaintext="1",
                      exsectionformat="wiki", lllang="sr", lllimit="1")
    page = data.get("query", {}).get("pages", [{}])[0]
    if page.get("missing") or not page.get("extract"):
        return None
    sr_title = (page.get("langlinks") or [{}])[0].get("title")
    return page["title"], page["extract"], sr_title


def to_markdown(title: str, text: str, lang: str, author: str) -> str:
    """Wiki '== Heading ==' -> Markdown headings, dropping reference sections."""
    out, skip = [], False
    for line in text.splitlines():
        m = re.match(r"^(=+)\s*(.*?)\s*=+$", line)
        if m:
            level = len(m.group(1))
            name = m.group(2)
            if level == 2:
                skip = bool(SKIP_SECTIONS.match(name))
            if not skip:
                out.append(f"{'#' * min(level, 6)} {name}")
            continue
        if not skip:
            out.append(line)
    body = re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()
    url = f"https://{lang}.wikipedia.org/wiki/{title.replace(' ', '_')}"
    header = (f"# {title}\n\nAutor / author: {author}. Izvor / source: Wikipedia ({lang}), {url}. "
              f"Licence: CC BY-SA 4.0.\n\n")
    return header + body + "\n"


def save(lang: str, author: str, title: str, text: str) -> int:
    if lang == "sr":
        title, text = to_latin(title), to_latin(text)
    folder = OUT / "library" / lang / safe_name(author)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{safe_name(title)}.md").write_text(to_markdown(title, text, lang, author), encoding="utf-8")
    return len(text)


def fetch_library() -> None:
    stats = {"en": 0, "sr": 0, "chars": 0, "missing": []}
    # Titles already downloaded are remembered, so a stopped run continues where it was.
    done_file = OUT / "library" / ".fetched.json"
    done = set(json.loads(done_file.read_text(encoding="utf-8"))) if done_file.exists() else set()
    with httpx.Client(headers=HEADERS, timeout=30.0, follow_redirects=True) as client:
        for author, titles in WRITERS.items():
            for title in titles:
                if title in done:
                    continue
                found = fetch_article(client, "en", title)
                if not found:
                    stats["missing"].append(f"en:{title}")
                    continue
                en_title, en_text, sr_title = found
                stats["chars"] += save("en", author, en_title, en_text)
                stats["en"] += 1
                if sr_title:
                    sr = fetch_article(client, "sr", sr_title)
                    if sr:
                        stats["chars"] += save("sr", author, sr[0], sr[1])
                        stats["sr"] += 1
                else:
                    stats["missing"].append(f"sr:{en_title}")
                done.add(title)
                done_file.write_text(json.dumps(sorted(done), ensure_ascii=False), encoding="utf-8")
            for sr_title in SR_ONLY.get(author, []):
                sr = fetch_article(client, "sr", sr_title)
                if sr:
                    stats["chars"] += save("sr", author, sr[0], sr[1])
                    stats["sr"] += 1
                else:
                    stats["missing"].append(f"sr:{sr_title}")
            print(f"  {author}: done", flush=True)
    print(f"library: {stats['en']} English + {stats['sr']} Serbian articles, {stats['chars'] / 1e6:.1f} M characters")
    if stats["missing"]:
        print("  not found:", ", ".join(stats["missing"]))


# Open Trivia DB categories and how many questions from each.
QUIZ = {9: ("General Knowledge", 150), 10: ("Books", 80), 23: ("History", 100), 22: ("Geography", 100),
        17: ("Science & Nature", 50), 25: ("Art", 20)}


def fetch_quiz() -> None:
    all_q = []
    with httpx.Client(headers=HEADERS, timeout=30.0) as client:
        token = client.get("https://opentdb.com/api_token.php", params={"command": "request"}).json()["token"]
        for cat, (name, wanted) in QUIZ.items():
            got: list[dict] = []
            while len(got) < wanted:
                time.sleep(5.5)                   # the API allows one request per 5 s
                amount = min(50, wanted - len(got))
                data = client.get("https://opentdb.com/api.php",
                                  params={"amount": amount, "category": cat, "token": token}).json()
                if data["response_code"] != 0 or not data["results"]:
                    break                         # category exhausted for this token
                got += data["results"]
            for q in got:
                all_q.append({
                    "category": name, "difficulty": q["difficulty"],
                    "question": html.unescape(q["question"]), "answer": html.unescape(q["correct_answer"]),
                    "wrong": [html.unescape(w) for w in q["incorrect_answers"]],
                })
            print(f"  {name}: {len(got)} questions", flush=True)

    folder = OUT / "quiz"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "quiz.json").write_text(json.dumps(all_q, ensure_ascii=False, indent=1), encoding="utf-8")
    write_quiz_markdown(all_q)
    print(f"quiz: {len(all_q)} questions in {len({q['category'] for q in all_q})} categories")


def write_quiz_markdown(all_q: list[dict]) -> None:
    """One Markdown file per category, one "## heading" per question, so each Q&A is its own chunk.
    The options are kept: "Which of the following..." questions mean nothing without them."""
    folder = OUT / "quiz"
    for name in {q["category"] for q in all_q}:
        lines = [f"# Quiz: {name}", "",
                 "Source: Open Trivia DB (opentdb.com), licence CC BY-SA 4.0.", ""]
        for q in (x for x in all_q if x["category"] == name):
            options = sorted([q["answer"], *q["wrong"]])
            lines += [f"## {q['question']}", "",
                      f"Options: {'; '.join(options)}.",
                      f"Answer: {q['answer']}. (Category: {name}, difficulty: {q['difficulty']}.)", ""]
        (folder / f"{safe_name(name).replace(' ', '_').replace('&', 'and')}.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["library", "quiz"])
    ap.add_argument("--quiz-markdown", action="store_true", help="only rebuild quiz/*.md from quiz.json (no download)")
    args = ap.parse_args()
    if args.quiz_markdown:
        write_quiz_markdown(json.loads((OUT / "quiz" / "quiz.json").read_text(encoding="utf-8")))
        print("quiz markdown rebuilt")
        return
    if args.only in (None, "library"):
        fetch_library()
    if args.only in (None, "quiz"):
        fetch_quiz()
    sources = OUT / "library" / "SOURCES.md"
    sources.parent.mkdir(parents=True, exist_ok=True)
    sources.write_text(
        "# Sources\n\nlibrary/: Wikipedia (en, sr) articles, CC BY-SA 4.0, https://creativecommons.org/licenses/by-sa/4.0/ "
        "(each file names its article URL). Serbian text converted from Cyrillic to Latin script.\n\n"
        "quiz/: Open Trivia DB (https://opentdb.com), CC BY-SA 4.0.\n", encoding="utf-8")


if __name__ == "__main__":
    main()
