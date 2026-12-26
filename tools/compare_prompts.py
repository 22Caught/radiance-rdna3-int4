#!/usr/bin/env python3
"""compare_prompts.py -- the same prompts against a server in different setups. Python 3.8+, no packages.

  1. Start the server in one setup, then:   python3 compare_prompts.py run stock
  2. Restart it in the next, then:          python3 compare_prompts.py run addon8
  3. And again:                             python3 compare_prompts.py run addon4
  4. Compare; the first name is the base:   python3 compare_prompts.py compare stock addon8 addon4

Each run writes NAME.json (every number and answer) and NAME.md (the long answers, to read side by
side). `run NAME --show` prints one example of each prompt without contacting a server.

  5. Text for Radiance's own accuracy measurement, from any plain text files:
         python3 compare_prompts.py corpus corpus.jsonl book.txt code.py ...
"""
import argparse
import json
import os
import random
import re
import statistics
import sys
import time
import urllib.error
import urllib.request

# ------------------------------------------------------------------------------- long documents

PEOPLE = ["Ana Reyes", "Tom Becker", "Priya Nair", "Luis Ortega", "Grace Kim", "Omar Haddad",
          "Nina Petrov", "Sam Whitlock", "Leah Cohen", "Ivan Marsh", "Dora Quinn", "Paul Adeyemi"]
PLACES = ["the north dock", "the cold store", "aisle 12", "the loading bay", "the repair shop",
          "the front office", "the pump room", "the roof walkway", "the archive", "the east gate"]
EVENTS = ["replaced a worn belt", "logged a slow leak", "moved six pallets", "checked the sprinklers",
          "found a loose cable", "reset the door sensor", "counted the spare filters",
          "cleaned the intake grille", "tightened a handrail", "updated the shift board",
          "tested the backup lamp", "returned a borrowed ladder"]
NOTES = ["No follow-up is needed.", "Parts are on order.", "Check again next week.",
         "The night shift was told.", "Photos are in the shared folder.", "It took about an hour.",
         "Nobody was hurt.", "The supplier has been called."]


def log_line(rng):
    return f"{rng.choice(PEOPLE)} {rng.choice(EVENTS)} at {rng.choice(PLACES)}. {rng.choice(NOTES)}"


def document(rng, chars, planted=()):
    """A numbered log of about `chars` characters with the planted lines in order, spread out."""
    lines, size = [], 0
    while size < chars:
        lines.append(log_line(rng))
        size += len(lines[-1]) + 12
    spots = sorted(rng.choices(range(len(lines) + 1), k=len(planted)))
    for shift, (spot, text) in enumerate(zip(spots, planted)):
        lines.insert(spot + shift, text)
    return "\n".join(f"Entry {i + 1}: {t}" for i, t in enumerate(lines))


# --------------------------------------------------------------- prompts with one right answer
# Each returns (document lines to plant, question, right answer).

def q_find(rng):
    ids = rng.sample(range(11, 99), 12)
    codes = rng.sample(range(10000, 99999), 12)
    i = rng.randrange(12)
    return ([f"The access code for locker Q-{a} is {c}." for a, c in zip(ids, codes)],
            f"What is the access code for locker Q-{ids[i]}? Reply with the code only.", codes[i])


def q_two_step(rng):
    names = rng.sample(["Maren Holt", "Felix Draper", "Ines Vogel", "Hugo Sandoval", "Tessa Lund",
                        "Arjun Mehta", "Clara Boone", "Yusuf Demir"], 6)
    teams = rng.sample(["Falcon", "Heron", "Osprey", "Plover", "Kestrel", "Wren"], 6)
    rooms = rng.sample(range(100, 999), 6)
    lines = [f"{n} joined the {t} team." for n, t in zip(names, teams)]
    lines += [f"The {t} team now works in room {r}." for t, r in zip(teams, rooms)]
    rng.shuffle(lines)
    i = rng.randrange(6)
    return lines, f"Which room does {names[i]} work in? Reply with the room number only.", rooms[i]


def q_latest(rng):
    ids = rng.sample(range(20, 90), 4)
    lines, last = [], {}
    for _ in range(3):
        for k in rng.sample(ids, 4):
            last[k] = rng.randrange(100, 999)
            lines.append(f"Shipment K-{k} was moved to shelf {last[k]}.")
    k = rng.choice(ids)
    return lines, (f"Shipments were moved more than once, and later entries replace earlier ones. "
                   f"Which shelf is shipment K-{k} on now? Reply with the shelf number only."), last[k]


def q_missing(rng):
    lines, _, _ = q_find(rng)
    used = {int(re.search(r"Q-(\d+)", s).group(1)) for s in lines}
    k = rng.choice([x for x in range(11, 99) if x not in used])
    return lines, (f"What is the access code for locker Q-{k}? Reply with the code only, or with "
                   f"NOT FOUND if the log does not give it."), "NOT FOUND"


def q_count(rng):
    names = rng.sample(["Birch", "Cedar", "Maple", "Alder"], 4)
    n = [rng.randrange(3, 8) for _ in names]
    lines = [f"The alarm test failed at Station {s}." for s, c in zip(names, n) for _ in range(c)]
    rng.shuffle(lines)
    return lines, (f"How many entries say the alarm test failed at Station {names[0]}? "
                   f"Reply with the number only."), n[0]


def q_sum(rng):
    firms = rng.sample(["Orchard Supply", "Blue Mesa Tools", "Harbor Paper", "Lindgren Glass"], 3)
    lines, total = [], 0
    for f in firms:
        for _ in range(3):
            v = rng.randrange(11, 99) * 10
            total += v if f == firms[0] else 0
            lines.append(f"{f} sent an invoice for {v} dollars.")
    rng.shuffle(lines)
    return lines, (f"Add up the three invoices from {firms[0]}. Reply with the total in dollars "
                   f"as a number only."), total


GRADED = [("find a fact", q_find), ("two-step lookup", q_two_step), ("latest update", q_latest),
          ("missing fact", q_missing), ("count entries", q_count), ("add three numbers", q_sum)]


def graded_prompt(maker, seed, chars):
    rng = random.Random(seed)
    lines, question, answer = maker(rng)
    return (f"Read this site log, then answer the question at the end.\n\n"
            f"{document(rng, chars, lines)}\n\nQuestion: {question}"), str(answer)


def is_right(text, answer):
    if answer == "NOT FOUND":
        return "not found" in text.lower()
    numbers = re.findall(r"\d+", text.replace(",", ""))
    return bool(numbers) and numbers[-1] == answer


# ------------------------------------------------------------------- prompts to read yourself

GREEK = ("Δαρείου καὶ Παρυσάτιδος γίγνονται παῖδες δύο, πρεσβύτερος μὲν Ἀρταξέρξης, νεώτερος δὲ "
         "Κῦρος· ἐπεὶ δὲ ἠσθένει Δαρεῖος καὶ ὑπώπτευε τελευτὴν τοῦ βίου, ἐβούλετο τὼ παῖδε "
         "ἀμφοτέρω παρεῖναι.")

CODE = '''def merge_shifts(shifts):
    """Merge overlapping (start, end) shifts. Shifts that only touch are merged too."""
    merged = []
    for start, end in shifts:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    return merged


def average_length(shifts):
    """Average length of the merged shifts, 0 when there are none."""
    total = 0
    for start, end in merge_shifts(shifts):
        total += end - start
    return total / len(merge_shifts(shifts))
'''


def open_prompts(chars):
    rng = random.Random(77)
    trouble = ["A forklift struck the main gas valve at the east gate. The area was cleared.",
               "The cold store reached 14 degrees overnight and the vaccine stock was not moved.",
               "Two smoke detectors in the archive have had no batteries since spring.",
               "The same smoke detectors in the archive were reported again. Still no batteries."]
    log = document(rng, chars, trouble)
    return [
        ("summary", f"Read this site log.\n\n{log}\n\nName the three most serious problems, most urgent "
                    f"first. For each, give the entry numbers and one sentence on why it matters."),
        ("code review", f"Here is background you can ignore unless it helps.\n\n{document(rng, chars // 2)}\n\n"
                        f"Now review this Python code. It has three bugs. Explain each one briefly, "
                        f"then give a corrected version.\n\n```python\n{CODE}```"),
        ("translation", f"Here is background you can ignore.\n\n{document(rng, chars // 2)}\n\nNow translate "
                        f"this Ancient Greek sentence into English, then into Spanish. Explain in one "
                        f"sentence why the text uses τὼ παῖδε and not τοὺς παῖδας.\n\n{GREEK}"),
    ]


# ------------------------------------------------------------------------------------- server

class TooLong(Exception):
    """The prompt does not fit the server's max-model-len."""


class Server:
    def __init__(self, a):
        self.url, self.key, self.think = a.url.rstrip("/"), a.key, a.think
        self.model = a.model or self.call("/v1/models")["data"][0]["id"]

    def call(self, path, body=None):
        head = {"Content-Type": "application/json"}
        if self.key:
            head["Authorization"] = "Bearer " + self.key
        data = json.dumps(body).encode() if body is not None else None
        try:
            with urllib.request.urlopen(urllib.request.Request(self.url + path, data, head), timeout=3600) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            why = e.read().decode(errors="replace")
            if "context_length_exceeded" in why:
                raise TooLong
            sys.exit(f"The server refused {path}: {e.code} {why[:400]}")
        except (urllib.error.URLError, OSError) as e:
            sys.exit(f"Cannot reach the server at {self.url}: {e}")

    def ask(self, prompt, max_tokens):
        t0 = time.time()
        r = self.call("/v1/chat/completions", {
            "model": self.model, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": 0, "seed": 1,
            "chat_template_kwargs": {"enable_thinking": self.think}})
        wall = time.time() - t0
        msg = r["choices"][0]["message"]
        text = re.sub(r"<think>.*?</think>", "", msg.get("content") or "", flags=re.S).strip()
        t = r.get("timings") or {}
        usage = r.get("usage") or {}
        return {"text": text, "tokens": usage.get("prompt_tokens") or 0, "cached": t.get("cache_n") or 0,
                "ms": t.get("prompt_ms"), "rate": t.get("prompt_per_second"), "wall": wall}


def run(a):
    if a.show:
        for name, maker in GRADED:
            p, ans = graded_prompt(maker, 1, 500)
            print(f"===== {name} (right answer: {ans})\n{p}\n")
        for name, p in open_prompts(500):
            print(f"===== {name}\n{p}\n")
        return
    s = Server(a)
    out = {"name": a.name, "model": s.model, "speed": [], "graded": [], "open": [],
           "setup": [a.doc_tokens, a.variants, a.think]}
    # a first request warms the server up and shows how many characters a token takes
    text = document(random.Random(time.time_ns()), 2000)
    first = s.ask(text + "\n\nReply with OK.", 1)
    if not first["tokens"]:
        sys.exit("The server did not report prompt_tokens, so prompt sizes cannot be set.")
    per = len(text) / first["tokens"]
    if first["rate"] is None:
        print("Note: this server reports no prefill timings; using total time for a 1-token reply instead.")

    print(f"Model {s.model}\n\nSpeed (prefill tokens per second)")
    for size in a.sizes:
        # one unmeasured run of each size first: the first use of a size also pays for setup
        rates, tokens = [], 0
        for rep in range(a.repeats + 1):
            try:
                r = s.ask(document(random.Random(time.time_ns()), size * per) + "\n\nReply with OK.", 1)
            except TooLong:
                print(f"  {size:7,d} tokens  skipped: longer than the server's max-model-len")
                break
            if r["cached"] > 64:
                print(f"  warning: {r['cached']} tokens came from the cache; this run is not a clean measurement")
            if rep:
                rates.append(r["rate"] or r["tokens"] / r["wall"])
                tokens = r["tokens"]
        if not rates:
            continue
        mid = statistics.median(rates)
        out["speed"].append({"size": size, "tokens": tokens, "rates": rates, "median": mid})
        print(f"  {tokens:7,d} tokens  {mid:8,.0f} tok/s   (runs: {', '.join(f'{x:,.0f}' for x in rates)})")

    print("\nQuestions with one right answer")
    chars = a.doc_tokens * per
    for name, maker in GRADED:
        good = 0
        for v in range(a.variants):
            p, ans = graded_prompt(maker, f"{name}-{v}", chars)
            r = s.ask(p, 2000 if a.think else 40)
            ok = is_right(r["text"], ans)
            good += ok
            out["graded"].append({"kind": name, "variant": v, "want": ans, "got": r["text"], "ok": ok})
        print(f"  {name:20s} {good} of {a.variants}")

    print("\nLong answers")
    md = [f"# {a.name}: {s.model}\n"]
    for name, p in open_prompts(chars):
        r = s.ask(p, 4000 if a.think else 700)
        out["open"].append({"kind": name, "got": r["text"]})
        md.append(f"## {name}\n\n{r['text']}\n")
        print(f"  {name}: saved")
    with open(a.name + ".json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    with open(a.name + ".md", "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print(f"\nWrote {a.name}.json and {a.name}.md")


def compare(a):
    runs = []
    for n in a.names:
        with open(n + ".json", encoding="utf-8") as f:
            runs.append(json.load(f))
    base = runs[0]
    for r in runs[1:]:
        if r["setup"] != base["setup"]:
            sys.exit(f"{r['name']} and {base['name']} used different settings, so their answers cannot be compared.")
    wide = max(12, *(len(r["name"]) + 2 for r in runs))
    print("Prefill, median tokens per second\n" + " " * 20 + "".join(f"{r['name']:>{wide + 8}s}" for r in runs))
    for i, row in enumerate(base["speed"]):
        cells = ""
        for r in runs:
            m = next((x["median"] for x in r["speed"] if x["size"] == row["size"]), None)
            cells += f"{m:>{wide},.0f} ({m / row['median']:.2f}x)" if m else " " * (wide + 5) + "-  "
        print(f"  {row['size']:>8,d} tokens   {cells}")
    print("\nRight answers\n" + " " * 24 + "".join(f"{r['name']:>{wide}s}" for r in runs))
    for kind in [k for k, _ in GRADED] + ["all"]:
        cells = ""
        for r in runs:
            g = [x["ok"] for x in r["graded"] if kind in ("all", x["kind"])]
            cells += f"{f'{sum(g)}/{len(g)}':>{wide}s}"
        print(f"  {kind:22s}{cells}")
    for r in runs[1:]:
        same = sum(x["got"] == y["got"] for x, y in zip(base["graded"], r["graded"]))
        print(f"\n{r['name']} against {base['name']}: {same} of {len(base['graded'])} short answers are word for word the same")
        for x, y in zip(base["graded"], r["graded"]):
            if x["ok"] != y["ok"]:
                print(f"  {x['kind']} #{x['variant']}: right answer {x['want']}, {base['name']} said "
                      f"{x['got'][:60]!r}, {r['name']} said {y['got'][:60]!r}")


def corpus(a):
    n = 0
    with open(a.out, "w", encoding="utf-8") as f:
        for path in a.files:
            text = open(path, encoding="utf-8", errors="replace").read()
            pieces = [text[i:i + a.chars] for i in range(0, len(text), a.chars)]
            pieces = [p for p in pieces if len(p) > a.chars // 2] or pieces[:1]
            step = max(1, len(pieces) // a.pieces)          # spread over the whole file
            for p in pieces[::step][:a.pieces]:
                f.write(json.dumps({"prompt": p, "source": os.path.basename(path)}, ensure_ascii=False) + "\n")
                n += 1
    print(f"Wrote {n} pieces to {a.out}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="do", required=True)
    r = sub.add_parser("run", help="send every prompt to the running server")
    r.add_argument("name", help="what to call this setup, e.g. stock")
    r.add_argument("--url", default="http://localhost:8000")
    r.add_argument("--model", help="default: the first the server lists")
    r.add_argument("--key", help="API key, if the server wants one")
    r.add_argument("--sizes", type=lambda s: [int(x) for x in s.split(",")], default=[2000, 8000, 24000],
                   help="speed prompts, in tokens (default 2000,8000,24000)")
    r.add_argument("--repeats", type=int, default=3)
    r.add_argument("--doc-tokens", type=int, default=6000, help="length of the question prompts")
    r.add_argument("--variants", type=int, default=5, help="versions of each question")
    r.add_argument("--think", action="store_true", help="let the model reason before it answers")
    r.add_argument("--show", action="store_true", help="print short examples of the prompts and stop")
    r.set_defaults(go=run)
    c = sub.add_parser("compare", help="compare finished runs; the first is the base")
    c.add_argument("names", nargs="+")
    c.set_defaults(go=compare)
    k = sub.add_parser("corpus", help="cut text files into a corpus for --kld-corpus")
    k.add_argument("out")
    k.add_argument("files", nargs="+")
    k.add_argument("--chars", type=int, default=8000, help="characters a piece")
    k.add_argument("--pieces", type=int, default=20, help="pieces a file")
    k.set_defaults(go=corpus)
    a = p.parse_args()
    try:
        a.go(a)
    except TooLong:
        sys.exit("The question prompts do not fit the server's max-model-len. Raise it, or use a smaller --doc-tokens.")
    except FileNotFoundError as e:
        sys.exit(f"No such file: {e.filename}")


if __name__ == "__main__":
    main()
