import json, os, time, unicodedata, urllib.error, urllib.request
from datetime import datetime, timedelta, timezone
from difflib import SequenceMatcher

LEAGUES = {"PL": "soccer_epl", "PD": "soccer_spain_la_liga", "SA": "soccer_italy_serie_a",
           "BL1": "soccer_germany_bundesliga", "FL1": "soccer_france_ligue_one",
           "PPL": "soccer_portugal_primeira_liga"}

def get(url, headers=None):
    req = urllib.request.Request(url, headers=headers or {})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            print("HTTP", e.code, e.read().decode("utf-8", "replace")[:300] if e.fp else "")
            if e.code not in (400, 429, 500, 502, 503) or attempt == 3:
                raise
            print("waiting 65s then retrying")
            time.sleep(65)

def norm(name):
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    return " ".join(w for w in s.split() if w not in ("fc", "cf", "afc", "sc", "ac", "as", "cd", "ud", "sl", "club"))

def when(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00"))

def sim(a, b):
    return SequenceMatcher(None, norm(a), norm(b)).ratio()

def add_odds(matches, events):
    for e in events:
        near = [m for m in matches if m["score"] is None
                and abs((when(m["utc"]) - when(e["commence_time"])).total_seconds()) <= 3600]
        if not near:
            continue
        m = max(near, key=lambda m: sim(m["hf"], e["home_team"]) + sim(m["af"], e["away_team"]))
        if min(sim(m["hf"], e["home_team"]), sim(m["af"], e["away_team"])) < 0.45:
            continue
        for book in e["bookmakers"]:
            prices = {o["name"]: o["price"] for o in book["markets"][0]["outcomes"]}
            keys = (e["home_team"], "Draw", e["away_team"])
            if all(k in prices for k in keys):
                m["od"] = [prices[k] for k in keys]
                break

GEMINI_MODEL = "gemini-2.5-flash-lite"  # free Google Search grounding
ODDS_HOURS, NEWS_HOURS, NEWS_AHEAD, RETRY_SECONDS = 11, 12, 72, 600

PROMPT = """ابحث في Google عن أخبار مباراة {h} ضد {a} يوم {date} ({league}).
لكل فريق: المصابون، الموقوفون، المشكوك في مشاركتهم، وأخبار مؤثرة (مدرب جديد، تدوير).
القواعد:
- أخبار آخر 7 أيام فقط، بالعربية وباختصار (8 أسطر على الأكثر).
- إذا لم تجد معلومة اكتب "غير معروف" ولا تخمّن.
- لا تقترح رهانا ولا تعط نسبا.
- اختم بسطر واحد: "تنبيه: نعم" إذا كان هناك غياب لاعب أساسي مؤكد بمصدر، وإلا "تنبيه: لا"."""

def age_hours(stamp):
    return (datetime.now(timezone.utc) - when(stamp)).total_seconds() / 3600 if stamp else 1e9

def ask_gemini(key, m):
    text = PROMPT.format(h=m["h"], a=m["a"], date=m["utc"][:10], league=m["lg"])
    body = {"contents": [{"parts": [{"text": text}]}], "tools": [{"google_search": {}}]}
    req = urllib.request.Request(
        f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent",
        data=json.dumps(body).encode(),
        headers={"x-goog-api-key": key, "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        c = json.load(r)["candidates"][0]
    answer = "".join(p.get("text", "") for p in c["content"]["parts"]).strip()
    meta = c.get("groundingMetadata", {})
    sources = [{"t": g["web"].get("title", ""), "u": g["web"]["uri"]}
               for g in meta.get("groundingChunks", []) if "web" in g][:4]
    if not answer or not sources:  # no source means we do not show it
        return None
    return {"text": answer.replace("*", ""), "alert": "تنبيه: نعم" in answer, "src": sources,
            "q": meta.get("webSearchQueries", [])[:3],
            "at": datetime.now(timezone.utc).isoformat()}

def add_news(key, matches, old):
    now = datetime.now(timezone.utc)
    todo = []
    for m in matches:
        prev = old.get(m["id"], {}).get("news")
        if prev:
            m["news"] = prev
        if now < when(m["utc"]) < now + timedelta(hours=NEWS_AHEAD) and (
                not prev or age_hours(prev["at"]) > NEWS_HOURS):
            todo.append(m)
    todo.sort(key=lambda m: m["utc"])
    print("news to fetch:", len(todo))
    for attempt in (1, 2):
        failed, errors = [], 0
        for i, m in enumerate(todo):
            try:
                news = ask_gemini(key, m)
                if news:
                    m["news"] = news
                errors = 0
            except Exception as e:
                detail = e.read().decode("utf-8", "replace")[:300] if getattr(e, "fp", None) else ""
                print("::warning::gemini", m["h"], "-", m["a"], type(e).__name__, getattr(e, "code", ""), detail)
                failed.append(m)
                errors += 1
                if errors == 3:  # stop hammering the API
                    failed += todo[i + 1:]
                    break
            time.sleep(7)
        todo = failed
        if not todo or attempt == 2:
            break
        print(f"gemini errors, retrying {len(todo)} matches in 10 minutes")
        time.sleep(RETRY_SECONDS)

def previous():
    try:
        return get(os.environ["PREV_URL"]) if os.environ.get("PREV_URL") else {}
    except Exception as e:
        print("no previous data", type(e).__name__)
        return {}

def main():
    token = os.environ["FOOTBALL_KEY"]
    odds_key = os.environ.get("ODDS_KEY")
    out = []
    prev = previous()
    old = {m["id"]: m for m in prev.get("matches", [])}
    fresh_odds = age_hours(prev.get("odds_at")) >= ODDS_HOURS
    odds_at = datetime.now(timezone.utc).isoformat() if fresh_odds else prev.get("odds_at")
    for code, sport in LEAGUES.items():
        try:
            data = get(f"https://api.football-data.org/v4/competitions/{code}/matches",
                       {"X-Auth-Token": token})
        except urllib.error.HTTPError as e:
            print(f"::warning::{code} failed with HTTP {e.code}")
            time.sleep(7)
            out += [m for m in old.values() if m["lg"] == code]  # keep the last copy
            continue
        matches = []
        for x in data["matches"]:
            h, a, ft = x["homeTeam"], x["awayTeam"], x["score"]["fullTime"]
            if not h.get("name") or not a.get("name"):
                continue
            matches.append({
                "id": str(x["id"]), "lg": code, "utc": x["utcDate"],
                "h": h.get("shortName") or h["name"], "a": a.get("shortName") or a["name"],
                "hf": h["name"], "af": a["name"], "status": x["status"],
                "score": [ft["home"], ft["away"]] if x["status"] == "FINISHED" else None})
        for m in matches:
            if m["score"] is None and "od" in old.get(m["id"], {}):
                m["od"] = old[m["id"]]["od"]
        if odds_key and fresh_odds:
            try:
                add_odds(matches, get(f"https://api.the-odds-api.com/v4/sports/{sport}/odds"
                                      f"?apiKey={odds_key}&regions=eu&markets=h2h&oddsFormat=decimal"))
            except Exception as e:  # odds are optional, matches still publish
                print("odds failed", code, type(e).__name__)
        for m in matches:
            del m["hf"], m["af"]
        out += matches
        print(code, len(matches))
        time.sleep(7)  # football-data free limit: 10 requests per minute
    if not out:
        raise SystemExit("no matches from any league")
    if os.environ.get("GEMINI_API_KEY"):
        add_news(os.environ["GEMINI_API_KEY"], out, old)
    with open("data.json", "w", encoding="utf-8") as f:
        json.dump({"updated": datetime.now(timezone.utc).isoformat(), "odds_at": odds_at, "matches": out}, f, ensure_ascii=False)

if __name__ == "__main__":
    main()
