import json, os, time, unicodedata, urllib.error, urllib.request
from datetime import datetime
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

def main():
    token = os.environ["FOOTBALL_KEY"]
    odds_key = os.environ.get("ODDS_KEY")
    out = []
    for code, sport in LEAGUES.items():
        try:
            data = get(f"https://api.football-data.org/v4/competitions/{code}/matches",
                       {"X-Auth-Token": token})
        except urllib.error.HTTPError as e:
            print(f"::warning::{code} failed with HTTP {e.code}")
            time.sleep(7)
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
        if odds_key:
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
    with open("data.json", "w", encoding="utf-8") as f:
        json.dump({"updated": datetime.utcnow().isoformat() + "Z", "matches": out}, f, ensure_ascii=False)

if __name__ == "__main__":
    main()
