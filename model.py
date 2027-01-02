"""قسيمتي — النموذج والتعلم اليومي.

كل الحساب هنا (Python، مكتبة قياسية فقط) باش المتصفح يعرض برك وما يعاودش
يحسب نموذج آخر يختلف. الفكرة: التطبيق يدير قسيمتو الورقية وحدو كل نهار،
يسجل تنبؤاتو قبل الماتش، يتحاسب عليها، ويتعلم من آخر 20 يوم.
"""
import math
from datetime import datetime, timedelta, timezone

MODEL_VERSION = "2.1"
MARKETS = ["1", "X", "2", "1X", "12", "X2", "GG"]
# عتبات البداية برك؛ التعلم اليومي يبدلها. التعادل عتبتو 0.30 (كانت 0.60،
# مستحيلة عملياً) لأن احتمال التعادل يدور عادة بين 0.22 و0.32.
BASE_THRESHOLDS = {"1": 0.55, "X": 0.30, "2": 0.55, "1X": 0.72,
                   "12": 0.72, "X2": 0.72, "GG": 0.58}
EDGE_MIN, EDGE_MAX = 0.02, 0.15      # حافة معقولة ضد السوق
LEARN_DAYS = 20                      # نافذة التعلم
DECAY_HALF_LIFE_DAYS = 7.0           # الأيام القريبة توزن أكثر
APP_STAKE = 100                      # مبلغ افتراضي (دج) لميزانية التطبيق اليومية
APP_BANKROLL_START = 10000
# أرضية الأمان لكل سوق: الاختيار «السيف» لازم يفوتها بعد المعايرة،
# ماشي غير العتبة المتحركة. الدابل شانص طبيعياً أعلى من الفوز/GG.
# التعادل أرضيتو 0.45 ما توصلش عملياً: ما يدخلش قسائم التطبيق،
# احتمالو (~0.30) ماشي «سيف» مهما كانت العتبة المتعلمة.
SAFE_FLOORS = {"1": 0.60, "X": 0.45, "2": 0.60, "1X": 0.78,
               "12": 0.78, "X2": 0.78, "GG": 0.62}
# «آمن بزاف / واضح»: أرضية أعلى + إشارات مستقلة متفقة (شوف extra_safe)
EXTRA_SAFE_FLOORS = {"1": 0.68, "X": 1.01, "2": 0.68, "1X": 0.85,
                     "12": 0.82, "X2": 0.85, "GG": 0.68}
MIN_SLIP_ODDS = 1.15   # أودز أقصر من هذا: مخاطرة بلا عائد يستاهل، يخرج من القسيمة
# درجة Safe فوق الأرضية الصلبة؛ بين الأرضية وهذي = Safe-ish (للقسيمة الثالثة)
SAFE_TIER_FLOORS = {"1": 0.64, "X": 0.45, "2": 0.64, "1X": 0.82,
                    "12": 0.82, "X2": 0.82, "GG": 0.65}
RHO = -0.08                          # تصحيح Dixon-Coles للنتائج القليلة


def when(s):
    return datetime.fromisoformat(str(s).replace("Z", "+00:00"))


def algiers_date(dt):
    """تاريخ Africa/Algiers (UTC+1 ثابت، بلا توقيت صيفي)."""
    return (dt.astimezone(timezone.utc) + timedelta(hours=1)).date().isoformat()


def won(market, score):
    h, a = score
    return {"1": h > a, "X": h == a, "2": h < a, "1X": h >= a,
            "12": h != a, "X2": h <= a, "GG": h > 0 and a > 0}[market]


def _clamp(x, lo, hi):
    return max(lo, min(hi, x))


def _logit(p):
    p = _clamp(p, 0.01, 0.99)
    return math.log(p / (1 - p))


def _sigmoid(x):
    return 1 / (1 + math.exp(-x))


# ---------------------------------------------------------------- النموذج
class Ratings:
    """قوة هجوم/دفاع لكل فريق، تتحدث ماتش بماتش وموزونة بقوة الخصم."""

    def __init__(self):
        self.leagues = {}   # lg -> {home_avg, away_avg, n, teams:{name:[att,def,games]}}

    def _league(self, lg):
        return self.leagues.setdefault(
            lg, {"home_avg": 1.45, "away_avg": 1.15, "n": 0, "teams": {}})

    def _team(self, lg, name):
        return self._league(lg)["teams"].setdefault(name, [1.0, 1.0, 0])

    def expected(self, lg, home, away, rest_h=None, rest_a=None):
        L = self._league(lg)
        ha, hd, _ = self._team(lg, home)
        aa, ad, _ = self._team(lg, away)
        lh = L["home_avg"] * ha * ad
        la = L["away_avg"] * aa * hd
        # أيام الراحة: أقل من 3 أيام = تعب خفيف؛ أكثر من 10 = إيقاع ناقص
        for rest, is_home in ((rest_h, True), (rest_a, False)):
            if rest is None:
                continue
            f = 0.94 if rest < 3 else 0.97 if rest > 10 else 1.0
            if is_home:
                lh *= f
            else:
                la *= f
        return _clamp(lh, 0.15, 4.5), _clamp(la, 0.1, 4.0)

    def update(self, lg, home, away, score):
        """تحديث بعد ماتش واحد: نقارن الواقع بالمتوقع ضد هذا الخصم بالذات."""
        lh, la = self.expected(lg, home, away)
        L = self._league(lg)
        lr = 0.06
        ht, at = self._team(lg, home), self._team(lg, away)
        # هجوم المضيف ودفاع الضيف من أهداف المضيف، والعكس
        ht[0] *= math.exp(lr * (score[0] - lh) / max(lh, 0.5))
        at[1] *= math.exp(lr * (score[0] - lh) / max(lh, 0.5))
        at[0] *= math.exp(lr * (score[1] - la) / max(la, 0.5))
        ht[1] *= math.exp(lr * (score[1] - la) / max(la, 0.5))
        for t in (ht, at):
            t[0] = _clamp(1 + (t[0] - 1) * 0.995, 0.45, 2.2)   # انكماش خفيف
            t[1] = _clamp(1 + (t[1] - 1) * 0.995, 0.45, 2.2)
            t[2] += 1
        n = L["n"]
        L["home_avg"] = (L["home_avg"] * min(n, 200) + score[0]) / (min(n, 200) + 1)
        L["away_avg"] = (L["away_avg"] * min(n, 200) + score[1]) / (min(n, 200) + 1)
        L["n"] = n + 1

    def games(self, lg, home, away):
        return min(self._team(lg, home)[2], self._team(lg, away)[2])


def fit_ratings(matches, before=None):
    """يبني القوى من الماتشات المخلصة قبل لحظة معينة (بلا تسريب من المستقبل)."""
    r = Ratings()
    done = [m for m in matches if m.get("score")
            and (before is None or when(m["utc"]) < before)]
    for m in sorted(done, key=lambda m: m["utc"]):
        r.update(m["lg"], m["h"], m["a"], m["score"])
    return r


def _poisson(lam, k):
    return math.exp(-lam) * lam ** k / math.factorial(k)


def _tau(i, j, lh, la, rho=RHO):
    if i == 0 and j == 0:
        return 1 - lh * la * rho
    if i == 0 and j == 1:
        return 1 + lh * rho
    if i == 1 and j == 0:
        return 1 + la * rho
    if i == 1 and j == 1:
        return 1 - rho
    return 1.0


def probabilities(lh, la):
    """احتمالات الأسواق السبعة من شبكة Poisson + Dixon-Coles."""
    p = {k: 0.0 for k in MARKETS}
    total = 0.0
    for i in range(11):
        for j in range(11):
            q = _poisson(lh, i) * _poisson(la, j) * _tau(i, j, lh, la)
            q = max(q, 0.0)
            total += q
            for k in MARKETS:
                if won(k, (i, j)):
                    p[k] += q
    return {k: v / total for k, v in p.items()}


def _valid_odds(odds, n):
    return bool(odds) and len(odds) == n and all(o and o > 1 for o in odds)


def market_probs(odds, gg_odds=None):
    """احتمالات السوق بعد نحي الهامش: [1,X,2] وGG من [Yes,No] إذا كاين."""
    q = {}
    if _valid_odds(odds, 3):
        inv = [1 / o for o in odds]
        s = sum(inv)
        q = {"1": inv[0] / s, "X": inv[1] / s, "2": inv[2] / s}
        q["1X"] = q["1"] + q["X"]
        q["12"] = q["1"] + q["2"]
        q["X2"] = q["X"] + q["2"]
    if _valid_odds(gg_odds, 2):
        inv = [1 / o for o in gg_odds]
        q["GG"] = inv[0] / sum(inv)
    return q or None


def derived_odds(odds, gg_odds=None):
    """أودز كل سوق: 1/X/2 وGG من المصدر، الدابل محسوب."""
    out = {}
    if _valid_odds(odds, 3):
        out = {"1": odds[0], "X": odds[1], "2": odds[2]}
        for k, a, b in (("1X", "1", "X"), ("12", "1", "2"), ("X2", "X", "2")):
            out[k] = round(1 / (1 / out[a] + 1 / out[b]), 3)
    if _valid_odds(gg_odds, 2):
        out["GG"] = gg_odds[0]
    return out


# ---------------------------------------------------------------- التعلم
def _weight(age_days, simulated=False):
    w = 0.5 ** (max(age_days, 0) / DECAY_HALF_LIFE_DAYS)
    return w * (0.5 if simulated else 1.0)


def _group_stats(records, key_fn, now):
    groups = {}
    for r in records:
        g = groups.setdefault(key_fn(r), {"n": 0.0, "pred": 0.0, "hits": 0.0,
                                          "be": 0.0, "be_n": 0.0, "raw_n": 0})
        age = (now - when(r["kickoff"])).total_seconds() / 86400
        w = _weight(age, r.get("simulated")) * quality_weight(r)
        g["n"] += w
        g["raw_n"] += 1
        g["pred"] += w * r["p"]
        g["hits"] += w * (1 if r["hit"] else 0)
        if r.get("odds"):
            g["be"] += w / r["odds"]
            g["be_n"] += w
    return groups


def learn(records, now):
    """يعاير من آخر 20 يوم: تصحيح لكل سوق ولكل دوري، عتبات متحركة، إيقاف.

    records: تنبؤات مسواة فيها market/lg/p (المعاير وقتها)/hit/kickoff/odds.
    الانكماش: عينة صغيرة = تصحيح صغير، ما كانش قفزات من الضجيج.
    """
    recent = [r for r in records
              if r.get("hit") is not None
              and 0 <= (now - when(r["kickoff"])).days <= LEARN_DAYS + 1]
    by_market = _group_stats(recent, lambda r: r["market"], now)
    by_league = _group_stats(recent, lambda r: r["lg"], now)
    by_both = _group_stats(recent, lambda r: (r["lg"], r["market"]), now)

    def delta(g):
        if not g or g["n"] < 3:
            return 0.0
        pred = g["pred"] / g["n"]
        # انكماش نحو التوقع نفسه بقوة 15 ماتش افتراضي
        actual = (g["hits"] + 15 * pred) / (g["n"] + 15)
        scale = g["n"] / (g["n"] + 20)
        return _clamp((_logit(actual) - _logit(pred)) * scale, -0.35, 0.35)

    markets, suspended, suspended_lg = {}, [], []
    for k in MARKETS:
        g = by_market.get(k)
        d = delta(g)
        threshold = BASE_THRESHOLDS[k]
        stats = {"n": 0, "pred": None, "actual": None, "delta": round(d, 3)}
        if g and g["n"] >= 3:
            pred, actual = g["pred"] / g["n"], g["hits"] / g["n"]
            stats.update(n=g["raw_n"], pred=round(pred, 3),
                         actual=round(actual, 3))
            # توقعنا أكثر من الواقع؟ نطلعو العتبة، والعكس نهبطوها شوية
            threshold += _clamp((pred - actual) * 0.5, -0.03, 0.08)
            breakeven = (g["be"] / g["be_n"]) if g["be_n"] >= 5 else threshold - 0.12
            if g["n"] >= 15 and actual < breakeven and actual < pred - 0.10:
                suspended.append(k)
        markets[k] = {**stats, "threshold": round(_clamp(threshold, 0.2, 0.9), 3),
                      "suspended": k in suspended}
    leagues = {}
    for lg, g in by_league.items():
        leagues[lg] = {"n": g["raw_n"], "delta": round(delta(g), 3),
                       "pred": round(g["pred"] / g["n"], 3) if g["n"] else None,
                       "actual": round(g["hits"] / g["n"], 3) if g["n"] else None}
    for (lg, k), g in by_both.items():
        if g["n"] >= 12:
            pred, actual = g["pred"] / g["n"], g["hits"] / g["n"]
            breakeven = (g["be"] / g["be_n"]) if g["be_n"] >= 5 else BASE_THRESHOLDS[k] - 0.12
            if actual < breakeven and actual < pred - 0.12:
                suspended_lg.append(f"{lg}:{k}")
    # تعلم من الصواب والغلط معاً: ثقة كل إشارة، وانحياز كل فريق
    signals = {}
    for name in SIGNAL_NAMES:
        present = [r for r in recent if (r.get("signals") or {}).get(name)]
        g = _group_stats(present, lambda r: name, now).get(name)
        if g and g["n"] >= 3:
            signals[name] = {"n": g["raw_n"],
                             "pred": round(g["pred"] / g["n"], 3),
                             "actual": round(g["hits"] / g["n"], 3),
                             "delta": round(delta(g), 3)}
    teams = {}
    backed = [r for r in recent if backed_team(r["market"], r.get("h"), r.get("a"))]
    for team, g in _group_stats(
            backed, lambda r: backed_team(r["market"], r.get("h"), r.get("a")),
            now).items():
        if g["n"] >= 4:
            teams[team] = {"n": g["raw_n"],
                           "pred": round(g["pred"] / g["n"], 3),
                           "actual": round(g["hits"] / g["n"], 3),
                           "delta": round(delta(g), 3)}
    xs = [r for r in recent if r.get("extra_safe")]
    xs_g = _group_stats(xs, lambda r: "extra_safe", now).get("extra_safe")
    extra_safe = ({"n": xs_g["raw_n"],
                   "pred": round(xs_g["pred"] / xs_g["n"], 3),
                   "actual": round(xs_g["hits"] / xs_g["n"], 3),
                   "misses": sum(1 for r in xs if not r["hit"])}
                  if xs_g and xs_g["n"] else {"n": 0, "pred": None,
                                               "actual": None, "misses": 0})
    tiers = {}
    for tier in ("extra", "safe", "safeish"):
        rows = [r for r in recent
                if r.get("safety_tier") == tier
                or (tier == "extra" and r.get("extra_safe")
                    and not r.get("safety_tier"))]
        g = _group_stats(rows, lambda r: tier, now).get(tier)
        tiers[tier] = ({"n": g["raw_n"],
                        "pred": round(g["pred"] / g["n"], 3),
                        "actual": round(g["hits"] / g["n"], 3)}
                       if g and g["n"] else {"n": 0, "pred": None,
                                              "actual": None})
    return {"markets": markets, "leagues": leagues, "signals": signals,
            "teams": teams, "extra_safe": extra_safe, "tiers": tiers,
            "suspended": suspended, "suspended_league_markets": suspended_lg,
            "window_days": LEARN_DAYS, "records": len(recent)}


def backed_team(market, h, a):
    return h if market in ("1", "1X") else a if market in ("2", "X2") else None


def calibrate(p_raw, market, lg, learning, team=None):
    d = learning["markets"].get(market, {}).get("delta", 0.0)
    d += 0.5 * learning["leagues"].get(lg, {}).get("delta", 0.0)
    if team:
        d += 0.5 * learning.get("teams", {}).get(team, {}).get("delta", 0.0)
    return _clamp(_sigmoid(_logit(p_raw) + d), 0.01, 0.99)


def grade(p_cal, market, lg, learning, edge=None, news_alert=False, few=False):
    info = learning["markets"].get(market, {})
    threshold = info.get("threshold", BASE_THRESHOLDS[market])
    if few:
        return "bad"
    g = "ok" if p_cal >= threshold else "warn" if p_cal >= threshold - 0.07 else "bad"
    if g == "ok" and (info.get("suspended")
                      or f"{lg}:{market}" in learning.get("suspended_league_markets", [])):
        g = "warn"
    if g == "ok" and news_alert:
        g = "warn"
    if g == "ok" and edge is not None and not (EDGE_MIN <= edge <= EDGE_MAX):
        g = "warn"      # حافة صغيرة ما تستاهلش، وكبيرة بزاف مشبوهة
    return g


def edge_band_ok(edge):
    return edge is not None and EDGE_MIN <= edge <= EDGE_MAX


# ------------------------------------------------------- سجل التنبؤات
def record_predictions(log, candidates, now):
    """يسجل تنبؤات قبل الماتش. المسجل ما يتبدلش أبداً (غير التسوية والأودز
    الختامي في حقول وحدها). candidates: قواميس جاهزة للتسجيل."""
    keys = {(r["match_id"], r["market"]) for r in log}
    added = 0
    for c in candidates:
        if (c["match_id"], c["market"]) in keys or when(c["kickoff"]) <= now:
            continue
        log.append({**c, "model": MODEL_VERSION,
                    "recorded_at": now.isoformat(), "hit": None,
                    "result": None, "closing_odds": None})
        keys.add((c["match_id"], c["market"]))
        added += 1
    return added


def settle_predictions(log, matches):
    by_id = {m["id"]: m for m in matches}
    settled = 0
    for r in log:
        m = by_id.get(r["match_id"])
        if not m:
            continue
        if r["hit"] is None and m.get("score"):
            r["result"] = m["score"]
            r["hit"] = won(r["market"], m["score"])
            r["review"] = make_review(r)
            settled += 1
        # حركة الأودز: آخر أودز قبل الماتش يتسجل وحدو، ما يمسش الأصلي
        od = derived_odds(m.get("od"), m.get("od_gg")).get(r["market"])
        if od and not m.get("score"):
            r["closing_odds"] = od
    return settled


def prune_log(log, now, keep_days=120):
    cutoff = now - timedelta(days=keep_days)
    return [r for r in log
            if r.get("hit") is None or when(r["kickoff"]) >= cutoff]


# ------------------------------------------------------- قسيمة التطبيق
def trap_reasons(c):
    """فخ «المفضل الواضح»: حاجات تهبط الاختيار من آمن بزاف ولا تخرجو."""
    sig = c.get("signals") or {}
    out = []
    if sig.get("news_alert") or "news_alert" in (c.get("reasons") or []):
        out.append("كاين تنبيه غيابات")
    edge = c.get("edge")
    if edge is not None and edge < -0.02:
        out.append("الأودز أقصر بزاف من الاحتمال، السوق ما يوافقش")
    if edge is not None and edge > EDGE_MAX:
        out.append("الحافة كبيرة بزاف، السوق يقدر يكون عارف حاجة")
    backed_home = c["market"] in ("1", "1X")
    backed_away = c["market"] in ("2", "X2")
    cong = sig.get("cong_h") if backed_home else sig.get("cong_a") if backed_away else None
    if cong is not None and cong >= 4:
        out.append("ازدحام مباريات وخطر تدوير التشكيلة")
    rest_own = sig.get("rest_h") if backed_home else sig.get("rest_a") if backed_away else None
    rest_opp = sig.get("rest_a") if backed_home else sig.get("rest_h") if backed_away else None
    if rest_own is not None and rest_opp is not None and rest_opp - rest_own >= 2:
        out.append("الخصم مرتاح أكثر")
    venue_diff = sig.get("venue_diff")
    if venue_diff is not None and ((backed_home and venue_diff < -0.8)
                                   or (backed_away and venue_diff > 0.8)):
        out.append("أرقام الدار/برا ضدنا بقوة")
    return out


def is_safe(c):
    """بار الأمان: درجة ok + أرضية السوق + حافة معقولة + أودز يستاهل +
    ما كانش تنبيه غيابات. ما نعمروش قسيمة باختيارات ماشي آمنة."""
    if c.get("grade") != "ok":
        return False
    if c["p_cal"] < SAFE_FLOORS[c["market"]]:
        return False
    if c["p_cal"] < c.get("threshold", 0):
        return False
    edge = c.get("edge")
    if edge is not None and not edge_band_ok(edge):
        return False
    odds = c.get("odds")
    if odds is not None and odds < MIN_SLIP_ODDS:
        return False
    sig = c.get("signals") or {}
    if sig.get("news_alert") or "news_alert" in (c.get("reasons") or []):
        return False
    if "few_matches" in (c.get("reasons") or []) or "suspended" in (c.get("reasons") or []):
        return False
    return True


def _alignment(c):
    """إشارات مستقلة متفقة مع الاختيار + أسبابها بالعربية."""
    sig = c.get("signals") or {}
    market, reasons = c["market"], []
    if edge_band_ok(c.get("edge")):
        reasons.append("السوق موافق (حافة معقولة)")
    if sig.get("form_strong"):
        reasons.append("الفورمة في آخر 5 في جهتنا")
    if sig.get("venue_strong"):
        reasons.append("أرقام الدار/برا في جهتنا")
    gap = c.get("ratings_gap")          # فرق الأهداف المتوقعة (مضيف - ضيف)
    if gap is not None:
        if market in ("1", "1X") and gap >= 0.7:
            reasons.append("فرق القوة واضح في جهتنا")
        elif market in ("2", "X2") and gap <= -0.7:
            reasons.append("فرق القوة واضح في جهتنا")
        elif market == "GG" and (c.get("xg_min") or 0) >= 1.15:
            reasons.append("الفريقين يسجلو عادة (أهداف متوقعة عالية للزوج)")
        elif market == "12" and abs(gap) >= 0.7:
            reasons.append("فرق القوة واضح، التعادل ضعيف")
    if market == "GG":
        bh, ba = sig.get("btts_h"), sig.get("btts_a")
        if bh is not None and ba is not None and bh >= 0.6 and ba >= 0.6:
            reasons.append("الفريقين سجلو واستقبلو في أغلب آخر ماتشاتهم")
    if sig.get("table_strong"):
        reasons.append("الترتيب في جهتنا")
    if sig.get("rest_adv"):
        reasons.append("الراحة في جهتنا")
    if sig.get("h2h_strong"):
        reasons.append("المواجهات المباشرة في جهتنا")
    return reasons


def is_extra_safe(c):
    """«آمن بزاف / واضح»: احتمال عالي + 3 إشارات مستقلة متفقة على الأقل
    + ما كان حتى فخ. رقم واحد قوي وحدو ما يكفيش."""
    if not is_safe(c) or c["p_cal"] < EXTRA_SAFE_FLOORS[c["market"]]:
        return False
    if trap_reasons(c):
        return False
    return len(_alignment(c)) >= 3


def safety_score(c, learning=None):
    """ترتيب الأمان: الاحتمال المعاير أولاً، وبونيس صغير للحافة وثقة
    الإشارات المتعلمة والاتفاق، وعقوبة للفخاخ."""
    score = c["p_cal"] + 0.15 * _clamp(c.get("edge") or 0, 0, EDGE_MAX)
    score += 0.01 * min(len(_alignment(c)), 5)
    if learning:
        sig = c.get("signals") or {}
        trust = sum(learning.get("signals", {}).get(name, {}).get("delta", 0)
                    for name in SIGNAL_NAMES if sig.get(name))
        score += 0.2 * _clamp(trust, -0.15, 0.15)
    score -= 0.03 * len(trap_reasons(c))
    return round(score, 4)


def annotate_candidates(candidates, learning=None):
    """يزيد safety/extra_safe/obvious_reasons/trap_reasons لكل مرشح."""
    for c in candidates:
        c["safe"] = is_safe(c)
        c["extra_safe"] = is_extra_safe(c)
        c["safety_tier"] = ("extra" if c["extra_safe"] else
                            "safe" if c["safe"]
                            and c["p_cal"] >= SAFE_TIER_FLOORS[c["market"]]
                            and not trap_reasons(c) else
                            "safeish" if c["safe"] else "risky")
        c["obvious_reasons"] = _alignment(c) if c["extra_safe"] else []
        c["trap_reasons"] = trap_reasons(c)
        c["safety"] = safety_score(c, learning)
    return candidates


def _market_utility(c):
    """اختيار السوق الأذكى لنفس الماتش: الأمان أولاً، بصح أودز يستاهل
    يرجح كفة الفوز/GG على دابل شانص قصير بزاف."""
    odds = c.get("odds")
    bonus = 0.06 * _clamp(((odds or 1.45) - MIN_SLIP_ODDS) / 0.85, 0, 1)
    return (1 if c.get("extra_safe") else 0) + c["safety"] + bonus


def safe_picks(candidates, learning=None):
    """أحسن اختيار آمن من كل ماتش، مرتب: آمن بزاف أولاً ثم الأمان."""
    annotate_candidates(candidates, learning)
    best = {}
    for c in candidates:
        if not c["safe"]:
            continue
        cur = best.get(c["match_id"])
        if cur is None or _market_utility(c) > _market_utility(cur):
            best[c["match_id"]] = c
    return sorted(best.values(),
                  key=lambda c: (c["extra_safe"], c["safety"]), reverse=True)


SLIP_NAMES = {"extra": "قسيمة Extra Safe", "safe": "قسيمة Safe",
              "third": "القسيمة الثالثة", "main": "القسيمة الأولى",
              "second": "القسيمة الثانية", "core": "قسيمة الأمان"}
TIER_NAMES = {"extra": "آمن بزاف", "safe": "آمن", "safeish": "أقل أماناً",
              "risky": "مخاطر"}
# سقوف الدرجات: الأولى حتى 7، الثانية حتى 8، الثالثة حتى 5، والمجموع ≤15
TIER_CAPS = (7, 8, 5)
MAX_DAY_PICKS = 15


def _product(values):
    out = 1.0
    for v in values:
        out *= v
    return out


def choose_app_slips(candidates, learning=None, matches_today=None):
    """سلم الأمان: الأولى Extra Safe برك، الثانية Safe، والثالثة اختيارية
    من اللي بقى فوق الأرضية الصلبة. تحت الأرضية = مخاطر، ما يدخل حتى
    قسيمة مهما كبر النهار. الأحجام تتبع عرض النهار، ما نعمروش بالضعيف."""
    ranked = safe_picks(candidates, learning)
    q = len(ranked)
    extra = [c for c in ranked if c["safety_tier"] == "extra"]
    safe = [c for c in ranked if c["safety_tier"] == "safe"]
    safeish = [c for c in ranked if c["safety_tier"] == "safeish"]
    counts = {"extra": len(extra), "safe": len(safe),
              "safeish": len(safeish)}
    if q < 2:
        why = (f"اليوم غير {q} اختيار فوق أرضية الأمان"
               + (f" من {matches_today} ماتش" if matches_today else "")
               + "، ما نلعبش — ما نهبطوش الأرضية.")
        return {"safe_count": q, "extra_safe_count": len(extra),
                "tier_counts": counts, "slips": [], "why": why}
    pools = []
    first = extra[:TIER_CAPS[0]]
    if first:
        pools.append(("extra", first))
    rest = extra[TIER_CAPS[0]:] + safe
    second = rest[:min(TIER_CAPS[1], MAX_DAY_PICKS - len(first))]
    if second:
        pools.append(("safe", second))
    used = {c["match_id"] for _, pool in pools for c in pool}
    leftover = [c for c in ranked if c["match_id"] not in used]
    total = sum(len(pool) for _, pool in pools)
    # الثالثة غير إذا بقاو 3+ فوق الأرضية بعد ما تعمرت الأولى والثانية
    if len(leftover) >= 3 and total < MAX_DAY_PICKS:
        pools.append(("third", leftover[:min(TIER_CAPS[2],
                                              MAX_DAY_PICKS - total)]))
    elif not pools:
        # نهار فيه غير Safe-ish: قسيمة وحدة صغيرة مسماة بصراحة
        pools.append(("third", safeish[:TIER_CAPS[2]]))
    splits = {1: [APP_STAKE], 2: [60, APP_STAKE - 60],
              3: [50, 35, APP_STAKE - 85]}[len(pools)]
    slips = []
    for (kind, pool), budget in zip(pools, splits):
        picks = allocate_stakes([dict(p) for p in pool], budget)
        slips.append({
            "kind": kind, "name": SLIP_NAMES[kind], "stake": budget,
            "status": "wait", "payout": None, "pnl": None,
            "combined_odds": round(_product(
                p.get("odds") or 1 / max(p["p_cal"], 0.05) for p in picks), 2),
            "combined_p": round(_product(p["p_cal"] for p in picks), 4),
            "picks": picks})
    size_txt = "+".join(str(len(pool)) for _, pool in pools)
    why = (f"اليوم {len(extra)} آمن بزاف، {len(safe)} آمن، "
           f"{len(safeish)} أقل أماناً بصح فوق الأرضية"
           + (f" من {matches_today} ماتش" if matches_today else "")
           + f"، درنا {size_txt}. تحت الأرضية ما يدخل حتى اختيار.")
    return {"safe_count": q, "extra_safe_count": len(extra),
            "tier_counts": counts, "slips": slips, "why": why}


def choose_app_slip(candidates, learning=None):
    """توافق قديم: اختيارات القسيمة الأولى برك."""
    result = choose_app_slips(candidates, learning)
    return result["slips"][0]["picks"] if result["slips"] else []


def _settle_one_slip(slip, by_id):
    """يسوي قسيمة وحدة (جديدة ولا قديمة بنفس الشكل)."""
    if not slip.get("picks"):
        slip["status"] = "noplay"
        slip["payout"] = 0
        slip["pnl"] = 0
        return
    results = []
    for pick in slip["picks"]:
        m = by_id.get(pick["match_id"])
        if m and m.get("score"):
            pick["result"] = m["score"]
            pick["hit"] = won(pick["market"], m["score"])
        results.append(pick.get("hit"))
    for pick in slip["picks"]:
        if pick.get("hit") is not None and not pick.get("review"):
            pick["review"] = make_review(pick)
    if all(r is not None for r in results):
        slip["status"] = "won" if all(results) else "lost"
        if all(p.get("stake") for p in slip["picks"]):
            slip["payout"] = round(sum(
                p["stake"] * (p.get("odds") or 1 / max(p["p_cal"], 0.05))
                for p in slip["picks"] if p["hit"]))
        elif slip["status"] == "won":
            mult = _product(p.get("odds") or 1 / max(p["p_cal"], 0.05)
                            for p in slip["picks"])
            slip["payout"] = round(slip["stake"] * mult)
        else:
            slip["payout"] = 0
        slip["pnl"] = slip["payout"] - slip["stake"]
    else:
        slip["status"] = "wait"
        slip["payout"] = None
        slip["pnl"] = None


def settle_app_slips(slips, matches):
    """يسوي أيام التطبيق ويحسب الرصيد الافتراضي. يفهم الشكل القديم
    (قسيمة وحدة في النهار) والجديد (زوج قسائم) معاً، والرصيد يتحرك
    مرة في النهار كي تتسوى قسائم ذاك النهار كامل."""
    by_id = {m["id"]: m for m in matches}
    bankroll = APP_BANKROLL_START
    curve = []
    for day in sorted(slips, key=lambda s: s["date"]):
        subs = day.get("slips")
        if subs:
            for sub in subs:
                _settle_one_slip(sub, by_id)
            # مزامنة النسخة المسطحة القديمة (picks) مع القسائم الفرعية
            settled = {(p["match_id"], p["market"]): p
                       for sub in subs for p in sub["picks"]}
            for pick in day.get("picks") or []:
                src = settled.get((pick["match_id"], pick["market"]))
                if src:
                    for key in ("hit", "result", "review"):
                        if src.get(key) is not None:
                            pick[key] = src[key]
            if all(sub.get("pnl") is not None for sub in subs):
                day["payout"] = sum(sub["payout"] for sub in subs)
                day["pnl"] = sum(sub["pnl"] for sub in subs)
                day["status"] = ("won" if all(s["status"] == "won" for s in subs)
                                 else "lost" if any(s["status"] == "lost"
                                                    for s in subs)
                                 else subs[0]["status"])
            else:
                day["payout"] = None
                day["pnl"] = None
                day["status"] = "wait"
        else:
            _settle_one_slip(day, by_id)   # شكل قديم: قسيمة وحدة
        if day.get("pnl") is not None:
            bankroll += day["pnl"]
            curve.append({"date": day["date"], "bankroll": bankroll,
                          "pnl": day["pnl"]})
    return bankroll, curve


def slip_style_stats(slips):
    """أي أسلوب يخدم خير: القسيمة الأولى/الثانية/نواة الأمان، والأحجام.
    القسائم القديمة تتسجل كأسلوب «قديمة» باش ما تختلطش."""
    groups = {}
    for day in slips:
        subs = day.get("slips") or ([{"kind": "old", "picks": day.get("picks") or [],
                                      "stake": day.get("stake", APP_STAKE),
                                      "pnl": day.get("pnl"),
                                      "status": day.get("status")}]
                                     if day.get("picks") else [])
        for sub in subs:
            if sub.get("pnl") is None or not sub.get("picks"):
                continue
            size = len(sub["picks"])
            bucket = "≤4" if size <= 4 else "5-7" if size <= 7 else "8"
            for key in (sub.get("kind", "old"), f"size:{bucket}"):
                g = groups.setdefault(key, {"n": 0, "won": 0, "stake": 0,
                                            "pnl": 0})
                g["n"] += 1
                g["won"] += 1 if sub.get("status") == "won" else 0
                g["stake"] += sub.get("stake") or 0
                g["pnl"] += sub["pnl"]
    for g in groups.values():
        g["roi"] = round(g["pnl"] / g["stake"], 3) if g["stake"] else None
    return groups


# ------------------------------------------------- محاكاة آخر 20 يوم
def walk_forward(matches, now, days=LEARN_DAYS):
    """محاكاة صادقة يوم بيوم: نتنبأ بمعلومات قبل ذاك النهار برك، نسوي،
    نتعلم، ونكمل. ما كانش أودز تاريخية، فالنتيجة: نسبة الإصابة، Brier
    ضد أساس ساذج (معدلات الدوري)، والمعايرة. بلا ROI مخترع."""
    finished = [m for m in matches if m.get("score")]
    sim_records, picks_total, picks_hit = [], 0, 0
    brier_model = brier_base = brier_n = 0.0
    per_day = []
    for offset in range(days, 0, -1):
        day_start = (now - timedelta(days=offset)).replace(
            hour=0, minute=0, second=0, microsecond=0)
        day_end = day_start + timedelta(days=1)
        todays = [m for m in finished if day_start <= when(m["utc"]) < day_end]
        if not todays:
            continue
        ratings = fit_ratings(finished, before=day_start)
        learning = learn(sim_records, day_start)
        day_picks = day_hits = 0
        for m in todays:
            lh, la = ratings.expected(m["lg"], m["h"], m["a"])
            lh_m, la_m, signals, _ = context(finished, m, ratings, None, None)
            raw = probabilities(lh * lh_m, la * la_m)
            # أساس ساذج: معدلات 1/X/2 في الدوري قبل ذاك النهار
            past = [x for x in finished if x["lg"] == m["lg"]
                    and when(x["utc"]) < day_start]
            if past:
                base = {k: sum(won(k, x["score"]) for x in past) / len(past)
                        for k in ("1", "X", "2")}
            else:
                base = {"1": 0.45, "X": 0.27, "2": 0.28}
            for k in ("1", "X", "2"):
                y = 1 if won(k, m["score"]) else 0
                brier_model += (raw[k] - y) ** 2
                brier_base += (base[k] - y) ** 2
            brier_n += 1
            if ratings.games(m["lg"], m["h"], m["a"]) < 3:
                continue
            best = None
            for k in MARKETS:
                p_cal = calibrate(raw[k], k, m["lg"], learning,
                                  backed_team(k, m["h"], m["a"]))
                g = grade(p_cal, k, m["lg"], learning)
                score = p_cal - learning["markets"][k]["threshold"]
                if g == "ok" and (best is None or score > best[0]):
                    best = (score, k, p_cal)
            if best:
                _, k, p_cal = best
                hit = won(k, m["score"])
                sim_records.append({
                    "match_id": m["id"], "market": k, "lg": m["lg"],
                    "h": m["h"], "a": m["a"],
                    "p": round(p_cal, 4), "hit": hit, "kickoff": m["utc"],
                    "odds": None, "edge": None, "simulated": True,
                    "signals": signals_for_market(signals, k)})
                picks_total += 1
                picks_hit += 1 if hit else 0
                day_picks += 1
                day_hits += 1 if hit else 0
        per_day.append({"date": algiers_date(day_start),
                        "picks": day_picks, "hits": day_hits})
    avg_p = (sum(r["p"] for r in sim_records) / len(sim_records)
             if sim_records else None)
    return {
        "days": days, "picks": picks_total, "hits": picks_hit,
        "hit_rate": round(picks_hit / picks_total, 3) if picks_total else None,
        "avg_predicted": round(avg_p, 3) if avg_p is not None else None,
        "brier_model": round(brier_model / brier_n, 4) if brier_n else None,
        "brier_baseline": round(brier_base / brier_n, 4) if brier_n else None,
        "matches_scored": int(brier_n), "per_day": per_day,
        "records": sim_records,
        "note": "بلا أودز تاريخية: ما كانش ROI ولا CLV في المحاكاة",
    }


def learning_sentences(learning, simulation, style_stats=None):
    """جمل «واش تعلم اليوم» بأرقام حقيقية من حالة التعلم."""
    out = []
    names = {"1": "فوز المضيف", "X": "التعادل", "2": "فوز الضيف",
             "1X": "دابل شانص 1X", "12": "1 أو 2", "X2": "دابل شانص X2",
             "GG": "تسجيل كلا الفريقين"}
    for k in MARKETS:
        s = learning["markets"][k]
        if s["n"] >= 10 and s["pred"] is not None:
            out.append(
                f"{names[k]}: في آخر {LEARN_DAYS} يوم توقعت "
                f"{round(s['pred']*100)}% وصابت {round(s['actual']*100)}% "
                f"من {s['n']} اختيار، العتبة ولات {round(s['threshold']*100)}%"
                + (" وتوقف مؤقتاً" if s["suspended"] else "") + ".")
    for item in learning.get("suspended_league_markets", []):
        lg, k = item.split(":")
        out.append(f"أوقفت {names[k]} في دوري {lg} مؤقتاً: يخسر أكثر من اللازم.")
    if simulation and simulation.get("picks"):
        out.append(
            f"محاكاة آخر {simulation['days']} يوم (يوم بيوم، بلا غش): "
            f"صابت {simulation['hits']} من {simulation['picks']} اختيار، "
            f"وBrier تاعي {simulation['brier_model']} ضد "
            f"{simulation['brier_baseline']} للأساس الساذج.")
    sig_names = {"edge_ok": "الحافة المعقولة ضد السوق",
                 "form_strong": "الفورمة القوية", "venue_strong": "قوة الدار/برا",
                 "rest_adv": "أفضلية الراحة", "table_strong": "أفضلية الترتيب",
                 "h2h_strong": "المواجهات المباشرة",
                 "news_alert": "تنبيه الغيابات"}
    for name, s in sorted(learning.get("signals", {}).items(),
                          key=lambda kv: -kv[1]["n"]):
        if s["n"] >= 8 and s["actual"] >= s["pred"]:
            out.append(f"واش صاب: إشارة «{sig_names.get(name, name)}» صابت "
                       f"{round(s['actual']*100)}% مقابل توقع "
                       f"{round(s['pred']*100)}% من {s['n']} اختيار، "
                       f"زدت ثقتي فيها شوية.")
            break
    biased = [(t, s) for t, s in learning.get("teams", {}).items()
              if s["n"] >= 6 and abs(s["actual"] - s["pred"]) >= 0.15]
    if biased:
        t, s = max(biased, key=lambda kv: abs(kv[1]["actual"] - kv[1]["pred"]))
        direction = "نقلل من قيمتو" if s["actual"] > s["pred"] else "نبالغ في قيمتو"
        out.append(f"فريق {t}: كنت {direction} — توقعت {round(s['pred']*100)}% "
                   f"وصاب {round(s['actual']*100)}% من {s['n']}، عدلت تقديري ليه.")
    xs = learning.get("extra_safe") or {}
    if xs.get("n", 0) >= 5 and xs.get("pred") is not None:
        out.append(
            f"الآمن بزاف (الواضح): توقعت {round(xs['pred']*100)}% وصاب "
            f"{round(xs['actual']*100)}% من {xs['n']} اختيار"
            + (f"، وغلط {xs['misses']} — هذوك الغلطات يعلمو أكثر."
               if xs.get("misses") else "، بلا غلطة لحد ذروك."))
    tiers = learning.get("tiers") or {}
    tier_names = {"extra": "آمن بزاف", "safe": "آمن",
                  "safeish": "أقل أماناً"}
    ready_tiers = [(k, v) for k, v in tiers.items()
                   if v.get("n", 0) >= 5 and v.get("pred") is not None]
    if len(ready_tiers) >= 2:
        out.append("درجات الأمان: " + "؛ ".join(
            f"{tier_names[k]} صاب {round(v['actual']*100)}% مقابل توقع "
            f"{round(v['pred']*100)}% من {v['n']}"
            for k, v in ready_tiers) + ".")
    if style_stats:
        names = {"extra": "قسيمة Extra Safe", "safe": "قسيمة Safe",
                 "third": "القسيمة الثالثة",
                 "main": "القسيمة الأولى", "second": "القسيمة الثانية",
                 "core": "قسيمة الأمان", "size:≤4": "القسائم الصغيرة (≤4)",
                 "size:5-7": "قسائم 5-7", "size:8": "قسائم 8"}
        ready = [(k, g) for k, g in style_stats.items()
                 if k in names and g["n"] >= 5 and g.get("roi") is not None]
        if len(ready) >= 2:
            best = max(ready, key=lambda kv: kv[1]["roi"])
            worst = min(ready, key=lambda kv: kv[1]["roi"])
            if best[0] != worst[0]:
                out.append(
                    f"أسلوب القسائم: {names[best[0]]} عائدها الافتراضي "
                    f"{round(best[1]['roi']*100)}% من {best[1]['n']} قسيمة، "
                    f"ضد {round(worst[1]['roi']*100)}% لـ{names[worst[0]]} "
                    f"من {worst[1]['n']}.")
    if not out:
        out.append("مازال نجمع في النتائج: التعلم يبدا كي تتسوى التنبؤات المسجلة.")
    return out


# ------------------------------------------- التعلم من الصواب ثاني
SIGNAL_NAMES = ["edge_ok", "form_strong", "venue_strong", "rest_adv",
                "table_strong", "h2h_strong", "news_alert"]


def quality_weight(r):
    """وزن التعزيز: اختيار صحيح بحافة حقيقية وسوق مشى في جهتنا (CLV)
    يعلم أكثر من فوز محظوظ بأودز قصير وحافة سالبة."""
    w = 1.0
    edge = r.get("edge")
    if edge is not None:
        w += 0.3 if edge_band_ok(edge) else -0.2 if edge < 0 else 0.0
    odds, closing = r.get("odds"), r.get("closing_odds")
    if odds and closing:
        w += 0.25 if closing < odds else -0.15 if closing > odds else 0.0
    if r.get("hit") and odds and odds < 1.35:
        w -= 0.15          # فوز بأودز قصير بزاف ما يثبتش بزاف
    return _clamp(w, 0.5, 1.5)


def make_review(r):
    """«علاه صاب / علاه غلط» من الإشارات المسجلة قبل الماتش."""
    sig = r.get("signals") or {}
    labels = {"edge_ok": "الحافة ضد السوق كانت معقولة",
              "form_strong": "الفورمة في آخر 5 كانت في جهتنا",
              "venue_strong": "أرقام الدار/برا كانت في جهتنا",
              "rest_adv": "الراحة كانت في جهتنا",
              "table_strong": "الترتيب كان في جهتنا",
              "h2h_strong": "المواجهات المباشرة كانت في جهتنا",
              "news_alert": "كان كاين تنبيه غيابات"}
    present = [labels[k] for k in SIGNAL_NAMES if sig.get(k)]
    if r.get("hit"):
        return "صاب: " + ("؛ ".join(present) if present
                           else "النموذج كان واثق بلا إشارة إضافية واضحة") + "."
    risks = []
    if sig.get("news_alert"):
        risks.append("تنبيه الغيابات كان موجود وتجاهلتو في الاختيار")
    if r.get("edge") is not None and r["edge"] > EDGE_MAX:
        risks.append("الحافة ضد السوق كانت كبيرة بزاف، السوق كان عارف حاجة")
    if r.get("edge") is not None and r["edge"] < 0:
        risks.append("ما كانتش كاينة حافة ضد السوق أصلاً")
    if not present:
        risks.append("ما كانت حتى إشارة قوية تسند الاختيار")
    return "غلط: " + "؛ ".join(risks or present or
                                 ["الإشارات كانت في جهتنا بصح الكرة ما مشاتش"]) + "."


# ------------------------------------------- الفورمة والسياق
def _team_matches(matches, lg, team, before, venue=None):
    out = []
    for m in matches:
        if m["lg"] != lg or not m.get("score") or when(m["utc"]) >= before:
            continue
        if venue == "home" and m["h"] != team:
            continue
        if venue == "away" and m["a"] != team:
            continue
        if venue is None and team not in (m["h"], m["a"]):
            continue
        home = m["h"] == team
        gf, ga = (m["score"] if home else m["score"][::-1])
        out.append({"opp": m["a"] if home else m["h"], "gf": gf, "ga": ga,
                    "venue": "home" if home else "away", "utc": m["utc"],
                    "pts": 3 if gf > ga else 1 if gf == ga else 0})
    return sorted(out, key=lambda x: x["utc"], reverse=True)


def form_stats(matches, lg, team, before, venue=None, ratings=None):
    """آخر 5 بالنتائج + إحصائيات آخر 5/10، موزونة بالحداثة وقوة الخصم."""
    games = _team_matches(matches, lg, team, before, venue)

    def agg(sample):
        if not sample:
            return {"n": 0, "gf": None, "ga": None, "cs": None, "btts": None,
                    "over25": None, "pts": None, "adj_pts": None}
        wsum = gf = ga = cs = btts = over = pts = adj = 0.0
        for i, g in enumerate(sample):
            w = 0.88 ** i
            wsum += w
            gf += w * g["gf"]; ga += w * g["ga"]
            cs += w * (g["ga"] == 0); btts += w * (g["gf"] > 0 and g["ga"] > 0)
            over += w * (g["gf"] + g["ga"] > 2); pts += w * g["pts"]
            strength = 1.0
            if ratings is not None:
                att, dfn, _ = ratings._team(lg, g["opp"])
                strength = _clamp((att + dfn) / 2, 0.7, 1.4)
            adj += w * g["pts"] * strength
        return {"n": len(sample), "gf": round(gf / wsum, 2),
                "ga": round(ga / wsum, 2), "cs": round(cs / wsum, 2),
                "btts": round(btts / wsum, 2), "over25": round(over / wsum, 2),
                "pts": round(pts / wsum, 2), "adj_pts": round(adj / wsum, 2)}

    streak = 0
    if games:
        kind = "W" if games[0]["pts"] == 3 else "D" if games[0]["pts"] == 1 else "L"
        for g in games:
            k = "W" if g["pts"] == 3 else "D" if g["pts"] == 1 else "L"
            if k != kind:
                break
            streak += 1
        streak = streak if kind == "W" else -streak if kind == "L" else 0
    return {"last5": games[:5], "s5": agg(games[:5]), "s10": agg(games[:10]),
            "streak": streak}


def standings(matches, lg, before):
    """ترتيب محسوب من النتائج (نقاط ثم فارق أهداف)."""
    table = {}
    for m in matches:
        if m["lg"] != lg or not m.get("score") or when(m["utc"]) >= before:
            continue
        for team, gf, ga in ((m["h"], *m["score"]), (m["a"], m["score"][1], m["score"][0])):
            t = table.setdefault(team, {"pts": 0, "gd": 0, "played": 0})
            t["pts"] += 3 if gf > ga else 1 if gf == ga else 0
            t["gd"] += gf - ga
            t["played"] += 1
    ranked = sorted(table.items(), key=lambda kv: (-kv[1]["pts"], -kv[1]["gd"]))
    return {team: {**v, "rank": i + 1} for i, (team, v) in enumerate(ranked)}


def context(matches, m, ratings, rest_h, rest_a, news_severity=0):
    """عوامل إضافية من بيانات عندنا برك، كلها مقيدة باش ما تنفخش الاحتمال.
    ترجع مضاعفات الأهداف المتوقعة + إشارات تتسجل مع التنبؤ + عرض للواجهة."""
    before = when(m["utc"])
    fh_venue = form_stats(matches, m["lg"], m["h"], before, "home", ratings)
    fa_venue = form_stats(matches, m["lg"], m["a"], before, "away", ratings)
    fh_all = form_stats(matches, m["lg"], m["h"], before, None, ratings)
    fa_all = form_stats(matches, m["lg"], m["a"], before, None, ratings)
    table = standings(matches, m["lg"], before)
    th = table.get(m["h"], {"pts": 0, "rank": None})
    ta = table.get(m["a"], {"pts": 0, "rank": None})
    h2h = [x for x in matches if x["lg"] == m["lg"] and x.get("score")
           and when(x["utc"]) < before
           and {x["h"], x["a"]} == {m["h"], m["a"]}]
    h2h = sorted(h2h, key=lambda x: x["utc"], reverse=True)[:5]
    # ازدحام: ماتشات آخر 14 يوم
    def congestion(team):
        return sum(1 for x in matches if x["lg"] == m["lg"]
                   and team in (x["h"], x["a"])
                   and before - timedelta(days=14) <= when(x["utc"]) < before)
    cong_h, cong_a = congestion(m["h"]), congestion(m["a"])
    # اتجاه أفضلية الدار في الدوري آخر 20 يوم
    recent = [x for x in matches if x["lg"] == m["lg"] and x.get("score")
              and before - timedelta(days=20) <= when(x["utc"]) < before]
    home_trend = (sum(x["score"][0] > x["score"][1] for x in recent) / len(recent)
                  if len(recent) >= 10 else None)

    lh_mult = la_mult = 1.0
    # فورمة الدار/برا: هجوم المضيف في دارو ضد دفاع الضيف برا (انكماش بالعينة)
    def shrink(stats, key, base):
        if not stats["n"] or stats[key] is None:
            return 1.0
        w = stats["n"] / (stats["n"] + 5)
        return 1 + w * _clamp(stats[key] / base - 1, -0.5, 0.5) * 0.35
    L = ratings._league(m["lg"])
    lh_mult *= shrink(fh_venue["s5"], "gf", L["home_avg"])
    lh_mult *= shrink(fa_venue["s5"], "ga", L["home_avg"])
    la_mult *= shrink(fa_venue["s5"], "gf", L["away_avg"])
    la_mult *= shrink(fh_venue["s5"], "ga", L["away_avg"])
    # سلسلة بانكماش نحو المعدل: 5 انتصارات ما تنفخش
    lh_mult *= 1 + 0.012 * _clamp(fh_all["streak"], -3, 3)
    la_mult *= 1 + 0.012 * _clamp(fa_all["streak"], -3, 3)
    # ازدحام وترتيب ومواجهات وأفضلية دار: تأثيرات صغيرة مقيدة
    if cong_h >= 4:
        lh_mult *= 0.96
    if cong_a >= 4:
        la_mult *= 0.96
    gap = th["pts"] - ta["pts"]
    lh_mult *= 1 + _clamp(gap / 1500, -0.03, 0.03)
    la_mult *= 1 - _clamp(gap / 1500, -0.03, 0.03)
    if h2h:
        home_wins = sum(1 for x in h2h
                        if (x["h"] == m["h"]) == (x["score"][0] > x["score"][1])
                        and x["score"][0] != x["score"][1])
        lh_mult *= 1 + _clamp((home_wins / len(h2h) - 0.45) * 0.06, -0.03, 0.03)
    if home_trend is not None:
        lh_mult *= 1 + _clamp((home_trend - 0.45) * 0.08, -0.03, 0.03)
    lh_mult = _clamp(lh_mult, 0.82, 1.18)
    la_mult = _clamp(la_mult, 0.82, 1.18)

    form_diff = ((fh_all["s5"]["adj_pts"] or 0) - (fa_all["s5"]["adj_pts"] or 0))
    venue_diff = ((fh_venue["s5"]["adj_pts"] or 0)
                  - (fa_venue["s5"]["adj_pts"] or 0))
    signals = {
        "form_strong": form_diff > 0.4, "venue_strong": venue_diff > 0.4,
        "rest_adv": (rest_h is not None and rest_a is not None
                     and rest_h - rest_a >= 2),
        "table_strong": gap >= 9,
        "h2h_strong": bool(h2h) and sum(
            1 for x in h2h if x["h"] == m["h"] and x["score"][0] > x["score"][1]
            or x["a"] == m["h"] and x["score"][1] > x["score"][0]) >= 2,
        "news_alert": news_severity > 0,
        "form_diff": round(form_diff, 2), "venue_diff": round(venue_diff, 2),
        "rest_h": rest_h, "rest_a": rest_a, "cong_h": cong_h, "cong_a": cong_a,
        "table_gap": gap, "streak_h": fh_all["streak"],
        "streak_a": fa_all["streak"], "news_severity": news_severity,
        "home_trend": round(home_trend, 3) if home_trend is not None else None,
        "btts_h": fh_venue["s5"]["btts"], "btts_a": fa_venue["s5"]["btts"],
        "gf_h": fh_venue["s5"]["gf"], "gf_a": fa_venue["s5"]["gf"],
    }
    display = {
        "home_venue": fh_venue, "away_venue": fa_venue,
        "home_all": fh_all, "away_all": fa_all,
        "table_h": th, "table_a": ta, "rest_h": rest_h, "rest_a": rest_a,
        "cong_h": cong_h, "cong_a": cong_a,
        "h2h": [{"h": x["h"], "a": x["a"], "score": x["score"],
                 "utc": x["utc"]} for x in h2h],
        "home_trend": signals["home_trend"],
    }
    return lh_mult, la_mult, signals, display


def confidence_tier(p_cal, threshold, edge):
    strength = (p_cal - threshold) + (edge or 0)
    return "قوية" if strength >= 0.12 else "متوسطة" if strength >= 0.05 else "خفيفة"


def allocate_stakes(picks, budget=APP_STAKE):
    """مبالغ افتراضية بكسر Kelly مقيد داخل ميزانية اليوم الثابتة."""
    if not picks:
        return picks
    weights = []
    for p in picks:
        odds = p.get("odds")
        if odds and odds > 1:
            kelly = (p["p_cal"] * odds - 1) / (odds - 1)
            w = _clamp(kelly, 0.01, 0.25)          # ربع Kelly كحد أقصى
        else:
            w = _clamp((p.get("edge") or 0.03), 0.01, 0.15)
        weights.append(w)
        p["tier"] = confidence_tier(p["p_cal"], p["threshold"], p.get("edge"))
    total = sum(weights)
    for p, w in zip(picks, weights):
        p["stake"] = max(1, round(budget * w / total))
    # نعدلو التقريب على أكبر مبلغ باش المجموع يبقى الميزانية بالضبط
    biggest = max(picks, key=lambda p: p["stake"])
    biggest["stake"] = max(1, biggest["stake"]
                           + budget - sum(p["stake"] for p in picks))
    return picks


def signals_for_market(signals, market):
    """الإشارات محسوبة من جهة المضيف؛ نقلبوها إذا الاختيار على الضيف."""
    out = dict(signals)
    if market in ("2", "X2"):
        out["form_strong"] = signals.get("form_diff", 0) < -0.4
        out["venue_strong"] = signals.get("venue_diff", 0) < -0.4
        out["rest_adv"] = (signals.get("rest_a") is not None
                           and signals.get("rest_h") is not None
                           and signals["rest_a"] - signals["rest_h"] >= 2)
        out["table_strong"] = signals.get("table_gap", 0) <= -9
        out["h2h_strong"] = False
    elif market in ("GG", "12", "X"):
        out["form_strong"] = abs(signals.get("form_diff", 0)) > 0.4
    out["edge_ok"] = False   # تتعبى في update كي يكون كاين أودز
    return out
