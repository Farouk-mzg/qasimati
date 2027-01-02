"""اختبارات قسيمتي — مكتبة قياسية برك: python -m unittest"""
import unittest
from datetime import datetime, timedelta, timezone

import model
import update

NOW = datetime(2027, 1, 1, 12, 0, tzinfo=timezone.utc)


def match(mid, days_ago, h="A", a="B", score=(2, 1), lg="PL", odds=None):
    m = {"id": str(mid), "lg": lg, "h": h, "a": a, "score": list(score) if score else None,
         "utc": (NOW - timedelta(days=days_ago)).isoformat()}
    if odds:
        m["od"] = odds
    return m


def season(n_days=60):
    teams = ["A", "B", "C", "D", "E", "F"]
    out, mid = [], 0
    for d in range(n_days, 0, -1):
        for i in range(0, 6, 2):
            mid += 1
            h, a = teams[(i + d) % 6], teams[(i + 1 + d) % 6]
            out.append(match(mid, d, h, a, ((d + i) % 4, (d + i + 1) % 3)))
    return out


class TestProbabilities(unittest.TestCase):
    def test_sums_and_complements(self):
        p = model.probabilities(1.6, 1.1)
        self.assertAlmostEqual(p["1"] + p["X"] + p["2"], 1.0, places=6)
        self.assertAlmostEqual(p["1X"], p["1"] + p["X"], places=9)
        self.assertTrue(0 < p["GG"] < 1)

    def test_dixon_coles_boosts_low_draws(self):
        p = model.probabilities(1.2, 1.1)
        # بلا تصحيح التعادل أقل؛ مع rho سالب يطلع شوية ويبقى معقول
        self.assertTrue(0.24 < p["X"] < 0.36)

    def test_draw_threshold_reachable(self):
        self.assertLessEqual(model.BASE_THRESHOLDS["X"], 0.32)

    def test_market_probs_remove_vig(self):
        q = model.market_probs([2.0, 3.4, 3.8])
        self.assertAlmostEqual(q["1"] + q["X"] + q["2"], 1.0, places=9)
        self.assertIsNone(model.market_probs(None))
        self.assertNotIn("GG", q)  # بلا أودز GG ما كانش احتمال سوق

    def test_gg_market_probs_and_derived_odds(self):
        q = model.market_probs([2.0, 3.4, 3.8], [1.8, 2.0])
        self.assertAlmostEqual(q["GG"], (1 / 1.8) / (1 / 1.8 + 1 / 2.0),
                               places=9)
        self.assertEqual(model.derived_odds([2.0, 3.4, 3.8], [1.8, 2.0])["GG"],
                         1.8)
        # GG وحدو يكفي، وغيابو يخلي fallback كيما قبل
        self.assertEqual(set(model.market_probs(None, [1.8, 2.0])), {"GG"})
        self.assertEqual(model.derived_odds(None, [1.8, 2.0]), {"GG": 1.8})
        self.assertEqual(model.derived_odds([2.0, 3.4, 3.8]).get("GG"), None)
        self.assertIsNone(model.market_probs(None, [1.8]))


class TestRatings(unittest.TestCase):
    def test_win_raises_attack(self):
        r = model.Ratings()
        before = r._team("PL", "A")[0]
        for _ in range(5):
            r.update("PL", "A", "B", (3, 0))
        self.assertGreater(r._team("PL", "A")[0], before)
        self.assertGreater(r._team("PL", "B")[1], 1.0)  # دفاع B يضعف

    def test_fit_before_cutoff_ignores_future(self):
        ms = season(30)
        early = model.fit_ratings(ms, before=NOW - timedelta(days=25))
        full = model.fit_ratings(ms)
        self.assertLess(early._league("PL")["n"], full._league("PL")["n"])


class TestFormVenue(unittest.TestCase):
    def test_venue_split_and_stats(self):
        ms = [match(1, 5, "A", "B", (3, 0)), match(2, 4, "C", "A", (1, 1)),
              match(3, 3, "A", "D", (2, 2)), match(4, 2, "E", "A", (0, 2))]
        home = model.form_stats(ms, "PL", "A", NOW, "home")
        overall = model.form_stats(ms, "PL", "A", NOW, None)
        self.assertEqual(home["s5"]["n"], 2)
        self.assertEqual(overall["s5"]["n"], 4)
        self.assertEqual(home["last5"][0]["opp"], "D")
        self.assertIsNotNone(home["s5"]["btts"])
        self.assertIsNotNone(home["s5"]["over25"])

    def test_context_multipliers_capped(self):
        ms = season(60)
        m = match(999, -1, "A", "B", None)
        r = model.fit_ratings(ms)
        lh_m, la_m, signals, display = model.context(ms, m, r, 7, 2, 0)
        self.assertTrue(0.82 <= lh_m <= 1.18 and 0.82 <= la_m <= 1.18)
        self.assertIn("home_venue", display)
        self.assertIn("form_diff", signals)

    def test_standings_from_results(self):
        ms = [match(1, 3, "A", "B", (2, 0)), match(2, 2, "A", "C", (1, 0))]
        table = model.standings(ms, "PL", NOW)
        self.assertEqual(table["A"]["rank"], 1)
        self.assertEqual(table["A"]["pts"], 6)


class TestLearning(unittest.TestCase):
    def records(self, market, n, hits, p=0.65, days=3, **kw):
        return [{"match_id": f"{market}-{i}", "market": market, "lg": "PL",
                 "h": "A", "a": "B", "p": p, "hit": i < hits,
                 "kickoff": (NOW - timedelta(days=days)).isoformat(),
                 "odds": 1.8, "edge": 0.05, "signals": {"form_strong": True},
                 **kw} for i in range(n)]

    def test_calibration_shrinkage_small_sample(self):
        small = model.learn(self.records("GG", 4, 0), NOW)
        big = model.learn(self.records("GG", 60, 10), NOW)
        self.assertLess(abs(small["markets"]["GG"]["delta"]),
                        abs(big["markets"]["GG"]["delta"]))

    def test_recency_decay(self):
        recent = model.learn(self.records("GG", 30, 5, days=1), NOW)
        old = model.learn(self.records("GG", 30, 5, days=19), NOW)
        self.assertLess(recent["markets"]["GG"]["delta"],
                        old["markets"]["GG"]["delta"])

    def test_suspension_and_threshold_rise(self):
        learning = model.learn(self.records("GG", 40, 12), NOW)
        self.assertTrue(learning["markets"]["GG"]["suspended"])
        self.assertGreater(learning["markets"]["GG"]["threshold"],
                           model.BASE_THRESHOLDS["GG"])

    def test_correct_picks_reinforce_signal(self):
        learning = model.learn(self.records("1", 30, 26, p=0.6), NOW)
        self.assertGreater(learning["signals"]["form_strong"]["delta"], 0)
        self.assertGreater(learning["markets"]["1"]["delta"], 0)

    def test_lucky_win_weighs_less(self):
        good = {"hit": True, "edge": 0.06, "odds": 2.0, "closing_odds": 1.8}
        lucky = {"hit": True, "edge": -0.05, "odds": 1.2, "closing_odds": 1.3}
        self.assertGreater(model.quality_weight(good),
                           model.quality_weight(lucky))

    def test_team_bias(self):
        learning = model.learn(self.records("1", 20, 18, p=0.55), NOW)
        self.assertIn("A", learning["teams"])
        self.assertGreater(learning["teams"]["A"]["delta"], 0)
        p = model.calibrate(0.55, "1", "PL", learning, team="A")
        self.assertGreater(p, 0.55)

    def test_sentences_include_correct_lessons(self):
        learning = model.learn(self.records("1", 30, 26, p=0.6), NOW)
        text = " ".join(model.learning_sentences(learning, None))
        self.assertIn("واش صاب", text)


class TestSlipRules(unittest.TestCase):
    def cand(self, mid, market="1", p=0.75, edge=0.05, grade="ok",
             odds=1.8, signals=None, threshold=0.55):
        # افتراضياً اختيار آمن بزاف: إشارات متفقة + فرق قوة
        if signals is None:
            signals = {"form_strong": True, "venue_strong": True,
                       "table_strong": True}
        return {"match_id": str(mid), "market": market, "lg": "PL", "h": "A",
                "a": "B", "kickoff": (NOW + timedelta(hours=5)).isoformat(),
                "p_cal": p, "p_raw": p, "odds": odds, "edge": edge,
                "grade": grade, "threshold": threshold, "reasons": [],
                "ratings_gap": 1.0, "xg_min": 1.3, "signals": signals}

    def safe(self, mid):
        return self.cand(mid, p=0.65, signals={})

    def safeish(self, mid):
        return self.cand(mid, p=0.61, signals={})

    def risky(self, mid):
        return self.cand(mid, p=0.58, signals={})

    def test_no_play_day(self):
        self.assertEqual(model.choose_app_slip(
            [self.cand(1, grade="warn"), self.cand(2, edge=0.30)]), [])

    def test_same_match_one_pick_only(self):
        result = model.choose_app_slips(
            [self.cand(1), self.cand(1, "GG", p=0.70, odds=None,
                                         threshold=0.58),
             self.cand(2), self.cand(3), self.cand(4)])
        picks = [p for s in result["slips"] for p in s["picks"]]
        self.assertEqual(len(picks), 4)
        self.assertEqual(len({p["match_id"] for p in picks}), 4)

    def test_stakes_sum_to_budget_and_tiers(self):
        picks = model.choose_app_slip([self.cand(1, p=0.8), self.cand(2, p=0.7)])
        self.assertEqual(sum(p["stake"] for p in picks), model.APP_STAKE)
        self.assertTrue(all(p["tier"] for p in picks))
        self.assertGreaterEqual(picks[0]["stake"], picks[1]["stake"])

    def test_edge_band(self):
        self.assertTrue(model.edge_band_ok(0.05))
        self.assertFalse(model.edge_band_ok(0.20))
        self.assertFalse(model.edge_band_ok(-0.01))
        self.assertFalse(model.edge_band_ok(None))


class TestTierLadder(TestSlipRules):
    def build(self, extra=0, safe=0, safeish=0, risky=0):
        cands, mid = [], 0
        for fn, n in ((self.cand, extra), (self.safe, safe),
                      (self.safeish, safeish), (self.risky, risky)):
            for _ in range(n):
                mid += 1
                cands.append(fn(mid))
        return model.choose_app_slips(cands, matches_today=mid)

    def sizes(self, result):
        return [(s["kind"], len(s["picks"])) for s in result["slips"]]

    def test_adaptive_sizes(self):
        cases = [
            ((3, 0, 0), [("extra", 3)]),          # نهار 3 ماتشات
            ((0, 3, 0), [("safe", 3)]),
            ((5, 0, 0), [("extra", 5)]),
            ((3, 2, 0), [("extra", 3), ("safe", 2)]),
            ((4, 3, 0), [("extra", 4), ("safe", 3)]),
            ((7, 7, 0), [("extra", 7), ("safe", 7)]),
            ((10, 10, 0), [("extra", 7), ("safe", 8)]),   # 20 ماتش: ماشي 20
            ((3, 7, 10), [("extra", 3), ("safe", 7), ("third", 5)]),
            ((0, 0, 5), [("third", 5)]),
            ((2, 2, 2), [("extra", 2), ("safe", 2)]),     # بقاو 2: ما كانش ثالثة
            ((7, 8, 5), [("extra", 7), ("safe", 8)]),     # المجموع سقفو 15
            ((0, 1, 0), []),                               # ما نلعبش
            ((0, 0, 0), []),
        ]
        for (e, s_, t), expected in cases:
            with self.subTest(extra=e, safe=s_, safeish=t):
                self.assertEqual(self.sizes(self.build(e, s_, t)), expected)

    def test_risky_never_included_even_on_huge_day(self):
        result = self.build(extra=3, risky=20)
        picks = [p for s in result["slips"] for p in s["picks"]]
        self.assertEqual(len(picks), 3)
        self.assertTrue(all(p["safety_tier"] == "extra" for p in picks))
        self.assertEqual(self.build(risky=20)["slips"], [])

    def test_tier_ordering_and_distinctness(self):
        result = self.build(extra=9, safe=5, safeish=5)
        slips = result["slips"]
        self.assertTrue(all(p["safety_tier"] == "extra"
                            for p in slips[0]["picks"]))
        self.assertTrue(all(p["safety_tier"] in ("extra", "safe")
                            for p in slips[1]["picks"]))
        ids = [p["match_id"] for s in slips for p in s["picks"]]
        self.assertEqual(len(ids), len(set(ids)))   # بلا تداخل

    def test_budget_splits(self):
        for args, expected in (((5, 0, 0), [100]),
                               ((3, 3, 0), [60, 40]),
                               ((3, 3, 5), [50, 35, 15])):
            result = self.build(*args)
            self.assertEqual([s["stake"] for s in result["slips"]], expected)
            self.assertEqual(sum(s["stake"] for s in result["slips"]),
                             model.APP_STAKE)
            for s in result["slips"]:
                self.assertEqual(sum(p["stake"] for p in s["picks"]),
                                 s["stake"])

    def test_safety_bar_exclusions(self):
        news = self.cand(1, signals={"form_strong": True,
                                     "venue_strong": True,
                                     "table_strong": True,
                                     "news_alert": True})
        short = self.cand(2, p=0.90, market="1X", odds=1.10, threshold=0.72)
        huge_edge = self.cand(3, edge=0.30)
        below_floor = self.cand(4, p=0.59, signals={})
        result = model.choose_app_slips(
            [news, short, huge_edge, below_floor, self.cand(5), self.cand(6)])
        ids = {p["match_id"] for s in result["slips"] for p in s["picks"]}
        self.assertEqual(ids, {"5", "6"})

    def test_extra_safe_needs_alignment(self):
        lone = self.cand(1, p=0.85, signals={})     # رقم قوي وحدو
        aligned = self.cand(2, p=0.72)             # إشارات متفقة
        self.assertFalse(model.is_extra_safe(lone))
        self.assertTrue(model.is_extra_safe(aligned))
        self.assertTrue(model._alignment(aligned))

    def test_trap_filter(self):
        favourite = self.cand(1, p=0.85, signals={
            "form_strong": True, "venue_strong": True, "table_strong": True,
            "news_alert": True})
        self.assertFalse(model.is_extra_safe(favourite))
        self.assertFalse(model.is_safe(favourite))
        congested = self.cand(2, p=0.85, signals={
            "form_strong": True, "venue_strong": True, "table_strong": True,
            "cong_h": 5})
        self.assertFalse(model.is_extra_safe(congested))
        self.assertTrue(model.trap_reasons(congested))

    def test_smartest_market_per_match(self):
        # GG هو الواضح: الفوز مليح بصح GG أعلى ومتفق، والدابل قصير بزاف
        gg_signals = {"form_strong": True, "venue_strong": True,
                      "btts_h": 0.8, "btts_a": 0.8}
        result = model.choose_app_slips([
            self.cand(1, "1", p=0.72, odds=1.5),
            self.cand(1, "GG", p=0.74, odds=None, threshold=0.58,
                      signals=gg_signals),
            self.cand(1, "1X", p=0.89, odds=1.14, threshold=0.72),
            self.cand(2)])
        pick = [p for s in result["slips"] for p in s["picks"]
                if p["match_id"] == "1"][0]
        self.assertEqual(pick["market"], "GG")
        # الفوز هو الواضح كي GG ضعيف
        result = model.choose_app_slips([
            self.cand(1, "1", p=0.78, odds=1.45),
            self.cand(1, "GG", p=0.60, odds=None, threshold=0.58,
                      signals=gg_signals),
            self.cand(2)])
        pick = [p for s in result["slips"] for p in s["picks"]
                if p["match_id"] == "1"][0]
        self.assertEqual(pick["market"], "1")
        # الدابل شانص هو النسخة الآمنة بزاف كي الفوز وحدو ماشي مضمون
        result = model.choose_app_slips([
            self.cand(1, "1", p=0.62, odds=1.9, signals={}),
            self.cand(1, "1X", p=0.86, odds=1.22, threshold=0.72),
            self.cand(2)])
        pick = [p for s in result["slips"] for p in s["picks"]
                if p["match_id"] == "1"][0]
        self.assertEqual(pick["market"], "1X")

    def test_old_format_day_settles_and_new_two_slips(self):
        old = {"date": "2026-12-30", "stake": 100, "status": "wait",
               "picks": [{"match_id": "1", "market": "1", "p_cal": 0.7,
                          "odds": 1.8, "stake": 100, "hit": None,
                          "signals": {}}]}
        result = self.build(extra=3, safe=3)
        new_day = {"date": "2026-12-31", "stake": 100, "format": 2,
                   "status": "wait", "slips": result["slips"],
                   "picks": [p for s in result["slips"] for p in s["picks"]]}
        matches = [match(i, 1, "A", "B", (2, 0)) for i in range(1, 8)]
        bankroll, curve = model.settle_app_slips([old, new_day], matches)
        self.assertEqual(old["status"], "won")
        self.assertEqual(new_day["slips"][0]["status"], "won")
        self.assertIsNotNone(new_day["pnl"])
        self.assertEqual(len(curve), 2)
        self.assertEqual(bankroll, model.APP_BANKROLL_START
                         + old["pnl"] + new_day["pnl"])
        stats = model.slip_style_stats([old, new_day])
        self.assertIn("old", stats)
        self.assertIn("extra", stats)

    def test_tier_learning(self):
        records = []
        for i in range(10):
            records.append({"match_id": str(i), "market": "1", "lg": "PL",
                            "h": "A", "a": "B", "p": 0.75,
                            "hit": i < 8, "kickoff": (NOW - timedelta(days=1)).isoformat(),
                            "odds": 1.5, "edge": 0.05, "signals": {},
                            "extra_safe": True, "safety_tier": "extra"})
        learning = model.learn(records, NOW)
        self.assertEqual(learning["tiers"]["extra"]["n"], 10)
        self.assertEqual(learning["extra_safe"]["misses"], 2)
        text = " ".join(model.learning_sentences(learning, None))
        self.assertIn("الآمن بزاف", text)


class TestLog(unittest.TestCase):
    def test_immutability_and_settlement_and_review(self):
        log = []
        c = {"match_id": "9", "market": "1", "lg": "PL", "h": "A", "a": "B",
             "kickoff": (NOW + timedelta(hours=3)).isoformat(), "p_raw": 0.6,
             "p": 0.62, "odds": 1.9, "edge": 0.05, "grade": "ok",
             "reasons": [], "signals": {"form_strong": True, "edge_ok": True}}
        self.assertEqual(model.record_predictions(log, [c], NOW), 1)
        changed = {**c, "p": 0.99}
        self.assertEqual(model.record_predictions(log, [changed], NOW), 0)
        self.assertEqual(log[0]["p"], 0.62)
        model.settle_predictions(log, [match(9, 0, "A", "B", (2, 0))])
        self.assertTrue(log[0]["hit"])
        self.assertIn("صاب", log[0]["review"])

    def test_review_for_miss(self):
        r = {"hit": False, "edge": 0.25, "signals": {"news_alert": True}}
        self.assertIn("غلط", model.make_review(r))

    def test_past_kickoff_not_recorded(self):
        log = []
        c = {"match_id": "1", "market": "1", "lg": "PL", "h": "A", "a": "B",
             "kickoff": (NOW - timedelta(hours=1)).isoformat(), "p": 0.6}
        self.assertEqual(model.record_predictions(log, [c], NOW), 0)


class TestWalkForward(unittest.TestCase):
    def test_no_leakage_and_shape(self):
        ms = season(70)
        sim = model.walk_forward(ms, NOW, days=20)
        self.assertGreater(sim["matches_scored"], 0)
        self.assertIsNotNone(sim["brier_model"])
        self.assertIsNotNone(sim["brier_baseline"])
        for r in sim["records"]:
            self.assertTrue(r["simulated"])
        # تغيير نتائج المستقبل (بعد NOW) ما يبدلش المحاكاة
        future = ms + [match(5000 + i, -i - 1, "A", "B", (9, 0))
                       for i in range(5)]
        sim2 = model.walk_forward(future, NOW, days=20)
        self.assertEqual(sim["picks"], sim2["picks"])
        self.assertEqual(sim["brier_model"], sim2["brier_model"])


class TestBuildData(unittest.TestCase):
    def test_end_to_end_and_state_chain(self):
        ms = season(70)
        upcoming = match(900, 0, "A", "B", None, odds=[1.9, 3.4, 4.0])
        upcoming["utc"] = (NOW + timedelta(hours=6)).isoformat()
        data = update.build_data(ms + [upcoming], {}, NOW)
        self.assertIn("app", data)
        self.assertIn("learning", data)
        self.assertIn("simulation", data)
        self.assertIn("pred", data["matches"][-1])
        self.assertIn("ctx", data["matches"][-1])
        self.assertTrue(data["state"]["predictions"])
        # تشغيل ثاني بالحالة السابقة: القسيمة ما تتعاودش تولد
        data2 = update.build_data(ms + [upcoming], data, NOW + timedelta(hours=1))
        self.assertEqual(len(data2["state"]["app_slips"]), 1)
        self.assertEqual(data2["app"]["today"]["generated_at"],
                         data["app"]["today"]["generated_at"])

    def test_old_format_today_not_regenerated(self):
        ms = season(70)
        today = model.algiers_date(NOW)
        old_day = {"date": today, "stake": 100, "status": "wait",
                   "generated_at": "old", "picks": [
                       {"match_id": "x", "market": "1", "p_cal": 0.7,
                        "odds": 1.8, "stake": 100, "hit": None,
                        "signals": {}}]}
        prev = {"state": {"predictions": [], "app_slips": [old_day]}}
        data = update.build_data(ms, prev, NOW)
        self.assertEqual(len(data["state"]["app_slips"]), 1)
        self.assertEqual(data["app"]["today"]["generated_at"], "old")
        self.assertNotIn("slips", data["app"]["today"])


class TestBttsOdds(TestSlipRules):
    PAYLOAD = {"bookmakers": [{"markets": [
        {"key": "h2h", "outcomes": [{"name": "A", "price": 2.0}]},
        {"key": "btts", "outcomes": [{"name": "Yes", "price": 1.8},
                                     {"name": "No", "price": 2.0}]}]}]}

    def test_parse_btts(self):
        self.assertEqual(update.parse_btts(self.PAYLOAD), [1.8, 2.0])
        self.assertIsNone(update.parse_btts({"bookmakers": []}))
        self.assertIsNone(update.parse_btts({"bookmakers": [{"markets": [
            {"key": "btts", "outcomes": [{"name": "Yes", "price": 1.8}]}]}]}))

    def test_add_odds_returns_matched_event_ids(self):
        m = {"id": "1", "score": None, "hf": "Arsenal", "af": "Chelsea",
             "utc": (NOW + timedelta(hours=5)).isoformat()}
        event = {"id": "ev1", "home_team": "Arsenal", "away_team": "Chelsea",
                 "commence_time": m["utc"], "bookmakers": [{"markets": [
                     {"key": "h2h", "outcomes": [
                         {"name": "Arsenal", "price": 2.0},
                         {"name": "Draw", "price": 3.4},
                         {"name": "Chelsea", "price": 3.8}]}]}]}
        self.assertEqual(update.add_odds([m], [event]), [(m, "ev1")])
        self.assertEqual(m["od"], [2.0, 3.4, 3.8])

    def test_fetch_btts_budget_window_and_carry_over(self):
        def m(mid, hours, **kw):
            return {"id": str(mid), "h": "A", "a": "B", "score": None,
                    "utc": (NOW + timedelta(hours=hours)).isoformat(), **kw}
        soon, later, far, carried = (m(1, 5), m(2, 30), m(3, 72),
                                     m(4, 2, od_gg=[1.7, 2.1]))
        calls = []

        def getter(url):
            calls.append(url)
            return self.PAYLOAD
        used = update.fetch_btts(
            "KEY", "soccer_epl",
            [(later, "ev2"), (far, "ev3"), (carried, "ev4"), (soon, "ev1")],
            budget=1, now=NOW, getter=getter)
        self.assertEqual(used, 1)                 # الميزانية صارمة
        self.assertIn("/events/ev1/odds", calls[0])  # الأقرب أولاً
        self.assertIn("markets=btts", calls[0])
        self.assertEqual(soon["od_gg"], [1.8, 2.0])
        self.assertNotIn("od_gg", later)
        self.assertEqual(carried["od_gg"], [1.7, 2.1])  # ما تعاودش
        # فشل طلب يحسب من الميزانية وما يطيحش الباقي
        def boom(url):
            raise OSError("down")
        self.assertEqual(update.fetch_btts("KEY", "soccer_epl",
                                           [(later, "ev2")], 8,
                                           now=NOW, getter=boom), 1)
        self.assertNotIn("od_gg", later)

    def test_gg_real_odds_drive_kelly_and_combined(self):
        picks = model.choose_app_slip([
            self.cand(1, "GG", p=0.75, odds=1.8, threshold=0.58),
            self.cand(2, "GG", p=0.72, odds=2.0, threshold=0.58)])
        self.assertEqual(len(picks), 2)
        self.assertGreater(picks[0]["stake"], 0)
        result = model.choose_app_slips([
            self.cand(1, "GG", p=0.75, odds=1.8, threshold=0.58),
            self.cand(2, "GG", p=0.72, odds=2.0, threshold=0.58)])
        self.assertEqual(result["slips"][0]["combined_odds"], 3.6)

    def test_build_data_gg_edge_from_real_odds(self):
        upcoming = match(900, 0, "A", "B", None, odds=[1.9, 3.4, 4.0])
        upcoming["utc"] = (NOW + timedelta(hours=6)).isoformat()
        upcoming["od_gg"] = [1.8, 2.0]
        data = update.build_data(season(70) + [upcoming], {}, NOW)
        gg = data["matches"][-1]["pred"]["GG"]
        self.assertEqual(gg["od"], 1.8)
        self.assertIsNotNone(gg["edge"])


if __name__ == "__main__":
    unittest.main()
