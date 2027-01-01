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
    def cand(self, mid, market="1", p=0.7, edge=0.05, grade="ok"):
        return {"match_id": str(mid), "market": market, "lg": "PL", "h": "A",
                "a": "B", "kickoff": (NOW + timedelta(hours=5)).isoformat(),
                "p_cal": p, "p_raw": p, "odds": 1.8, "edge": edge,
                "grade": grade, "threshold": 0.55, "reasons": [],
                "signals": {}}

    def test_no_play_day(self):
        self.assertEqual(model.choose_app_slip(
            [self.cand(1, grade="warn"), self.cand(2, edge=0.30)]), [])

    def test_same_match_excluded_and_max_three(self):
        picks = model.choose_app_slip(
            [self.cand(1), self.cand(1, "GG"), self.cand(2),
             self.cand(3), self.cand(4)])
        self.assertEqual(len(picks), 3)
        self.assertEqual(len({p["match_id"] for p in picks}), 3)

    def test_stakes_sum_to_budget_and_tiers(self):
        picks = model.choose_app_slip([self.cand(1, p=0.8), self.cand(2, p=0.6)])
        self.assertEqual(sum(p["stake"] for p in picks), model.APP_STAKE)
        self.assertTrue(all(p["tier"] for p in picks))
        self.assertGreaterEqual(picks[0]["stake"], picks[1]["stake"])

    def test_edge_band(self):
        self.assertTrue(model.edge_band_ok(0.05))
        self.assertFalse(model.edge_band_ok(0.20))
        self.assertFalse(model.edge_band_ok(-0.01))
        self.assertFalse(model.edge_band_ok(None))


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


if __name__ == "__main__":
    unittest.main()
