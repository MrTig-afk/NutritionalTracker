"""Workouts from openGym: the signed webhook, Claude's read tools, the export sheet, and the token-only label scan.

Run:  venv/Scripts/python -m unittest backend.tests.test_workouts -v
No network: FakeConn scripts the DB. PAYLOAD was built by openGym 1.4.7's own workoutPayload(), names and numbers made up.
"""
import hashlib
import hmac
import json
import time
import unittest
from unittest import mock

import main
import api_v1
import export
import workouts
from .test_api_v1 import V1Case, TOKEN, token_row
from .test_export import full_conn
from .test_image_upload import jpeg_bytes
from .test_mcp import WithConnectorAuth, WithReadsFixture
from .test_phase0 import FakeConn

KEY = "test-signing-key"
PAYLOAD = {
    "id": "w_1", "name": "Workout A", "date": "2026-12-26", "startedAt": "2026-12-26T09:28:15.153Z",
    "endedAt": "2026-12-26T10:28:15.153Z", "durationMin": 60, "timeZone": "Australia/Melbourne", "unit": "kg",
    "bodyweight": None, "totals": {"exercises": 3, "sets": 4, "reps": 25, "volume": 950},
    "exercises": [
        {"id": "0025", "name": "barbell bench press", "sets": [{"weight": 20, "reps": 10, "warmup": True},
                                                               {"weight": 80, "reps": 5}, {"weight": 80, "reps": 5, "rir": 2}]},
        {"id": "c1", "name": "Face Pull", "sets": [{"sides": {"left": {"weight": 10, "reps": 8},
                                                              "right": {"weight": 10, "reps": 7}}}]},
        {"id": "0001", "name": "Plank", "sets": [{"seconds": 45}]}],
    "records": [{"id": "0025", "name": "barbell bench press"}], "note": "line1\nline2"}
STORED = workouts.Workout.model_validate(PAYLOAD).stored()


def event(workout=PAYLOAD, **kw):
    return {"version": 1, "id": "evt_1", "type": "workout.finished", "createdAt": "2026-12-26T10:28:16.000Z",
            "data": {"workout": workout}, **kw}


class Hook(V1Case):
    def setUp(self):
        super().setUp()
        self.conn.script.append(("SELECT 1 WHERE EXISTS", [(1,)]))
        for target, value in (("OPENGYM_KEY", KEY), ("ADMIN_USER_ID", "admin-1")):
            p = mock.patch.object(main, target, value)
            p.start()
            self.addCleanup(p.stop)

    def send(self, body, key=KEY, age=0, raw=None):
        raw = raw if raw is not None else json.dumps(body).encode()
        t = str(int(time.time()) - age)
        sig = hmac.new(key.encode(), t.encode() + b"." + raw, hashlib.sha256).hexdigest()
        return self.client.post("/hooks/opengym", content=raw, headers={"X-OpenGym-Signature": f"t={t},v1={sig}"})

    def inserts(self):
        return [(s, p) for s, p in self.conn.executed if "INSERT INTO workouts" in s]

    def test_a_signed_workout_is_stored_for_the_owner_and_drops_cached_reads(self):
        api_v1._read_cache["admin-1"]["workouts:x"] = ([], time.time())
        r = self.send(event())
        self.assertEqual(r.status_code, 200, r.text)
        (sql, params), = self.inserts()
        self.assertIn("ON CONFLICT (user_id, workout_id) DO NOTHING", sql)   # a retry is the same row
        self.assertEqual((params[0], params[1], str(params[2])), ("admin-1", "w_1", "2026-12-26"))
        data = json.loads(params[3])
        self.assertEqual(data["exercises"][0]["sets"][1], {"weight": 80, "reps": 5})
        self.assertEqual(data["note"], "line1 line2")
        self.assertNotIn("totals", data)   # openGym counts one dumbbell, so its volume would mislead
        self.assertEqual(self.conn.commits, 1)
        self.assertNotIn("admin-1", api_v1._read_cache)

    def test_bad_signatures_store_nothing(self):
        raw = json.dumps(event()).encode()
        for name, r in {
            "wrong key": self.send(event(), key="other"), "too old": self.send(event(), age=301),
            "from the future": self.send(event(), age=-301),
            "none": self.client.post("/hooks/opengym", content=raw),
            "garbage": self.client.post("/hooks/opengym", content=raw, headers={"X-OpenGym-Signature": "t=x,v1,=,v1=é".encode()}),
        }.items():
            self.assertEqual(r.status_code, 401, name)
        self.assertEqual(self.conn.executed, [])

    def test_a_changed_body_fails_the_signature(self):
        t = int(time.time())
        sig = hmac.new(KEY.encode(), f"{t}.".encode() + b"{}", hashlib.sha256).hexdigest()
        self.assertTrue(workouts.signature_ok(KEY, f"t={t},v1={sig}", b"{}"))   # control
        self.assertFalse(workouts.signature_ok(KEY, f"t={t},v1={sig}", b"{ }"))

    def test_without_a_key_or_an_owner_the_route_is_off(self):
        for target in ("OPENGYM_KEY", "ADMIN_USER_ID"):
            with mock.patch.object(main, target, ""):
                self.assertEqual(self.send(event(), key="").status_code, 404, target)
        self.assertEqual(self.conn.executed, [])

    def test_test_events_and_other_types_are_accepted_and_not_stored(self):
        for body in (event(test=True), event(type="workout.pr"), event(type="weighin.logged")):
            r = self.send(body)
            self.assertEqual((r.status_code, r.json()), (200, {"stored": False}))
        self.assertEqual(self.inserts(), [])

    def test_a_malformed_workout_is_refused_for_good(self):
        bad = [{**PAYLOAD, "date": "yesterday"}, {**PAYLOAD, "unit": "stone"}, {**PAYLOAD, "id": ""},
               {**PAYLOAD, "exercises": [{"name": "x", "sets": [{"weight": 1e9}]}]},
               {**PAYLOAD, "exercises": [{"name": "x", "sets": [{}] * 51}]}, None]
        for w in bad:
            self.assertEqual(self.send(event(w)).status_code, 422, str(w)[:60])
        for raw in (b"not json", b"[]", b"\xff", b'{"type": "workout.finished"}'):
            self.assertEqual(self.send(None, raw=raw).status_code, 422, raw)
        self.assertEqual(self.inserts(), [])

    def test_half_an_emoji_does_not_lose_the_workout(self):
        raw = json.dumps(event({**PAYLOAD, "note": "strong \ud83d", "name": "A \U0001f4aa"})).encode()
        self.assertEqual(self.send(None, raw=raw).status_code, 200)
        data = json.loads(self.inserts()[0][1][3])
        self.assertEqual((data["note"], data["name"]), ("strong", "A \U0001f4aa"))

    def test_a_deleted_account_gets_no_new_workouts(self):
        self.conn.script[:] = [("SELECT 1 WHERE EXISTS", [])]
        self.assertEqual(self.send(event()).status_code, 401)   # a 4xx: openGym does not try again
        self.assertEqual(self.inserts(), [])

    def test_a_database_failure_asks_for_a_retry(self):
        def boom(sql, params):
            raise RuntimeError("neon is asleep")
        self.conn.script.insert(0, ("INSERT INTO workouts", boom))
        self.assertEqual(self.send(event()).status_code, 500)

    def test_a_paused_month_still_takes_the_workout(self):
        with mock.patch.object(main, "budget_used", return_value=0.95):
            self.assertEqual(self.send(event()).status_code, 200)
        self.assertEqual(len(self.inserts()), 1)

    def test_a_locked_account_takes_nothing(self):
        with mock.patch.object(main, "_frozen", {"admin-1"}):
            self.assertEqual(self.send(event()).status_code, 423)
        self.assertEqual(self.inserts(), [])


class ClaudeReads(WithConnectorAuth, WithReadsFixture, V1Case):
    def setUp(self):
        super().setUp()
        self.conn.script.append(("FROM workouts", [("2026-12-26", STORED)]))

    def body(self, name, args=None):
        r = self.call_tool(args, name=name).json()["result"]
        self.assertFalse(r["isError"], r)
        return json.loads(r["content"][0]["text"])

    def test_a_huge_workout_does_not_push_out_the_food_log(self):
        self.conn.script[-1] = ("FROM workouts", [("2026-12-26", {**STORED, "note": "x" * api_v1.RESPONSE_CAP})])
        body = self.body("get_context", {"date": "2026-12-26"})
        self.assertEqual(body["workouts"], [])
        self.assertIn("shortened", body)
        self.assertIn("totals", body)

    def test_a_long_history_keeps_the_newest_and_says_so(self):
        big = {**STORED, "exercises": [{**STORED["exercises"][0], "name": f"barbell bench press {'x' * 4000}"}]}
        self.conn.script[-1] = ("FROM workouts", [(f"2026-12-{26 - i}", big) for i in range(20)])
        body = self.body("get_exercise_history", {"exercise": "bench"})
        self.assertEqual(body["history"][0]["date"], "2026-12-26")
        self.assertTrue(0 < len(body["history"]) < 20)
        self.assertIn("shortened", body)

    def error(self, name, args):
        return self.call_tool(args, name=name).json()["result"]["isError"]

    def test_get_context_carries_the_days_workouts_and_leaves_the_food_budget_alone(self):
        with_gym = self.body("get_context", {"date": "2026-12-26"})
        self.assertEqual(with_gym["workouts"][0]["name"], "Workout A")
        api_v1._read_cache.clear()
        self.conn.script[-1] = ("FROM workouts", [])
        without = self.body("get_context", {"date": "2026-12-26"})
        self.assertEqual(without["workouts"], [])
        self.assertEqual(with_gym["remaining"], without["remaining"])

    def test_get_workouts_range(self):
        out = self.body("get_workouts", {"from": "2026-12-01", "to": "2026-12-31"})
        self.assertEqual((out["workouts"][0]["date"], out["workouts"][0]["unit"]), ("2026-12-26", "kg"))
        params = [p for s, p in self.conn.executed if "FROM workouts" in s][0]
        self.assertEqual([str(p) for p in params], ["admin-1", "2026-12-01", "2026-12-31"])
        week = self.body("get_workouts", {"to": "2026-12-26"})
        self.assertEqual(week["from"], "2026-12-20")
        for args in ({"from": "2026-11-01", "to": "2026-12-31"}, {"from": "2026-12-27", "to": "2026-12-26"}, {"to": "x"}):
            self.assertTrue(self.error("get_workouts", args), args)

    def test_exercise_history_keeps_only_the_matching_exercise(self):
        out = self.body("get_exercise_history", {"exercise": " Bench "})
        self.assertEqual([e["name"] for e in out["history"][0]["exercises"]], ["barbell bench press"])
        for args in ({}, {"exercise": " x "}, {"exercise": 5}, {"exercise": "x" * 81}):
            self.assertTrue(self.error("get_exercise_history", args), args)

    def test_the_tools_are_listed_as_read_only(self):
        tools = {t["name"]: t for t in self.rpc({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}).json()["result"]["tools"]}
        for name in ("get_workouts", "get_exercise_history"):
            self.assertTrue(tools[name]["annotations"]["readOnlyHint"])
            self.assertIn("ONE dumbbell", tools[name]["description"])


class ExportSheet(unittest.TestCase):
    def test_workouts_get_a_sheet_only_when_there_are_any(self):
        self.assertEqual(len(export.tables(full_conn().cursor(), "u")), 4)
        conn = FakeConn([("FROM workouts", [("2026-12-26", STORED)]), *full_conn().script])
        name, header, rows = export.tables(conn.cursor(), "u")[-1]
        self.assertEqual(name, "Workouts")
        self.assertEqual([r[5] for r in rows], ["20 x 10 (warm-up); 80 x 5; 80 x 5, RIR 2", "L 10 x 8 / R 10 x 7", "45 s"])
        self.assertEqual([r[6] for r in rows], ["Yes", "", ""])
        self.assertTrue(all(len(r) == len(header) for r in rows))
        self.assertEqual(workouts.set_text({"minutes": 20.0, "speedKmh": 10.0, "incline": 3.0}), "20 min, 10 km/h, 3 % incline")

    def test_a_workout_without_exercises_keeps_its_row(self):
        conn = FakeConn([("FROM workouts", [("2026-12-26", {**STORED, "exercises": []})]), *full_conn().script])
        self.assertEqual(export.tables(conn.cursor(), "u")[-1][2],
                         [["2026-12-26", "Workout A", 60, "", "kg", "", "", "line1 line2"]])

    def test_account_deletion_wipes_workouts(self):
        self.assertIn("workouts", main._ACCOUNT_TABLES)


class ScanLabel(V1Case):
    LABEL = {"per_serving": {"size": "250 mL", "calories": 850, "protein": "9.3 g", "sodium": "105 mg"}}

    def setUp(self):
        super().setUp()
        main._scan_burst_log.clear()
        main._scan_id_cache.clear()
        self.conn.script += [("RETURNING (xmax = 0)", [(False,)]), ("SELECT count FROM api_usage", [(0,)])]

        async def gemini(contents, label=""):
            return json.dumps(self.LABEL)
        for target, value in (("gemini_client", object()), ("call_gemini_with_retry", gemini)):
            p = mock.patch.object(main, target, value)
            p.start()
            self.addCleanup(p.stop)

    def scan(self, body=None, ctype="image/jpeg", token=TOKEN, **headers):
        return self.client.post("/v1/scan-label", content=jpeg_bytes() if body is None else body,
                                headers={"Authorization": f"Bearer {token}", "Content-Type": ctype, **headers})

    def test_it_stores_no_result(self):
        self.scan()
        self.assertFalse([s for s, _ in self.conn.executed if "INSERT INTO image_records" in s])

    def test_it_counts_on_the_callers_day_like_the_app(self):
        day = (api_v1.melbourne_today() - api_v1.timedelta(days=1)).isoformat()
        self.assertEqual(self.scan(**{"X-Client-Date": day}).status_code, 200)
        self.assertIn(["user-1", day], [list(p) for s, p in self.conn.executed if "SELECT count FROM api_usage" in s])

    def test_an_invented_date_opens_no_new_allowance(self):
        today = main.date.today()
        for sent, used in (("2020-01-01", today), ("soon", today), (None, today), (str(today - main.timedelta(days=1)), today - main.timedelta(days=1))):
            self.assertEqual(main._usage_day(sent), used.isoformat(), sent)

    def test_at_the_limit_a_retry_passes_and_a_new_photo_never_does(self):
        self.scan()
        i = next(i for i, (k, _) in enumerate(self.conn.script) if k == "SELECT count FROM api_usage")
        self.conn.script[i] = ("SELECT count FROM api_usage", [(main.DAILY_LIMIT,)])
        with mock.patch.object(main, "notify_admin"), mock.patch.object(main, "send_push_to_user"):
            self.assertEqual(self.scan().status_code, 200)
            for _ in range(2):   # refused once is not "seen": the second try is refused too
                self.assertEqual(self.scan(jpeg_bytes(2, 2)).status_code, 429)

    def test_milligrams_of_a_gram_nutrient_are_converted(self):
        self.LABEL = {"per_serving": {"calories": 90, "protein": "500 mg", "fat": "<100mg", "carbohydrates": "12 g", "sodium": "105 mg"}}
        got = self.scan().json()["macros"]
        self.assertEqual((got["protein_g"], got["fat_g"], got["carbs_g"], got["sodium_mg"]), (0.5, 0.1, 12, 105))
        for text, to, want in (("less than 100 mg", "g", 0.1), ("~500 mg", "g", 0.5), ("<0.05 mg", "g", 0.00005), ("12", "g", 12),
                               ("9.3 grams", "g", 9.3), ("1,200 mg", "g", 1.2), ("400 milligrams", "mg", 400), ("0.2 g", "mg", 200)):
            got = api_v1.log_service._parse_num(api_v1._in_unit(text, to, to))
            self.assertAlmostEqual(got, want, msg=text)
        self.assertEqual(api_v1._in_unit("nil", "g", "g"), "nil")

    def test_a_decimal_comma_keeps_its_decimals(self):
        self.LABEL = {"per_100g": {"calories": "99,5", "sodium": "0,2 g", "sugars": "2,5 g", "fat": "0,125 g", "protein": "1,200 mg"}}
        got = self.scan().json()["macros"]
        self.assertEqual((got["calories"], got["sodium_mg"], got["sugars_g"], got["fat_g"], got["protein_g"]),
                         (99, 200, 2.5, 0.1, 1.2))   # energy is a whole number, as on every scan

    def test_a_serving_column_with_only_energy_loses_to_the_full_table(self):
        self.LABEL = {"per_serving": {"calories": 150}, "per_100g": {"calories": 500, "fat": "10 g", "protein": "5 g", "carbohydrates": "70 g"}}
        got = self.scan().json()
        self.assertEqual((got["basis"], got["macros"]["fat_g"]), ("per_100g", 10))
        self.LABEL = {"per_serving": {"calories": 150}}
        self.assertEqual(self.scan().json()["basis"], "per_serving")

    def test_energy_that_was_not_read_is_named(self):
        self.LABEL = {"per_serving": {"size": "30 g", "calories": 0, "fat": "10 g", "protein": "5 g"}}
        self.assertIn("calories", self.scan().json()["not_found"])

    def test_the_contract_names_the_photo_and_the_key(self):
        doc = api_v1.openapi_v1()
        op = doc["paths"]["/v1/scan-label"]["post"]
        self.assertIn("image/*", op["requestBody"]["content"])
        self.assertIn("labels:scan", op["description"])
        self.assertEqual(doc["components"]["securitySchemes"]["bearer"]["scheme"], "bearer")

    def test_a_token_reads_a_label_and_the_numbers_fit_an_entry(self):
        r = self.scan()
        self.assertEqual(r.status_code, 200, r.text)
        out = r.json()
        self.assertEqual((out["basis"], out["portion"]), ("per_serving", "250 mL"))
        api_v1.Macros.model_validate(out["macros"])   # POST /v1/entries takes them as they are
        self.assertEqual(out["macros"]["sodium_mg"], 105)
        users = [(s, p) for s, p in self.conn.executed if "INSERT INTO users" in s][0]
        self.assertEqual(users[1][:2], ["user-1", ""])
        self.assertIn("COALESCE(NULLIF(EXCLUDED.email, ''), users.email)", users[0])   # a token has no email: keep ours
        self.assertFalse([s for s, _ in self.conn.executed if "INSERT INTO daily_log" in s])

    def test_what_the_photo_did_not_show_is_named_and_not_made_up(self):
        out = self.scan().json()
        self.assertEqual(out["not_found"], ["carbs_g", "fat_g", "fibre_g", "sugars_g", "sat_fat_g"])
        self.assertNotIn("sugars_g", out["macros"])
        self.assertEqual(out["macros"]["fat_g"], 0)   # an entry needs it

    def test_a_photo_without_values_is_refused(self):
        for label in ({}, {"per_serving": {"size": "30 g"}}, {"per_serving": {"calories": 0}, "per_100g": {"calories": 0}},
                      {"per_serving": {"fat": "N/A"}}):
            self.LABEL = label
            r = self.scan()
            self.assertEqual((r.status_code, r.json()["error_type"]), (422, "no_label_found"), label)

    def test_a_serving_size_alone_does_not_hide_the_100g_numbers(self):
        for serving in ({"size": "30 g"}, {"size": "30 g", "calories": 0}):
            self.LABEL = {"per_serving": serving, "per_100g": {"calories": 380, "fat": "10 g"}}
            out = self.scan().json()
            self.assertEqual((out["basis"], out["portion"], out["macros"]["calories"]), ("per_100g", "100 g", 380))

    def test_a_real_zero_is_kept_and_an_unreadable_value_is_not_found(self):
        self.LABEL = {"per_serving": {"size": "250 mL", "calories": 0, "fat": "nil", "protein": "0 g", "sodium": "N/A"}}
        out = self.scan().json()
        self.assertEqual(out["macros"]["calories"], 0)
        self.assertTrue({"calories", "fat_g", "protein_g"}.isdisjoint(out["not_found"]))
        self.assertIn("sodium_mg", out["not_found"])
        self.assertNotIn("sodium_mg", out["macros"])

    def test_a_retry_of_the_same_photo_uses_one_scan(self):
        self.scan()
        self.scan()
        self.scan(jpeg_bytes(2, 2))   # another photo counts
        self.assertEqual(len([s for s, _ in self.conn.executed if "UPDATE api_usage SET count" in s]), 2)

    def test_only_an_access_key_scans_never_a_login_or_a_connected_app(self):
        with mock.patch.object(main, "get_user_id", lambda a=None, **k: "admin-1"):
            self.assertEqual(self.scan(token="a.login.jwt").status_code, 401)
        self.assertNotIn("labels:scan", api_v1.CONNECTOR_SCOPES)

    def test_a_blocked_ip_gets_no_more_guesses(self):
        for _ in range(21):
            self.scan(token="nsk_live_" + "B" * 43)
            self.conn.script[0] = ("resolve_api_token", [])
            api_v1._token_cache.clear()
        lookups = len(self.conn.executed)
        self.assertEqual(self.scan().status_code, 429)
        self.assertEqual(len(self.conn.executed), lookups)

    def test_a_bare_sodium_number_is_mg_and_a_long_portion_fits(self):
        for sodium, mg in ((105, 105), ("105", 105), ("0.2 g", 200), ("<5 mg", 5)):
            main._scan_burst_log.clear()
            api_v1._calls.clear()
            self.LABEL = {"per_serving": {"size": "1 cup (240 ml) prepared with skim milk, approx", "calories": 90, "sodium": sodium}}
            out = self.scan().json()
            self.assertEqual(out["macros"]["sodium_mg"], mg, sodium)
            api_v1.Item.model_validate({"name": "x", "portion": out["portion"], "macros": out["macros"]})

    def test_a_stranger_is_refused_before_the_photo_is_read(self):
        from starlette.requests import Request
        with mock.patch.object(Request, "body", side_effect=AssertionError("read the body")):
            self.assertEqual(self.scan(token="nope").status_code, 401)
            self.assertEqual(self.scan(token="nsk_live_short").status_code, 401)

    def test_it_needs_its_own_scope_and_a_token(self):
        others = [s for s in api_v1.SCOPES if s != "labels:scan"]
        self.conn.script[0] = ("resolve_api_token", [token_row(scopes=others)])
        self.assertEqual(self.scan().json()["error_type"], "insufficient_scope")
        self.assertEqual(self.scan(token="nope").status_code, 401)

    def test_what_is_not_a_photo_is_refused_before_the_paid_call(self):
        self.assertEqual(self.scan(b"{}", ctype="application/json").status_code, 415)
        self.assertEqual(self.scan(b"<html>").status_code, 415)
        self.assertEqual(self.scan(b"x" * (api_v1.SCAN_CAP + 1)).status_code, 413)
        self.assertFalse([s for s, _ in self.conn.executed if "api_usage" in s])   # no scan used

    def test_other_v1_routes_keep_the_json_rule_and_the_small_cap(self):
        h = {"Authorization": f"Bearer {TOKEN}", "Content-Type": "image/jpeg"}
        self.assertEqual(self.client.post("/v1/entries", content=b"x", headers=h).status_code, 415)
        self.assertEqual(self.client.post("/v1/entries", content=b"x" * (main.APP_BODY_CAP + 1), headers=h).status_code, 413)


if __name__ == "__main__":
    unittest.main()
