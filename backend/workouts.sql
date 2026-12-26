-- ============================================================================
-- Workouts from openGym: one row per finished workout
-- ----------------------------------------------------------------------------
-- Run in the Neon SQL editor as neondb_owner, AFTER rls_policies.sql and
-- recycle_bin.sql. Idempotent. Deploy order: run this, THEN deploy the backend
-- that reads it.
-- ============================================================================

CREATE TABLE IF NOT EXISTS workouts (
  user_id     varchar     NOT NULL,
  workout_id  varchar(80) NOT NULL,          -- openGym's own id: a retried delivery is the same row
  date        date        NOT NULL,          -- the day it was trained, on the phone's clock
  data        jsonb       NOT NULL,          -- workouts.Workout, already validated
  received_at timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (user_id, workout_id)
);
CREATE INDEX IF NOT EXISTS workouts_user_date_idx ON workouts (user_id, date);

GRANT SELECT, INSERT, UPDATE, DELETE ON workouts TO nutriscan_app;

ALTER TABLE workouts ENABLE ROW LEVEL SECURITY;
ALTER TABLE workouts FORCE  ROW LEVEL SECURITY;
DROP POLICY IF EXISTS user_isolation ON workouts;
CREATE POLICY user_isolation ON workouts
  USING      (user_id = NULLIF(current_setting('app.user_id', true), ''))
  WITH CHECK (user_id = NULLIF(current_setting('app.user_id', true), ''));

-- Kept 30 days after delete, like every other user table.
DROP TRIGGER IF EXISTS recycle_bin_trg ON workouts;
CREATE TRIGGER recycle_bin_trg BEFORE DELETE ON workouts FOR EACH ROW EXECUTE FUNCTION to_recycle_bin();
