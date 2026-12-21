-- Run with psql as the isolated cluster administrator before 0038.
\set ON_ERROR_STOP on
BEGIN;
DO $$
BEGIN
  IF current_database() NOT IN ('cdp_v5_dev','cdp_v5_prod','cdp_v5_s6_check') OR
     current_user <> 'cdp_v5_bootstrap' THEN
    RAISE EXCEPTION 'V5 bootstrap target required';
  END IF;
  CREATE ROLE cdp_v5_worker LOGIN NOINHERIT NOSUPERUSER NOCREATEDB
    NOCREATEROLE NOREPLICATION NOBYPASSRLS;
  EXECUTE format('GRANT CONNECT ON DATABASE %I TO cdp_v5_worker',current_database());
END $$;
GRANT USAGE ON SCHEMA public TO cdp_v5_worker;
COMMIT;
-- Set the password separately with psql \password cdp_v5_worker.
