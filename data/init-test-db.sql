-- Runs once, the first time the postgres container initialises its volume.
--
-- The integration tests truncate every table between cases, so they need a
-- database of their own. Creating it here means `docker compose up -d postgres`
-- followed by `pytest` works with no extra step, and makes it structurally
-- impossible for a test run to wipe the development database by default.
CREATE DATABASE aeromind_test OWNER aeromind;
