-- ---------------------------------------------------------------------------
-- AeroMind — PostgreSQL schema (PHASE 2)
--
-- GENERATED FILE. Do not edit.
--   Source:     app/memory/orm.py
--   Regenerate: python scripts/dump_schema.py
--   Generated:  2026-09-19
--
-- This file is for reading. The schema is created and evolved by Alembic:
--   alembic upgrade head
--
-- It is kept in the repository so the table design can be reviewed without
-- starting a database, and so schema changes show up as a readable diff in
-- code review rather than only as Python operations in a migration.
-- ---------------------------------------------------------------------------


CREATE TABLE drones (
	id VARCHAR(32) NOT NULL, 
	name VARCHAR(64) NOT NULL, 
	status VARCHAR(32) NOT NULL, 
	battery FLOAT NOT NULL, 
	latitude FLOAT NOT NULL, 
	longitude FLOAT NOT NULL, 
	capabilities TEXT[] DEFAULT '{}' NOT NULL, 
	current_mission VARCHAR(32), 
	home_site_id VARCHAR(32), 
	health JSONB DEFAULT '{}' NOT NULL, 
	last_seen TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL, 
	CONSTRAINT pk_drones PRIMARY KEY (id), 
	CONSTRAINT ck_drones_battery_range CHECK (battery >= 0 AND battery <= 100), 
	CONSTRAINT ck_drones_drone_status CHECK (status IN ('AVAILABLE', 'ASSIGNED', 'ACTIVE', 'WARNING', 'RETURNING', 'LANDED', 'CHARGING', 'MAINTENANCE_REQUIRED'))
);

CREATE INDEX ix_drones_status ON drones (status);

CREATE TABLE missions (
	id VARCHAR(32) NOT NULL, 
	name VARCHAR(128) NOT NULL, 
	priority VARCHAR(32) NOT NULL, 
	status VARCHAR(32) NOT NULL, 
	assigned_drone VARCHAR(32), 
	progress FLOAT DEFAULT '0' NOT NULL, 
	remaining_work FLOAT GENERATED ALWAYS AS (100 - progress) STORED NOT NULL, 
	target_lat FLOAT NOT NULL, 
	target_lon FLOAT NOT NULL, 
	required_capabilities TEXT[] DEFAULT '{}' NOT NULL, 
	estimated_duration_minutes FLOAT DEFAULT '30' NOT NULL, 
	deadline TIMESTAMP WITH TIME ZONE, 
	resume_point VARCHAR(64), 
	previous_drones TEXT[] DEFAULT '{}' NOT NULL, 
	created_at TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL, 
	completed_at TIMESTAMP WITH TIME ZONE, 
	CONSTRAINT pk_missions PRIMARY KEY (id), 
	CONSTRAINT ck_missions_progress_range CHECK (progress >= 0 AND progress <= 100), 
	CONSTRAINT ck_missions_mission_priority CHECK (priority IN ('LOW', 'NORMAL', 'HIGH', 'CRITICAL')), 
	CONSTRAINT ck_missions_mission_status CHECK (status IN ('PENDING', 'ACTIVE', 'INTERRUPTED', 'RECOVERING', 'RESUMED', 'COMPLETED')), 
	CONSTRAINT fk_missions_assigned_drone_drones FOREIGN KEY(assigned_drone) REFERENCES drones (id) ON DELETE SET NULL
);

CREATE INDEX ix_missions_assigned_drone ON missions (assigned_drone);
CREATE INDEX ix_missions_status ON missions (status);

CREATE TABLE mission_checkpoints (
	id BIGSERIAL NOT NULL, 
	mission_id VARCHAR(32) NOT NULL, 
	label VARCHAR(64) NOT NULL, 
	progress FLOAT NOT NULL, 
	latitude FLOAT NOT NULL, 
	longitude FLOAT NOT NULL, 
	note TEXT, 
	created_at TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL, 
	CONSTRAINT pk_mission_checkpoints PRIMARY KEY (id), 
	CONSTRAINT fk_mission_checkpoints_mission_id_missions FOREIGN KEY(mission_id) REFERENCES missions (id) ON DELETE CASCADE
);

CREATE INDEX ix_checkpoints_mission_created ON mission_checkpoints (mission_id, created_at);

CREATE TABLE incidents (
	id VARCHAR(32) NOT NULL, 
	mission_id VARCHAR(32), 
	drone_id VARCHAR(32) NOT NULL, 
	type VARCHAR(32) NOT NULL, 
	severity VARCHAR(32) NOT NULL, 
	confidence FLOAT NOT NULL, 
	status VARCHAR(32) NOT NULL, 
	latitude FLOAT, 
	longitude FLOAT, 
	evidence JSONB DEFAULT '{}' NOT NULL, 
	image_path TEXT, 
	detected_at TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL, 
	resolved_at TIMESTAMP WITH TIME ZONE, 
	CONSTRAINT pk_incidents PRIMARY KEY (id), 
	CONSTRAINT ck_incidents_confidence_range CHECK (confidence >= 0 AND confidence <= 1), 
	CONSTRAINT fk_incidents_mission_id_missions FOREIGN KEY(mission_id) REFERENCES missions (id) ON DELETE SET NULL, 
	CONSTRAINT fk_incidents_drone_id_drones FOREIGN KEY(drone_id) REFERENCES drones (id) ON DELETE CASCADE, 
	CONSTRAINT ck_incidents_incident_type CHECK (type IN ('LOW_BATTERY', 'GPS_DEGRADED', 'COMMUNICATION_LOST', 'OBSTACLE_DETECTED', 'DRONE_FAILURE', 'EQUIPMENT_DAMAGE', 'UNUSUAL_ACTIVITY')), 
	CONSTRAINT ck_incidents_incident_severity CHECK (severity IN ('INFO', 'WARNING', 'CRITICAL')), 
	CONSTRAINT ck_incidents_incident_status CHECK (status IN ('OPEN', 'ANALYZING', 'AWAITING_APPROVAL', 'RESOLVED', 'FAILED'))
);

CREATE INDEX ix_incidents_drone_detected ON incidents (drone_id, detected_at);
CREATE INDEX ix_incidents_status ON incidents (status);
CREATE INDEX ix_incidents_type_detected ON incidents (type, detected_at);

CREATE TABLE decisions (
	id BIGSERIAL NOT NULL, 
	incident_id VARCHAR(32) NOT NULL, 
	action VARCHAR(64) NOT NULL, 
	arguments JSONB DEFAULT '{}' NOT NULL, 
	reason TEXT NOT NULL, 
	confidence FLOAT NOT NULL, 
	selected_drone VARCHAR(32), 
	safety_verdict VARCHAR(32), 
	safety_checks JSONB DEFAULT '{}' NOT NULL, 
	rag_sources TEXT[] DEFAULT '{}' NOT NULL, 
	langsmith_run_id VARCHAR(64), 
	created_at TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL, 
	CONSTRAINT pk_decisions PRIMARY KEY (id), 
	CONSTRAINT ck_decisions_confidence_range CHECK (confidence >= 0 AND confidence <= 1), 
	CONSTRAINT fk_decisions_incident_id_incidents FOREIGN KEY(incident_id) REFERENCES incidents (id) ON DELETE CASCADE, 
	CONSTRAINT fk_decisions_selected_drone_drones FOREIGN KEY(selected_drone) REFERENCES drones (id) ON DELETE SET NULL
);

CREATE INDEX ix_decisions_incident ON decisions (incident_id);

CREATE TABLE actions (
	id BIGSERIAL NOT NULL, 
	decision_id BIGINT NOT NULL, 
	tool_name VARCHAR(64) NOT NULL, 
	arguments JSONB DEFAULT '{}' NOT NULL, 
	status VARCHAR(32) NOT NULL, 
	result JSONB DEFAULT '{}' NOT NULL, 
	created_at TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL, 
	CONSTRAINT pk_actions PRIMARY KEY (id), 
	CONSTRAINT fk_actions_decision_id_decisions FOREIGN KEY(decision_id) REFERENCES decisions (id) ON DELETE CASCADE
);

CREATE INDEX ix_actions_decision ON actions (decision_id);

CREATE TABLE recovery_history (
	id BIGSERIAL NOT NULL, 
	incident_id VARCHAR(32), 
	mission_id VARCHAR(32), 
	failed_drone VARCHAR(32), 
	replacement_drone VARCHAR(32), 
	resume_point VARCHAR(64), 
	outcome VARCHAR(32) NOT NULL, 
	recovery_seconds FLOAT, 
	created_at TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL, 
	CONSTRAINT pk_recovery_history PRIMARY KEY (id), 
	CONSTRAINT fk_recovery_history_incident_id_incidents FOREIGN KEY(incident_id) REFERENCES incidents (id) ON DELETE SET NULL, 
	CONSTRAINT fk_recovery_history_mission_id_missions FOREIGN KEY(mission_id) REFERENCES missions (id) ON DELETE SET NULL, 
	CONSTRAINT fk_recovery_history_failed_drone_drones FOREIGN KEY(failed_drone) REFERENCES drones (id) ON DELETE SET NULL, 
	CONSTRAINT fk_recovery_history_replacement_drone_drones FOREIGN KEY(replacement_drone) REFERENCES drones (id) ON DELETE SET NULL
);

CREATE INDEX ix_recovery_failed_drone ON recovery_history (failed_drone);
CREATE INDEX ix_recovery_mission_created ON recovery_history (mission_id, created_at);

CREATE TABLE maintenance_events (
	id BIGSERIAL NOT NULL, 
	drone_id VARCHAR(32) NOT NULL, 
	reason TEXT NOT NULL, 
	severity VARCHAR(32) NOT NULL, 
	status VARCHAR(32) NOT NULL, 
	evidence JSONB DEFAULT '{}' NOT NULL, 
	acknowledged BOOLEAN DEFAULT 'false' NOT NULL, 
	created_at TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL, 
	resolved_at TIMESTAMP WITH TIME ZONE, 
	CONSTRAINT pk_maintenance_events PRIMARY KEY (id), 
	CONSTRAINT fk_maintenance_events_drone_id_drones FOREIGN KEY(drone_id) REFERENCES drones (id) ON DELETE CASCADE
);

CREATE INDEX ix_maintenance_drone_created ON maintenance_events (drone_id, created_at);
