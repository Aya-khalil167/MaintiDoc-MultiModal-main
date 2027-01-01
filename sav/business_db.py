"""PostgreSQL pour le domaine maintenance. Les enregistrements de démonstration sont marqués simulés."""
from __future__ import annotations

import json
import os
import threading
from datetime import date
from pathlib import Path

import psycopg2
from psycopg2.extras import Json, RealDictCursor

from config import PG

_LOCK = threading.Lock()
_READY = False
DATA_DIR = Path(__file__).resolve().parent / "data"


def enabled() -> bool:
    return os.getenv("MAINTIDOC_STORAGE", "postgres").strip().lower() == "postgres"


def _connect():
    return psycopg2.connect(**PG, connect_timeout=5)


def ensure_schema() -> None:
    """Crée les tables sans supprimer de données et importe le jeu de démonstration une seule fois."""
    global _READY
    if _READY:
        return
    with _LOCK:
        if _READY:
            return
        with _connect() as conn, conn.cursor() as cur:
            cur.execute("""
                CREATE TABLE IF NOT EXISTS maintenance_equipment (
                    equipment_id TEXT PRIMARY KEY, product TEXT NOT NULL, family TEXT NOT NULL DEFAULT 'autre',
                    purchase_date DATE, warranty_months INTEGER NOT NULL DEFAULT 0,
                    simulated BOOLEAN NOT NULL DEFAULT TRUE, metadata JSONB NOT NULL DEFAULT '{}'::jsonb
                );
                CREATE TABLE IF NOT EXISTS maintenance_users (
                    username TEXT PRIMARY KEY, role TEXT NOT NULL, password_salt TEXT, password_hash TEXT,
                    simulated BOOLEAN NOT NULL DEFAULT TRUE
                );
                ALTER TABLE maintenance_users ADD COLUMN IF NOT EXISTS password_salt TEXT;
                ALTER TABLE maintenance_users ADD COLUMN IF NOT EXISTS password_hash TEXT;
                CREATE TABLE IF NOT EXISTS maintenance_permissions (
                    role TEXT NOT NULL, permission TEXT NOT NULL, simulated BOOLEAN NOT NULL DEFAULT TRUE,
                    PRIMARY KEY(role,permission)
                );
                CREATE TABLE IF NOT EXISTS maintenance_interventions (
                    intervention_id BIGSERIAL PRIMARY KEY, equipment_id TEXT NOT NULL REFERENCES maintenance_equipment(equipment_id),
                    occurred_on DATE NOT NULL, kind TEXT NOT NULL, description TEXT NOT NULL,
                    technician TEXT NOT NULL, status TEXT NOT NULL, simulated BOOLEAN NOT NULL DEFAULT TRUE
                );
                CREATE TABLE IF NOT EXISTS maintenance_tickets (
                    ticket_id TEXT PRIMARY KEY, equipment_id TEXT NOT NULL REFERENCES maintenance_equipment(equipment_id),
                    title TEXT NOT NULL, description TEXT NOT NULL, content_hash TEXT NOT NULL,
                    status TEXT NOT NULL, approved_by TEXT, payload JSONB NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT now(), decided_at TIMESTAMPTZ,
                    simulated BOOLEAN NOT NULL DEFAULT TRUE
                );
                CREATE SEQUENCE IF NOT EXISTS maintenance_ticket_number_seq;
                CREATE UNIQUE INDEX IF NOT EXISTS maintenance_ticket_active_hash
                  ON maintenance_tickets(content_hash) WHERE status IN ('en_attente_validation', 'ouvert');
                CREATE TABLE IF NOT EXISTS maintenance_confirmations (
                    confirmation_id BIGSERIAL PRIMARY KEY, ticket_id TEXT NOT NULL REFERENCES maintenance_tickets(ticket_id),
                    token_sha256 TEXT NOT NULL UNIQUE, approved_by TEXT NOT NULL, expires_at TIMESTAMPTZ NOT NULL,
                    used_at TIMESTAMPTZ, cancelled_at TIMESTAMPTZ
                );
            """)
        _seed_demo()
        _READY = True


def _seed_demo() -> None:
    warranties_path = DATA_DIR / "garanties.json"
    interventions_path = DATA_DIR / "interventions.json"
    users_path = DATA_DIR / "utilisateurs.json"
    warranties = json.loads(warranties_path.read_text(encoding="utf-8")) if warranties_path.exists() else []
    interventions = json.loads(interventions_path.read_text(encoding="utf-8")) if interventions_path.exists() else []
    users = json.loads(users_path.read_text(encoding="utf-8")) if users_path.exists() else {}
    accounts_path = DATA_DIR / "comptes.json"
    accounts = json.loads(accounts_path.read_text(encoding="utf-8")) if accounts_path.exists() else {}
    # Ces ajouts sont explicitement des appareils de simulation, distincts des manuels du corpus.
    industrial_demo = [
        {"numero_serie": "MTR-SIM-001", "produit": "Moteur asynchrone simulé 15 kW", "family": "moteur_electrique"},
        {"numero_serie": "PMP-SIM-001", "produit": "Pompe centrifuge simulée 30 m3/h", "family": "pompe"},
        {"numero_serie": "PMP-SIM-002", "produit": "Pompe de relevage simulée", "family": "pompe"},
    ]
    with _connect() as conn, conn.cursor() as cur:
        cur.execute("SELECT count(*) FROM maintenance_equipment")
        if cur.fetchone()[0] == 0:
            for item in warranties:
                cur.execute("""INSERT INTO maintenance_equipment
                    (equipment_id, product, family, purchase_date, warranty_months, simulated, metadata)
                    VALUES (%s,%s,%s,%s,%s,TRUE,%s) ON CONFLICT DO NOTHING""",
                    (item["numero_serie"], item["produit"], "equipement_simule", item.get("date_achat"),
                     item.get("duree_garantie_mois", 0), Json(item)))
            for item in industrial_demo:
                cur.execute("""INSERT INTO maintenance_equipment
                    (equipment_id, product, family, simulated, metadata) VALUES (%s,%s,%s,TRUE,%s)
                    ON CONFLICT DO NOTHING""",
                    (item["numero_serie"], item["produit"], item["family"], Json({"source": "jeu de simulation"})))
        from sav.securite import PERMISSIONS
        for role, actions in PERMISSIONS.items():
            for action in actions:
                cur.execute("""INSERT INTO maintenance_permissions(role,permission,simulated) VALUES (%s,%s,TRUE)
                               ON CONFLICT DO NOTHING""", (role, action))
        for username, role in users.items():
            account = accounts.get(username) or {}
            cur.execute("""INSERT INTO maintenance_users(username,role,password_salt,password_hash,simulated)
                           VALUES (%s,%s,%s,%s,TRUE)
                           ON CONFLICT(username) DO UPDATE SET role=EXCLUDED.role,
                             password_salt=COALESCE(EXCLUDED.password_salt,maintenance_users.password_salt),
                             password_hash=COALESCE(EXCLUDED.password_hash,maintenance_users.password_hash)""",
                        (username, role, account.get("sel"), account.get("hash")))
        cur.execute("SELECT count(*) FROM maintenance_interventions")
        if cur.fetchone()[0] == 0:
            for item in interventions:
                cur.execute("""INSERT INTO maintenance_interventions
                    (equipment_id,occurred_on,kind,description,technician,status,simulated)
                    VALUES (%s,%s,%s,%s,%s,%s,TRUE) ON CONFLICT DO NOTHING""",
                    (item["numero_serie"], item["date"], item["type"], item["description"],
                     item["technicien"], item["statut"]))


    # Preserve legacy JSON tickets in PostgreSQL; the original file is never deleted or rewritten.
    legacy_path = DATA_DIR / "tickets.json"
    legacy_tickets = json.loads(legacy_path.read_text(encoding="utf-8")) if legacy_path.exists() else []
    if legacy_tickets:
        from sav.securite import empreinte_contenu
        with _connect() as conn, conn.cursor() as cur:
            for original in legacy_tickets:
                ticket = dict(original)
                equipment_id = (ticket.get("equipment_id") or ticket.get("numero_serie") or "").strip().upper()
                if not equipment_id:
                    continue
                ticket["equipment_id"] = ticket["numero_serie"] = equipment_id
                ticket.setdefault("description", "")
                ticket.setdefault("title", ticket["description"][:60])
                ticket.setdefault("content_hash", empreinte_contenu(equipment_id, ticket["title"], ticket["description"]))
                if ticket.get("statut") == "valide":
                    ticket["statut"] = "ouvert"
                ticket.setdefault("statut", "ouvert")
                cur.execute("""INSERT INTO maintenance_equipment
                    (equipment_id,product,family,simulated,metadata) VALUES (%s,%s,'legacy',TRUE,%s)
                    ON CONFLICT(equipment_id) DO NOTHING""",
                    (equipment_id, "?quipement import? depuis les tickets existants",
                     Json({"source": "migration tickets.json"})))
                cur.execute("""INSERT INTO maintenance_tickets
                    (ticket_id,equipment_id,title,description,content_hash,status,approved_by,payload,
                     created_at,decided_at,simulated)
                    VALUES (%s,%s,%s,%s,%s,%s,%s,%s,COALESCE(%s::timestamptz,now()),%s::timestamptz,TRUE)
                    ON CONFLICT(ticket_id) DO NOTHING""",
                    (ticket["id"],equipment_id,ticket["title"],ticket["description"],ticket["content_hash"],
                     ticket["statut"],ticket.get("approuve_par"),Json(ticket),ticket.get("cree_le"),
                     ticket.get("decide_le")))
            cur.execute("""SELECT COALESCE(MAX(NULLIF(regexp_replace(ticket_id,'[^0-9]','','g'),'')::bigint),0)
                           FROM maintenance_tickets""")
            highest_id = cur.fetchone()[0]
            if highest_id:
                cur.execute("SELECT setval('maintenance_ticket_number_seq',%s,TRUE)", (highest_id,))


def get_equipment(equipment_id: str) -> dict | None:
    ensure_schema()
    with _connect() as conn, conn.cursor(cursor_factory=RealDictCursor) as cur:
        cur.execute("SELECT * FROM maintenance_equipment WHERE equipment_id=%s", (equipment_id.strip().upper(),))
        row = cur.fetchone()
        return dict(row) if row else None


def list_equipment() -> list[dict]:
    ensure_schema()
    with _connect() as conn, conn.cursor(cursor_factory=RealDictCursor) as cur:
        cur.execute("SELECT * FROM maintenance_equipment ORDER BY equipment_id")
        return [dict(row) for row in cur.fetchall()]


def list_users() -> list[dict]:
    ensure_schema()
    with _connect() as conn, conn.cursor(cursor_factory=RealDictCursor) as cur:
        cur.execute("SELECT username,role,simulated FROM maintenance_users ORDER BY username")
        return [dict(row) for row in cur.fetchall()]


def equipment_history(equipment_id: str) -> list[dict]:
    ensure_schema()
    with _connect() as conn, conn.cursor(cursor_factory=RealDictCursor) as cur:
        cur.execute("""SELECT occurred_on AS date,kind AS type,description,technician,status
                       FROM maintenance_interventions WHERE equipment_id=%s ORDER BY occurred_on DESC""",
                    (equipment_id.strip().upper(),))
        return [dict(row) for row in cur.fetchall()]


def list_tickets() -> list[dict]:
    ensure_schema()
    with _connect() as conn, conn.cursor(cursor_factory=RealDictCursor) as cur:
        cur.execute("SELECT payload FROM maintenance_tickets ORDER BY created_at,ticket_id")
        return [dict(row["payload"]) for row in cur.fetchall()]


def create_draft(ticket: dict) -> dict:
    """Advisory lock par empreinte + index partiel: deux requêtes simultanées ne créent pas deux tickets actifs."""
    ensure_schema()
    with _connect() as conn, conn.cursor(cursor_factory=RealDictCursor) as cur:
        cur.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s,0))", (ticket["content_hash"],))
        cur.execute("""SELECT payload FROM maintenance_tickets WHERE content_hash=%s
                       AND status IN ('en_attente_validation','ouvert') LIMIT 1""", (ticket["content_hash"],))
        existing = cur.fetchone()
        if existing:
            return dict(existing["payload"]) | {"doublon": True}
        cur.execute("SELECT nextval('maintenance_ticket_number_seq')")
        ticket["id"] = f"T-{cur.fetchone()['nextval']:04d}"
        cur.execute("""INSERT INTO maintenance_tickets
          (ticket_id,equipment_id,title,description,content_hash,status,payload,simulated)
          VALUES (%s,%s,%s,%s,%s,%s,%s,TRUE)""",
          (ticket["id"],ticket["equipment_id"],ticket["title"],ticket["description"],
           ticket["content_hash"],ticket["statut"],Json(ticket)))
    return ticket


def save_ticket(ticket: dict) -> None:
    ensure_schema()
    with _connect() as conn, conn.cursor() as cur:
        cur.execute("""UPDATE maintenance_tickets SET title=%s,description=%s,content_hash=%s,status=%s,
          approved_by=%s,decided_at=CASE WHEN %s IS NULL THEN decided_at ELSE now() END,payload=%s
          WHERE ticket_id=%s""",
          (ticket["title"],ticket["description"],ticket["content_hash"],ticket["statut"],
           ticket.get("approuve_par"),ticket.get("decide_le"),Json(ticket),ticket["id"]))


def save_confirmation(ticket_id: str, token_sha256: str, username: str, expires_at_epoch: int) -> None:
    ensure_schema()
    with _connect() as conn, conn.cursor() as cur:
        cur.execute("""INSERT INTO maintenance_confirmations
          (ticket_id,token_sha256,approved_by,expires_at)
          VALUES (%s,%s,%s,to_timestamp(%s)) ON CONFLICT(token_sha256) DO NOTHING""",
          (ticket_id,token_sha256,username,expires_at_epoch))


def mark_confirmation_used(token_sha256: str) -> None:
    ensure_schema()
    with _connect() as conn, conn.cursor() as cur:
        cur.execute("""UPDATE maintenance_confirmations SET used_at=COALESCE(used_at,now())
                       WHERE token_sha256=%s AND expires_at>=now() AND cancelled_at IS NULL""", (token_sha256,))



def user_roles() -> dict[str, str]:
    ensure_schema()
    with _connect() as conn, conn.cursor() as cur:
        cur.execute("SELECT username,role FROM maintenance_users")
        return dict(cur.fetchall())


def user_credentials(username: str) -> dict | None:
    ensure_schema()
    with _connect() as conn, conn.cursor(cursor_factory=RealDictCursor) as cur:
        cur.execute("SELECT password_salt,password_hash FROM maintenance_users WHERE username=%s", (username,))
        row = cur.fetchone()
        return dict(row) if row and row["password_salt"] and row["password_hash"] else None


def save_user_credentials(username: str, salt: str, password_hash: str) -> None:
    ensure_schema()
    with _connect() as conn, conn.cursor() as cur:
        cur.execute("""UPDATE maintenance_users SET password_salt=%s,password_hash=%s WHERE username=%s""",
                    (salt,password_hash,username))
        if cur.rowcount != 1:
            raise ValueError(f"Utilisateur inconnu: {username}")


def role_permissions(role: str) -> set[str]:
    ensure_schema()
    with _connect() as conn, conn.cursor() as cur:
        cur.execute("SELECT permission FROM maintenance_permissions WHERE role=%s", (role,))
        return {row[0] for row in cur.fetchall()}


def cancel_confirmations(ticket_id: str) -> None:
    ensure_schema()
    with _connect() as conn, conn.cursor() as cur:
        cur.execute("""UPDATE maintenance_confirmations SET cancelled_at=COALESCE(cancelled_at,now())
                       WHERE ticket_id=%s AND used_at IS NULL""", (ticket_id,))
