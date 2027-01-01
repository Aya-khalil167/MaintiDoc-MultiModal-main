"""Real PostgreSQL checks; run with $env:MAINTIDOC_TEST_POSTGRES='1'."""
from __future__ import annotations

import os
import uuid

import psycopg2
import pytest

from config import PG
from sav import business_db as B
from sav import maintenance as M
from sav import securite as S

pytestmark = pytest.mark.skipif(
    os.getenv("MAINTIDOC_TEST_POSTGRES") != "1",
    reason="requires the real local PostgreSQL service",
)


def test_seeded_equipment_users_roles_and_history():
    equipment = B.list_equipment()
    assert {x["equipment_id"] for x in equipment} >= {"MTR-SIM-001", "PMP-SIM-001", "PMP-SIM-002"}
    assert all(x["simulated"] for x in equipment)
    assert B.user_roles()["aya"] == "technicien"
    assert "approuver" in B.role_permissions("technicien")
    assert "approuver" not in B.role_permissions("lecteur")
    assert M.get_equipment_history("SN-1001")


def test_real_postgres_ticket_confirmation_cancel_and_idempotence():
    suffix = uuid.uuid4().hex
    classify = lambda _: {"categorie": "maintenance", "priorite": "basse",
                          "bloquant": False, "valide": True}
    created = []
    try:
        draft = M.preparer_ticket("MTR-SIM-001", f"PG smoke approve {suffix}", classer=classify)
        created.append(draft["id"])
        token = M.approuver_brouillon(draft["id"], "aya")
        opened = M.create_ticket(draft["equipment_id"], draft["title"], draft["description"], token)
        replay = M.create_ticket(draft["equipment_id"], draft["title"], draft["description"], token)
        assert opened["statut"] == M.OUVERT
        assert replay["doublon"] is True

        cancelled = M.preparer_ticket("MTR-SIM-001", f"PG smoke cancel {suffix}", classer=classify)
        created.append(cancelled["id"])
        cancel_token = M.approuver_brouillon(cancelled["id"], "aya")
        assert M.annuler_brouillon(cancelled["id"], "aya")["statut"] == M.ANNULE
        with pytest.raises(S.JetonInvalide):
            M.create_ticket(cancelled["equipment_id"], cancelled["title"],
                            cancelled["description"], cancel_token)

        with psycopg2.connect(**PG) as conn, conn.cursor() as cur:
            cur.execute("""SELECT used_at IS NOT NULL, cancelled_at IS NOT NULL
                           FROM maintenance_confirmations WHERE ticket_id=ANY(%s) ORDER BY confirmation_id""",
                        (created,))
            states = cur.fetchall()
        assert states == [(True, False), (False, True)]
    finally:
        if created:
            with psycopg2.connect(**PG) as conn, conn.cursor() as cur:
                cur.execute("DELETE FROM maintenance_confirmations WHERE ticket_id=ANY(%s)", (created,))
                cur.execute("DELETE FROM maintenance_tickets WHERE ticket_id=ANY(%s)", (created,))

