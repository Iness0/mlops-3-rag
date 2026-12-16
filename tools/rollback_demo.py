import json
import os
import uuid

import httpx
import psycopg

from app.evaluation import create_database, db_name, drop_database, port, start_server, stop


def main():
    database = db_name()
    process = None
    created = False
    try:
        create_database(database)
        created = True
        env = dict(os.environ, PGDATABASE=database)
        bind_port = port()
        token = env.get("TOKEN_ALICE", "")
        if not token:
            raise RuntimeError("TOKEN_ALICE is not configured")
        headers = {"Authorization": "Bearer " + token}
        base = f"http://127.0.0.1:{bind_port}"
        observations = []
        conversation_id = None
        for config in ("baseline", "candidate", "baseline"):
            env["AGENT_CONFIG"] = f"/app/config/{config}.toml"
            process = start_server("app.main:app", bind_port, env)
            with httpx.Client(timeout=10) as client:
                if conversation_id is None:
                    response = client.post(base + "/conversations", headers=headers)
                    response.raise_for_status()
                    conversation_id = response.json()["id"]
                    with psycopg.connect(host=env.get("PGHOST", "postgres"), dbname=database,
                                         user=env.get("PGUSER", "nimbusdesk"), password=env.get("PGPASSWORD", "")) as db:
                        db.execute("INSERT INTO messages (id, conversation_id, role, content) VALUES (%s, %s, %s, %s)",
                                   (uuid.uuid4(), conversation_id, "user", "Synthetic rollback check"))
                response = client.get(f"{base}/conversations/{conversation_id}/messages", headers=headers)
                response.raise_for_status()
                messages = response.json()
                observations.append({"config": config, "status": response.status_code,
                                     "message_count": len(messages),
                                     "synthetic_message_present": any(m["content"] == "Synthetic rollback check" for m in messages)})
            stop(process)
            process = None
        if not all(item["synthetic_message_present"] for item in observations):
            raise RuntimeError("Conversation changed during the switch")
        print(json.dumps({"conversation_id": conversation_id, "setup": "one synthetic message inserted directly in test DB",
                          "observations": observations}, ensure_ascii=False))
    finally:
        stop(process)
        if created:
            drop_database(database)


if __name__ == "__main__":
    main()
