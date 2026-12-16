import os
from pathlib import Path

from domain_service.store import Store


def main():
    path = os.environ.get("DOMAIN_DB_PATH", "/data/domain.sqlite3")
    fixture = Path(os.environ.get("DOMAIN_FIXTURE", "/app/data/service_state.json"))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Store(path).seed(fixture)
    print("Domain fixtures loaded; existing records retained.")


if __name__ == "__main__":
    main()
