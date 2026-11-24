"""Offline recovery after ALL old P/D clients and ALL native reads on both nodes have drained."""

import argparse, fcntl, sqlite3
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--confirmed-all-old-io-drained", action="store_true", required=True
    )
    parser.add_argument("database", type=Path)
    file = parser.parse_args().database.resolve(strict=True)
    with open(str(file) + ".lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        db = sqlite3.connect(file.as_uri() + "?mode=rw", uri=True)
        with db:
            if db.execute("UPDATE state SET drained=1 WHERE id=1").rowcount != 1:
                raise RuntimeError("Unknown FULL directory state")
        db.close()
        # Unknown pending writes remain isolated, including after a clean reader drain.
    print(
        "Next startup may recover retired reader slots; outstanding write reservations are preserved."
    )


if __name__ == "__main__":
    main()
