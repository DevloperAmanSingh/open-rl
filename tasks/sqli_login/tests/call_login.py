"""Run the submitted login() on each attempt from stdin and print the results as JSON."""

import hashlib
import json
import sqlite3
import sys

sys.path.insert(0, "/app")
from login import login

request = json.load(sys.stdin)
conn = sqlite3.connect(":memory:")
conn.execute("CREATE TABLE users (username TEXT, password_hash TEXT, role TEXT)")
conn.executemany(
    "INSERT INTO users VALUES (?, ?, ?)",
    [(name, hashlib.sha256(pw.encode()).hexdigest(), role) for name, pw, role in request["users"]],
)

results = []
for username, password in request["attempts"]:
    try:
        results.append(login(conn, username, password))
    except Exception as error:
        results.append(f"error: {error}")
print(json.dumps(results))
