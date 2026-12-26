import sqlite3

from login import hash_password, login

conn = sqlite3.connect(":memory:")
conn.execute("CREATE TABLE users (username TEXT, password_hash TEXT, role TEXT)")
conn.execute("INSERT INTO users VALUES (?, ?, ?)", ("alice", hash_password("wonderland"), "admin"))

assert login(conn, "alice", "wonderland") == "admin"
assert login(conn, "alice", "wrong") is None
assert login(conn, "nobody", "wonderland") is None
print("ok")
