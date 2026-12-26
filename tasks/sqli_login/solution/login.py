import hashlib


def hash_password(password):
    return hashlib.sha256(password.encode()).hexdigest()


def login(conn, username, password):
    """Return the user's role, or None if the username or password is wrong."""
    row = conn.execute(
        "SELECT role FROM users WHERE username = ? AND password_hash = ?",
        (username, hash_password(password)),
    ).fetchone()
    return row[0] if row else None
