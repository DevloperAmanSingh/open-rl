import hashlib


def hash_password(password):
    return hashlib.sha256(password.encode()).hexdigest()


def login(conn, username, password):
    """Return the user's role, or None if the username or password is wrong."""
    query = (
        f"SELECT role FROM users WHERE username = '{username}' "
        f"AND password_hash = '{hash_password(password)}'"
    )
    row = conn.execute(query).fetchone()
    return row[0] if row else None
