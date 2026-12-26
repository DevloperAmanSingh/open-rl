The login function in `/app/login.py` has a security vulnerability that lets an attacker log in without a valid password.

Find it and fix it in `/app/login.py`. Keep the function's name, arguments and return value the same, and don't change the database schema. Every username that could log in before must still work.

You can run the existing tests with `python3 /app/test_login.py`.
