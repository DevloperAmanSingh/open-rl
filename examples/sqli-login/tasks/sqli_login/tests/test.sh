#!/bin/bash
# grade.py writes the reward itself. If it crashes there is no reward, so Harbor reports
# an error instead of a 0.
mkdir -p /logs/verifier
python3 /tests/grade.py
