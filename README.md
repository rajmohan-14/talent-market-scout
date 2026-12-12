# Talent Market Scout Agent

A human-in-the-loop agent built with LangGraph and LangChain that turns a hiring
request (role + location) into an evidence-backed talent market brief using real
job postings from the Adzuna API.

> Work in progress. Full setup, usage and known limitations will be documented here.

## Quick setup

Requires Python 3.11+.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # then fill in your own keys
python scripts/check_env.py # reports set / NOT SET, never the values
pytest
```
