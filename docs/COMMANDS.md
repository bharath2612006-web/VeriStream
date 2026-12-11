# Commands

Run Python commands in the repository virtual environment.

- Backend tests: python -m pytest -q
- Frontend install and build: cd frontend && npm ci && npm run build
- Browser test: activate the virtual environment using an absolute PATH, then run cd frontend && npx playwright install chromium && npx playwright test. CHROME_CHANNEL=chrome selects an existing Chrome installation.
- Validate deployment configuration: docker compose config --quiet
- Inspect service health: docker compose ps
- Stop services and preserve volumes: docker compose down
- Full-stack smoke check: with the Compose stack running and ANALYST_PASSWORD exported, run python tests/smoke_compose.py. This creates one clearly named synthetic WAV record in the catalog.
