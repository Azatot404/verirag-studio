.PHONY: test lint dev-backend dev-frontend up down

test:
	cd backend && .venv/bin/pytest -v

lint:
	cd backend && .venv/bin/ruff check app tests
	cd frontend && npm run typecheck

dev-backend:
	cd backend && .venv/bin/uvicorn app.main:app --reload --port 8000

dev-frontend:
	cd frontend && npm run dev

up:
	docker compose up --build

down:
	docker compose down
