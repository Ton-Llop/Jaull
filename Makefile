.DEFAULT_GOAL := help
.PHONY: help setup sync docker-build check-uv check-docker version bump jaull tui app jaull-app installer test lint check

help:
	@printf '%s\n' 'Jaull setup (GNU Make)' '  make setup        Sync locked Python environment and build evaluator' '  make sync         uv sync --locked only' '  make docker-build Build jaull-quality-eval:gguf-v1 only' '  make version      Show the version in every file that carries it' '  make bump VERSION=x.y.z  Write that version in all of them' '' 'Shortcuts' '  make jaull        Open the terminal interface (also: make tui)' '  make app          Build and open the Windows desktop app (also: make jaull-app)' '  make installer    Build the Windows installer (desktop/installer/build.ps1)' '  make test         Python tests' '  make lint         ruff and mypy' '  make check        lint, Python tests and the desktop app tests, as the CI' '  make help         Show this help';

setup: sync docker-build

check-uv:
	@command -v uv >/dev/null 2>&1 || { printf '%s\n' 'Error: uv is required. Install uv and add it to PATH.' >&2; exit 1; }

sync: check-uv
	uv sync --locked

check-docker:
	@command -v docker >/dev/null 2>&1 || { printf '%s\n' 'Error: Docker CLI is required.' >&2; exit 1; }
	@docker info >/dev/null 2>&1 || { printf '%s\n' 'Error: Docker daemon is unavailable. Start Docker and check permissions.' >&2; exit 1; }

docker-build: check-docker
	docker build --platform linux/amd64 --tag jaull-quality-eval:gguf-v1 pilot/quality_eval

version: check-uv
	uv run --no-sync python scripts/version.py

bump: check-uv
	@test -n "$(VERSION)" || { printf '%s\n' 'Usage: make bump VERSION=x.y.z' >&2; exit 2; }
	uv run --no-sync python scripts/version.py $(VERSION)

jaull tui: check-uv
	uv run jaull ui

app jaull-app:
	cd desktop && cargo run --locked --release

installer:
	powershell -ExecutionPolicy Bypass -File desktop/installer/build.ps1

test: check-uv
	uv run pytest -q

lint: check-uv
	uv run ruff check .
	uv run mypy src

check: lint test
	cd desktop && cargo test --locked
