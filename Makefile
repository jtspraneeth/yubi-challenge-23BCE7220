.PHONY: run test lock docker-build docker-run

lock:
	uv lock

test:
	uv run --frozen pytest

run:
	uv run --frozen pytest
	uv run --frozen yubi-pms --clients 50 --days 504

docker-build:
	docker build -t yubi-pms:latest .

docker-run: docker-build
	docker run --rm yubi-pms:latest
