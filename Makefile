CONFIG ?= baseline
CONCURRENCY ?= 4

.PHONY: up health seed test eval load down clean

up:
	CONFIG_NAME=$(CONFIG) docker compose up -d --build

health:
	@python3 -c "import urllib.request, json; r=urllib.request.urlopen('http://localhost:8000/health?check_llm=true'); print(json.dumps(json.loads(r.read()), indent=2, ensure_ascii=False))"

seed:
	docker compose exec -T domain-api python -m domain_service.seed
	docker compose exec -T app python -m app.seed

test:
	docker compose exec -T -e LLM_MODE=mock app pytest -q

eval:
	docker compose exec -T -e CONFIG_NAME=$(CONFIG) app python -m eval.run_eval --config $(CONFIG)

load:
	docker compose exec -T -e CONFIG_NAME=$(CONFIG) app python -m eval.run_load --config $(CONFIG) --concurrency $(CONCURRENCY)

down:
	docker compose down

clean:
	docker compose down -v --remove-orphans
