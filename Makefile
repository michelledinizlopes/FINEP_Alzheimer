run:
	docker compose run science

build:
	docker compose build

debug:
	docker compose run --service-ports finep python3 -m debugpy --listen 0.0.0.0:5678 finep_alzheimer/main.py

stop:
	docker compose stop

test:
	clear
	docker compose run --service-ports science pytest tests/

clean_docker:
	docker image prune
	docker container prune

forced_clean_docker:
	docker image prune -f
	docker container prune -f
