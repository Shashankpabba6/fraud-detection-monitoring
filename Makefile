.PHONY: run test
run:    ## simulate -> features -> train -> monitor -> retrain -> reports/ (~1 min)
	docker compose run --rm --build train
test:
	docker compose build train && docker compose run --rm tests
