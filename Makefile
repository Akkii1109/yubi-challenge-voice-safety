.PHONY: test run docker-build docker-run

PYTHON ?= python

test:
	$(PYTHON) -m unittest discover -s tests -v

run:
	$(PYTHON) -m unittest discover -s tests -v
	PYTHONPATH=src $(PYTHON) -m voice_safety.cli run-all

docker-build:
	docker build -t yubi-voice-safety:latest .

docker-run: docker-build
	docker run --rm yubi-voice-safety:latest
