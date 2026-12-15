smoke:        ## local CPU smoke tests only
	pytest -q tests

sync:
	python tools/kaggle_run.py sync

tel-gpu:
	python tools/kaggle_run.py run --job "telemetry.train --config configs/telemetry/lstm_ae.yaml"

rl-cpu:
	python tools/kaggle_run.py run --cpu --tag rl --job "rl.train --config configs/rl/ppo_lander.yaml"

pull:
	python tools/kaggle_run.py pull
