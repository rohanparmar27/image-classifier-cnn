PY ?= python
export PYTHONPATH := src

.PHONY: install data train quick app test

install:   ## install dependencies
	$(PY) -m pip install -r requirements.txt

data:      ## download EuroSAT (~94 MB) and split 70/15/15
	$(PY) -m imgcls.prepare_data --dataset eurosat

train:     ## two-stage fine-tuning of ResNet-18
	$(PY) -m imgcls.train --data-dir data/eurosat --arch resnet18 --vertical-flip --out-dir runs/full

quick:     ## small sanity run on 50 images per class
	$(PY) -m imgcls.train --data-dir data/eurosat --limit-per-class 50 --head-epochs 1 --finetune-epochs 1 --out-dir runs/quick

app:       ## launch the Streamlit demo on http://localhost:8501
	streamlit run app.py

test:
	$(PY) -m pytest -q
