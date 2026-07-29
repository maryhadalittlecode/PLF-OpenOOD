
cd ~/workspace/OpenOOD
pip install -e .
(Use pyproject.toml by running pip install -e . from the repo root.)

python -m pip install -U pip setuptools wheel

pip install git+https://github.com/Jingkang50/OpenOOD
pip install libmr

python -m pip install "numpy<2.0"
python -m pip install statsmodels
pip install timm
pip install foolbox
python -m pip install scikit-optimize