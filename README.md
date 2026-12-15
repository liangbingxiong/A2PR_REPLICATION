## Install dependency
Environment configuration and dependencies are available in `environment.yaml` and `requirements.txt`.

First, create the conda environment.
```bash
conda env create -f environment.yaml
conda activate A2PR
```

Then install the remaining requirements (with MuJoCo already downloaded, if not see [here](#MuJoCo-installation)): 
```bash
pip install -r requirements.txt
```
## run the experiments
```bash
bash run_random.sh parallel
bash run_medium.sh parallel
bash run_medium_replay.sh parallel
bash run_expert.sh parallel
```
