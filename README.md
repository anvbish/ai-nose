# AI Nose: Molecular Odor Prediction App

A Streamlit web app that predicts how a molecule smells. Enter a molecule as a SMILES string (for example `CCO` for ethanol) and the app draws its structure and shows the top predicted odor descriptors, such as *sweet*, *alcoholic* or *fruity*.

**Live demo:** https://ai-nose-anvbish.streamlit.app

![App screenshot](screenshot.png)

## What it does

- Accepts a SMILES string and validates it with RDKit
- Draws the molecule's structure
- Predicts scores for 138 odor descriptors using a 10-model ensemble
- Shows the top N descriptors (adjustable) as a bar chart and a results table
- Exports results as CSV or JSON
- Includes one-click example molecules (ethanol, ethyl acetate, vanillin, limonene, menthol)

## How it works

The prediction model is **OpenPOM**, an open-source implementation of the Principal Odor Map from the 2023 paper *A Principal Odor Map Unifies Diverse Tasks in Human Olfactory Perception* (Lee et al., *Science*).

1. The SMILES string is converted into a molecular graph (atoms as nodes, bonds as edges).
2. A message-passing neural network (MPNN) processes the graph and produces a molecule-level embedding.
3. A feed-forward head outputs a score for each of the 138 odor descriptors (multi-label classification).
4. Ten independently trained models are averaged to give the final scores.

## What is mine and what is not

**I did not train the model.** The pretrained OpenPOM weights (the 10 checkpoints in `openpom/models/ensemble_models`) come from the OpenPOM project. My work in this repository is the application around it:

- The Streamlit app (`app.py`): input validation, structure drawing, charts, table, and CSV/JSON export
- Getting the PyTorch, DGL, DeepChem and RDKit stack working on CPU, on Windows and on a Linux server
- Changing the original script's hardcoded GPU setting to run on CPU
- Deployment

## Training data

According to the OpenPOM project, the model was trained on about 5,000 molecules merged from two public fragrance and flavor databases, **The Good Scents Company** and **Leffingwell**. The curated files are in `openpom/openpom/data/curated_datasets/`. I did not collect or label any data myself.

## Run it locally

Requires Python 3.10 or newer (3.10 was used for development). A GPU is not needed.

```bash
git clone https://github.com/anvbish/ai-nose.git
cd ai-nose
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m streamlit run app.py
```

Notes:

- `requirements.txt` holds the versions used for the Linux deployment (torch 2.2.1, DGL 2.1.0). On Windows I developed with torch 2.3.0 and DGL 2.2.1.
- DGL loads a native library built for one exact PyTorch version, so PyTorch and DGL versions must match.
- NumPy must stay below 2.0 for this stack.
- The first prediction is slower because all 10 models are loaded once.

## Project structure

```
ai-nose/
├── app.py                 # Streamlit app
├── requirements.txt
└── openpom/               # OpenPOM code, pretrained weights and datasets
    ├── openpom/           # Python package (featurizer, model, layers)
    └── models/ensemble_models/   # 10 pretrained checkpoints
```

## Limitations

- Odor labels come from human experts, so they are subjective.
- The training set is small (about 5,000 molecules) and focused on fragrance and flavor compounds. Unusual molecules may be predicted poorly.
- Real smell depends on concentration and mixtures; this model predicts for a single molecule.
- Scores are model outputs, not calibrated probabilities or measured smells.
- I did not reproduce the model's published benchmark myself.

## Possible next steps

- Compare two molecules side by side
- Batch prediction from a CSV file
- An uncertainty estimate from the spread across the 10 models
- Sensor-based input (for example, a gas sensor array) as a front end

## Credits

- **OpenPOM**: the open-source replication of the Principal Odor Map that this app is built on. See `openpom/README.md` and `openpom/LICENSE`.
- **Paper**: Lee et al., *A Principal Odor Map Unifies Diverse Tasks in Human Olfactory Perception*, Science, 2023.
- Built with PyTorch, DGL, DeepChem, RDKit, and Streamlit.
