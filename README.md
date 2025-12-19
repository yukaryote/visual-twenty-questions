# 20 Questions Face Guessing Game

An interactive visual preference game that uses a heavily quantized FlexTok model to guess the face you're thinking of through 20+ visual questions.

## Usage

### Play
insert url here once I get a hostname

### Installation (for development)
1. Clone this repository and navigate to the root directory:
```bash
git clone https://github.com/yukaryote/visual-twenty-questions
cd visual-twenty-questions
```

2. Create a new conda environment, then install the package and its dependencies:
```bash
conda create -n flextok python=3.10 -y
source activate flextok
pip install --upgrade pip  # enable PEP 660 support
pip install -r requirements.txt
pip install -e .
```

3. Verify that CUDA is available in PyTorch by running the following in a Python shell:
```bash
# Run in Python shell
import torch
print(torch.cuda.is_available())  # Should return True
```
If CUDA is not available, consider re-installing PyTorch following the [official installation instructions](https://pytorch.org/get-started/locally/).

4. Play the game via
```bash
python app.py
```

and visit [http://127.0.0.1:5000](http://127.0.0.1:5000) to play.