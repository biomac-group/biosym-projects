# biosym workshop

## Step 1: Installation

In Python, you typically use one "virtual environment" per project. Virtual environments storing all external packages you need to run your code. `biosym` is one such external package, and `biosym` itself relies on several others.

Although I would recommend to generally manage virtual environments using `uv`, it is easiest to work with `biosym` and `IPOPT` when using `conda`. 


### Requirements

- Windows (64-bit), Linux (x86_64) or macOS 15 or newer on Apple Silicon.
- About 5 GB of free disk space and an internet connection.

### 1.1 Install conda

If `conda --version` does not work in your terminal, install [Miniforge](https://github.com/conda-forge/miniforge#install). It is a small conda installer that uses the free `conda-forge` channel. On Windows, run all following commands in the "Miniforge Prompt".

### 1.2 Create the environment

```bash
conda create -n biosym-workshop -c conda-forge python=3.12 cyipopt pip ipykernel
conda activate biosym-workshop
```

This installs `cyipopt` together with `IPOPT`, so you do not have to build anything yourself.

### 1.3 Install biosym

```bash
pip install biosym
```

Optional, only for rendering videos with Blender (a large download):

```bash
pip install "biosym[render]"
```

### 1.4 Check the installation

```bash
python -c "import cyipopt, opensim, biosym; print('Installation OK')"
```

Run `conda activate biosym-workshop` again every time you open a new terminal. In VS Code, select the `biosym-workshop` environment as Python interpreter.

### Troubleshooting

- `pip` tries to build `cyipopt` and fails: the environment is probably not active. Run `conda activate biosym-workshop` and try again.
- Start from scratch: `conda deactivate`, then `conda env remove -n biosym-workshop`, then repeat step 1.2.
