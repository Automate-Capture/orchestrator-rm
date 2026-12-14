# Installation

Install the latest version directly from GitHub:

```bash
pip install git+https://github.com/Automate-Capture/orchestrator-rm.git
```

Requires Python ≥ 3.10. The distribution is named `orchestrator-rm`; the package you import is `orchestrator_rm`. The only declared dependency is PyTorch (`torch>=2.0`), which is a large download.

### Development install

```bash
git clone https://github.com/Automate-Capture/orchestrator-rm.git
cd orchestrator-rm
pip install -e ".[dev]"
pytest -q
```

> Not published to PyPI — install from source as shown above.
