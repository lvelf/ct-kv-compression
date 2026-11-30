# Original BBH study (11/30)

This directory contains the original November 30 Python and Bash programs, BBH inputs, license and pinned split manifest. The publication supplies this English guide and updates the guide's entry in the release checksum file. The source code and benchmark inputs are byte-identical to the original experiment.

Run the following commands inside this directory on a single A100-SXM4-80GB with an authorized copy of Meta-Llama-3-8B-Instruct. The setup command checks or installs the pinned packages. The access command locates or downloads the pinned model revision. Models and credentials are provided by the operator.

```bash
bash study.sh plan all
bash study.sh setup && bash study.sh access && bash study.sh preflight all
bash study.sh smoke all && bash study.sh start all
bash study.sh status all
```

The original study contains 18 early-stopping, 36 K/V-update and 180 TTT endpoints. Original positive-budget TTT endpoints trained LoRA separately for each arm. Use the shared-adapter audit and final tables documented in the [reproduction guide](../README.md) for comparisons of CT0 against CT8 after TTT.
