# TargetPC
Source code and data for "Knowledge-driven multimodal mutual learning for cell line-targeted anticancer peptide prediction".

![Framework of TargetPC](https://github.com/liuxuan666/TargetPC/blob/main/framework.png)  

# Requirements
* Python >= 3.10
* PyTorch >= 2.7
* fair-esm >= 1.0
* DeepChem >= 2.4
* RDkit >= 2024.09

Chemberta-zinc base-v1 is a pre-trained deep learning model focused on structural analysis of chemical molecules, which can be downloaded from https://huggingface.co/seyonec/ChemBERTa-zinc-base-v1/tree/main.

The detailed conda environment for configuring the model can be found in "environment.yaml".

# Usage
You can run the following command in Python development environment:

* python Main.py \<parameters\>  #---classification task with 5-fold CV
