# Custom LoRA for Multilingual ASR

This repository contains a customized implementation of a **Multi-Level Mixture-of-Experts LoRA** architecture designed specifically for Multilingual Automatic Speech Recognition (ASR).

This project is built upon heavily modified versions of **LLaMA-Factory**, **Transformers**, and **PEFT**. It introduces a two-stage training strategy and a custom adapter architecture capable of utilizing speech and language features for dynamic routing.

---

## Key Features

### 1. Custom LoRA Architecture
A specialized LoRA variant is designed for low-resource and multilingual ASR scenarios. The architecture utilizes a **two-stage training process**:

* **Stage 1 (LID-Awareness):** A standard LoRA module is trained on a Language Identification (LID) task. This forces the adapter to learn representations capable of distinguishing between different languages.
* **Stage 2 (Multi-Level MoE):** A complex Mixture-of-Experts structure is initialized. It features:
    * **Routers:** Sentence-level & Language-level.
    * **Experts:** Speech-feature-level & Language-family-level.
    * **Mechanism:** The model dynamically routes inputs to specific LoRA experts.



### 2. Deep Library Modifications
To support this complex architecture, deep modifications were made to the standard Hugging Face ecosystem:

* **LLaMA-Factory:**
    * Modified data loaders to support custom dataset formats and pass auxiliary data during training.
    * Modified the SFT pipeline to initialize and load the custom LoRA structures.
* **Transformers:**
    * Modified Qwen2 and Qwen2Audio modeling files (`modeling_qwen2_audio.py`).
    * Injects extra arguments into the forward pass, allowing them to propagate down to the specific LoRA layers.
* **PEFT:**
    * Implemented multiple LoRA variants. 
    * Added logic to handle auxiliary inputs in the LoRA linear layers.

---

> [!CAUTION]
> **Disclaimer:** This is a research prototype. The custom modifications to `transformers` and `peft` may not be compatible with other standard models without further adjustments.



## Citation

If you use this work or the modified libraries, please cite the following:

```bibtex
@inproceedings{zheng2024llamafactory,
  title={LlamaFactory: Unified Efficient Fine-Tuning of 100+ Language Models},
  author={Yaowei Zheng and Richong Zhang and Junhao Zhang and Yanhan Ye and Zheyan Luo and Zhangchi Feng and Yongqiang Ma},
  booktitle={Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 3: System Demonstrations)},
  address={Bangkok, Thailand},
  publisher={Association for Computational Linguistics},
  year={2024},
  url={[http://arxiv.org/abs/2403.13372](http://arxiv.org/abs/2403.13372)}
}

@Misc{peft,
  title =        {{PEFT}: State-of-the-art Parameter-Efficient Fine-Tuning methods},
  author =       {Sourab Mangrulkar and Sylvain Gugger and Lysandre Debut and Younes Belkada and Sayak Paul and Benjamin Bossan and Marian Tietz},
  howpublished = {\url{[https://github.com/huggingface/peft](https://github.com/huggingface/peft)}},
  year =         {2022}
}

@inproceedings{wolf-etal-2020-transformers,
    title = "Transformers: State-of-the-Art Natural Language Processing",
    author = "Thomas Wolf and Lysandre Debut and Victor Sanh and Julien Chaumond and Clement Delangue and Anthony Moi and Pierric Cistac and Tim Rault and Rémi Louf and Morgan Funtowicz and Joe Davison and Sam Shleifer and Patrick von Platen and Clara Ma and Yacine Jernite and Julien Plu and Canwen Xu and Teven Le Scao and Sylvain Gugger and Mariama Drame and Quentin Lhoest and Alexander M. Rush",
    booktitle = "Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing: System Demonstrations",
    month = oct,
    year = "2020",
    address = "Online",
    publisher = "Association for Computational Linguistics",
    url = "[https://www.aclweb.org/anthology/2020.emnlp-demos.6](https://www.aclweb.org/anthology/2020.emnlp-demos.6)",
    pages = "38--45"
}