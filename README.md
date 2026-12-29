# Self-Tuning Spectral Clustering for Speaker Diarization

## About
This repository contains the implementation for the paper:
- Nikhil Raghav, Avisek Gupta, Md Sahidullah, and Swagatam Das, *Self-Tuning Spectral Clustering for Speaker Diarization*, in Proc. of ICASSP 2025.

The details of the technique can be found in the [paper](https://ieeexplore.ieee.org/abstract/document/10890194), and the poster can be accessed [here](ICASSP_SC-pNA_poster.pdf).

## Video Presentation

<a href="https://youtu.be/wOC5cuOD8n0">
  <img src="video_preview.png" alt="Watch the SC-pNA presentation" width="600">
</a>

## Dependencies
Our implementation is based on a modified version of the AMI recipe provided in the SpeechBrain toolkit.
- Follow the installation guidelines provided in the [SpeechBrain repository](https://github.com/speechbrain/speechbrain).

## Method
The following three files were modified from the existing AMI recipe and adapted for the experiments on the DIHARD-III dataset. They contain the scripts for the proposed SC-pNA technique:

| File | Location in SpeechBrain |
|---|---|
| `experiment.py` | `speechbrain/recipes/AMI/Diarization/experiment.py` |
| `ecapa_tdnn.yaml` | `speechbrain/recipes/AMI/Diarization/ecapa_tdnn.yaml` |
| `diarization.py` | `speechbrain/speechbrain/processing/diarization.py` |

## Citation
If you find our approach useful in your research, please consider citing:

```bibtex
@INPROCEEDINGS{10890194,
  author={Raghav, Nikhil and Gupta, Avisek and Sahidullah, Md and Das, Swagatam},
  booktitle={ICASSP 2025 - 2025 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)},
  title={Self-Tuning Spectral Clustering for Speaker Diarization},
  year={2025},
  volume={},
  number={},
  pages={1-5},
  keywords={Laplace equations;Costs;Clustering algorithms;Signal processing;Gaussian distribution;Acoustics;Computational efficiency;Sparse matrices;Speech processing;Tuning;speaker diarization;spectral clustering;matrix sparsification;eigengap;DIHARD-III},
  doi={10.1109/ICASSP49660.2025.10890194}}
```

## License
This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for the full terms.
