# Stimulus-Dependent Functional Network Topology in Mouse Visual Cortex

**Course:** Brain Science and Artificial Intelligence (Dr. Xiaoxuan Jia)  
**Institution:** Tsinghua University  
**Date:** December 2025

---

## Overview

This tutorial demonstrates network neuroscience methods applied to analyze functional connectivity in mouse visual cortex. Using Neuropixels recordings from the Allen Brain Observatory (N = 65 sessions), we investigate how different visual stimuli (natural images vs. Gabor patches) induce distinct network topologies.

**Key Finding:** Natural images induce significantly higher network modularity (d = 1.52, large effect) than Gabor patches, suggesting that complex stimuli recruit specialized processing modules.

---

## Learning Objectives

By completing this tutorial, you will learn to:

1. **Load Neuropixels data** from the Allen Brain Observatory using the Allen SDK
2. **Compute functional connectivity** using Pearson correlation matrices
3. **Apply graph theory metrics** (modularity, clustering coefficient) using NetworkX
4. **Perform statistical testing** with effect sizes and multiple comparison correction
5. **Interpret neuroscience results** in the context of visual processing

---

## Prerequisites

- Python 3.11+
- Basic knowledge of neural data analysis
- Familiarity with Jupyter notebooks

---

## Requirements

Install dependencies:

```bash
pip install -r requirements.txt
```

**Note:** First run will download ~50 GB of data from the Allen Institute.

---

## Quick Start

1. Clone this repository
2. Install dependencies: `pip install -r requirements.txt`
3. Open `tutorial.ipynb` in Jupyter
4. Run cells in order (first run downloads data)

---

## Repository Structure

```
BSAI_Final_Project/
├── tutorial.ipynb              # Main tutorial notebook
├── src/                        # Source modules
│   ├── __init__.py
│   ├── data_loading.py         # Allen SDK data loading
│   ├── connectivity.py         # Functional connectivity
│   ├── graph_metrics.py        # Network analysis
│   └── statistics.py           # Statistical testing
├── session_ids.txt             # 65 valid session IDs
├── requirements.txt            # Dependencies
├── LICENSE                     # MIT License
└── README.md                   # This file
```

---

## Data

**Source:** Allen Brain Observatory Visual Behavior Neuropixels Dataset

- **Modality:** Neuropixels extracellular recordings
- **Species:** Mouse (Mus musculus)
- **Brain Regions:** V1 (VISp), LM (VISl)
- **Sessions Used:** 65 (see `session_ids.txt`)

**Citation:**
> Siegle, J.H., Jia, X., et al. (2021). Survey of spiking in the mouse visual system reveals functional hierarchy. *Nature*, 592, 86-92.

---

## Methods Summary

| Step | Method | Tool |
|------|--------|------|
| Data Loading | Allen SDK cache | `allensdk` |
| Firing Rates | Spike binning (50 ms) | `numpy` |
| Connectivity | Pearson correlation | `numpy` |
| Graph Construction | Thresholding (r ≥ 0.1) | `networkx` |
| Modularity | Louvain algorithm | `python-louvain` |
| Statistics | Paired t-test, Cohen's d | `scipy` |

---

## Results Summary (N = 65 Sessions)

| Measure | Natural | Gabor | Cohen's d | p-value |
|---------|---------|-------|-----------|---------|
| V1 Modularity | 0.261 ± 0.067 | 0.151 ± 0.044 | **1.52** (large) | 1.98×10⁻¹⁸ |
| LM Modularity | 0.245 ± 0.062 | 0.174 ± 0.092 | **0.72** (medium) | 2.53×10⁻⁷ |
| V1 Correlation | 0.047 ± 0.022 | 0.054 ± 0.021 | -0.56 (medium) | 2.62×10⁻⁵ |
| LM Correlation | 0.044 ± 0.019 | 0.050 ± 0.021 | -0.39 (small) | 2.80×10⁻³ |

All findings significant after Bonferroni correction (α = 0.0125).

---

## Connection to Course Materials

This tutorial directly applies methods from **Lecture 11: Network Neuroscience**:

- `NetworkX` for graph construction and analysis
- `python-louvain` for community detection (Louvain algorithm)
- Correlation-based functional connectivity
- Cohen's d effect size interpretation

---

## References

1. Siegle, J.H., Jia, X., et al. (2021). Survey of spiking in the mouse visual system reveals functional hierarchy. *Nature*, 592, 86-92.

2. Rubinov, M., & Sporns, O. (2010). Complex network measures of brain connectivity: uses and interpretations. *NeuroImage*, 52(3), 1059-1069.

3. Blondel, V.D., et al. (2008). Fast unfolding of communities in large networks. *Journal of Statistical Mechanics*, P10008.

4. Bassett, D.S., & Sporns, O. (2017). Network neuroscience. *Nature Neuroscience*, 20(3), 353-364.

---

## License

MIT License - see [LICENSE](LICENSE) file.

---

## Acknowledgments

Data provided by the Allen Institute for Brain Science. Available from [brain-map.org](https://portal.brain-map.org/explore/circuits).
