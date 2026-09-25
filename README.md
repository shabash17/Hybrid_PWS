# Hybrid-PWS Simulation Framework

## Overview

This repository contains the reference simulation framework for evaluating the **Hybrid Private Web Search (Hybrid-PWS)** protocol. The framework investigates privacy preservation, query diversification, routing fairness, and scalability in distributed private web search systems.

The implementation evaluates a hybrid architecture that combines:

- Proxy-query obfuscation
- Peer-to-peer (P2P) query forwarding
- Rendezvous hashing for query routing
- Load-balancing analysis across Query Receiving Peers (QRPs)

## Main Experiments

The simulation reproduces the experiments reported in the manuscript:

1. **QRP Intent Inference**
   - Measures intent-linkage accuracy as the percentage of related queries increases.

2. **Query Diversification**
   - Evaluates how related queries are distributed across QRPs for different network sizes.

3. **Hashing Strategy Comparison**
   - Cryptographic SHA-256 + Salt
   - Double Hashing (SHA-256 + MurmurHash3)
   - XOR Diversification
   - MinHash + Random Projection

4. **Load Balancing**
   - Uses the Gini coefficient to quantify routing fairness.

5. **Sensitivity Analysis**
   - Number of QRPs
   - Session length
   - Proxy group size
   - Related-query ratio

---

## Requirements

Install the required packages:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn scipy
```

## Running the Simulation

Execute the notebook or Python script:

```bash
python hybrid_pws_simulation.py
```

The framework automatically:

- Generates synthetic topics and documents
- Builds the proxy dictionary
- Creates TF-IDF indexes
- Performs rendezvous-hashing-based routing
- Executes all experiments
- Exports results to CSV files

---

## Output Files

The simulation generates:

- `hybrid_pws_intent_inference.csv`
- `hybrid_pws_query_diversification.csv`
- `hybrid_pws_load_balancing.csv`
- `hybrid_pws_qrp_sensitivity.csv`
- `hybrid_pws_session_sensitivity.csv`
- `hybrid_pws_proxy_group_sensitivity.csv`
- `hybrid_pws_simulation_results.zip`

---

## Reproducibility

The repository includes:

- Complete simulation source code
- Pseudocode implementation of the Hybrid-PWS protocol
- Configuration parameters used in the experiments
- Random seeds for reproducibility

All experiments use fixed seeds to ensure consistent results across executions.

---

## Citation

If you use this code in academic research, please cite the corresponding Hybrid-PWS publication.

## License

This repository is provided for academic and research purposes.
