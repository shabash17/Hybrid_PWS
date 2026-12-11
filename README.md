# Hybrid-PWS Simulation Framework

## Overview

This repository contains the implementation for
evaluating the Hybrid Private Web Search (Hybrid-PWS) protocol. The
implementation simulates query transformation, peer-to-peer (P2P) query
forwarding, cover-query retrieval, search-engine interaction, and result
delivery using Query-Issuing Peers (QIPs) and Query-Receiving Peers
(QRPs).

The framework uses **History-Aware Random QRP Selection (HARQS)** to
distribute proxy queries among available QRPs. It also supports a
user-provided CSV proxy dictionary containing sensitive and
non-sensitive queries.

## Main Components

The implementation includes the following components:

* **Central Server:** Registers QIPs and QRPs, maintains peer roles
and session information, and provides QIPs with the list of
currently available QRPs.
* **Query-Issuing Peers (QIPs):** Generate true queries, convert them
into corresponding proxy queries using the constructed proxy
dictionary, select QRPs using HARQS, and extract the results
corresponding to their original queries.
* **Query-Receiving Peers (QRPs):** Receive proxy queries, retrieve
the associated cover queries, submit the proxy query and cover
queries to the search engine, and forward the returned results to
the originating QIP.
* **Artificial Search Engine:** Simulates search-engine processing and
returns reproducible artificial documents for submitted queries.
* **HARQS:** Maintains a local forwarding history at each QIP to avoid
repeatedly selecting the same QRP while unused QRPs remain. When all
available QRPs have been used, the QIP selects among the least-used
QRPs based on its local forwarding counts.

## Proxy Dictionary

The simulation uses an externally supplied CSV file named
`Proxy\_dictionary.csv` with the following three columns:

1. `Topic Name`
2. `Query of topic (2-terms or 3-terms)`
3. `Sensitive or Non-Sensitive`

The implementation validates the required columns and removes duplicate
query entries.

For the simulation, proxy groups are constructed from the CSV entries.
Each group contains:

* One sensitive query.
* N non-sensitive queries.

One member is randomly designated as the proxy query, while the
remaining five members serve as cover queries. 

## Simulation Configuration

The main configurable parameters include:

\---

Parameter                                Default value Description

\---

`N\_QRPS`                                           200 Number of
Query-Receiving Peers

`N\_QIPS`                                            30 Number of
Query-Issuing Peers

`TOTAL\_QUERIES`                                    500 Total true queries
issued by all QIPs

`GROUP\_SIZE`                                         6 One proxy query and
five cover queries

`N\_PROXY\_GROUPS`                                    30 Number of proxy
groups constructed
from the CSV

`RANDOM\_SEED`                                       42 Random seed for
reproducibility

`N\_RETRIEVED\_DOCUMENTS`                             Retrieves N documents
returned per
submitted query
---

An optional configuration allows a QRP to become unavailable during the
simulation.

## Running the Simulation

### Requirements

Install the required package:

``` bash
pip install pandas
```

The simulation is designed to run in Google Colab. Upload the Python
notebook or execute the Python script in a Colab environment, and
provide the `Proxy\_dictionary.csv` file when prompted.

### Execution

Run the notebook cells or execute the Python script:

``` bash
python Hybrid\_PWS\_HARQS\_CSV\_Dictionary.py
```

The implementation automatically:

1. Loads and validates the CSV proxy dictionary.
2. Constructs proxy groups containing one sensitive query and N
non-sensitive queries.
3. Initializes the central server, QIPs, QRPs, and search
engine.
4. Generates the configured number of true queries.
5. Converts each true query into its corresponding proxy query.
6. Retrieves the available QRP list and selects a QRP using HARQS.
7. Retrieves the associated cover queries at the selected QRP.
8. Submits the proxy query and cover queries to the artificial search
engine.
9. Returns the search results to the originating QIP.
10. Calculates QRP forwarding loads.

## Console Output

The simulation processes queries sequentially. For each query, it prints
the complete protocol execution before proceeding to the next query:

1. QIP identifier and original query text.
2. Conversion of the original query into a proxy query.
3. Number and identifiers of available QRPs.
4. QRP selected by HARQS.
5. Cover queries retrieved by the selected QRP.
6. Queries submitted to the search engine.
7. Results returned by the search engine.
8. Results received and extracted by the originating QIP.

## Output Files

The simulation exports the following CSV files:

\---

File                                Description

\---

`central\_server\_logs.csv`           Peer registration, QRP availability
requests, and availability changes

`qip\_peer\_logs.csv`                 True-query issuance, proxy-query
transformation, QRP selection, and
result extraction

`qrp\_peer\_logs.csv`                 Proxy-query reception, cover-query
retrieval, and result forwarding

`search\_engine\_logs.csv`            Queries submitted to the artificial
search engine and returned document
counts

`simulation\_results.csv`            Summary of individual query
executions and selected QRPs

`qip\_qrp\_forwarding\_matrix.csv`     Number of queries forwarded by each
QIP to each QRP
---

The simulation also prints the forwarding matrix, total query load per
QRP, minimum and maximum loads, mean load, and Gini coefficient.

**No graphs or plots are generated.** Load-balancing results are
presented as numerical output and exported CSV data.

## Reproducibility

The implementation uses a fixed random seed (`RANDOM\_SEED = 42`) to
support reproducibility of the random operations. The simulation records
timestamps and exports protocol-level logs and query execution results
for further analysis.

## Important Implementation Note

The search engine in this framework is implemented using an artificial simulation model that generates deterministic sample documents based on the submitted query text. This component is intended to simulate search-engine interactions within the Hybrid-PWS protocol. However, the artificial search engine can be replaced with a real search engine through an appropriate search API or interface, allowing the framework to interact with live web-search services and retrieve actual search results. This modular design enables the simulation to be extended from protocol-level testing to experiments involving real-world search engines.

## License

This repository is provided for academic and research purposes.

