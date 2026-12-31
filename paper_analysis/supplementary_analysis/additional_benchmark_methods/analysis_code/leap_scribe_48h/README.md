# leap_scribe_48h

LEAP and SCRIBE on **48 time points** (500 cells at each of 48 hours). Both methods order cells in time, so this run tests whether they improve with many time points. SCRIBE is run with a delay of 5 cells, as in the other run, and with a delay of 500 cells, which is one hour (`SCRIBE_1h`). `compare_48h.py` compares 48 hours with 20 h only and with 1 h and 20 h.

[`../leap_scribe/`](../leap_scribe/) has a different purpose: it compares the methods with the others on the data of the main benchmark. The R scripts are the same in both folders, so that each run is complete on its own. The inputs, settings and comparisons differ.
