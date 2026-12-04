# Shockwave prover

This directory contains the C++ Shockwave prover. The evaluator workflow
builds the pinned Zera compiler, checks one proof, and runs the full
Table XI sweep. [Evaluation guide](../../REPRODUCE-ALL.md#native-compiler-and-shockwave-table-xi)

The Table XI runner sets `SPARTAN_N` to the base-two logarithm of the
number of R1CS constraints. It verifies each proof and reports the time
inside `spartan_prove`.
