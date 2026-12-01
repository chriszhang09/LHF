# Chignolin code and third-party notices

The CLN025 adapters use a common coordinate diffusion objective and the native message-passing or attention blocks listed below. The files in [licenses](licenses/) carry the applicable upstream notices.

| Code | Upstream and changes | Terms |
| --- | --- | --- |
| `diffusion/edm_engine.py`, coordinate diffusion and EGNN layers | Adapted from [EDM](https://github.com/ehoogeboom/e3_diffusion_for_molecules). The peptide wrapper fixes atom identities, diffuses coordinates, and supports ordered frame nodes. | [EDM MIT](licenses/EDM_MIT.txt) |
| `components/painn.py` | Modified subset of [EwaldMP at b0a4423](https://github.com/arthurkosmala/EwaldMP/tree/b0a44236d9d76d26779800380650f2934b40c7dd) including OCP PaiNN, GemNet radial layers and Ewald blocks. The included runtime uses tensor sum reductions and PyG radius graphs. The adapter adds time conditioning, auxiliary edges, RMS normalization and a vector readout. | [EwaldMP Hippocratic License](licenses/EwaldMP_LICENSE.md) and [OCP MIT notice](licenses/OCP_LICENSE.txt) |
| `components/equiformer_v1/` | Selected modules from [Equiformer at 64cb786](https://github.com/atomicarchitects/equiformer/tree/64cb7866f48b9aa156e74a9d6a2ef2663b367437). The adapter calls the original attention blocks on the peptide graph. | [Equiformer MIT](licenses/EquiformerV1-MIT.txt) |
| `components/equiformer_v3/` | Selected modules from [Equiformer V3 at a7300c5](https://github.com/atomicarchitects/equiformer_v3/tree/a7300c58df683dc99cb48027d5bfd4c887486c48). The adapter uses the direct vector head and deterministic edge-local axes. The fairchem trainer registration is removed. Analytic Wigner rotation constants through degree four are represented in Python. | [Equiformer V3 MIT](licenses/EquiformerV3-MIT.txt) and [e3nn notice](licenses/e3nn-MIT.txt) |

The notice for EwaldMP applies to its bundled derivatives, including the Ewald blocks in the PaiNN implementation. See section 5 of that license for distribution terms.
