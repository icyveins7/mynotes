# mynotes

Writing style and repo workflow for agents: see [`AGENTS.md`](AGENTS.md).

## Polyphase filter banks

Annotated lecture notes on polyphase filter banks — the 1D DFT channeliser, the 2D separable complex bank, and the cosine-modulated bank (including the MDCT) — are in [`polyphase-filter-banks/`](polyphase-filter-banks/).

The compiled PDF is not stored in git. Push the tag `polyphase-notes-v1` (any tag matching `polyphase-notes-v*`) to build it and publish a GitHub release with `polyphase_notes.pdf` attached. The workflow is [`.github/workflows/release-polyphase-notes.yml`](.github/workflows/release-polyphase-notes.yml).

## Anomaly detection

Annotated lecture notes on non-ML anomaly detection for 1D signals — currently Chapter 1, Huber IRLS robust Whittaker smoothing for background removal — are in [`anomaly-detection/`](anomaly-detection/).

The compiled PDF is not stored in git. Push the tag `anomaly-detection-v1` (any tag matching `anomaly-detection-v*`) to build it and publish a GitHub release with `anomaly_detection.pdf` attached. The workflow is [`.github/workflows/release-anomaly-detection.yml`](.github/workflows/release-anomaly-detection.yml).

## Matrix methods

Annotated lecture notes on generic matrix methods — currently Preliminary Reading (triangular solves, SPD matrices, LU and LDL transpose), Chapter 1, Cholesky factorisation, and Chapter 2, LDL transpose factorisation — are in [`matrix-methods/`](matrix-methods/).

The compiled PDF is not stored in git. Push the tag `matrix-methods-v1` (any tag matching `matrix-methods-v*`) to build it and publish a GitHub release with `matrix_methods.pdf` attached. The workflow is [`.github/workflows/release-matrix-methods.yml`](.github/workflows/release-matrix-methods.yml).
