"""Reuse the prior SFM driver for candidate A; save as a separate survey."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "topic-survey-20261025"))
import mine_literature as survey

survey.QUERIES = {
    "quantum_collapse": 'all:quantum AND (all:"posterior collapse" OR all:"information preference")',
    "quantum_vae": 'all:"variational autoencoder" AND all:quantum AND (all:autoregressive OR all:correlation OR all:interpretable)',
    "snapshot_representation": 'all:"quantum snapshots" AND (all:"sample complexity" OR all:"finite samples" OR all:representation)',
}

if __name__ == "__main__":
    survey.main()
