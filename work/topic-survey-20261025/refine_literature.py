"""Refine broad-pass false positives; keep both passes and query provenance."""
import mine_literature as survey

survey.QUERIES = {
    'tomography_precise': '(ti:"quantum state tomography" OR abs:"quantum state tomography" OR ti:"Hamiltonian learning") AND (abs:neural OR abs:learning)',
    'state_models_precise': '(ti:"neural quantum" OR ti:"neural-network quantum") AND (abs:foundation OR abs:excited OR abs:generalization OR abs:interpretability)',
    'physical_latents_precise': '(ti:interpretable OR ti:interpretability OR ti:latent) AND (abs:"quantum states" OR abs:"quantum data" OR abs:"quantum many-body")',
    'physics_discovery_precise': '(ti:neural OR ti:learning) AND (ti:"physical concepts" OR ti:"order parameters" OR ti:"conservation laws" OR ti:"collective variables")',
}

if __name__ == '__main__':
    survey.main()
