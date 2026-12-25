# VeriSpec-Bench Colab Evaluation

| Model | Regime | Samples | JSON Parse Rate | 0-Violation Acc | Collateral Reg Rate | Mean Latency (ms) | P95 Latency (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base gemma-4-E4B-it | raw | 500 | 77.2% | 56.2% | 17.0% | 662.6 | 662.6 |
| Base gemma-4-E4B-it | slicer_verifier | 500 | 82.6% | 69.8% | 9.8% | 398.4 | 398.4 |
| Base gemma-4-E4B-it | slicer_cegis | 500 | 82.6% | 82.4% | 0.0% | 486.2 | 902.9 |
| Distilled VeriSpec-Gemma4-E4B | raw | 500 | 87.0% | 78.6% | 6.0% | 617.3 | 617.3 |
| Distilled VeriSpec-Gemma4-E4B | slicer_verifier | 500 | 100.0% | 98.0% | 0.2% | 344.6 | 344.6 |
| Distilled VeriSpec-Gemma4-E4B | slicer_cegis | 500 | 100.0% | 100.0% | 0.0% | 381.1 | 343.8 |
