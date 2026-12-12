# Resultats de la comprovació del predictor de velocitat a CPU

Amplada de banda efectiva de la calibració: 33.3 GB/s

| Model | tg128 predit | tg128 mesurat | Error |
|---|---:|---:|---:|
| gemma-2-2b-it-Q4_K_M.gguf | 19.47 | 18.61 | +4.6% |
| Llama-3.2-3B-Instruct-Q4_K_M.gguf | 16.47 | 16.62 | -0.9% |
| Phi-3.5-mini-instruct-Q4_K_M.gguf | 13.90 | 13.64 | +1.9% |
| qwen2.5-3b-instruct-q5_k_m.gguf | 13.64 | 15.05 | -9.4% |
| Mistral-7B-Instruct-v0.3-Q4_K_M.gguf | 7.61 | 8.27 | -8.0% |
| qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf | 7.10 | 8.29 | -14.3% |
| granite-3.1-8b-instruct-Q4_K_M.gguf | 6.73 | 7.18 | -6.3% |
| gemma-2-9b-it-Q4_K_M.gguf | 5.77 | 5.95 | -3.0% |

- Dins de ±15%: 8 de 8 (cal 7 de 8)
- Error absolut mitjà: 6.0% (cal ≤ 10%)
- Biaix mitjà: -4.4%
- Deriva de la calibració (final contra inicial): -0.4% (estable si ≤ ±10%)
- Veredicte: es valida
