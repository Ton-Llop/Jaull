# Resultats de la comprovació del predictor de velocitat a CPU

Amplada de banda efectiva de la calibració: 25.4 GB/s

| Model | tg128 predit | tg128 mesurat | Error |
|---|---:|---:|---:|
| gemma-2-2b-it-Q4_K_M.gguf | 14.89 | 15.06 | -1.1% |
| Llama-3.2-3B-Instruct-Q4_K_M.gguf | 12.60 | 13.36 | -5.7% |
| Phi-3.5-mini-instruct-Q4_K_M.gguf | 10.63 | 11.23 | -5.3% |
| qwen2.5-3b-instruct-q5_k_m.gguf | 10.43 | 12.18 | -14.3% |
| Mistral-7B-Instruct-v0.3-Q4_K_M.gguf | 5.82 | 6.33 | -8.0% |
| qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf | 5.43 | 6.33 | -14.2% |
| granite-3.1-8b-instruct-Q4_K_M.gguf | 5.15 | 5.54 | -7.1% |
| gemma-2-9b-it-Q4_K_M.gguf | 4.42 | 4.63 | -4.7% |

- Dins de ±15%: 8 de 8 (cal 7 de 8)
- Error absolut mitjà: 7.6% (cal ≤ 10%)
- Biaix mitjà: -7.6%
- Deriva de la calibració (final contra inicial): +4.6% (estable si ≤ ±10%)
- Veredicte: es valida
