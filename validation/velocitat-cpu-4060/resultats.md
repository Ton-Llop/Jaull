# Resultats de la comprovació del predictor de velocitat a CPU

Amplada de banda efectiva de la calibració: 38.2 GB/s

| Model | tg128 predit | tg128 mesurat | Error |
|---|---:|---:|---:|
| gemma-2-2b-it-Q4_K_M.gguf | 22.35 | 21.45 | +4.2% |
| Llama-3.2-3B-Instruct-Q4_K_M.gguf | 18.91 | 19.78 | -4.4% |
| Phi-3.5-mini-instruct-Q4_K_M.gguf | 15.96 | 16.11 | -1.0% |
| qwen2.5-3b-instruct-q5_k_m.gguf | 15.66 | 17.89 | -12.5% |
| Mistral-7B-Instruct-v0.3-Q4_K_M.gguf | 8.73 | 9.40 | -7.1% |
| qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf | 8.15 | 8.72 | -6.5% |
| granite-3.1-8b-instruct-Q4_K_M.gguf | 7.73 | 8.21 | -5.8% |
| gemma-2-9b-it-Q4_K_M.gguf | 6.63 | 6.47 | +2.4% |

- Dins de ±15%: 8 de 8 (cal 7 de 8)
- Error absolut mitjà: 5.5% (cal ≤ 10%)
- Biaix mitjà: -3.8%
- Deriva de la calibració (final contra inicial): +2.7% (estable si ≤ ±10%)
- Veredicte: es valida
