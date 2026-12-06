## baseline results

| Metric                  | Measured             | Candidate target       | Result |
| ----------------------- | -------------------- | ---------------------- | ------ |
| GPU-resident weights    | 942.29 MiB           | <= 384.00 MiB          | FAIL   |
| Peak CUDA allocation    | 982.18 MiB           | -                      | -      |
| Perplexity              | 18.018 (1.000x FP16) | <= 18.919 (1.05x FP16) | PASS   |
| p95 time to first token | 42.25 ms             | <= 300 ms              | PASS   |
| p95 decode time         | 30.92 ms/token       | <= 30 ms/token         | FAIL   |
| Completed requests      | 100 / 100            | 100 / 100              | PASS   |

There are two things that need fixing: (1) the model size, and (2) p95 decode time. I could choose a smaller model to meet the memory requirement (and possibly the decode time) but I have decided that a constraint is to work with Qwen, therefore I have to fix these two metrics with the current model. SO given this, I know that the model size has to reduce, which means quantization. I also know that quantization impacts decode time, so optimizing for decode time before quantization doesn't make sense. This means I begin with quantizing the model and then benchmark afterwards to see what changed. 

The issue though is now determining where and what should I quantize? This leads me to think of what is the intelligent way to figure this out before simply deciding "let me apply every quantization technique I know and just see what the benchmarked results are". Answering this question though is the hardest part.  

To begin the investigation into figuring this out, I want to start with considering my assumptions of what I am working with, i.e., begin with my model configuration, architecture, tool kit of techniques, and metrics. 

Therefore, when I take a look at this problem, I am starting with the following assumptions: (1) I know I must reduce the model by at least 384 MiB,  
(2) I know that certain weight tensors impact perplexity more,  
(3) I know that quantizing certain parts impact kernel efficiency and therefore GPU utilization, and  
(4) I know that there are methods of calculating estimated impact on perplexity.

So then the question becomes: "where do I start?" 

Probably the simplest technique to see if it satisfies both throughput and memory. This means regular weight quantization. But which one?  

I will start with what I am working with, i.e., the model architecture and config.

the model config: (https://huggingface.co/Qwen/Qwen2.5-0.5B/blob/main/config.json)
{ 
  "architectures": [
    "Qwen2ForCausalLM"
  ],
  "attention_dropout": 0.0,
  "bos_token_id": 151643,
  "eos_token_id": 151643,
  "hidden_act": "silu",
  "hidden_size": 896,
  "initializer_range": 0.02,
  "intermediate_size": 4864,
  "max_position_embeddings": 32768,
  "max_window_layers": 24,
  "model_type": "qwen2",
  "num_attention_heads": 14,
  "num_hidden_layers": 24,
  "num_key_value_heads": 2,
  "rms_norm_eps": 1e-06,
  "rope_theta": 1000000.0,
  "sliding_window": 32768,
  "tie_word_embeddings": true,
  "torch_dtype": "bfloat16",
  "transformers_version": "4.40.1",
  "use_cache": true,
  "use_mrope": false,
  "use_sliding_window": false,
  "vocab_size": 151936
}

The model parameters associated with the architecture:  

- total MLP parameters = L × 3 × H × I = 24 × 13,074,432 = 313,786,368
- total attention parameters = L × (1,835,008 + 1,152) = 44,067,840
- embedding parameters = V × H = 151,936 × 896 = 136,134,656
- RMSNorm parameters = (2 × L + 1) × H = (2 × 24 + 1) × 896 = 43,904
- total parameters = 313,786,368 + 44,067,840 + 136,134,656 + 43,904 = 494,032,768

The required avg bits per parameter based on the model memory:

- FP16 weight memory = 494,032,768 × 2 / 2^20 = 942.29 MiB
- required memory reduction = 942.29 - 384 = 558.29 MiB
- maximum average bits per parameter = 384 × 2^20 × 8 / 494,032,768 ≈ 6.52 bits  

The goal here is to find mixed precision RTN quantizations across the architecture to meet the memory requirement. I could naively quantize the whole model to INT4 and meet the budget easily because it is below the avg bits per parameter. However, because there is another requirement of only a 5% increase in perplexity, I want to focus on doing the least amount of quantization in an intelligent way to ensure perplexity doesn't increase too much. (If I were to quantize the whole model to INT4, I don't think I'd meet that goal.) And I believe there is no way to analytically estimate the impact of INT4 on perplexity without running the experiment, so I will use mixed precision and intelligently decide which weights, and at which precision, to quantize.  

Memory calculations: 
- memory (MiB) = N × b / (8 × 2^20)
- savings (MiB) = N × (16 - b) / (8 × 2^20)

Based on the architecture and parameter calculations, there are three main categories to quantize: 
- (1) the MLP parameters -> 
- (2) the tied embedding parameters (tied between in and out projections), and 
- (3) the attention parameters

Because there is an avg bits per paramter of 6.52, I know that I will use a combination of INT4 and INT8, and maybe keep some at FP16. Here is a table with estimations:

| Component           | Parameters  | FP16 memory | Selected precision | Estimated memory | Memory saved |
| ------------------- | ----------- | ----------- | ------------------ | ---------------- | ------------ |
| MLP                 | 313,786,368 | 598.50 MiB  | INT4               | 149.63 MiB       | 448.88 MiB   |
| Embedding / LM head | 136,134,656 | 259.66 MiB  | INT8               | 129.83 MiB       | 129.83 MiB   |
| Attention           | 44,067,840  | 84.05 MiB   | FP16               | 84.05 MiB        | 0.00 MiB     |
| RMSNorm             | 43,904      | 0.08 MiB    | FP16               | 0.08 MiB         | 0.00 MiB     |
| Quantization scales | -           | 0.00 MiB    | FP16               | 6.70 MiB         | -6.70 MiB    |
| Total               | 494,032,768 | 942.29 MiB  | Mixed              | 370.29 MiB       | 572.00 MiB   |

This table shows that choosing INT4 for MLP, INT8 for embedding, and keeping FP16 for attention will lead to meeting the memory requirement. However, now comes the decision on what group size to pick for the quantization to reduce outlier impact while keeping the memory below the budget.

| Group size | Number of scales | Scale memory | Total weight memory | Remaining budget | Result |
| ---------- | ---------------- | ------------ | ------------------- | ---------------- | ------ |
| 16         | 28,120,064       | 53.63 MiB    | 417.22 MiB          | -33.22 MiB       | FAIL   |
| 32         | 14,060,032       | 26.82 MiB    | 390.41 MiB          | -6.41 MiB        | FAIL   |
| 64         | 7,030,016        | 13.41 MiB    | 377.00 MiB          | 7.00 MiB         | PASS   |
| 128        | 3,515,008        | 6.70 MiB     | 370.29 MiB          | 13.71 MiB        | PASS   |

Based on the table results, we can go ahead and choose the group size of 64. I could also analytically determine whether 64 vs 128 leads to better reconstruction error but since I have the memory savings to use a group size of 64 and I assume that it would have better reconstruction error I simply chose to use it.  

So from all this, I have decided so far to quantize the MLP weights to INT4, the tied in and out projection (embeddings) to INT8 and to keep FP16 for the attention weights and RMSNorm parameters. 

On a side note: choosing to keep FP16 is also a specific decision because we only have 2 kv heads, meaning that keeping a higher precision for attention is beneficial since the impact of quantization has a higher effect due to the low group size for grouped query attention. 



I'm thinking if there is a tool that takes into consideration many of these starting assumptions. What pops to mind is AWQ and/or GPTQ because I want to quantize with the focus of keeping perplexity below my target. So then which technique to use? I could implement and benchmark both but there is likely an intelligent way to decide which one is better to use. 

I already know that GPTQ requires computing the Hessian, which is much more expensive than AWQ (a study (https://pmc.ncbi.nlm.nih.gov/articles/PMC11728678/?utm_source=chatgpt.com) does show this), e.g., for the MLP down proj which has shape (4864, 896), AWQ only needs a vector of 4864 elements whereas GPTQ requires the Hessian, which is a matrix of (4864, 4864). Assuming fp32 for both statistics, there is ~20KiB for AWQ and ~90MiB for GPTQ. 

