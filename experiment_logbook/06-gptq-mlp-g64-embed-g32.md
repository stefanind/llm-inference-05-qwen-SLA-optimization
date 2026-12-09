## gptq mlp gs64 embed gs32

| Metric                  | Measured             | Candidate target       | Result |
| ----------------------- | -------------------- | ---------------------- | ------ |
| GPU-resident weights    | 381.06 MiB           | <= 384.00 MiB          | PASS   |
| Peak CUDA allocation    | 684.37 MiB           | -                      | -      |
| Perplexity              | 19.201 (1.066x FP16) | <= 18.919 (1.05x FP16) | FAIL   |
| p95 time to first token | 67.69 ms             | <= 300 ms              | PASS   |
| p95 decode time         | 49.04 ms/token       | <= 30 ms/token         | FAIL   |
| Completed requests      | 100 / 100            | 100 / 100              | PASS   |

From this experiment it is quite clear that utilizing memory budget on group size for the tied embeddings is not helpful. This makes me wonder if using memory budget on the tied embeddings is helpful at all. For instance, if we put it to INT4 rather than INT8 and use this remaining memory budget to reduce the group size to be even more precise for the MLP weights (e.g., group size of 16), would that be more beneficial? This also makes me look back in hindsight to claim that I should have run ablation experiments at the start to see the impact of quantization on perplexity on different weights.  

To take that attitude, I will simply run a group size of 16 on the MLPs as an experiment (knowing that it won't meet the memory contract) to see if it will bring perplexity below the requirement. If it does, then I will gain memory back by further quantizing the tied embeddings. Since I know extra precision for them leads to small gains in perplexity, I assume quantizing it to INT4 with a small group size to gain memory back will likely be sufficient. 

Therefore, I will run the next experiment by using group size 16 for the MLPs while expecting the memory constraint to fail. 

