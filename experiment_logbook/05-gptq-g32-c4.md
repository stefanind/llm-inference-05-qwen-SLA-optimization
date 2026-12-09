## gptq group size 32 mlp using c4 calibration data

| Metric                  | Measured             | Candidate target       | Result |
| ----------------------- | -------------------- | ---------------------- | ------ |
| GPU-resident weights    | 382.58 MiB           | <= 384.00 MiB          | PASS   |
| Peak CUDA allocation    | 685.53 MiB           | -                      | -      |
| Perplexity              | 19.162 (1.064x FP16) | <= 18.919 (1.05x FP16) | FAIL   |
| p95 time to first token | 72.43 ms             | <= 300 ms              | PASS   |
| p95 decode time         | 51.29 ms/token       | <= 30 ms/token         | FAIL   |
| Completed requests      | 100 / 100            | 100 / 100              | PASS   |

Perplexity got worse than utilizing WikiText for the calibration data, which makes sense since we're also validating on WikiText. Utilizing C4 as the calibration data was a cheap and hopeful attempt of squeezing out a little more performance before going into harder and more expensive optimizations. But I am now at that point. 

However, I just realized something important. I haven't focused on the group size for the tied embeddings at all. I only narrowed the group size for the mlp weights. This is a mistake because the tied embeddings contain about 30% of the parameters. Therefore, instead of using the remaining budget to go from group size 64 on the MLP weights to group size 32, I should calculate what group size can be used for the embedding parameters.

To emphasize my mistake, I had gotten 19.205 for gptq group size 64 on the INT4 MLP weights, and 18.973 for gptq group size 32 on the INT4 MLP weights. Reducing the group size led to this decrease in perplexity. Since the INT8 embedding weights are currently at group size of 896, it is immediately clear to me that I should have used the remainder of the budget to reduce this group size rather than going from 64 to 32 in the MLP weights.

Therefore, going back to assuming the memory used for GPTQ with group size 64 (03-gptq.md experiment results). The following table shows what group size we have enough memory for the INT8 embedding weights.  

| Group size | Number of scales | Scale memory | Total weight memory | Remaining budget | Result |
| ---------- | ---------------- | ------------ | ------------------- | ---------------- | ------ |
| 16         | 8,508,416        | 16.23 MiB    | 389.17 MiB          | −5.17 MiB        | FAIL   |
| 28         | 4,861,952        | 9.27 MiB     | 382.21 MiB          | 1.79 MiB         | PASS   |
| 32         | 4,254,208        | 8.11 MiB     | 381.06 MiB          | 2.94 MiB         | PASS   |
| 64         | 2,127,104        | 4.06 MiB     | 377.00 MiB          | 7.00 MiB         | PASS   |

Here we have enough memory to utilize a group size of 28, but I will choose a group size of 32 because it aligns with the current GPTQ solver. Therefore, after implementing this, I believe I will achieve the target perplexity which means I can then focus on reducing decode throughput.  